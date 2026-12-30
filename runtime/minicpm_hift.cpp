#include "runtime/minicpm_hift.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/safetensors.hpp"
#include "kernels/hift.hpp"

#include <algorithm>

namespace faf {

void MiniCpmHiftScratch::ensure(int64_t t_mel) {
    if (t_mel <= max_t_mel) return;
    const int64_t t_wav = t_mel * 480;
    const int64_t t_stft = t_wav / 4 + 1;
    // Max intermediate elements: stage 2 has 64 * (t_mel * 120 + 1), stage 1 has 128 * (t_mel * 40) = 5120 * t_mel
    const int64_t max_feat = std::max<int64_t>(512 * t_mel * 8, 128 * t_mel * 40 + 1024);
    const int64_t max_feat2 = std::max<int64_t>(max_feat, 128 * (t_mel * 120 + 8));

    f0_a = DeviceBuffer<float>((size_t)(512 * t_mel), "hift.f0_a");
    f0_b = DeviceBuffer<float>((size_t)(512 * t_mel), "hift.f0_b");
    f0_out = DeviceBuffer<float>((size_t)t_mel, "hift.f0_out");
    s_stft = DeviceBuffer<float>((size_t)(18 * t_stft), "hift.s_stft");
    x = DeviceBuffer<float>((size_t)max_feat2, "hift.x");
    up_tmp = DeviceBuffer<float>((size_t)max_feat2, "hift.up_tmp");
    res_a = DeviceBuffer<float>((size_t)max_feat2, "hift.res_a");
    res_b = DeviceBuffer<float>((size_t)max_feat2, "hift.res_b");
    res_sum = DeviceBuffer<float>((size_t)max_feat2, "hift.res_sum");
    si = DeviceBuffer<float>((size_t)max_feat2, "hift.si");
    si_tmp = DeviceBuffer<float>((size_t)max_feat2, "hift.si_tmp");
    conv_post = DeviceBuffer<float>((size_t)(18 * (t_mel * 120 + 4)), "hift.conv_post");
    wav_out = DeviceBuffer<float>((size_t)t_wav, "hift.wav_out");
    max_t_mel = t_mel;
}

const float *MiniCpmHiftVocoder::upload_f32(const SafetensorsFile &sf, const std::string &name,
                                            std::vector<int64_t> *shape) {
    const TensorInfo &ti = sf.get(name);
    FAF_CHECK(ti.dtype == Dtype::F32, "MiniCpmHiftVocoder: expected F32 for '", name, "'");
    if (shape) *shape = ti.shape;
    DeviceBuffer<float> buf((size_t)ti.numel(), "hift.w");
    FAF_HIP_CHECK(hipMemcpy(buf.get(), sf.data(ti), ti.byte_length, hipMemcpyHostToDevice), "hift w H2D");
    const float *ptr = buf.get();
    storage_.push_back(std::move(buf));
    return ptr;
}

MiniCpmHiftVocoder::ConvW MiniCpmHiftVocoder::load_conv(const SafetensorsFile &sf, const std::string &prefix) {
    ConvW c;
    std::vector<int64_t> sh;
    c.w = upload_f32(sf, prefix + ".weight", &sh);
    FAF_CHECK(sh.size() == 3, "MiniCpmHiftVocoder: expected 3D conv weight ", prefix);
    c.c_out = sh[0];
    c.c_in = sh[1];
    c.k = sh[2];
    c.b = upload_f32(sf, prefix + ".bias");
    return c;
}

MiniCpmHiftVocoder::ResBlockW MiniCpmHiftVocoder::load_resblock(const SafetensorsFile &sf, const std::string &prefix) {
    ResBlockW rb;
    for (int i = 0; i < 3; ++i) {
        rb.convs1[i] = load_conv(sf, prefix + ".convs1." + std::to_string(i));
        rb.convs2[i] = load_conv(sf, prefix + ".convs2." + std::to_string(i));
        rb.act1[i] = upload_f32(sf, prefix + ".activations1." + std::to_string(i) + ".alpha");
        rb.act2[i] = upload_f32(sf, prefix + ".activations2." + std::to_string(i) + ".alpha");
    }
    rb.c = rb.convs1[0].c_out;
    rb.k = rb.convs1[0].k;
    return rb;
}

MiniCpmHiftVocoder::MiniCpmHiftVocoder(const std::string &path) {
    SafetensorsFile sf(path);
    const int f0_idxs[5] = {0, 2, 4, 6, 8};
    for (int i = 0; i < 5; ++i) {
        f0_convs_[i] = load_conv(sf, "f0_predictor.condnet." + std::to_string(f0_idxs[i]));
    }
    f0_cls_w_ = upload_f32(sf, "f0_predictor.classifier.weight");
    f0_cls_b_ = upload_f32(sf, "f0_predictor.classifier.bias");

    conv_pre_ = load_conv(sf, "conv_pre");
    conv_post_ = load_conv(sf, "conv_post");
    for (int i = 0; i < 3; ++i) {
        ups_[i] = load_conv(sf, "ups." + std::to_string(i));
        src_downs_[i] = load_conv(sf, "source_downs." + std::to_string(i));
        src_resblocks_[i] = load_resblock(sf, "source_resblocks." + std::to_string(i));
    }
    for (int i = 0; i < 9; ++i) {
        resblocks_[i] = load_resblock(sf, "resblocks." + std::to_string(i));
    }
}

void MiniCpmHiftVocoder::predict_f0(const float *mel_dev, int64_t t_mel, MiniCpmHiftScratch &sc,
                                    hipStream_t stream) const {
    sc.ensure(t_mel);
    // condnet[0]: right-causal k=4 (pad_left=0, pad_right=3) + ELU
    kernels::hift_conv1d_f32(mel_dev, f0_convs_[0].w, f0_convs_[0].b, sc.f0_a.get(),
                             f0_convs_[0].c_in, t_mel, f0_convs_[0].c_out, f0_convs_[0].k, 1, 1,
                             /*pad_left=*/0, /*pad_right=*/3, /*act=ELU*/ 1, false, stream);
    float *cur = sc.f0_a.get(), *nxt = sc.f0_b.get();
    for (int i = 1; i < 5; ++i) {
        // condnet[2,4,6,8]: left-causal k=3 (pad_left=2, pad_right=0) + ELU
        kernels::hift_conv1d_f32(cur, f0_convs_[i].w, f0_convs_[i].b, nxt,
                                 f0_convs_[i].c_in, t_mel, f0_convs_[i].c_out, f0_convs_[i].k, 1, 1,
                                 /*pad_left=*/2, /*pad_right=*/0, /*act=ELU*/ 1, false, stream);
        std::swap(cur, nxt);
    }
    kernels::hift_f0_head_f32(cur, f0_cls_w_, f0_cls_b_, sc.f0_out.get(), 512, t_mel, stream);
}

void MiniCpmHiftVocoder::run_resblock(const ResBlockW &rb, const float *in, float *out,
                                      float *tmp_a, float *tmp_b, int64_t t, hipStream_t stream) const {
    if (out != in) {
        FAF_HIP_CHECK(hipMemcpyAsync(out, in, (size_t)(rb.c * t) * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream), "rb copy");
    }
    for (int i = 0; i < 3; ++i) {
        const int64_t dil = rb.dilations[i];
        const int64_t pad1 = (rb.k * dil - dil);  // causal_padding for odd k
        const int64_t pad2 = (rb.k - 1);
        kernels::hift_snake_f32(out, rb.act1[i], tmp_a, rb.c, t, stream);
        kernels::hift_conv1d_f32(tmp_a, rb.convs1[i].w, rb.convs1[i].b, tmp_b,
                                 rb.c, t, rb.c, rb.k, 1, dil, pad1, 0, 0, false, stream);
        kernels::hift_snake_f32(tmp_b, rb.act2[i], tmp_a, rb.c, t, stream);
        kernels::hift_conv1d_f32(tmp_a, rb.convs2[i].w, rb.convs2[i].b, out,
                                 rb.c, t, rb.c, rb.k, 1, 1, pad2, 0, 0, /*add_to_out=*/true, stream);
    }
}

void MiniCpmHiftVocoder::decode(const float *mel_dev, const float *source_dev, int64_t t_mel,
                                MiniCpmHiftScratch &sc, hipStream_t stream) const {
    sc.ensure(t_mel);
    const int64_t t_wav = t_mel * 480;
    const int64_t t_stft = t_wav / 4 + 1;

    // 1. Source STFT [18, t_stft]
    kernels::hift_stft16_f32(source_dev, sc.s_stft.get(), t_wav, stream);

    // 2. conv_pre (right-causal, k=5, pad_right=4): [80, t_mel] -> [512, t_mel]
    kernels::hift_conv1d_f32(mel_dev, conv_pre_.w, conv_pre_.b, sc.x.get(),
                             conv_pre_.c_in, t_mel, conv_pre_.c_out, conv_pre_.k, 1, 1,
                             0, conv_pre_.k - 1, 0, false, stream);

    int64_t cur_c = 512;
    int64_t cur_t = t_mel;

    // 3. 3 upsample stages (8x -> 5x -> 3x)
    for (int i = 0; i < 3; ++i) {
        kernels::hift_leaky_relu_f32(sc.x.get(), cur_c * cur_t, 0.1f, stream);
        const int64_t up_t = cur_t * up_rates_[i];
        kernels::hift_upsample_nearest_f32(sc.x.get(), sc.up_tmp.get(), cur_c, cur_t, up_rates_[i], stream);
        const int64_t next_c = ups_[i].c_out;
        kernels::hift_conv1d_f32(sc.up_tmp.get(), ups_[i].w, ups_[i].b, sc.x.get(),
                                 cur_c, up_t, next_c, ups_[i].k, 1, 1, ups_[i].k - 1, 0, 0, false, stream);
        cur_c = next_c;
        cur_t = up_t;

        if (i == 2) {
            kernels::hift_reflect_pad1_f32(sc.x.get(), sc.up_tmp.get(), cur_c, cur_t, stream);
            cur_t += 1;
            FAF_HIP_CHECK(hipMemcpyAsync(sc.x.get(), sc.up_tmp.get(), (size_t)(cur_c * cur_t) * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream), "rpad copy");
        }

        // Source downsample + source_resblock + fusion add
        const int64_t sd_stride = src_down_strides_[i];
        const int64_t sd_pad = (sd_stride > 1) ? (sd_stride - 1) : 0;
        kernels::hift_conv1d_f32(sc.s_stft.get(), src_downs_[i].w, src_downs_[i].b, sc.si.get(),
                                 18, t_stft, cur_c, src_downs_[i].k, sd_stride, 1, sd_pad, 0, 0, false, stream);
        run_resblock(src_resblocks_[i], sc.si.get(), sc.si.get(), sc.res_a.get(), sc.res_b.get(), cur_t, stream);
        kernels::hift_axpby_f32(sc.x.get(), sc.si.get(), cur_c * cur_t, 1.0f, 1.0f, stream);

        // Average of 3 resblocks
        for (int j = 0; j < 3; ++j) {
            run_resblock(resblocks_[i * 3 + j], sc.x.get(), sc.si_tmp.get(), sc.res_a.get(), sc.res_b.get(), cur_t, stream);
            if (j == 0) {
                FAF_HIP_CHECK(hipMemcpyAsync(sc.res_sum.get(), sc.si_tmp.get(), (size_t)(cur_c * cur_t) * sizeof(float),
                                             hipMemcpyDeviceToDevice, stream), "rb sum0");
            } else {
                kernels::hift_axpby_f32(sc.res_sum.get(), sc.si_tmp.get(), cur_c * cur_t, 1.0f, 1.0f, stream);
            }
        }
        kernels::hift_axpby_f32(sc.res_sum.get(), nullptr, cur_c * cur_t, 1.0f / 3.0f, 0.0f, stream);
        FAF_HIP_CHECK(hipMemcpyAsync(sc.x.get(), sc.res_sum.get(), (size_t)(cur_c * cur_t) * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream), "rb out");
    }

    // 4. LeakyReLU(0.01) -> conv_post(64 -> 18, k=7, left-causal) -> ISTFT(n_fft=16, hop=4)
    kernels::hift_leaky_relu_f32(sc.x.get(), cur_c * cur_t, 0.01f, stream);
    kernels::hift_conv1d_f32(sc.x.get(), conv_post_.w, conv_post_.b, sc.conv_post.get(),
                             cur_c, cur_t, 18, conv_post_.k, 1, 1, conv_post_.k - 1, 0, 0, false, stream);
    kernels::hift_istft16_f32(sc.conv_post.get(), sc.wav_out.get(), cur_t, t_wav, 0.99f, stream);
}

}  // namespace faf
