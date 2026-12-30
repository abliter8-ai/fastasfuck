#pragma once

// Native HIP CausalHiFTGenerator (Token2Wav 24 kHz vocoder) for MiniCPM-o 5.5.
// Loads weight-norm folded FP32 safetensors directly onto GPU with zero Python/PyTorch dependencies.

#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace faf {

struct MiniCpmHiftScratch {
    DeviceBuffer<float> f0_a, f0_b, f0_out;
    DeviceBuffer<float> s_stft;
    DeviceBuffer<float> x, up_tmp, res_a, res_b, res_sum, si, si_tmp, conv_post, wav_out;
    int64_t max_t_mel = 0;

    void ensure(int64_t t_mel);
};

class MiniCpmHiftVocoder {
public:
    explicit MiniCpmHiftVocoder(const std::string &folded_safetensors_path);

    // Predict F0 [t_mel] from mel [80, t_mel] (FP32 on device).
    void predict_f0(const float *mel_dev, int64_t t_mel, MiniCpmHiftScratch &sc, hipStream_t stream) const;

    // Decode mel [80, t_mel] + harmonic source s [t_mel * 480] -> 24 kHz waveform [t_mel * 480] in sc.wav_out.
    void decode(const float *mel_dev, const float *source_dev, int64_t t_mel,
                MiniCpmHiftScratch &sc, hipStream_t stream) const;

private:
    struct ConvW {
        const float *w = nullptr;
        const float *b = nullptr;
        int64_t c_out = 0, c_in = 0, k = 0;
    };
    struct ResBlockW {
        int64_t c = 0, k = 0;
        std::array<int64_t, 3> dilations{1, 3, 5};
        std::array<ConvW, 3> convs1, convs2;
        std::array<const float *, 3> act1, act2;
    };

    const float *upload_f32(const class SafetensorsFile &sf, const std::string &name, std::vector<int64_t> *shape = nullptr);
    ConvW load_conv(const class SafetensorsFile &sf, const std::string &prefix);
    ResBlockW load_resblock(const class SafetensorsFile &sf, const std::string &prefix);
    void run_resblock(const ResBlockW &rb, const float *in, float *out, float *tmp_a, float *tmp_b,
                      int64_t t, hipStream_t stream) const;

    std::vector<DeviceBuffer<float>> storage_;
    std::array<ConvW, 5> f0_convs_;
    const float *f0_cls_w_ = nullptr, *f0_cls_b_ = nullptr;

    ConvW conv_pre_, conv_post_;
    std::array<ConvW, 3> ups_;
    std::array<int64_t, 3> up_rates_{8, 5, 3};
    std::array<ConvW, 3> src_downs_;
    std::array<int64_t, 3> src_down_strides_{15, 3, 1};
    std::array<ResBlockW, 3> src_resblocks_;
    std::array<ResBlockW, 9> resblocks_;
};

}  // namespace faf
