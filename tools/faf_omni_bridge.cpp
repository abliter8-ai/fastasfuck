#include "common/check.hpp"
#include "runtime/minicpm_audio.hpp"
#include "runtime/minicpm_vision.hpp"
#include "runtime/qwen35moe.hpp"
#include "third_party/cpp-httplib/httplib.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: faf_omni_bridge <weights.faf> [port=8736] [capacity=32768] "
                     "[--vision <vision.faf>] [--audio <audio.faf>]\n");
        return 1;
    }
    const std::string weights = argv[1];
    int port = 8736;
    int64_t capacity = 32768;
    std::string vision_path;
    std::string audio_path;

    int pos_idx = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--vision" && i + 1 < argc) {
            vision_path = argv[++i];
        } else if (a == "--audio" && i + 1 < argc) {
            audio_path = argv[++i];
        } else if (pos_idx == 0) {
            port = std::atoi(argv[i]);
            ++pos_idx;
        } else if (pos_idx == 1) {
            capacity = std::atoll(argv[i]);
            ++pos_idx;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    faf::Qwen35MoeModel model(weights);
    faf::Qwen35MoeSession session(model, capacity, /*max_tokens=*/2048, faf::PrefillMath::WmmaBf16, /*mtp=*/false,
                                  faf::KvFormat::Q8);

    std::unique_ptr<faf::MiniCpmVisionTower> vision;
    faf::MiniCpmVisionScratch vis_sc;
    if (!vision_path.empty()) {
        vision = std::make_unique<faf::MiniCpmVisionTower>(vision_path);
    }

    std::unique_ptr<faf::MiniCpmAudioTower> audio;
    faf::MiniCpmAudioState aud_st;
    if (!audio_path.empty()) {
        audio = std::make_unique<faf::MiniCpmAudioTower>(audio_path);
    }

    hipStream_t tower_stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&tower_stream), "tower_stream create");

    auto t1 = std::chrono::steady_clock::now();
    double boot_s = std::chrono::duration<double>(t1 - t0).count();
    const int64_t D = model.dims().d;
    std::fprintf(stderr,
                 "[faf_omni_bridge] loaded %s (layers=%lld, d=%lld, cap=%lld, vision=%s, audio=%s) in %.2fs, "
                 "listening on 127.0.0.1:%d\n",
                 weights.c_str(), (long long)model.dims().layers, (long long)D, (long long)capacity,
                 vision ? "native-hip" : "off", audio ? "native-hip" : "off", boot_s, port);

    std::mutex mu;
    httplib::Server svr;
    svr.set_payload_max_length(128u << 20);
    svr.set_socket_options([](socket_t sock) {
        int yes = 1;
        ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    });

    svr.Get("/health", [&](const httplib::Request &, httplib::Response &res) {
        std::lock_guard<std::mutex> lk(mu);
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "{\"status\":\"ok\",\"pos\":%lld,\"d\":%lld,\"layers\":%lld,\"capacity\":%lld,"
                      "\"vision_native\":%s,\"audio_native\":%s,\"audio_pos\":%lld}",
                      (long long)session.pos(0), (long long)D, (long long)model.dims().layers, (long long)capacity,
                      vision ? "true" : "false", audio ? "true" : "false", (long long)aud_st.past_len);
        res.set_content(buf, "application/json");
    });

    svr.Post("/v1/omni/reset", [&](const httplib::Request &, httplib::Response &res) {
        std::lock_guard<std::mutex> lk(mu);
        session.reset(0);
        aud_st.reset();
        res.set_content("{\"pos\":0,\"audio_pos\":0}", "application/json");
    });

    svr.Post("/v1/omni/hidden", [&](const httplib::Request &req, httplib::Response &res) {
        const size_t row_bytes = (size_t)D * 2;
        if (req.body.empty() || (req.body.size() % row_bytes) != 0) {
            res.status = 400;
            res.set_content("{\"error\":\"body must be non-empty multiple of d*2 BF16 bytes\"}", "application/json");
            return;
        }
        const int64_t T = (int64_t)(req.body.size() / row_bytes);
        const bool last_only = (req.has_param("last_only") && req.get_param_value("last_only") == "1");
        const int64_t out_rows = last_only ? 1 : T;
        std::string out(out_rows * row_bytes, '\0');

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        session.forward_embeds_hidden(0, reinterpret_cast<const uint16_t *>(req.body.data()), T,
                                      reinterpret_cast<uint16_t *>(out.data()), last_only);
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        res.set_header("X-Faf-Pos", std::to_string(session.pos(0)));
        res.set_header("X-Faf-Ms", std::to_string(ms));
        res.set_content(std::move(out), "application/octet-stream");
    });

    svr.Post("/v1/omni/encode_vision", [&](const httplib::Request &req, httplib::Response &res) {
        if (!vision) {
            res.status = 503;
            res.set_content("{\"error\":\"native vision tower not loaded\"}", "application/json");
            return;
        }
        if (!req.has_param("h") || !req.has_param("w")) {
            res.status = 400;
            res.set_content("{\"error\":\"missing h or w query param\"}", "application/json");
            return;
        }
        const int64_t grid_h = std::stoll(req.get_param_value("h"));
        const int64_t grid_w = std::stoll(req.get_param_value("w"));
        const int64_t P = vision->dims().patch_size;
        const size_t expected_bytes = (size_t)(3 * P * grid_h * grid_w * P) * 2;
        if (grid_h < 4 || grid_w < 4 || (grid_h % 4) != 0 || (grid_w % 4) != 0 || req.body.size() != expected_bytes) {
            res.status = 400;
            res.set_content("{\"error\":\"bad grid or body byte length for BF16 pixel_values\"}", "application/json");
            return;
        }

        const int64_t out_rows = (grid_h / 4) * (grid_w / 4);
        const int64_t out_dim = vision->dims().out_hidden;
        std::string out((size_t)(out_rows * out_dim) * 2, '\0');

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        vis_sc.ensure(vision->dims(), grid_h, grid_w, faf::kernels::Act::BF16);
        FAF_HIP_CHECK(hipMemcpyAsync(vis_sc.pv_raw.get(), req.body.data(), expected_bytes,
                                     hipMemcpyHostToDevice, tower_stream), "vision H2D");
        vision->forward(reinterpret_cast<const uint16_t *>(vis_sc.pv_raw.get()), grid_h, grid_w, vis_sc, tower_stream);
        FAF_HIP_CHECK(hipMemcpyAsync(out.data(), vis_sc.out.get(), out.size(),
                                     hipMemcpyDeviceToHost, tower_stream), "vision D2H");
        FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "vision sync");
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();

        res.set_header("X-Out-Rows", std::to_string(out_rows));
        res.set_header("X-Out-Dim", std::to_string(out_dim));
        res.set_header("X-Faf-Ms", std::to_string(ms));
        res.set_content(std::move(out), "application/octet-stream");
    });

    svr.Post("/v1/omni/encode_audio", [&](const httplib::Request &req, httplib::Response &res) {
        if (!audio) {
            res.status = 503;
            res.set_content("{\"error\":\"native audio tower not loaded\"}", "application/json");
            return;
        }
        const int64_t mel_bins = audio->dims().mel_bins;
        const size_t col_bytes = (size_t)mel_bins * 2;
        if (req.body.empty() || (req.body.size() % col_bytes) != 0) {
            res.status = 400;
            res.set_content("{\"error\":\"body must be non-empty BF16 [80, t_mel]\"}", "application/json");
            return;
        }
        const int64_t t_mel = req.has_param("t_mel")
                                  ? std::stoll(req.get_param_value("t_mel"))
                                  : (int64_t)(req.body.size() / col_bytes);
        if ((size_t)(mel_bins * t_mel) * 2 != req.body.size()) {
            res.status = 400;
            res.set_content("{\"error\":\"t_mel does not match body byte length\"}", "application/json");
            return;
        }
        const bool do_reset = (req.has_param("reset") && req.get_param_value("reset") == "1");
        const int64_t prefix_trim = req.has_param("prefix_trim") ? std::stoll(req.get_param_value("prefix_trim")) : 0;
        const int64_t suffix_trim = req.has_param("suffix_trim") ? std::stoll(req.get_param_value("suffix_trim")) : 0;

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        if (do_reset) aud_st.reset();
        aud_st.ensure(audio->dims(), t_mel, faf::kernels::Act::BF16);
        FAF_HIP_CHECK(hipMemcpyAsync(aud_st.mel_raw.get(), req.body.data(), req.body.size(),
                                     hipMemcpyHostToDevice, tower_stream), "audio H2D");
        const int64_t out_rows = audio->forward_chunk(reinterpret_cast<const uint16_t *>(aud_st.mel_raw.get()),
                                                      t_mel, aud_st, tower_stream, nullptr, prefix_trim, suffix_trim);
        const int64_t out_dim = audio->dims().out_hidden;
        std::string out((size_t)(out_rows * out_dim) * 2, '\0');
        FAF_HIP_CHECK(hipMemcpyAsync(out.data(), aud_st.out.get(), out.size(),
                                     hipMemcpyDeviceToHost, tower_stream), "audio D2H");
        FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "audio sync");
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();

        res.set_header("X-Out-Rows", std::to_string(out_rows));
        res.set_header("X-Out-Dim", std::to_string(out_dim));
        res.set_header("X-Audio-Pos", std::to_string(aud_st.past_len));
        res.set_header("X-Faf-Ms", std::to_string(ms));
        res.set_content(std::move(out), "application/octet-stream");
    });

    svr.listen("127.0.0.1", port);
    FAF_HIP_CHECK(hipStreamDestroy(tower_stream), "tower_stream destroy");
    return 0;
}
