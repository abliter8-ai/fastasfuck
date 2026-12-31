#include "common/check.hpp"
#include "runtime/minicpm_audio.hpp"
#include "runtime/minicpm_flow.hpp"
#include "runtime/minicpm_hift.hpp"
#include "runtime/minicpm_tts.hpp"
#include "runtime/minicpm_vision.hpp"
#include "runtime/qwen35moe.hpp"
#include "serve/qwen_session_backend.hpp"
#include "third_party/cpp-httplib/httplib.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <netinet/tcp.h>
#include <random>
#include <string>
#include <sys/socket.h>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: faf_omni_bridge <weights.faf> [port=8736] [capacity=32768] "
                     "[--vision <vision.faf>] [--audio <audio.faf>] [--tts <tts.faf>] "
                     "[--flow <flow.safetensors>] [--hift <hift.safetensors>]\n");
        return 1;
    }
    const std::string weights = argv[1];
    int port = 8736;
    int64_t capacity = 32768;
    std::string vision_path, audio_path, tts_path, flow_path, hift_path;

    int pos_idx = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--vision" && i + 1 < argc) vision_path = argv[++i];
        else if (a == "--audio" && i + 1 < argc) audio_path = argv[++i];
        else if (a == "--tts" && i + 1 < argc) tts_path = argv[++i];
        else if (a == "--flow" && i + 1 < argc) flow_path = argv[++i];
        else if (a == "--hift" && i + 1 < argc) hift_path = argv[++i];
        else if (pos_idx == 0) { port = std::atoi(argv[i]); ++pos_idx; }
        else if (pos_idx == 1) { capacity = std::atoll(argv[i]); ++pos_idx; }
    }

    auto t0 = std::chrono::steady_clock::now();
    faf::Qwen35MoeModel model(weights);
    faf::Qwen35MoeSession session(model, capacity, /*max_tokens=*/2048, faf::PrefillMath::WmmaBf16, /*mtp=*/false,
                                  faf::KvFormat::Q8);
    std::optional<faf::AblitSpec> ablit_spec;
    bool uncensor_on = false;
    {
        const auto sibling = std::filesystem::path(weights).parent_path() / "uncensor_spec.json";
        std::error_code ec;
        if (std::filesystem::is_regular_file(sibling, ec)) {
            ablit_spec = faf::load_ablit_spec(sibling.string());
            session.set_ablit(*ablit_spec);
            session.set_ablit_enabled(false);
            std::fprintf(stderr, "[faf_omni_bridge] uncensor spec %s hidden=%lld layers=%zu\n",
                         sibling.c_str(), (long long)ablit_spec->hidden, ablit_spec->attn_w.size());
        } else {
            std::fprintf(stderr, "[faf_omni_bridge] no sibling uncensor spec at %s\n", sibling.c_str());
        }
    }

    std::unique_ptr<faf::MiniCpmVisionTower> vision;
    faf::MiniCpmVisionScratch vis_sc;
    if (!vision_path.empty()) vision = std::make_unique<faf::MiniCpmVisionTower>(vision_path);

    std::unique_ptr<faf::MiniCpmAudioTower> audio;
    faf::MiniCpmAudioState aud_st;
    if (!audio_path.empty()) audio = std::make_unique<faf::MiniCpmAudioTower>(audio_path);

    std::unique_ptr<faf::MiniCpmTtsModel> tts;
    faf::MiniCpmTtsState tts_st;
    if (!tts_path.empty()) tts = std::make_unique<faf::MiniCpmTtsModel>(tts_path);

    std::unique_ptr<faf::MiniCpmFlowModel> flow;
    faf::MiniCpmFlowState flow_st;
    faf::MiniCpmFlowSnapshot flow_snap;
    faf::DeviceBuffer<uint16_t> tts_in_dev;
    std::mt19937 tts_rng(std::random_device{}());
    if (!flow_path.empty()) flow = std::make_unique<faf::MiniCpmFlowModel>(flow_path);

    std::unique_ptr<faf::MiniCpmHiftVocoder> hift;
    faf::MiniCpmHiftScratch hift_st;
    if (!hift_path.empty()) hift = std::make_unique<faf::MiniCpmHiftVocoder>(hift_path);

    // Deterministic standard-normal rand_noise [80, 4096] for Flow Matching
    constexpr int64_t kNoiseLen = 4096;
    std::vector<float> flow_noise((size_t)(80 * kNoiseLen));
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (float &v : flow_noise) v = dist(rng);
    }
    std::vector<float> active_spk(192, 0.0f);

    hipStream_t tower_stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&tower_stream), "tower_stream create");

    auto t1 = std::chrono::steady_clock::now();
    double boot_s = std::chrono::duration<double>(t1 - t0).count();
    const int64_t D = model.dims().d;
    const bool t2w_native = (flow != nullptr && hift != nullptr);
    std::fprintf(stderr,
                 "[faf_omni_bridge] loaded %s (layers=%lld, d=%lld, cap=%lld, vision=%s, audio=%s, tts=%s, t2w=%s) "
                 "in %.2fs, listening on 127.0.0.1:%d\n",
                 weights.c_str(), (long long)model.dims().layers, (long long)D, (long long)capacity,
                 vision ? "native-hip" : "off", audio ? "native-hip" : "off",
                 tts ? "native-hip" : "off", t2w_native ? "native-hip" : "off", boot_s, port);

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
        char buf[768];
        std::snprintf(buf, sizeof(buf),
                      "{\"status\":\"ok\",\"pos\":%lld,\"d\":%lld,\"layers\":%lld,\"capacity\":%lld,"
                      "\"vision_native\":%s,\"audio_native\":%s,\"tts_native\":%s,\"token2wav_native\":%s,"
                      "\"audio_pos\":%lld,\"tts_pos\":%lld,\"uncensor\":%s,\"uncensor_spec\":%s}",
                      (long long)session.pos(0), (long long)D, (long long)model.dims().layers, (long long)capacity,
                      vision ? "true" : "false", audio ? "true" : "false",
                      tts ? "true" : "false", t2w_native ? "true" : "false",
                      (long long)aud_st.past_len, (long long)tts_st.past_len,
                      uncensor_on ? "true" : "false", ablit_spec ? "true" : "false");
        res.set_content(buf, "application/json");
    });

    svr.Post("/v1/omni/reset", [&](const httplib::Request &, httplib::Response &res) {
        std::lock_guard<std::mutex> lk(mu);
        session.reset(0);
        aud_st.reset();
        tts_st.reset();
        res.set_content("{\"pos\":0,\"audio_pos\":0,\"tts_pos\":0}", "application/json");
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
        int want_uncensor = uncensor_on ? 1 : 0;
        bool set_uncensor = false;
        if (req.has_param("uncensor")) {
            const std::string v = req.get_param_value("uncensor");
            if (v != "0" && v != "1") {
                res.status = 400;
                res.set_content("{\"error\":\"uncensor must be 0 or 1\"}", "application/json");
                return;
            }
            want_uncensor = v == "1" ? 1 : 0;
            set_uncensor = true;
        }
        if (want_uncensor == 1 && !ablit_spec) {
            res.status = 503;
            res.set_content("{\"error\":\"uncensor spec not loaded\"}", "application/json");
            return;
        }

        std::lock_guard<std::mutex> lk(mu);
        if (set_uncensor && ((want_uncensor == 1) != uncensor_on)) {
            session.reset(0);
            session.set_ablit_enabled(want_uncensor == 1);
            uncensor_on = want_uncensor == 1;
        }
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
        res.set_header("X-Out-Rows", std::to_string(out_rows));
        res.set_header("X-Out-Dim", std::to_string(out_dim));
        res.set_header("X-Faf-Ms", std::to_string(std::chrono::duration<double, std::milli>(s1 - s0).count()));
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
        res.set_header("X-Out-Rows", std::to_string(out_rows));
        res.set_header("X-Out-Dim", std::to_string(out_dim));
        res.set_header("X-Audio-Pos", std::to_string(aud_st.past_len));
        res.set_header("X-Faf-Ms", std::to_string(std::chrono::duration<double, std::milli>(s1 - s0).count()));
        res.set_content(std::move(out), "application/octet-stream");
    });

    svr.Post("/v1/omni/tts_forward", [&](const httplib::Request &req, httplib::Response &res) {
        if (!tts) {
            res.status = 503;
            res.set_content("{\"error\":\"native tts model not loaded\"}", "application/json");
            return;
        }
        const bool do_reset = (req.has_param("reset") && req.get_param_value("reset") == "1");
        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        if (do_reset) tts_st.reset();
        if (req.has_param("token_id")) {
            const int32_t tid = std::stoi(req.get_param_value("token_id"));
            tts->forward_code_token(tid, tts_st, tower_stream);
        } else {
            const size_t row_bytes = (size_t)tts->dims().hidden * 2;
            if (req.body.empty() || (req.body.size() % row_bytes) != 0) {
                res.status = 400;
                res.set_content("{\"error\":\"bad tts embeds body\"}", "application/json");
                return;
            }
            const int64_t t_new = (int64_t)(req.body.size() / row_bytes);
            tts_st.ensure(tts->dims(), t_new, faf::kernels::Act::BF16);
            FAF_HIP_CHECK(hipMemcpyAsync(tts_st.x.get(), req.body.data(), req.body.size(),
                                         hipMemcpyHostToDevice, tower_stream), "tts H2D");
            tts->forward_embeds(reinterpret_cast<const uint16_t *>(tts_st.x.get()), t_new, tts_st, tower_stream);
        }
        std::string out((size_t)tts->dims().vocab_code * 2, '\0');
        FAF_HIP_CHECK(hipMemcpyAsync(out.data(), tts_st.logits.get(), out.size(),
                                     hipMemcpyDeviceToHost, tower_stream), "tts D2H");
        FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "tts sync");
        auto s1 = std::chrono::steady_clock::now();
        res.set_header("X-Tts-Pos", std::to_string(tts_st.past_len));
        res.set_header("X-Faf-Ms", std::to_string(std::chrono::duration<double, std::milli>(s1 - s0).count()));
        res.set_content(std::move(out), "application/octet-stream");
    });


    svr.Post("/v1/omni/tts_hidden", [&](const httplib::Request &req, httplib::Response &res) {
        if (!tts) {
            res.status = 503;
            res.set_content("{\"error\":\"native tts model not loaded\"}", "application/json");
            return;
        }
        const size_t row_bytes = (size_t)tts->dims().hidden * 2;
        if (req.body.empty() || (req.body.size() % row_bytes) != 0) {
            res.status = 400;
            res.set_content("{\"error\":\"bad tts embeds body\"}", "application/json");
            return;
        }
        const int64_t t_new = (int64_t)(req.body.size() / row_bytes);
        const bool do_reset = (req.has_param("reset") && req.get_param_value("reset") == "1");
        const bool last_only = (req.has_param("last_only") && req.get_param_value("last_only") == "1");
        const int64_t out_rows = last_only ? 1 : t_new;

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        if (do_reset) tts_st.reset();
        tts_st.ensure(tts->dims(), t_new, faf::kernels::Act::BF16);
        FAF_HIP_CHECK(hipMemcpyAsync(tts_st.x.get(), req.body.data(), req.body.size(),
                                     hipMemcpyHostToDevice, tower_stream), "tts_h H2D");
        tts->forward_embeds(reinterpret_cast<const uint16_t *>(tts_st.x.get()), t_new, tts_st, tower_stream);
        std::string out((size_t)out_rows * row_bytes, '\0');
        const uint8_t *src = last_only ? (tts_st.x.get() + (size_t)(t_new - 1) * row_bytes) : tts_st.x.get();
        FAF_HIP_CHECK(hipMemcpyAsync(out.data(), src, out.size(), hipMemcpyDeviceToHost, tower_stream), "tts_h D2H");
        FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "tts_h sync");
        auto s1 = std::chrono::steady_clock::now();
        res.set_header("X-Tts-Pos", std::to_string(tts_st.past_len));
        res.set_header("X-Faf-Ms", std::to_string(std::chrono::duration<double, std::milli>(s1 - s0).count()));
        res.set_content(std::move(out), "application/octet-stream");
    });


    svr.Post("/v1/omni/tts_generate_chunk", [&](const httplib::Request &req, httplib::Response &res) {
        if (!tts) {
            res.status = 503;
            res.set_content("{\"error\":\"native tts model not loaded\"}", "application/json");
            return;
        }
        const int64_t H = tts->dims().hidden;
        const int64_t V = tts->dims().vocab_code;
        const size_t row_bytes = (size_t)H * 2;
        if (req.body.empty() || (req.body.size() % row_bytes) != 0) {
            res.status = 400;
            res.set_content("{\"error\":\"body must be non-empty BF16 [T, 768]\"}", "application/json");
            return;
        }
        const int64_t t_cond = (int64_t)(req.body.size() / row_bytes);
        const bool do_reset = (req.has_param("reset") && req.get_param_value("reset") == "1");
        const int max_new = req.has_param("max_new") ? std::max(1, std::min(512, std::stoi(req.get_param_value("max_new")))) : 26;
        const int min_new = req.has_param("min_new") ? std::max(0, std::stoi(req.get_param_value("min_new"))) : 0;
        const int eos_id = req.has_param("eos") ? std::stoi(req.get_param_value("eos")) : 6561;
        const float temp = req.has_param("temp") ? std::max(1e-4f, std::stof(req.get_param_value("temp"))) : 0.8f;
        const float rep_pen = req.has_param("rep_pen") ? std::stof(req.get_param_value("rep_pen")) : 1.05f;
        const bool force_no_stop = (req.has_param("force_no_stop") && req.get_param_value("force_no_stop") == "1");

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        if (do_reset) tts_st.reset();
        const size_t n_u16 = (size_t)(t_cond * H);
        if (tts_in_dev.size() < n_u16) tts_in_dev = faf::DeviceBuffer<uint16_t>(n_u16, "tts_in");
        FAF_HIP_CHECK(hipMemcpyAsync(tts_in_dev.get(), req.body.data(), req.body.size(),
                                     hipMemcpyHostToDevice, tower_stream), "tts_gen H2D");

        std::vector<uint16_t> h_logits_bf16((size_t)V);
        std::vector<float> logits((size_t)V);
        std::vector<int32_t> generated;
        generated.reserve((size_t)max_new);
        std::vector<uint8_t> seen((size_t)V, 0);

        int t_end = 0;
        int32_t prev_tok = 0;
        for (int t = 0; t < max_new; ++t) {
            if (t == 0) {
                tts->forward_embeds(tts_in_dev.get(), t_cond, tts_st, tower_stream);
            } else {
                tts->forward_code_token(prev_tok, tts_st, tower_stream);
            }
            FAF_HIP_CHECK(hipMemcpyAsync(h_logits_bf16.data(), tts_st.logits.get(), (size_t)V * 2,
                                         hipMemcpyDeviceToHost, tower_stream), "tts_gen logits D2H");
            FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "tts_gen sync");

            for (int64_t i = 0; i < V; ++i) {
                uint32_t u = ((uint32_t)h_logits_bf16[(size_t)i]) << 16;
                float f;
                std::memcpy(&f, &u, 4);
                logits[(size_t)i] = f / temp;
            }
            if (t > 0 && rep_pen != 1.0f) {
                for (int64_t tok = 0; tok < V; ++tok) {
                    if (seen[(size_t)tok]) {
                        float &v = logits[(size_t)tok];
                        v = (v < 0.0f) ? (v * rep_pen) : (v / rep_pen);
                    }
                }
            }
            if ((force_no_stop || t < min_new) && eos_id >= 0 && eos_id < V) {
                logits[(size_t)eos_id] = -1e30f;
            }
            // Stable softmax + multinomial sample
            float mx = -1e30f;
            for (int64_t i = 0; i < V; ++i) if (logits[(size_t)i] > mx) mx = logits[(size_t)i];
            double sum = 0.0;
            for (int64_t i = 0; i < V; ++i) {
                float p = std::exp(logits[(size_t)i] - mx);
                logits[(size_t)i] = p;
                sum += (double)p;
            }
            std::uniform_real_distribution<double> u01(0.0, sum);
            double r = u01(tts_rng);
            int32_t next_tok = (int32_t)(V - 1);
            double acc = 0.0;
            for (int64_t i = 0; i < V; ++i) {
                acc += (double)logits[(size_t)i];
                if (acc >= r) { next_tok = (int32_t)i; break; }
            }
            t_end = t;
            if (next_tok == eos_id) {
                break;
            }
            generated.push_back(next_tok);
            if (next_tok >= 0 && next_tok < V) seen[(size_t)next_tok] = 1;
            prev_tok = next_tok;
        }
        // Match modeling_minicpmo.py: return new_tokens[:, 0:t_end, :]
        const int n_ret = std::min((int)generated.size(), t_end);
        std::string out;
        out.resize((size_t)n_ret * 4);
        if (n_ret > 0) std::memcpy(out.data(), generated.data(), out.size());
        auto s1 = std::chrono::steady_clock::now();
        res.set_header("X-Tts-Pos", std::to_string(tts_st.past_len));
        res.set_header("X-Faf-Ms", std::to_string(std::chrono::duration<double, std::milli>(s1 - s0).count()));
        res.set_content(std::move(out), "application/octet-stream");
    });

    svr.Post("/v1/omni/token2wav_setup", [&](const httplib::Request &req, httplib::Response &res) {
        if (!t2w_native) {
            res.status = 503;
            res.set_content("{\"error\":\"native token2wav not loaded\"}", "application/json");
            return;
        }
        if (req.body.size() < 8) {
            res.status = 400;
            res.set_content("{\"error\":\"body too short\"}", "application/json");
            return;
        }
        int32_t t_pt = 0, t_pf = 0;
        std::memcpy(&t_pt, req.body.data(), 4);
        std::memcpy(&t_pf, req.body.data() + 4, 4);
        const size_t expected = 8 + (size_t)t_pt * 4 + (size_t)t_pf * 80 * 4 + 192 * 4;
        if (t_pt < 3 || t_pf < 1 || req.body.size() != expected) {
            res.status = 400;
            res.set_content("{\"error\":\"bad token2wav_setup payload size\"}", "application/json");
            return;
        }
        const auto *pt = reinterpret_cast<const int32_t *>(req.body.data() + 8);
        const auto *pf = reinterpret_cast<const float *>(req.body.data() + 8 + (size_t)t_pt * 4);
        const auto *spk = reinterpret_cast<const float *>(req.body.data() + 8 + (size_t)t_pt * 4 + (size_t)t_pf * 80 * 4);

        std::vector<int32_t> pt_cat(pt, pt + t_pt);
        for (int i = 0; i < 3; ++i) pt_cat.push_back(pt[i]);

        // FNV-1a 64-bit hash of the prompt payload for instant GPU cache restore on repeat turns
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : req.body) { h ^= (uint64_t)c; h *= 1099511628211ULL; }
        if (h == 0) h = 1;

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        std::memcpy(active_spk.data(), spk, 192 * sizeof(float));
        bool cache_hit = false;
        if (flow_snap.key_hash == h) {
            flow_snap.restore(flow_st, tower_stream);
            cache_hit = true;
        } else {
            flow->setup_cache(pt_cat.data(), (int64_t)pt_cat.size(), pf, t_pf, active_spk.data(),
                              flow_noise.data(), kNoiseLen, flow_st, tower_stream);
            flow_snap.save(h, flow_st, tower_stream);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "t2w setup sync");
        auto s1 = std::chrono::steady_clock::now();
        char buf[192];
        std::snprintf(buf, sizeof(buf), "{\"status\":\"ok\",\"prompt_mel_frames\":%d,\"cached\":%s,\"ms\":%.2f}",
                      t_pf, cache_hit ? "true" : "false", std::chrono::duration<double, std::milli>(s1 - s0).count());
        res.set_content(buf, "application/json");
    });

    svr.Post("/v1/omni/token2wav_chunk", [&](const httplib::Request &req, httplib::Response &res) {
        if (!t2w_native) {
            res.status = 503;
            res.set_content("{\"error\":\"native token2wav not loaded\"}", "application/json");
            return;
        }
        if (req.body.empty() || (req.body.size() % 4) != 0) {
            res.status = 400;
            res.set_content("{\"error\":\"body must be non-empty int32 tokens\"}", "application/json");
            return;
        }
        const int64_t t_tok = (int64_t)(req.body.size() / 4);
        const bool last_chunk = (req.has_param("last_chunk") && req.get_param_value("last_chunk") == "1");
        const auto *tok = reinterpret_cast<const int32_t *>(req.body.data());

        std::lock_guard<std::mutex> lk(mu);
        auto s0 = std::chrono::steady_clock::now();
        const int64_t t_mel = flow->inference_chunk(tok, t_tok, active_spk.data(), flow_noise.data(), kNoiseLen,
                                                    last_chunk, flow_st, tower_stream);
        hift->synthesize(flow_st.mel_out_ct.get(), t_mel, hift_st, tower_stream);
        const int64_t n_samples = t_mel * 480;
        std::vector<float> wav((size_t)n_samples);
        FAF_HIP_CHECK(hipMemcpyAsync(wav.data(), hift_st.wav_out.get(), (size_t)n_samples * sizeof(float),
                                     hipMemcpyDeviceToHost, tower_stream), "t2w D2H");
        FAF_HIP_CHECK(hipStreamSynchronize(tower_stream), "t2w chunk sync");
        std::string pcm((size_t)n_samples * 2, '\0');
        auto *pcm16 = reinterpret_cast<int16_t *>(pcm.data());
        for (int64_t i = 0; i < n_samples; ++i) {
            const float c = std::max(-1.0f, std::min(1.0f, wav[(size_t)i]));
            pcm16[i] = (int16_t)std::lrint(c * 32767.0f);
        }
        auto s1 = std::chrono::steady_clock::now();
        res.set_header("X-Samples", std::to_string(n_samples));
        res.set_header("X-Faf-Ms", std::to_string(std::chrono::duration<double, std::milli>(s1 - s0).count()));
        res.set_content(std::move(pcm), "application/octet-stream");
    });

    svr.listen("127.0.0.1", port);
    FAF_HIP_CHECK(hipStreamDestroy(tower_stream), "tower_stream destroy");
    return 0;
}
