#include "runtime/qwen35moe.hpp"
#include "third_party/cpp-httplib/httplib.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: faf_omni_bridge <weights.faf> [port=8736] [capacity=32768]\n");
        return 1;
    }
    const std::string weights = argv[1];
    const int port = (argc >= 3) ? std::atoi(argv[2]) : 8736;
    const int64_t capacity = (argc >= 4) ? std::atoll(argv[3]) : 32768;

    auto t0 = std::chrono::steady_clock::now();
    faf::Qwen35MoeModel model(weights);
    faf::Qwen35MoeSession session(model, capacity, /*max_tokens=*/2048, faf::PrefillMath::WmmaBf16, /*mtp=*/false,
                                  faf::KvFormat::Q8);
    auto t1 = std::chrono::steady_clock::now();
    double boot_s = std::chrono::duration<double>(t1 - t0).count();
    const int64_t D = model.dims().d;
    std::fprintf(stderr, "[faf_omni_bridge] loaded %s (layers=%lld, d=%lld, cap=%lld) in %.2fs, listening on 127.0.0.1:%d\n",
                 weights.c_str(), (long long)model.dims().layers, (long long)D, (long long)capacity, boot_s, port);

    std::mutex mu;
    httplib::Server svr;
    svr.set_payload_max_length(128u << 20);

    svr.Get("/health", [&](const httplib::Request &, httplib::Response &res) {
        std::lock_guard<std::mutex> lk(mu);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "{\"status\":\"ok\",\"pos\":%lld,\"d\":%lld,\"layers\":%lld,\"capacity\":%lld}",
                      (long long)session.pos(0), (long long)D, (long long)model.dims().layers, (long long)capacity);
        res.set_content(buf, "application/json");
    });

    svr.Post("/v1/omni/reset", [&](const httplib::Request &, httplib::Response &res) {
        std::lock_guard<std::mutex> lk(mu);
        session.reset(0);
        res.set_content("{\"pos\":0}", "application/json");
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

    svr.listen("127.0.0.1", port);
    return 0;
}
