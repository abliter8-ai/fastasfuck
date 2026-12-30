#pragma once

#include "runtime/qwen35moe.hpp"
#include "serve/qwen_session_backend.hpp"

namespace faf {

struct Qwen35MoeTraits {
    using Model = Qwen35MoeModel;
    using Session = Qwen35MoeSession;
    using Snapshot = Qwen35MoeSnapshot;
    static constexpr const char *kClassName = "Qwen35MoeBackend";
    static constexpr const char *kArchName = "qwen35moe";
};

using Qwen35MoeBackend = QwenSessionBackend<Qwen35MoeTraits>;

}  // namespace faf
