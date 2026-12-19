// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once

#include "modules/aie2_q4nx_host.hpp"

#include <map>

namespace flm::q4nx {

// One cache per immutable model weight set. Declare it after the runner so
// the mapped BOs are released before the runtime context.
class Q4MvWeightCache {
public:
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        weights_.clear();
        used_ = 0;
    }

    template <typename Output, typename Pack>
    bool try_matvec(Aie2LinearRunner& runner, Output* y, const uint16_t* x,
                    const uint8_t* source, int rows, int cols, size_t variant,
                    const char* tag, const Pack& pack) {
        if (!source) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (!runner.can_decode_on_npu(rows, cols)) return false;
        const auto key = std::make_tuple(reinterpret_cast<uintptr_t>(source), rows, cols, variant);
        auto pos = weights_.find(key);
        if (pos == weights_.end()) {
            const uint64_t bytes = flm::aie2::q4mv_weight_bytes(rows, cols);
            if (bytes > kCapacity - used_) return false;
            auto bo = runner.alloc_weight_bo(static_cast<size_t>(bytes));
            if (!bo.valid() || !pack(bo.ptr)) return false;
            try {
                bo.sync_to_device();
            } catch (const std::exception&) {
                return false;
            }
            pos = weights_.emplace(key, std::move(bo)).first;
            used_ += pos->second.bytes;
        }
        const auto& bo = pos->second;
        const qmat weight{bo.ptr, rows, cols, false, 2, 0, 0};
        if constexpr (std::is_same_v<Output, float>) {
            return runner.try_linear_vec_f32_bo(y, weight, bo, 0, x, tag);
        } else {
            return runner.try_linear_vec_bo(y, weight, bo, 0, x, tag);
        }
    }

private:
    static constexpr size_t kCapacity = 512ull * 1024 * 1024;
    std::mutex mutex_;
    std::map<std::tuple<uintptr_t, int, int, size_t>, flm::aie2::Q4MvWeightBo> weights_;
    size_t used_ = 0;
};

} // namespace flm::q4nx
