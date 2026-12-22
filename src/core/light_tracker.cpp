// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/light_tracker.hpp"

#include <algorithm>
#include <bit>
#include <string>

namespace cynvc {

namespace {

enum Word : uint32_t { kStep = 0, kDuration = 1, kFloorBits = 2, kCapacity = 3 };

} // namespace

LightChangeTracker::LightChangeTracker(const NvcConfig& cfg) {
    const uint32_t capacity = trackedLightCapacity(cfg);
    if (capacity == 0u) {
        return;
    }
    words_.assign(static_cast<size_t>(kLightStateHeaderWords) + capacity, 0u);
    words_[kDuration] = cfg.changedLightSteps;
    words_[kFloorBits] = std::bit_cast<uint32_t>(cfg.changedLightVisibility);
    words_[kCapacity] = capacity;
}

Status LightChangeTracker::checkId(uint32_t lightId) const {
    if (words_.empty()) {
        return Status::error(StatusCode::Unsupported, "Light tracking is off (NvcConfig::maxTrackedLights == 0)");
    }
    if (lightId >= capacity()) {
        return Status::error(StatusCode::OutOfRange,
            "Light id " + std::to_string(lightId) + " is out of range (" + std::to_string(capacity()) + " tracked)");
    }
    return Status::success();
}

Status LightChangeTracker::markChanged(uint32_t lightId) {
    if (auto st = checkId(lightId); !st.ok()) {
        return st;
    }
    words_[kLightStateHeaderWords + lightId] = words_[kStep] + 1u;
    boostEnd_ = words_[kStep] + words_[kDuration];
    return Status::success();
}

Status LightChangeTracker::markRemoved(uint32_t lightId) {
    if (auto st = checkId(lightId); !st.ok()) {
        return st;
    }
    words_[kLightStateHeaderWords + lightId] = 0u;
    return Status::success();
}

void LightChangeTracker::advance() noexcept {
    // Without a boost to fade, the clock stops: nothing to compute and nothing to upload.
    if (anyBoost()) {
        ++words_[kStep];
    }
}

float LightChangeTracker::boost(uint32_t lightId) const noexcept {
    if (lightId >= capacity()) {
        return 0.0f;
    }
    const uint32_t stamp = words_[kLightStateHeaderWords + lightId];
    if (stamp == 0u) {
        return 0.0f;
    }
    const uint32_t age = words_[kStep] + 1u - stamp;
    const uint32_t duration = words_[kDuration];
    return (age < duration) ? 1.0f - static_cast<float>(age) / static_cast<float>(duration) : 0.0f;
}

float LightChangeTracker::floor(uint32_t lightId, float minVisibility) const noexcept {
    const float b = boost(lightId);
    if (!(b > 0.0f)) {
        return minVisibility;
    }
    const float top = std::max(std::bit_cast<float>(words_[kFloorBits]), minVisibility);
    return minVisibility + (top - minVisibility) * b;
}

uint32_t LightChangeTracker::capacity() const noexcept {
    return words_.empty() ? 0u : words_[kCapacity];
}

bool LightChangeTracker::anyBoost() const noexcept {
    return !words_.empty() && words_[kStep] < boostEnd_;
}

uint32_t trackedLightId(const NvcGpuParams& params, const NvcQuery& query) noexcept {
    if (params.encodingMode == static_cast<uint32_t>(EncodingMode::LightCluster)) {
        return std::min(query.clusterId, std::max(params.outputDim, 1u) - 1u);
    }
    return query.flags - 1u; // 0 (no light) wraps to UINT32_MAX, which no tracker holds
}

float boostedAcceptProb(float acceptProb, float boost) noexcept {
    const float p = std::clamp(acceptProb, 0.0f, 1.0f);
    return p + (1.0f - p) * std::clamp(boost, 0.0f, 1.0f);
}

} // namespace cynvc
