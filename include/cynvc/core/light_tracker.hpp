// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Lights that moved, appeared or disappeared: until the network has seen them again, its prediction
// describes the old light. A changed light gets a higher visibility floor, which falls back to
// minVisibility over a number of training steps. The floor stays positive for every light, so the
// estimator stays unbiased whatever the tracker says.

#pragma once

#include "cynvc/core/config.hpp"
#include "cynvc/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynvc {

// Layout of the light state shared with Slang (StructuredBuffer<uint>, see cynvcLightBoost):
//   [0] training steps done, [1] steps a boost lasts, [2] bits of the raised floor (float),
//   [3] number of ids, [4 + id] step of the last change + 1 (0 = no boost).
inline constexpr uint32_t kLightStateHeaderWords = 4u;

class LightChangeTracker {
public:
    LightChangeTracker() = default; // tracks nothing: every floor is minVisibility
    explicit LightChangeTracker(const NvcConfig& cfg);

    // The light moved, appeared, or took over the id of another one.
    [[nodiscard]] Status markChanged(uint32_t lightId);
    // The light is gone: its id gives no boost any more.
    [[nodiscard]] Status markRemoved(uint32_t lightId);
    // One training step was done (boosts do not fade while the weights are frozen).
    void advance() noexcept;

    // 1 right after a change, then linearly down to 0. 0 for ids that are not tracked.
    [[nodiscard]] float boost(uint32_t lightId) const noexcept;
    // Visibility floor of a light: minVisibility without boost, changedLightVisibility at full boost.
    [[nodiscard]] float floor(uint32_t lightId, float minVisibility) const noexcept;

    [[nodiscard]] uint32_t capacity() const noexcept;
    // True while at least one boost may not have faded.
    [[nodiscard]] bool anyBoost() const noexcept;
    [[nodiscard]] std::span<const uint32_t> words() const noexcept { return words_; }

private:
    [[nodiscard]] Status checkId(uint32_t lightId) const;

    std::vector<uint32_t> words_; // empty = nothing tracked
    uint32_t boostEnd_ = 0;       // step at which the most recent boost has faded
};

// Id whose boost applies to a query: the cluster in LightCluster mode (the output channel that has to
// be learned again), the light of NvcQuery::flags in LightPos mode. UINT32_MAX = none.
[[nodiscard]] uint32_t trackedLightId(const NvcGpuParams& params, const NvcQuery& query) noexcept;

// Probability of keeping a shadow ray for training: acceptProb without boost, 1 at full boost.
[[nodiscard]] float boostedAcceptProb(float acceptProb, float boost) noexcept;

} // namespace cynvc
