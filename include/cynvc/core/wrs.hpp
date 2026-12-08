// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynvc/core/types.hpp"

#include <cstdint>

namespace cynvc {

// Deterministic PCG32 RNG for CPU Monte-Carlo / WRS tests (identical constants to Slang).
struct Pcg32 {
    uint32_t state = 0x853c49e6u;

    [[nodiscard]] static constexpr uint32_t hash(uint32_t v) noexcept {
        const uint32_t s = v * 747796405u + 2891336453u;
        const uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
        return (w >> 22u) ^ w;
    }

    constexpr explicit Pcg32(uint32_t seed = 1u) noexcept : state(hash(seed)) {}

    constexpr uint32_t nextUint() noexcept {
        state = state * 747796405u + 2891336453u;
        const uint32_t w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (w >> 22u) ^ w;
    }

    // Uniform float in [0, 1) with 24 bits of mantissa.
    constexpr float nextFloat() noexcept {
        return static_cast<float>(nextUint() >> 8u) * (1.0f / 16777216.0f);
    }
};

// Unbiased Weighted Reservoir Sampling (WRS / RIS) reservoir matching Slang CynvcReservoir.
struct WrsReservoir {
    uint32_t lightIndex = 0u;
    float weightSum = 0.0f;
    float selectedTargetPdf = 0.0f;
    uint32_t candidateCount = 0u;

    // Streams one candidate light with resampling weight w = targetPdf / proposalPdf.
    // Returns true if this candidate won the reservoir slot.
    bool update(uint32_t candidateLight,
                float targetPdf,
                float proposalPdf,
                float randomU) noexcept;

    // Final unbiased RIS weight: W = weightSum / (M * selectedTargetPdf).
    // Multiply by F(x, l*) * V_true(x, l*) to obtain an exact unbiased estimate of sum_l F(x, l) V(x, l).
    [[nodiscard]] float unbiasedWeight() const noexcept;

    [[nodiscard]] bool hasValidSample() const noexcept {
        return candidateCount > 0u && weightSum > 0.0f && selectedTargetPdf > 0.0f;
    }
};

// Computes guided target PDF:
//   p_guided(x, l) = p_unocc(x, l) * max(predictedVis, minVisibility)
[[nodiscard]] float guidedTargetPdf(float unoccludedTargetPdf,
                                    float predictedVis,
                                    float minVisibility) noexcept;

} // namespace cynvc
