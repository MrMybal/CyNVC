// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/wrs.hpp"

#include <algorithm>
#include <cmath>

namespace cynvc {

bool WrsReservoir::update(uint32_t candidateLight,
                          float targetPdf,
                          float proposalPdf,
                          float randomU) noexcept {
    ++candidateCount;
    if (!(targetPdf > 0.0f) || !(proposalPdf > 0.0f) || !std::isfinite(targetPdf) || !std::isfinite(proposalPdf)) {
        return false;
    }
    const float w = targetPdf / proposalPdf;
    weightSum += w;
    if (randomU * weightSum < w) {
        lightIndex = candidateLight;
        selectedTargetPdf = targetPdf;
        return true;
    }
    return false;
}

float WrsReservoir::unbiasedWeight() const noexcept {
    if (candidateCount == 0u || !(weightSum > 0.0f) || !(selectedTargetPdf > 0.0f)) {
        return 0.0f;
    }
    return weightSum / (static_cast<float>(candidateCount) * selectedTargetPdf);
}

float guidedTargetPdf(float unoccludedTargetPdf,
                      float predictedVis,
                      float minVisibility) noexcept {
    if (!(unoccludedTargetPdf > 0.0f) || !std::isfinite(unoccludedTargetPdf)) {
        return 0.0f;
    }
    const float vClamped = std::isfinite(predictedVis) ? std::clamp(predictedVis, 0.0f, 1.0f) : 0.0f;
    const float vFloor = std::clamp(minVisibility, 1e-4f, 1.0f);
    return unoccludedTargetPdf * std::max(vClamped, vFloor);
}

} // namespace cynvc
