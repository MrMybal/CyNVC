// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/encoding.hpp"

#include <algorithm>
#include <cmath>

namespace cynvc {

namespace {

inline float clamp01(float v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0f;
    }
    return std::clamp(v, 0.0f, 1.0f);
}

} // namespace

void packQueryInput(const NvcGpuParams& params,
                    const float shadingPos[3],
                    const float lightPos[3],
                    std::span<float> dst) noexcept {
    const float sx = clamp01((shadingPos[0] - params.worldMin[0]) * params.worldInvExtent[0]);
    const float sy = clamp01((shadingPos[1] - params.worldMin[1]) * params.worldInvExtent[1]);
    const float sz = clamp01((shadingPos[2] - params.worldMin[2]) * params.worldInvExtent[2]);

    dst[0] = sx;
    dst[1] = sy;
    dst[2] = sz;

    if (params.encodingMode == static_cast<uint32_t>(EncodingMode::LightCluster)) {
        return;
    }

    if (params.lightPosFeature == static_cast<uint32_t>(LightPosFeature::DualHashGrid)) {
        dst[3] = clamp01((lightPos[0] - params.worldMin[0]) * params.worldInvExtent[0]);
        dst[4] = clamp01((lightPos[1] - params.worldMin[1]) * params.worldInvExtent[1]);
        dst[5] = clamp01((lightPos[2] - params.worldMin[2]) * params.worldInvExtent[2]);
        return;
    }

    // LightPos + DirDist (7 floats): [posNorm.xyz, unitDir.xyz, distNorm]
    const float dx = lightPos[0] - shadingPos[0];
    const float dy = lightPos[1] - shadingPos[1];
    const float dz = lightPos[2] - shadingPos[2];
    const float distSq = dx * dx + dy * dy + dz * dz;
    const float dist = std::sqrt(std::max(distSq, 0.0f));
    if (dist > 1e-6f) {
        const float invDist = 1.0f / dist;
        dst[3] = dx * invDist;
        dst[4] = dy * invDist;
        dst[5] = dz * invDist;
    } else {
        dst[3] = 0.0f;
        dst[4] = 0.0f;
        dst[5] = 1.0f;
    }
    dst[6] = clamp01(dist * params.invMaxDistance);
}

void packQueries(const NvcGpuParams& params,
                 std::span<const NvcQuery> queries,
                 std::span<float> dst) noexcept {
    const uint32_t inDim = params.inputDim;
    for (size_t i = 0; i < queries.size(); ++i) {
        packQueryInput(params, queries[i].shadingPos, queries[i].lightPos,
                       dst.subspan(i * inDim, inDim));
    }
}

void packTrainSamples(const NvcGpuParams& params,
                      std::span<const NvcTrainSample> samples,
                      std::span<float> dst) noexcept {
    const uint32_t inDim = params.inputDim;
    for (size_t i = 0; i < samples.size(); ++i) {
        packQueryInput(params, samples[i].shadingPos, samples[i].lightPos,
                       dst.subspan(i * inDim, inDim));
    }
}

} // namespace cynvc
