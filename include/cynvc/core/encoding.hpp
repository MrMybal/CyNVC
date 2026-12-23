// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynvc/core/types.hpp"

#include <cstdint>
#include <span>

namespace cynvc {

// Deterministic CPU feature packing (bit-identical math to shaders/public/cynvc_common.slang).
//   - LightPos + DirDist      : [posNorm.x, posNorm.y, posNorm.z, dir.x, dir.y, dir.z, distNorm] (7 floats)
//   - LightPos + DualHashGrid : [posNorm.x, posNorm.y, posNorm.z, lightNorm.x, lightNorm.y, lightNorm.z] (6 floats)
//   - LightCluster            : [posNorm.x, posNorm.y, posNorm.z] (3 floats)
void packQueryInput(const NvcGpuParams& params,
                    const float shadingPos[3],
                    const float lightPos[3],
                    std::span<float> dst) noexcept;

// False for a position outside of the world box. The network answers there for the nearest point of the
// box, and a training sample would teach that point the visibility of another place: a host whose scene
// is larger than the box should keep neither.
[[nodiscard]] bool insideWorldBox(const NvcGpuParams& params, const float pos[3]) noexcept;

void packQueries(const NvcGpuParams& params,
                 std::span<const NvcQuery> queries,
                 std::span<float> dst) noexcept;

void packTrainSamples(const NvcGpuParams& params,
                      std::span<const NvcTrainSample> samples,
                      std::span<float> dst) noexcept;

} // namespace cynvc
