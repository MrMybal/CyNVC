// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/config.hpp"
#include "cynvc/core/types.hpp"

#include <cstdint>

namespace cynvc {

inline constexpr uint32_t kMinClusterCount = 1u;
inline constexpr uint32_t kMaxClusterCount = 64u; // Matches CyNNL CoopVec inline output limit
inline constexpr uint32_t kMaxTrackedLights = 1u << 20u;
inline constexpr uint32_t kMaxChangedLightSteps = 65536u;

struct NvcConfig {
    NvcPreset preset = NvcPreset::Balanced;
    EncodingMode encodingMode = EncodingMode::LightPos;
    LightPosFeature lightPosFeature = LightPosFeature::DirDist;

    // World AABB mapped to [0, 1]^3 for spatial HashGrid3D / TriangleWave encodings.
    // Box covered by the network. Its size is final; a session can move it (moveWorldBox).
    Vec3 worldMin{0.0f, 0.0f, 0.0f};
    Vec3 worldMax{10.0f, 6.0f, 10.0f};

    // Maximum light distance used to normalize distance into [0, 1].
    // 0.0f => automatically uses length(worldMax - worldMin).
    float maxDistance = 0.0f;

    // Defensive visibility lower bound v_min in (0, 1] guaranteeing 100% unbiasedness and
    // instant detection when previously occluded geometry/doors open.
    float minVisibility = 0.025f;

    // Number of light clusters when encodingMode == EncodingMode::LightCluster (in [1, 64]).
    uint32_t clusterCount = 16;

    // Optional Lite/ARM64 toggle: use parameter-free TriangleWave instead of 6-level HashGrid3D.
    bool liteUseTriangleWave = false;

    // Online training hyperparameters (Adam + EMA on CyNNL).
    float learningRate = 1.5e-2f;
    float encodingLearningRate = 2.0e-2f;
    float weightDecay = 1e-6f;
    float emaDecay = 0.95f;
    bool emaEnabled = true;
    bool emaBiasCorrectedWarmup = true;
    float lossScale = 128.0f;
    bool dynamicLossScale = false;

    // Initial output layer weight scale (small values start predictions near sigmoid(0) = 0.5).
    float outputLayerInitScale = 0.25f;

    uint64_t seed = 42;

    // Lights that move, appear or disappear (notifyLightChanged / notifyLightRemoved).
    // Number of light ids that can be marked in LightPos mode, 0 = off. In LightCluster mode the ids
    // are the clusters: any value above 0 tracks all of them.
    uint32_t maxTrackedLights = 0;
    // Visibility floor of a light right after a change (at least minVisibility). 0.5 is what an
    // untrained network answers; 1 ignores the network until it has learned the light again.
    float changedLightVisibility = 0.5f;
    // Training steps after which the floor is back to minVisibility.
    uint32_t changedLightSteps = 32;

    // Convenience preset builders.
    [[nodiscard]] static NvcConfig fromPreset(NvcPreset preset,
                                              EncodingMode mode = EncodingMode::LightPos,
                                              uint32_t clusterCount = 16) noexcept;
};

[[nodiscard]] Status validateConfig(const NvcConfig& cfg);

// Computes raw network input/output dimensions for a given NvcConfig.
[[nodiscard]] uint32_t computeInputDim(const NvcConfig& cfg) noexcept;
[[nodiscard]] uint32_t computeOutputDim(const NvcConfig& cfg) noexcept;

// Number of ids notifyLightChanged() accepts: maxTrackedLights, or the clusters in LightCluster mode.
[[nodiscard]] uint32_t trackedLightCapacity(const NvcConfig& cfg) noexcept;

// Builds the matching CyNNL 0.4.0 NetworkConfig (LossType::External, outputActivation = None
// because CyNVC computes exact BCE on logits via Split Forward/Backward).
[[nodiscard]] Result<cynnl::NetworkConfig> buildNetworkConfig(const NvcConfig& cfg);

// Builds the 64-byte GPU/CPU parameter block used by feature packing and inline Slang shaders.
[[nodiscard]] NvcGpuParams makeGpuParams(const NvcConfig& cfg) noexcept;

} // namespace cynvc
