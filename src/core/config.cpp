// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/config.hpp"

#include "cynnl/version.hpp"

#include <cmath>
#include <string>

static_assert(CYNNL_VERSION >= 402 && CYNNL_VERSION < 500,
              "CyNVC targets the CyNNL 0.4 API, from 0.4.2 (shared SPIR-V library)");

namespace cynvc {

namespace {

Status invalid(std::string msg) {
    return Status::error(StatusCode::InvalidArgument, std::move(msg));
}

bool isFiniteVec3(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

NvcConfig NvcConfig::fromPreset(NvcPreset preset, EncodingMode mode, uint32_t clusterCount) noexcept {
    NvcConfig cfg{};
    cfg.preset = preset;
    cfg.encodingMode = mode;
    cfg.clusterCount = clusterCount;
    switch (preset) {
    case NvcPreset::Ultra:
        cfg.learningRate = 1.0e-2f;
        cfg.encodingLearningRate = 1.5e-2f;
        cfg.emaDecay = 0.96f;
        break;
    case NvcPreset::Balanced:
        cfg.learningRate = 1.5e-2f;
        cfg.encodingLearningRate = 2.0e-2f;
        cfg.emaDecay = 0.95f;
        break;
    case NvcPreset::Lite:
        cfg.learningRate = 2.0e-2f;
        cfg.encodingLearningRate = 2.5e-2f;
        cfg.emaDecay = 0.94f;
        break;
    }
    return cfg;
}

uint32_t computeInputDim(const NvcConfig& cfg) noexcept {
    if (cfg.encodingMode == EncodingMode::LightCluster) {
        return 3u;
    }
    return (cfg.lightPosFeature == LightPosFeature::DualHashGrid) ? 6u : 7u;
}

uint32_t computeOutputDim(const NvcConfig& cfg) noexcept {
    if (cfg.encodingMode == EncodingMode::LightCluster) {
        return cfg.clusterCount;
    }
    return 1u;
}

uint32_t trackedLightCapacity(const NvcConfig& cfg) noexcept {
    if (cfg.maxTrackedLights == 0u) {
        return 0u;
    }
    return (cfg.encodingMode == EncodingMode::LightCluster) ? cfg.clusterCount : cfg.maxTrackedLights;
}

Status validateConfig(const NvcConfig& cfg) {
    if (static_cast<uint32_t>(cfg.preset) > static_cast<uint32_t>(NvcPreset::Lite)) {
        return invalid("Unknown NvcPreset");
    }
    if (static_cast<uint32_t>(cfg.encodingMode) > static_cast<uint32_t>(EncodingMode::LightCluster)) {
        return invalid("Unknown EncodingMode");
    }
    if (static_cast<uint32_t>(cfg.lightPosFeature) > static_cast<uint32_t>(LightPosFeature::DualHashGrid)) {
        return invalid("Unknown LightPosFeature");
    }
    if (!isFiniteVec3(cfg.worldMin) || !isFiniteVec3(cfg.worldMax)) {
        return invalid("worldMin and worldMax must be finite");
    }
    if (cfg.worldMax.x <= cfg.worldMin.x || cfg.worldMax.y <= cfg.worldMin.y || cfg.worldMax.z <= cfg.worldMin.z) {
        return invalid("worldMax must be strictly greater than worldMin on all axes");
    }
    if (!std::isfinite(cfg.maxDistance) || cfg.maxDistance < 0.0f) {
        return invalid("maxDistance must be finite and >= 0");
    }
    if (!std::isfinite(cfg.minVisibility) || cfg.minVisibility <= 0.0f || cfg.minVisibility > 1.0f) {
        return invalid("minVisibility (v_min) must be in (0, 1] to guarantee strict unbiasedness");
    }
    if (cfg.encodingMode == EncodingMode::LightCluster) {
        if (cfg.clusterCount < kMinClusterCount || cfg.clusterCount > kMaxClusterCount) {
            return invalid("clusterCount must be in [1, 64] for LightCluster mode");
        }
    }
    if (!std::isfinite(cfg.learningRate) || cfg.learningRate <= 0.0f) {
        return invalid("learningRate must be finite and > 0");
    }
    if (!std::isfinite(cfg.encodingLearningRate) || cfg.encodingLearningRate <= 0.0f) {
        return invalid("encodingLearningRate must be finite and > 0");
    }
    if (!std::isfinite(cfg.weightDecay) || cfg.weightDecay < 0.0f) {
        return invalid("weightDecay must be finite and >= 0");
    }
    if (!std::isfinite(cfg.emaDecay) || cfg.emaDecay < 0.0f || cfg.emaDecay >= 1.0f) {
        return invalid("emaDecay must be in [0, 1)");
    }
    if (!std::isfinite(cfg.lossScale) || cfg.lossScale <= 0.0f) {
        return invalid("lossScale must be finite and > 0");
    }
    if (!std::isfinite(cfg.outputLayerInitScale) || cfg.outputLayerInitScale <= 0.0f) {
        return invalid("outputLayerInitScale must be finite and > 0");
    }
    if (cfg.maxTrackedLights > kMaxTrackedLights) {
        return invalid("maxTrackedLights must be at most " + std::to_string(kMaxTrackedLights));
    }
    if (!(cfg.changedLightVisibility >= 0.0f) || cfg.changedLightVisibility > 1.0f) {
        return invalid("changedLightVisibility must be in [0, 1]");
    }
    if (cfg.changedLightSteps == 0u || cfg.changedLightSteps > kMaxChangedLightSteps) {
        return invalid("changedLightSteps must be in [1, 65536]");
    }
    return Status::success();
}

Result<cynnl::NetworkConfig> buildNetworkConfig(const NvcConfig& cfg) {
    if (auto st = validateConfig(cfg); !st.ok()) {
        return st;
    }

    cynnl::NetworkConfig net{};
    net.seed = cfg.seed;
    net.networkCount = 1u;

    // CyNVC computes exact Binary Cross-Entropy on raw logits via CyNNL 0.4.0 Split Forward/Backward.
    net.loss = cynnl::LossType::External;

    net.optimizer.type = cynnl::OptimizerType::Adam;
    net.optimizer.learningRate = cfg.learningRate;
    net.optimizer.encodingLearningRate = cfg.encodingLearningRate;
    net.optimizer.beta1 = 0.9f;
    net.optimizer.beta2 = 0.99f;
    net.optimizer.epsilon = 1e-15f;
    net.optimizer.weightDecay = cfg.weightDecay;
    net.optimizer.lossScale = cfg.lossScale;
    net.optimizer.dynamicLossScale = cfg.dynamicLossScale;

    net.ema.enabled = cfg.emaEnabled;
    net.ema.decay = cfg.emaDecay;
    net.ema.biasCorrectedWarmup = cfg.emaBiasCorrectedWarmup;

    net.mlp.hiddenActivation = cynnl::Activation::ReLU;
    net.mlp.outputActivation = cynnl::Activation::None; // Raw logit z
    net.mlp.useBias = true;
    net.mlp.outputLayerInitScale = cfg.outputLayerInitScale;
    net.mlp.outputDim = computeOutputDim(cfg);

    const uint32_t inDim = computeInputDim(cfg);
    std::vector<cynnl::EncodingSlice> slices;

    if (cfg.encodingMode == EncodingMode::LightPos) {
        if (cfg.lightPosFeature == LightPosFeature::DirDist) {
            switch (cfg.preset) {
            case NvcPreset::Ultra:
                // HashGrid3D(10L x 2F, T=2^15) + SH3(dir) + OneBlob8(dist) -> 20 + 9 + 8 = 37 -> 48
                slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(10u, 2u, 8u, 1.42f, 15u)});
                slices.push_back({3u, cynnl::EncodingConfig::makeSphericalHarmonics(3u, true)});
                slices.push_back({6u, cynnl::EncodingConfig::makeOneBlob(1u, 8u)});
                net.mlp.hiddenLayers = 3u;
                net.mlp.hiddenWidth = 64u;
                break;

            case NvcPreset::Balanced:
                // HashGrid3D(8L x 2F, T=2^14) + SH2(dir) + OneBlob4(dist) -> 16 + 4 + 4 = 24 -> 32
                slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(8u, 2u, 8u, 1.45f, 14u)});
                slices.push_back({3u, cynnl::EncodingConfig::makeSphericalHarmonics(2u, true)});
                slices.push_back({6u, cynnl::EncodingConfig::makeOneBlob(1u, 4u)});
                net.mlp.hiddenLayers = 2u;
                net.mlp.hiddenWidth = 32u;
                break;

            case NvcPreset::Lite:
                // TriangleWave(3D, 4 oct) or HashGrid3D(6L x 2F, T=2^12) + SH2(dir) -> 12 + 4 = 16
                if (cfg.liteUseTriangleWave) {
                    slices.push_back({0u, cynnl::EncodingConfig::makeTriangleWave(3u, 4u, false)});
                } else {
                    slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(6u, 2u, 6u, 1.50f, 12u)});
                }
                slices.push_back({3u, cynnl::EncodingConfig::makeSphericalHarmonics(2u, true)});
                net.mlp.hiddenLayers = 2u;
                net.mlp.hiddenWidth = 16u;
                break;
            }
        } else {
            // DualHashGrid: HashGrid3D(shadingPos) + HashGrid3D(lightPos) [inputDim = 6]
            switch (cfg.preset) {
            case NvcPreset::Ultra:
                slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(8u, 2u, 8u, 1.45f, 15u)});
                slices.push_back({3u, cynnl::EncodingConfig::makeHashGrid3D(8u, 2u, 8u, 1.45f, 14u)});
                net.mlp.hiddenLayers = 3u;
                net.mlp.hiddenWidth = 64u;
                break;

            case NvcPreset::Balanced:
                slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(6u, 2u, 8u, 1.50f, 14u)});
                slices.push_back({3u, cynnl::EncodingConfig::makeHashGrid3D(6u, 2u, 6u, 1.50f, 13u)});
                net.mlp.hiddenLayers = 2u;
                net.mlp.hiddenWidth = 32u;
                break;

            case NvcPreset::Lite:
                if (cfg.liteUseTriangleWave) {
                    slices.push_back({0u, cynnl::EncodingConfig::makeTriangleWave(3u, 3u, false)});
                    slices.push_back({3u, cynnl::EncodingConfig::makeTriangleWave(3u, 3u, false)});
                } else {
                    slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(4u, 2u, 6u, 1.55f, 12u)});
                    slices.push_back({3u, cynnl::EncodingConfig::makeHashGrid3D(4u, 2u, 6u, 1.55f, 11u)});
                }
                net.mlp.hiddenLayers = 2u;
                net.mlp.hiddenWidth = 16u;
                break;
            }
        }
    } else {
        // LightCluster: spatial HashGrid3D(shadingPos) -> M cluster logits in 1 single MLP evaluation.
        switch (cfg.preset) {
        case NvcPreset::Ultra:
            slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(10u, 2u, 8u, 1.42f, 15u)});
            net.mlp.hiddenLayers = 3u;
            net.mlp.hiddenWidth = 64u;
            break;

        case NvcPreset::Balanced:
            slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(8u, 2u, 8u, 1.45f, 14u)});
            net.mlp.hiddenLayers = 2u;
            net.mlp.hiddenWidth = 32u;
            break;

        case NvcPreset::Lite:
            if (cfg.liteUseTriangleWave) {
                slices.push_back({0u, cynnl::EncodingConfig::makeTriangleWave(3u, 5u, false)});
            } else {
                slices.push_back({0u, cynnl::EncodingConfig::makeHashGrid3D(6u, 2u, 6u, 1.50f, 12u)});
            }
            net.mlp.hiddenLayers = 2u;
            net.mlp.hiddenWidth = (cfg.clusterCount > 32u) ? 32u : 16u;
            break;
        }
    }

    net.encoding = cynnl::EncodingConfig::makeComposite(inDim, std::move(slices), true);

    if (auto st = cynnl::validateNetworkConfig(net); !st.ok()) {
        return st;
    }
    return net;
}

NvcGpuParams makeGpuParams(const NvcConfig& cfg) noexcept {
    NvcGpuParams p{};
    const Vec3 extent = cfg.worldMax - cfg.worldMin;
    p.worldMin[0] = cfg.worldMin.x;
    p.worldMin[1] = cfg.worldMin.y;
    p.worldMin[2] = cfg.worldMin.z;

    p.worldInvExtent[0] = (extent.x > 1e-8f) ? (1.0f / extent.x) : 1.0f;
    p.worldInvExtent[1] = (extent.y > 1e-8f) ? (1.0f / extent.y) : 1.0f;
    p.worldInvExtent[2] = (extent.z > 1e-8f) ? (1.0f / extent.z) : 1.0f;

    const float maxDist = (cfg.maxDistance > 1e-6f) ? cfg.maxDistance : std::max(length(extent), 1e-6f);
    p.invMaxDistance = 1.0f / maxDist;
    p.minVisibility = cfg.minVisibility;
    p.encodingMode = static_cast<uint32_t>(cfg.encodingMode);
    p.lightPosFeature = static_cast<uint32_t>(cfg.lightPosFeature);
    p.inputDim = computeInputDim(cfg);
    p.outputDim = computeOutputDim(cfg);
    p.clusterCount = (cfg.encodingMode == EncodingMode::LightCluster) ? cfg.clusterCount : 1u;
    return p;
}

} // namespace cynvc
