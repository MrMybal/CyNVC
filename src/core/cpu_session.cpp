// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/cpu_session.hpp"

#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/encoding.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace cynvc {

CpuNvcSession::CpuNvcSession(const NvcConfig& cfg, cynnl::CpuNetwork net)
    : cfg_(cfg), gpuParams_(makeGpuParams(cfg)), network_(std::move(net)), lightTracker_(cfg) {}

Result<CpuNvcSession> CpuNvcSession::create(const NvcConfig& cfg) {
    auto netCfgRes = buildNetworkConfig(cfg);
    if (!netCfgRes.ok()) {
        return netCfgRes.status();
    }
    auto netRes = cynnl::CpuNetwork::create(netCfgRes.value());
    if (!netRes.ok()) {
        return netRes.status();
    }
    return CpuNvcSession(cfg, std::move(netRes.value()));
}

Status CpuNvcSession::inferLogits(std::span<const NvcQuery> queries,
                                  std::span<float> outLogits,
                                  bool useEmaWeights,
                                  cynnl::CpuPrecisionMode mode) const {
    const uint32_t n = static_cast<uint32_t>(queries.size());
    if (n == 0u) {
        return Status::success();
    }
    const uint32_t inDim = gpuParams_.inputDim;
    const uint32_t outDim = gpuParams_.outputDim;
    if (outLogits.size() < static_cast<size_t>(n) * outDim) {
        return Status::error(StatusCode::InvalidArgument, "outLogits span too small");
    }

    std::vector<float> packed(static_cast<size_t>(n) * inDim);
    packQueries(gpuParams_, queries, packed);
    return network_.tryInfer(packed, outLogits, n, useEmaWeights, mode, 0u);
}

Status CpuNvcSession::queryVisibility(std::span<const NvcQuery> queries,
                                      std::span<float> outVisibilities,
                                      bool applyDefensiveFloor,
                                      bool useEmaWeights,
                                      cynnl::CpuPrecisionMode mode) const {
    const uint32_t n = static_cast<uint32_t>(queries.size());
    if (n == 0u) {
        return Status::success();
    }
    if (outVisibilities.size() < n) {
        return Status::error(StatusCode::InvalidArgument, "outVisibilities span too small");
    }

    const uint32_t outDim = gpuParams_.outputDim;
    std::vector<float> logits(static_cast<size_t>(n) * outDim);
    if (auto st = inferLogits(queries, logits, useEmaWeights, mode); !st.ok()) {
        return st;
    }

    for (uint32_t i = 0; i < n; ++i) {
        const float vMin = applyDefensiveFloor ? lightVisibilityFloor(trackedLightId(gpuParams_, queries[i])) : 0.0f;
        uint32_t ch = 0u;
        if (cfg_.encodingMode == EncodingMode::LightCluster) {
            ch = std::min(queries[i].clusterId, outDim - 1u);
        }
        const float z = logits[static_cast<size_t>(i) * outDim + ch];
        outVisibilities[i] = effectiveVisibilityFromLogit(z, vMin);
    }
    return Status::success();
}

Status CpuNvcSession::queryAllClusters(std::span<const Vec3> shadingPositions,
                                       std::span<float> outVisibilities,
                                       bool applyDefensiveFloor,
                                       bool useEmaWeights,
                                       cynnl::CpuPrecisionMode mode) const {
    if (cfg_.encodingMode != EncodingMode::LightCluster) {
        return Status::error(StatusCode::InvalidArgument, "queryAllClusters requires EncodingMode::LightCluster");
    }
    const uint32_t n = static_cast<uint32_t>(shadingPositions.size());
    if (n == 0u) {
        return Status::success();
    }
    const uint32_t outDim = gpuParams_.outputDim;
    const size_t totalOut = static_cast<size_t>(n) * outDim;
    if (outVisibilities.size() < totalOut) {
        return Status::error(StatusCode::InvalidArgument, "outVisibilities span too small for LightCluster");
    }

    std::vector<float> packed(static_cast<size_t>(n) * 3u);
    const float dummyLight[3] = {0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < n; ++i) {
        const float pos[3] = {shadingPositions[i].x, shadingPositions[i].y, shadingPositions[i].z};
        packQueryInput(gpuParams_, pos, dummyLight, std::span<float>(packed.data() + static_cast<size_t>(i) * 3u, 3u));
    }

    if (auto st = network_.tryInfer(packed, outVisibilities, n, useEmaWeights, mode, 0u); !st.ok()) {
        return st;
    }

    for (size_t i = 0; i < totalOut; ++i) {
        const float vMin = applyDefensiveFloor ? lightVisibilityFloor(static_cast<uint32_t>(i % outDim)) : 0.0f;
        outVisibilities[i] = effectiveVisibilityFromLogit(outVisibilities[i], vMin);
    }
    return Status::success();
}

Result<float> CpuNvcSession::trainStep(std::span<const NvcTrainSample> samples) {
    if (frozen_ || samples.empty()) {
        return 0.0f;
    }

    const uint32_t n = static_cast<uint32_t>(samples.size());
    const uint32_t inDim = gpuParams_.inputDim;
    const uint32_t outDim = gpuParams_.outputDim;

    scratchInputs_.resize(static_cast<size_t>(n) * inDim);
    scratchLogits_.resize(static_cast<size_t>(n) * outDim);
    scratchTargets_.resize(n);
    scratchDLogits_.resize(static_cast<size_t>(n) * outDim);

    packTrainSamples(gpuParams_, samples, scratchInputs_);

    const bool isCluster = (cfg_.encodingMode == EncodingMode::LightCluster);
    if (isCluster) {
        scratchClusters_.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            scratchTargets_[i] = samples[i].visibility;
            scratchClusters_[i] = std::min(samples[i].clusterId, outDim - 1u);
        }
    } else {
        scratchClusters_.clear();
        for (uint32_t i = 0; i < n; ++i) {
            scratchTargets_[i] = samples[i].visibility;
        }
    }

    // 1. Forward pass with master weights (no EMA) to compute exact logits.
    if (auto st = network_.tryInfer(scratchInputs_, scratchLogits_, n, /*useEmaWeights=*/false,
                                    cynnl::CpuPrecisionMode::Fp32, 0u);
        !st.ok()) {
        return st;
    }

    // 2. Exact BCE-on-logits gradient: dL/dz = (sigmoid(z) - y) / N.
    const std::span<const uint32_t> clusterSpan =
        isCluster ? std::span<const uint32_t>(scratchClusters_) : std::span<const uint32_t>{};
    const float loss = computeBceLogitsLossAndGrad(
        scratchLogits_, scratchTargets_, clusterSpan, scratchDLogits_, n, outDim);

    // 3. Backward + Adam + EMA update via CyNNL 0.4.0 external output gradient API.
    auto res = network_.trainStepFromOutputGrad(
        scratchInputs_, scratchDLogits_, n, /*networkId=*/0u, /*gradScale=*/1.0f, loss);
    if (!res.ok()) {
        return res;
    }

    ++trainSteps_;
    lightTracker_.advance();
    return loss;
}

cynnl::GradCheckReport CpuNvcSession::checkEndToEndGradient(std::span<const NvcTrainSample> samples,
                                                            bool checkEncodingParams,
                                                            const cynnl::GradCheckOptions& opt) const {
    cynnl::GradCheckReport rep{};
    const uint32_t n = static_cast<uint32_t>(samples.size());
    if (n == 0u || opt.maxIndicesToCheck == 0u) {
        rep.passed = false;
        rep.detail = "nothing checked (empty samples or maxIndicesToCheck == 0)";
        return rep;
    }

    const uint32_t inDim = gpuParams_.inputDim;
    const uint32_t encDim = network_.encodedDim();
    const uint32_t outDim = gpuParams_.outputDim;

    std::vector<float> packed(static_cast<size_t>(n) * inDim);
    packTrainSamples(gpuParams_, samples, packed);

    std::vector<float> targets(n);
    std::vector<uint32_t> clusters;
    const bool isCluster = (cfg_.encodingMode == EncodingMode::LightCluster);
    if (isCluster) {
        clusters.resize(n);
    }
    for (uint32_t i = 0; i < n; ++i) {
        targets[i] = samples[i].visibility;
        if (isCluster) {
            clusters[i] = std::min(samples[i].clusterId, outDim - 1u);
        }
    }

    // Analytical backward through Encoding -> MLP -> BCE logits
    std::vector<float> encoded(static_cast<size_t>(n) * encDim);
    network_.encoding().forward(packed, network_.encMasterParams(), encoded, n);

    cynnl::MlpForwardCache cache;
    std::vector<float> logits(static_cast<size_t>(n) * outDim);
    network_.mlp().forwardTrain(encoded, network_.mlpMasterParams(), logits, cache, n, 0u);

    std::vector<float> dLogits(static_cast<size_t>(n) * outDim, 0.0f);
    (void)computeBceLogitsLossAndGrad(logits, targets, clusters, dLogits, n, outDim);

    std::vector<float> dMlp(network_.mlpMasterParams().size(), 0.0f);
    std::vector<float> dEncoded(static_cast<size_t>(n) * encDim, 0.0f);
    network_.mlp().backward(encoded, network_.mlpMasterParams(), cache, dLogits, dMlp, dEncoded, 0u);

    std::vector<float> dEnc(network_.encMasterParams().size(), 0.0f);
    if (checkEncodingParams) {
        if (network_.encMasterParams().empty()) {
            rep.passed = false;
            rep.detail = "nothing checked (encoding has no trainable parameters)";
            return rep;
        }
        network_.encoding().backward(packed, network_.encMasterParams(), dEncoded, dEnc, {}, n);
    }

    auto evalLoss = [&](std::span<const float> encParams, std::span<const float> mlpParams) -> double {
        std::vector<float> encTmp(static_cast<size_t>(n) * encDim);
        std::vector<float> logTmp(static_cast<size_t>(n) * outDim);
        network_.encoding().forward(packed, encParams, encTmp, n);
        network_.mlp().forward(encTmp, mlpParams, logTmp, n, 0u);
        return static_cast<double>(computeBceLogitsLossAndGrad(logTmp, targets, clusters, {}, n, outDim));
    };

    std::vector<float> encPert(network_.encMasterParams().begin(), network_.encMasterParams().end());
    std::vector<float> mlpPert(network_.mlpMasterParams().begin(), network_.mlpMasterParams().end());
    const std::span<const float> analytical = checkEncodingParams ? std::span<const float>(dEnc) : std::span<const float>(dMlp);
    std::vector<float>& targetParams = checkEncodingParams ? encPert : mlpPert;

    // For large hash tables, prefer checking indices that actually have non-zero gradients + uniform samples.
    std::vector<size_t> indices;
    indices.reserve(opt.maxIndicesToCheck);
    if (targetParams.size() <= opt.maxIndicesToCheck) {
        for (size_t i = 0; i < targetParams.size(); ++i) {
            indices.push_back(i);
        }
    } else {
        for (size_t i = 0; i < targetParams.size() && indices.size() < opt.maxIndicesToCheck / 2u; ++i) {
            if (std::abs(analytical[i]) > 1e-7f) {
                indices.push_back(i);
            }
        }
        for (size_t k = 0; indices.size() < opt.maxIndicesToCheck && k < targetParams.size(); ++k) {
            const size_t idx = (k * targetParams.size()) / opt.maxIndicesToCheck;
            indices.push_back(idx);
        }
    }

    const double eps = static_cast<double>(opt.eps);
    bool allPass = true;
    for (size_t idx : indices) {
        const float orig = targetParams[idx];

        targetParams[idx] = static_cast<float>(static_cast<double>(orig) + eps);
        const double lp = evalLoss(encPert, mlpPert);

        targetParams[idx] = static_cast<float>(static_cast<double>(orig) - eps);
        const double lm = evalLoss(encPert, mlpPert);

        targetParams[idx] = orig;

        const double num = (lp - lm) / (2.0 * eps);
        const double ana = static_cast<double>(analytical[idx]);
        const double absErr = std::abs(ana - num);
        const double denom = std::max(std::abs(ana), std::abs(num));
        const double relErr = (denom > 1e-12) ? (absErr / denom) : 0.0;

        if (absErr > rep.maxAbsError) {
            rep.maxAbsError = absErr;
            rep.worstIndex = idx;
            rep.worstAnalytical = ana;
            rep.worstNumerical = num;
        }
        if (relErr > rep.maxRelError) {
            rep.maxRelError = relErr;
        }
        if (absErr > opt.absTol + opt.relTol * denom || !std::isfinite(ana) || !std::isfinite(num)) {
            allPass = false;
        }
        rep.checkedCount++;
    }

    rep.passed = allPass && rep.checkedCount > 0;
    std::ostringstream oss;
    oss << (checkEncodingParams ? "enc" : "mlp")
        << " checked=" << rep.checkedCount
        << " maxAbsErr=" << rep.maxAbsError
        << " maxRelErr=" << rep.maxRelError
        << " worstIdx=" << rep.worstIndex
        << " (ana=" << rep.worstAnalytical << ", num=" << rep.worstNumerical << ")";
    rep.detail = oss.str();
    return rep;
}

Status CpuNvcSession::saveWeights(const std::filesystem::path& path, cynnl::SaveFlags flags) const {
    return network_.save(path, flags);
}

Status CpuNvcSession::loadWeights(const std::filesystem::path& path) {
    auto loaded = cynnl::CpuNetwork::load(path);
    if (!loaded.ok()) {
        return loaded.status();
    }
    if (auto st = cynnl::checkCompatible(loaded.value().config(), network_.config()); !st.ok()) {
        return st;
    }
    network_ = std::move(loaded.value());
    return Status::success();
}

} // namespace cynvc
