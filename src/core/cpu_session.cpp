// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/cpu_session.hpp"

#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/encoding.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <new>
#include <sstream>
#include <vector>

namespace cynvc {

namespace {

// Larger calls are processed in chunks of this many queries, the size CyNNL uses.
constexpr uint32_t kQueryChunk = 16384u;

Status outOfMemory(const char* where) {
    return Status::error(StatusCode::OutOfRange, std::string("Out of memory in ") + where);
}

} // namespace

struct CpuNvcSession::QueryScratch : cynnl::HostAllocated {
    cynnl::Vector<float> packed;
    cynnl::Vector<float> logits;
    cynnl::CpuInferWorkspace workspace;
};

CpuNvcSession::QueryScratchPool::QueryScratchPool() noexcept = default;
CpuNvcSession::QueryScratchPool::~QueryScratchPool() = default;
CpuNvcSession::QueryScratchPool::QueryScratchPool(const QueryScratchPool&) noexcept : QueryScratchPool() {}
CpuNvcSession::QueryScratchPool::QueryScratchPool(QueryScratchPool&&) noexcept : QueryScratchPool() {}
CpuNvcSession::QueryScratchPool& CpuNvcSession::QueryScratchPool::operator=(const QueryScratchPool&) noexcept {
    return *this; // the sets kept here serve any session: inferPacked() rebuilds a workspace that does not fit
}
CpuNvcSession::QueryScratchPool& CpuNvcSession::QueryScratchPool::operator=(QueryScratchPool&&) noexcept {
    return *this;
}

// A set of buffers for the duration of one call. Taking and returning it are the only parts of a query
// that lock.
class CpuNvcSession::QueryScratchLease {
public:
    explicit QueryScratchLease(QueryScratchPool& pool) : pool_(pool) {
        const std::lock_guard lock(pool_.mutex);
        if (!pool_.idle.empty()) {
            scratch_ = std::move(pool_.idle.back());
            pool_.idle.pop_back();
            return;
        }
        pool_.idle.reserve(pool_.total + 1u); // so that returning it never allocates
        scratch_ = std::make_unique<QueryScratch>();
        ++pool_.total;
    }
    ~QueryScratchLease() {
        const std::lock_guard lock(pool_.mutex);
        pool_.idle.push_back(std::move(scratch_));
    }
    QueryScratchLease(const QueryScratchLease&) = delete;
    QueryScratchLease& operator=(const QueryScratchLease&) = delete;

    [[nodiscard]] QueryScratch& operator*() const noexcept { return *scratch_; }

private:
    QueryScratchPool& pool_;
    std::unique_ptr<QueryScratch> scratch_;
};

CpuNvcSession::CpuNvcSession(const NvcConfig& cfg, cynnl::CpuNetwork net)
    : cfg_(cfg), gpuParams_(makeGpuParams(cfg)), network_(std::move(net)), lightTracker_(cfg), world_(cfg) {}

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

    try {
        const QueryScratchLease lease(scratchPool_);
        QueryScratch& scratch = *lease;
        scratch.packed.resize(static_cast<size_t>(std::min(n, kQueryChunk)) * inDim);
        for (uint32_t first = 0; first < n; first += kQueryChunk) {
            const uint32_t count = std::min(n - first, kQueryChunk);
            packQueries(gpuParams_, queries.subspan(first, count), scratch.packed);
            if (auto st = inferPacked(scratch, scratch.packed, outLogits.subspan(static_cast<size_t>(first) * outDim),
                                      count, useEmaWeights, mode); !st.ok()) {
                return st;
            }
        }
    } catch (const std::bad_alloc&) {
        return outOfMemory("inferLogits");
    }
    return Status::success();
}

Status CpuNvcSession::inferPacked(QueryScratch& scratch, std::span<const float> packed, std::span<float> outLogits,
                                  uint32_t n, bool useEmaWeights, cynnl::CpuPrecisionMode mode) const {
    cynnl::CpuInferWorkspace& ws = scratch.workspace;
    const uint32_t batch = std::min(n, kQueryChunk);
    if (ws.maxBatch() >= batch) {
        if (network_.infer(packed, outLogits, n, ws, useEmaWeights, 0u, mode).ok()) {
            return Status::success();
        }
        // The host may have put another network in network(): try again with a workspace made for it.
    }
    auto grown = cynnl::CpuInferWorkspace::create(network_, std::max(std::bit_ceil(batch), ws.maxBatch()));
    if (!grown.ok()) {
        return grown.status();
    }
    ws = std::move(grown.value());
    return network_.infer(packed, outLogits, n, ws, useEmaWeights, 0u, mode);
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

    const uint32_t inDim = gpuParams_.inputDim;
    const uint32_t outDim = gpuParams_.outputDim;
    const bool isCluster = (cfg_.encodingMode == EncodingMode::LightCluster);
    try {
        const QueryScratchLease lease(scratchPool_);
        QueryScratch& scratch = *lease;
        scratch.packed.resize(static_cast<size_t>(std::min(n, kQueryChunk)) * inDim);
        scratch.logits.resize(static_cast<size_t>(std::min(n, kQueryChunk)) * outDim);
        for (uint32_t first = 0; first < n; first += kQueryChunk) {
            const uint32_t count = std::min(n - first, kQueryChunk);
            const auto chunk = queries.subspan(first, count);
            packQueries(gpuParams_, chunk, scratch.packed);
            if (auto st = inferPacked(scratch, scratch.packed, scratch.logits, count, useEmaWeights, mode); !st.ok()) {
                return st;
            }
            for (uint32_t i = 0; i < count; ++i) {
                const float vMin = applyDefensiveFloor ? lightVisibilityFloor(trackedLightId(gpuParams_, chunk[i])) : 0.0f;
                const uint32_t ch = isCluster ? std::min(chunk[i].clusterId, outDim - 1u) : 0u;
                outVisibilities[first + i] =
                    effectiveVisibilityFromLogit(scratch.logits[static_cast<size_t>(i) * outDim + ch], vMin);
            }
        }
    } catch (const std::bad_alloc&) {
        return outOfMemory("queryVisibility");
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
    if (outVisibilities.size() < static_cast<size_t>(n) * outDim) {
        return Status::error(StatusCode::InvalidArgument, "outVisibilities span too small for LightCluster");
    }

    const float dummyLight[3] = {0.0f, 0.0f, 0.0f};
    try {
        const QueryScratchLease lease(scratchPool_);
        QueryScratch& scratch = *lease;
        scratch.packed.resize(static_cast<size_t>(std::min(n, kQueryChunk)) * 3u);
        for (uint32_t first = 0; first < n; first += kQueryChunk) {
            const uint32_t count = std::min(n - first, kQueryChunk);
            for (uint32_t i = 0; i < count; ++i) {
                const Vec3& p = shadingPositions[first + i];
                const float pos[3] = {p.x, p.y, p.z};
                packQueryInput(gpuParams_, pos, dummyLight,
                               std::span<float>(scratch.packed.data() + static_cast<size_t>(i) * 3u, 3u));
            }
            const auto out = outVisibilities.subspan(static_cast<size_t>(first) * outDim, static_cast<size_t>(count) * outDim);
            if (auto st = inferPacked(scratch, scratch.packed, out, count, useEmaWeights, mode); !st.ok()) {
                return st;
            }
            for (size_t i = 0; i < out.size(); ++i) {
                const float vMin = applyDefensiveFloor ? lightVisibilityFloor(static_cast<uint32_t>(i % outDim)) : 0.0f;
                out[i] = effectiveVisibilityFromLogit(out[i], vMin);
            }
        }
    } catch (const std::bad_alloc&) {
        return outOfMemory("queryAllClusters");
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
    try {
        const QueryScratchLease lease(scratchPool_);
        if (auto st = inferPacked(*lease, scratchInputs_, scratchLogits_, n, /*useEmaWeights=*/false,
                                  cynnl::CpuPrecisionMode::Fp32); !st.ok()) {
            return st;
        }
    } catch (const std::bad_alloc&) {
        return outOfMemory("trainStep");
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

Status CpuNvcSession::setOrigin(const Vec3d& origin) {
    auto st = world_.setOrigin(origin);
    if (st.ok()) {
        world_.apply(gpuParams_);
    }
    return st;
}

Status CpuNvcSession::moveWorldBox(const Vec3d& worldMin) {
    auto st = world_.moveBox(worldMin);
    if (st.ok()) {
        world_.apply(gpuParams_);
    }
    return st;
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
