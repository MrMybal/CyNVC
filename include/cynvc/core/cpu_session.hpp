// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/grad_check.hpp"
#include "cynnl/core/network.hpp"
#include "cynvc/core/config.hpp"
#include "cynvc/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynvc {

// Pure C++20 CPU reference session for CyNVC (zero Vulkan dependency).
// Trains on exact BCE over logits via CyNNL's CpuNetwork::trainStepFromOutputGrad(),
// and evaluates visibility with EMA weights + defensive lower floor v_min.
class CpuNvcSession {
public:
    CpuNvcSession() = default;
    static Result<CpuNvcSession> create(const NvcConfig& cfg);

    // Evaluates raw logits for a batch of queries.
    //   - LightPos     : outLogits size >= queries.size() (1 logit per query)
    //   - LightCluster : outLogits size >= queries.size() * clusterCount (all M cluster logits per query)
    [[nodiscard]] Status inferLogits(std::span<const NvcQuery> queries,
                                     std::span<float> outLogits,
                                     bool useEmaWeights = true,
                                     cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Evaluates visibility probabilities in [0, 1] (or [minVisibility, 1] if applyDefensiveFloor).
    // For LightCluster, extracts the probability of each query's clusterId (1 float per query).
    [[nodiscard]] Status queryVisibility(std::span<const NvcQuery> queries,
                                         std::span<float> outVisibilities,
                                         bool applyDefensiveFloor = true,
                                         bool useEmaWeights = true,
                                         cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Evaluates all M cluster visibilities in one MLP pass per position (LightCluster mode only).
    // outVisibilities must have size >= positions.size() * clusterCount.
    [[nodiscard]] Status queryAllClusters(std::span<const Vec3> shadingPositions,
                                          std::span<float> outVisibilities,
                                          bool applyDefensiveFloor = true,
                                          bool useEmaWeights = true,
                                          cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32) const;

    // Runs one online training step from shadow-ray samples using exact BCE on logits.
    // Returns the mean BCE loss before the optimizer step.
    [[nodiscard]] Result<float> trainStep(std::span<const NvcTrainSample> samples);

    // Runs central finite-difference check end-to-end (Encoding -> MLP -> BCE logits loss)
    // w.r.t. MLP weights or trainable encoding parameters.
    [[nodiscard]] cynnl::GradCheckReport checkEndToEndGradient(std::span<const NvcTrainSample> samples,
                                                               bool checkEncodingParams = false,
                                                               const cynnl::GradCheckOptions& opt = {}) const;

    // Freezing weights turns trainStep() into a deterministic no-op (returns 0.0f).
    void setWeightsFrozen(bool frozen) noexcept { frozen_ = frozen; }
    [[nodiscard]] bool weightsFrozen() const noexcept { return frozen_; }

    // Serialization (delegates to CyNNL's .cynnl binary format).
    [[nodiscard]] Status saveWeights(const std::filesystem::path& path,
                                     cynnl::SaveFlags flags = cynnl::SaveFlags::Default) const;
    [[nodiscard]] Status loadWeights(const std::filesystem::path& path);

    [[nodiscard]] const NvcConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const NvcGpuParams& gpuParams() const noexcept { return gpuParams_; }
    [[nodiscard]] const cynnl::CpuNetwork& network() const noexcept { return network_; }
    [[nodiscard]] cynnl::CpuNetwork& network() noexcept { return network_; }
    [[nodiscard]] uint64_t trainSteps() const noexcept { return trainSteps_; }

private:
    CpuNvcSession(const NvcConfig& cfg, cynnl::CpuNetwork net);

    NvcConfig cfg_{};
    NvcGpuParams gpuParams_{};
    cynnl::CpuNetwork network_;
    bool frozen_ = false;
    uint64_t trainSteps_ = 0;

    // Reusable scratch buffers for trainStep (allocated via CyNNL's host allocator)
    cynnl::Vector<float> scratchInputs_;
    cynnl::Vector<float> scratchLogits_;
    cynnl::Vector<float> scratchTargets_;
    cynnl::Vector<uint32_t> scratchClusters_;
    cynnl::Vector<float> scratchDLogits_;
};

} // namespace cynvc
