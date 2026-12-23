// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/grad_check.hpp"
#include "cynnl/core/network.hpp"
#include "cynvc/core/config.hpp"
#include "cynvc/core/light_tracker.hpp"
#include "cynvc/core/types.hpp"
#include "cynvc/core/world_frame.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>

namespace cynvc {

// Pure C++20 CPU reference session for CyNVC (zero Vulkan dependency).
// Trains on exact BCE over logits via CyNNL's CpuNetwork::trainStepFromOutputGrad(),
// and evaluates visibility with EMA weights + defensive lower floor v_min.
//
// The const functions may be called from several threads at once, as long as no other thread changes
// the session (trainStep, loadWeights, notifyLight*, setOrigin, moveWorldBox, network()). A session
// keeps the memory of its queries, one set per simultaneous call and at most 16384 queries each: once a
// query of a size went through, the next ones do not allocate.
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

    // Dynamic lights (NvcConfig::maxTrackedLights > 0). The network keeps predicting the old light
    // until it has seen the new one: call notifyLightChanged() when a light moved, appeared or took
    // over an id, or when something in front of it changed. queryVisibility() then raises its floor,
    // and lets it back down over the next training steps. In LightCluster mode the id is the cluster.
    Status notifyLightChanged(uint32_t lightId) { return lightTracker_.markChanged(lightId); }
    Status notifyLightRemoved(uint32_t lightId) { return lightTracker_.markRemoved(lightId); }
    [[nodiscard]] const LightChangeTracker& lightTracker() const noexcept { return lightTracker_; }
    // Floor to give guidedTargetPdf() for this light: minVisibility unless it changed recently.
    [[nodiscard]] float lightVisibilityFloor(uint32_t lightId) const noexcept {
        return lightTracker_.floor(lightId, cfg_.minVisibility);
    }

    // Large and moving worlds. Every position given to the session is relative to its origin, {0, 0, 0}
    // until it is set: a float only has steps of 8 mm at 100 km. Keep the origin within a kilometre or
    // so of the box, for example at the camera. The box and what was learned stay where they are in the
    // world; the queries and samples that follow are relative to the new origin. See fromWorld().
    Status setOrigin(const Vec3d& origin);
    [[nodiscard]] Vec3d origin() const noexcept { return world_.origin(); }
    // Moves the world box: `worldMin` is its new corner in world coordinates, its size stays that of the
    // config. What was learned in the part the box still covers is kept, whatever the step: it can
    // follow the camera every frame. The part that enters the box starts with the answers of the part
    // that left it, and has to be trained; after a jump as long as the box, that is all of it.
    // Weights go with the config, not with the place of the box: a session of the same config moved to
    // worldBoxMin() reads them right (loadWeights, uploadFromCpu).
    Status moveWorldBox(const Vec3d& worldMin);
    [[nodiscard]] Vec3d worldBoxMin() const noexcept { return world_.boxMin(); }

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

    // Memory of one query call (packed inputs, logits, CyNNL's inference workspace).
    struct QueryScratch;
    // The sets no call is using. A copied or moved session starts with none.
    struct QueryScratchPool {
        QueryScratchPool() noexcept;
        ~QueryScratchPool();
        QueryScratchPool(const QueryScratchPool&) noexcept;
        QueryScratchPool(QueryScratchPool&&) noexcept;
        QueryScratchPool& operator=(const QueryScratchPool&) noexcept;
        QueryScratchPool& operator=(QueryScratchPool&&) noexcept;

        std::mutex mutex;
        cynnl::Vector<std::unique_ptr<QueryScratch>> idle;
        size_t total = 0; // idle or in use
    };
    class QueryScratchLease;

    Status inferPacked(QueryScratch& scratch, std::span<const float> packed, std::span<float> outLogits,
                       uint32_t n, bool useEmaWeights, cynnl::CpuPrecisionMode mode) const;

    NvcConfig cfg_{};
    NvcGpuParams gpuParams_{};
    cynnl::CpuNetwork network_;
    LightChangeTracker lightTracker_;
    WorldFrame world_;
    bool frozen_ = false;
    uint64_t trainSteps_ = 0;

    mutable QueryScratchPool scratchPool_;

    // Reusable scratch buffers for trainStep (allocated via CyNNL's host allocator)
    cynnl::Vector<float> scratchInputs_;
    cynnl::Vector<float> scratchLogits_;
    cynnl::Vector<float> scratchTargets_;
    cynnl::Vector<uint32_t> scratchClusters_;
    cynnl::Vector<float> scratchDLogits_;
};

} // namespace cynvc
