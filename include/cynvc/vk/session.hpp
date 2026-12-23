// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/inline_eval.hpp"
#include "cynnl/vk/network.hpp"
#include "cynvc/core/config.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/light_tracker.hpp"
#include "cynvc/vk/shader_source.hpp"

#include <cstdint>
#include <memory>

namespace cynvc::vk {

struct VkNvcSessionCreateInfo {
    NvcConfig config;
    uint32_t maxQueryBatchSize = 262144; // Max queries per recordQuery / recordQueryIndirect call
    uint32_t maxTrainBatchSize = 32768;  // Max shadow-ray training samples per recordTrain call
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
    bool enableTraining = true;
    bool enableFusedInference = true;
    bool deterministicReductions = false;
    bool enableDeviceAddressBuffers = true; // Enables CynnlInlineAddresses BDA when device supports BDA + int64
    uint32_t maxFramesInFlight = 0;         // Forwarded to CyNNL VkNetwork & DescriptorArena
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    // Source of CyNVC's compute programs, asked before the shaderSource of the context and the embedded
    // SPIR-V. With CYNVC_EMBED_SPIRV=OFF, one of the two sources is required.
    const IShaderBinarySource* shaderSource = nullptr;
};

// Non-owning Vulkan 1.3/1.4 online Neural Visibility Cache session built on CyNNL.
// Supports:
//   1. Wavefront batched / indirect visibility queries (CoopMat / CoopVec / DP4a / FP16)
//   2. Zero-copy inline shader evaluation via `import cynvc;` (BDA CynnlInlineAddresses & bound CynnlInlineBuffers)
//   3. Exact online BCE-on-logits training via CyNNL 0.4.0 Split Forward / Backward + Adam + EMA
//   4. Non-blocking Cyngine-style transfers (StagingRange, beginFrame, setSyncScope, setWeightsFrozen)
class VkNvcSession {
public:
    VkNvcSession();
    ~VkNvcSession();

    VkNvcSession(const VkNvcSession&) = delete;
    VkNvcSession& operator=(const VkNvcSession&) = delete;
    VkNvcSession(VkNvcSession&&) noexcept;
    VkNvcSession& operator=(VkNvcSession&&) noexcept;

    static Result<VkNvcSession> create(const cynnl::vk::VkContext& ctx,
                                       const VkNvcSessionCreateInfo& info);

    // Per-frame descriptor arena management & sync scope (mirrors CyNNL 0.4.0).
    // The scope only describes the host's work: every record* call also waits for the compute and
    // transfer work of the previous ones, so consecutive calls need no host barrier.
    void beginFrame(uint32_t frameSlot) noexcept;
    void setSyncScope(const cynnl::vk::SyncScope& scope) noexcept;
    [[nodiscard]] cynnl::vk::SyncScope syncScope() const noexcept;

    // -----------------------------------------------------------------------
    // Wavefront Batched & Indirect Visibility Queries
    // -----------------------------------------------------------------------
    // queriesBuf: NvcQuery[queryCount], visOutBuf: float[queryCount] (or float[queryCount * clusterCount] if allClusters)
    Status recordQuery(VkCommandBuffer cmd,
                       cynnl::vk::BufferSlice queriesBuf,
                       cynnl::vk::BufferSlice visOutBuf,
                       uint32_t queryCount,
                       bool applyDefensiveFloor = true,
                       bool useEmaWeights = true,
                       bool allClusters = false);

    // indirectCountBuf: uint32_t[1] on GPU (clamped to maxQueries). Every pass is dispatched for that
    // count: maxQueries can be the worst case of a frame at no cost.
    Status recordQueryIndirect(VkCommandBuffer cmd,
                               cynnl::vk::BufferSlice queriesBuf,
                               cynnl::vk::BufferSlice visOutBuf,
                               cynnl::vk::BufferSlice indirectCountBuf,
                               uint32_t maxQueries,
                               bool applyDefensiveFloor = true,
                               bool useEmaWeights = true,
                               bool allClusters = false);

    // Evaluates raw logits [queryCount * outputDim] without sigmoid/floor (useful for parity checks).
    Status recordQueryLogits(VkCommandBuffer cmd,
                             cynnl::vk::BufferSlice queriesBuf,
                             cynnl::vk::BufferSlice logitsOutBuf,
                             uint32_t queryCount,
                             bool useEmaWeights = true);

    // -----------------------------------------------------------------------
    // Online Training (Exact BCE on Logits via CyNNL 0.4.0 Split Forward / Backward)
    // -----------------------------------------------------------------------
    // samplesBuf: NvcTrainSample[sampleCount]. No-op when weightsFrozen() is true.
    Status recordTrain(VkCommandBuffer cmd,
                       cynnl::vk::BufferSlice samplesBuf,
                       uint32_t sampleCount);

    // indirectCountBuf: uint32_t[1] on GPU (clamped to maxSamples), dispatched for that count.
    Status recordTrainIndirect(VkCommandBuffer cmd,
                               cynnl::vk::BufferSlice samplesBuf,
                               cynnl::vk::BufferSlice indirectCountBuf,
                               uint32_t maxSamples);

    // Deterministically subsamples raw shadow-ray pool -> compact training buffer + uint32 count.
    Status recordSubsampleTrainBuffer(VkCommandBuffer cmd,
                                      cynnl::vk::BufferSlice rawSamplesBuf,
                                      cynnl::vk::BufferSlice rawCountBuf,
                                      uint32_t rawMaxSamples,
                                      bool useIndirectRawCount,
                                      cynnl::vk::BufferSlice outSamplesBuf,
                                      cynnl::vk::BufferSlice outCountBuf,
                                      uint32_t maxOutSamples,
                                      uint64_t seed);

    // Loss readback (4-byte float mean BCE loss of last recordTrain* call).
    Status recordBceLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst4Bytes) const;
    Result<float> readLastBceLoss(VkQueue queue, VkCommandPool cmdPool) const;

    // -----------------------------------------------------------------------
    // Dynamic Lights (NvcConfig::maxTrackedLights > 0)
    // -----------------------------------------------------------------------
    // The network keeps predicting the old light until it has learned the new one. Call
    // notifyLightChanged() when a light moved, appeared or took over an id, or when something in
    // front of it changed: its visibility floor is raised, then falls back to minVisibility over the
    // next changedLightSteps training steps. In LightCluster mode the id is the cluster.
    // recordQuery* apply the floors by themselves (NvcQuery::flags names the light in LightPos mode).
    Status notifyLightChanged(uint32_t lightId);
    Status notifyLightRemoved(uint32_t lightId);
    [[nodiscard]] const LightChangeTracker& lightTracker() const noexcept;
    // For host shaders that read lightStateBuffer() (cynvcLightVisibilityFloor, cynvcLightBoost):
    // record it once per frame before them, and at least once before the first read. It uploads the
    // changes made since the last call and makes them visible to every later shader stage; the
    // command buffer has to be submitted. The entry scope (setSyncScope) must cover the stages that
    // read the buffer in the previous frame.
    Status recordLightUpdates(VkCommandBuffer cmd);
    [[nodiscard]] cynnl::vk::BufferSlice lightStateBuffer() const noexcept; // empty without tracking

    // -----------------------------------------------------------------------
    // Large and Moving Worlds
    // -----------------------------------------------------------------------
    // Every position given to the session is relative to its origin, {0, 0, 0} until it is set: a float
    // only has steps of 8 mm at 100 km. Keep the origin within a kilometre or so of the box, for example
    // at the camera. The box and what was learned stay where they are in the world; the queries and
    // samples of the record* calls that follow must be relative to the new origin. See fromWorld().
    Status setOrigin(const Vec3d& origin);
    [[nodiscard]] Vec3d origin() const noexcept;
    // Moves the world box: `worldMin` is its new corner in world coordinates, its size stays that of the
    // config. What was learned in the part the box still covers is kept, whatever the step: it can
    // follow the camera every frame. The part that enters the box starts with the answers of the part
    // that left it, and has to be trained; after a jump as long as the box, that is all of it.
    // Weights go with the config, not with the place of the box (see CpuNvcSession::moveWorldBox): the
    // weight transfers do not move the box of either session.
    Status moveWorldBox(const Vec3d& worldMin);
    [[nodiscard]] Vec3d worldBoxMin() const noexcept;
    // Both take effect in the command buffer, with the next record* call: the calls recorded before
    // keep the previous values, frames in flight included. For host shaders that read paramsBuffer():
    // record this once per frame before them. It uploads the changes made since the last call and makes
    // them visible to every later shader stage; the command buffer has to be submitted. The entry scope
    // (setSyncScope) must cover the stages that read the buffer in the previous frame.
    Status recordWorldUpdates(VkCommandBuffer cmd);

    // -----------------------------------------------------------------------
    // Inline Slang Integration (`import cynvc;` / `import cynvc_coopvec;`)
    // -----------------------------------------------------------------------
    [[nodiscard]] cynnl::vk::BufferSlice paramsBuffer() const noexcept;
    [[nodiscard]] Result<cynnl::vk::InlineEvalDesc> inlineEvalDesc(bool useEma = true) const;
    [[nodiscard]] cynnl::vk::BufferSlice inlineEvalDescBuffer(bool useEma = true) const noexcept;
    [[nodiscard]] cynnl::vk::InlineInferBindings inlineInferBindings(bool useEma = true) const;
    [[nodiscard]] Result<cynnl::vk::InlineInferAddresses> inlineInferAddresses(bool useEma = true) const;
    [[nodiscard]] bool deviceAddressBuffersEnabled() const noexcept;

    // -----------------------------------------------------------------------
    // Weights Freeze & Non-Blocking Cyngine Staging Transfers
    // -----------------------------------------------------------------------
    void setWeightsFrozen(bool frozen) noexcept;
    [[nodiscard]] bool weightsFrozen() const noexcept;

    [[nodiscard]] uint64_t uploadStagingBytes() const noexcept;
    Status recordUploadFromCpu(VkCommandBuffer cmd, const CpuNvcSession& cpuSession,
                               const cynnl::vk::StagingRange& staging);
    [[nodiscard]] uint64_t downloadStagingBytes() const noexcept;
    Status recordDownloadToCpu(VkCommandBuffer cmd, cynnl::vk::BufferSlice staging) const;
    Status applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNvcSession& cpuSession) const;
    Status recordReinitialize(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging, uint64_t seed);

    // Synchronous convenience wrappers for tests & tools.
    Status reinitialize(VkQueue queue, VkCommandPool cmdPool, uint64_t seed);
    Status uploadFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuNvcSession& cpuSession);
    Status downloadToCpu(VkQueue queue, VkCommandPool cmdPool, CpuNvcSession& cpuSession) const;

    // -----------------------------------------------------------------------
    // Inspection
    // -----------------------------------------------------------------------
    [[nodiscard]] const NvcConfig& config() const noexcept;
    [[nodiscard]] const NvcGpuParams& gpuParams() const noexcept;
    [[nodiscard]] const cynnl::vk::VkNetwork& network() const noexcept;
    [[nodiscard]] cynnl::vk::VkNetwork& network() noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeTrainBackend() const noexcept;
    [[nodiscard]] bool isFusedInferenceActive() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynvc::vk
