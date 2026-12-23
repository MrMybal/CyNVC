// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/vk/session.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynvc/core/world_frame.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace cynvc::vk {

namespace {

struct BuildDispatchPushConstants {
    uint32_t maxSamples = 0;
    uint32_t maxGroupsX = 0;
};

struct PreparePushConstants {
    uint32_t maxSamples = 0;
    uint32_t useIndirectCount = 0;
};

struct PostprocessPushConstants {
    uint32_t maxSamples = 0;
    uint32_t useIndirectCount = 0;
    uint32_t applyDefensiveFloor = 1;
    uint32_t allClusters = 0;
    uint32_t trackLights = 0;
};

struct SubsamplePushConstants {
    uint32_t maxOutSamples = 0;
    uint32_t srcMaxSamples = 0;
    uint32_t useIndirectSrcCount = 0;
    uint32_t seedLo = 0;
    uint32_t seedHi = 0;
};

// The source of the session, then that of the context, then the embedded SPIR-V.
Result<std::span<const uint32_t>> resolveProgramSpirv(const cynnl::vk::VkContext& ctx,
                                                      const IShaderBinarySource* sessionSource,
                                                      std::string_view name) {
    for (const IShaderBinarySource* source : {sessionSource, ctx.shaderSource()}) {
        if (source == nullptr) {
            continue;
        }
        auto s = source->spirv(name);
        if (!s.empty()) {
            if (auto st = validateSpirv(s, name); !st.ok()) {
                return st;
            }
            return s;
        }
    }
    auto emb = embeddedSpirv(name);
    if (!emb.empty()) {
        return emb;
    }
    return Status::error(StatusCode::Unsupported,
        "CyNVC SPIR-V program '" + std::string(name) +
        "' not found (built with CYNVC_EMBED_SPIRV=OFF, and neither the shaderSource of the session nor that "
        "of the context has it)");
}

} // namespace

struct VkNvcSession::Impl {
    cynnl::vk::VkContext ctx;
    NvcConfig cfg{};
    NvcGpuParams gpuParams{};
    uint32_t maxQueryBatchSize = 0;
    uint32_t maxTrainBatchSize = 0;
    bool enableTraining = true;
    bool bdaEnabled = false;

    cynnl::vk::VkNetwork network;
    cynnl::vk::DescriptorArena arena;

    cynnl::vk::ComputeKernel buildDispatchKernel;
    cynnl::vk::ComputeKernel prepareQueriesKernel;
    cynnl::vk::ComputeKernel postprocessLogitsKernel;
    cynnl::vk::ComputeKernel prepareTrainSamplesKernel;
    cynnl::vk::ComputeKernel computeBceGradKernel;
    cynnl::vk::ComputeKernel recordTrainSamplesKernel;

    // GPU buffers owned by the session
    cynnl::vk::GpuBuffer paramsBuf;
    cynnl::vk::GpuBuffer inlineDescEma;    // one InlineEvalDesc each
    cynnl::vk::GpuBuffer inlineDescMaster;
    cynnl::vk::GpuBuffer queryInputBuf;     // [maxQueryBatchSize * inputDim] FP32
    cynnl::vk::GpuBuffer queryLogitsBuf;    // [maxQueryBatchSize * outputDim] FP32
    cynnl::vk::GpuBuffer trainInputBuf;     // [maxTrainBatchSize * inputDim] FP32
    cynnl::vk::GpuBuffer trainDLogitsBuf;   // [maxTrainBatchSize * outputDim] FP32
    cynnl::vk::GpuBuffer clampedCountBuf;   // uint32_t[1]
    cynnl::vk::GpuBuffer dispatchCmdBuf;    // VkDispatchIndirectCommand of the call being recorded
    cynnl::vk::GpuBuffer dummyCountBuf;     // uint32_t[1] (bound when !useIndirectCount)
    cynnl::vk::GpuBuffer bceLossBuf;        // float[1] (accumulated via CAS atomic add)
    cynnl::vk::GpuBuffer bceLossReadbackBuf;// host-visible float[1]
    cynnl::vk::GpuBuffer lightStateBuf;     // LightChangeTracker::words() (empty without tracking)
    uint64_t ownDeviceBytes = 0;

    cynnl::vk::SyncScope syncScope{};

    WorldFrame world;
    bool paramsUploaded = true;             // paramsBuf holds gpuParams once the recorded work ran

    LightChangeTracker lights;
    std::vector<uint32_t> dirtyLights;      // ids marked since the last upload
    bool lightStateUploaded = false;
    uint32_t uploadedLightStep = 0;

    // Entry barrier of every record* call, as in CyNNL: the host's scope plus this session's own
    // compute and transfer work, so that a narrow scope still orders consecutive calls.
    void entryBarrier(VkCommandBuffer cmd) const noexcept {
        ctx.memoryBarrier(cmd,
                          syncScope.entrySrcStage | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                          syncScope.entrySrcAccess | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                          VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                              VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                              VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }
    // Exit barrier of the calls that end with one of this session's own kernels
    // (SyncScope::emitExitBarrier). The other calls end inside CyNNL, which records its own.
    void exitBarrier(VkCommandBuffer cmd) const noexcept {
        if (syncScope.emitExitBarrier) {
            ctx.memoryBarrier(cmd,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                              syncScope.exitDstStage, syncScope.exitDstAccess);
        }
    }

    // Sizes the 256-wide kernels of an indirect call after its GPU count: dispatchCounted() then
    // runs ceil(min(count, maxSamples) / 256) groups, and at least one.
    Status recordBuildDispatch(VkCommandBuffer cmd, cynnl::vk::BufferSlice countBuf, uint32_t maxSamples) {
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {countBuf, dispatchCmdBuf.slice()};
        const BuildDispatchPushConstants pc{maxSamples, cynnl::vk::effectiveMaxGroupCountX(ctx.limits())};
        if (auto st = buildDispatchKernel.bind(cmd, bufs, &pc, sizeof(pc), &arena); !st.ok()) {
            return st;
        }
        buildDispatchKernel.dispatch(cmd, 1u);
        ctx.barrierComputeToIndirectAndCompute(cmd);
        return Status::success();
    }
    // The box or the origin moved: gpuParams follows now, paramsBuf in the next command buffer.
    void applyWorld() noexcept {
        world.apply(gpuParams);
        paramsUploaded = false;
    }
    // Same path as the light state below: the calls already recorded keep their values.
    void recordWorldState(VkCommandBuffer cmd) {
        if (paramsUploaded) {
            return;
        }
        ctx.table().vkCmdUpdateBuffer(cmd, paramsBuf.handle(), 0u, sizeof(NvcGpuParams), &gpuParams);
        paramsUploaded = true;
        ctx.memoryBarrier(cmd,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT);
    }
    // Uploads the light state words that changed. The copies travel in the command buffer
    // (vkCmdUpdateBuffer), so frames in flight keep the state they were recorded with.
    [[nodiscard]] bool lightStateIsStale() const noexcept {
        return !lights.words().empty() &&
               (!lightStateUploaded || !dirtyLights.empty() || uploadedLightStep != lights.words()[0]);
    }
    void recordLightState(VkCommandBuffer cmd) {
        if (!lightStateIsStale()) {
            return;
        }
        const std::span<const uint32_t> words = lights.words();
        auto update = [&](size_t first, size_t count) {
            constexpr size_t kMaxWords = 65536u / sizeof(uint32_t); // limit of vkCmdUpdateBuffer
            for (size_t done = 0; done < count; done += kMaxWords) {
                const size_t n = std::min(count - done, kMaxWords);
                ctx.table().vkCmdUpdateBuffer(cmd, lightStateBuf.handle(), (first + done) * sizeof(uint32_t),
                                              n * sizeof(uint32_t), words.data() + first + done);
            }
        };
        if (!lightStateUploaded) {
            update(0u, words.size());
        } else {
            update(0u, kLightStateHeaderWords);
            // Close neighbours travel together: one copy of a few unchanged words beats many commands.
            constexpr uint32_t kMaxGap = 64u;
            std::sort(dirtyLights.begin(), dirtyLights.end());
            for (size_t i = 0; i < dirtyLights.size();) {
                size_t last = i;
                while (last + 1u < dirtyLights.size() && dirtyLights[last + 1u] - dirtyLights[last] <= kMaxGap) {
                    ++last;
                }
                update(kLightStateHeaderWords + dirtyLights[i], dirtyLights[last] - dirtyLights[i] + 1u);
                i = last + 1u;
            }
        }
        dirtyLights.clear();
        lightStateUploaded = true;
        uploadedLightStep = words[0];
        // The readers are this session's kernels and any shader stage of the host.
        ctx.memoryBarrier(cmd,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    }
    // The light state bound to the finishing kernel, which reads it only when tracking is on.
    [[nodiscard]] cynnl::vk::BufferSlice lightStateSlice() const noexcept {
        return lights.words().empty() ? dummyCountBuf.slice() : lightStateBuf.slice();
    }
    // One training step was recorded: the boosts fade.
    Status finishTrain(Status st) noexcept {
        if (st.ok()) {
            lights.advance();
        }
        return st;
    }

    void dispatchCounted(VkCommandBuffer cmd) const noexcept {
        ctx.table().vkCmdDispatchIndirect(cmd, dispatchCmdBuf.handle(), 0u);
    }
};

VkNvcSession::VkNvcSession() = default;
VkNvcSession::~VkNvcSession() = default;
VkNvcSession::VkNvcSession(VkNvcSession&&) noexcept = default;
VkNvcSession& VkNvcSession::operator=(VkNvcSession&&) noexcept = default;

Result<VkNvcSession> VkNvcSession::create(const cynnl::vk::VkContext& ctx,
                                          const VkNvcSessionCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid VkContext");
    }
    if (info.maxQueryBatchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "maxQueryBatchSize must be > 0");
    }
    if (info.enableTraining && info.maxTrainBatchSize == 0u) {
        return Status::error(StatusCode::InvalidArgument, "maxTrainBatchSize must be > 0 when training is enabled");
    }

    auto netCfgRes = buildNetworkConfig(info.config);
    if (!netCfgRes.ok()) {
        return netCfgRes.status();
    }

    const auto& caps = ctx.capabilities();
    const bool useBda = info.enableDeviceAddressBuffers &&
                        caps.supportsBufferDeviceAddress &&
                        caps.supportsInt64;

    cynnl::vk::VkNetworkCreateInfo netInfo{};
    netInfo.config = netCfgRes.value();
    netInfo.maxBatchSize = std::max(info.maxQueryBatchSize, info.maxTrainBatchSize);
    netInfo.maxInferBatchSize = info.maxQueryBatchSize;
    netInfo.maxTrainBatchSize = info.enableTraining ? info.maxTrainBatchSize : 1u;
    netInfo.inferBackend = info.inferBackend;
    netInfo.trainBackend = info.trainBackend;
    netInfo.enableTraining = info.enableTraining;
    netInfo.enableFusedInference = info.enableFusedInference;
    netInfo.deterministicReductions = info.deterministicReductions;
    netInfo.deviceAddressBuffers = useBda;
    netInfo.maxFramesInFlight = info.maxFramesInFlight;
    netInfo.pipelineCache = info.pipelineCache;

    auto netRes = cynnl::vk::VkNetwork::create(ctx, netInfo);
    if (!netRes.ok()) {
        return netRes.status();
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->cfg = info.config;
    impl->gpuParams = makeGpuParams(info.config);
    impl->world = WorldFrame(info.config);
    impl->lights = LightChangeTracker(info.config);
    impl->maxQueryBatchSize = info.maxQueryBatchSize;
    impl->maxTrainBatchSize = info.enableTraining ? info.maxTrainBatchSize : 0u;
    impl->enableTraining = info.enableTraining;
    impl->bdaEnabled = useBda;
    impl->network = std::move(netRes.value());

    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = (info.maxFramesInFlight > 0u) ? info.maxFramesInFlight : 3u;
    arenaDesc.setsPerPool = 128u;
    arenaDesc.maxBuffersPerSet = 8u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) {
        return arenaRes.status();
    }
    impl->arena = std::move(arenaRes.value());

    // Helper to build CyNVC compute kernels from shaderSource or embedded SPIR-V.
    auto createKernel = [&](std::string_view progName, const char* entry,
                            uint32_t storageBuffers, uint32_t pcBytes) -> Result<cynnl::vk::ComputeKernel> {
        auto spvRes = resolveProgramSpirv(ctx, info.shaderSource, progName);
        if (!spvRes.ok()) {
            return spvRes.status();
        }
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spvRes.value();
        kd.entryPoint = entry;
        kd.storageBufferCount = storageBuffers;
        kd.pushConstantBytes = pcBytes;
        kd.pipelineCache = info.pipelineCache;
        return cynnl::vk::ComputeKernel::create(ctx, kd);
    };

    if (auto k = createKernel("build_dispatch", "buildDispatchMain", 2u, sizeof(BuildDispatchPushConstants)); k.ok()) {
        impl->buildDispatchKernel = std::move(k.value());
    } else {
        return k.status();
    }

    if (auto k = createKernel("prepare_queries", "prepareQueriesMain", 4u, sizeof(PreparePushConstants)); k.ok()) {
        impl->prepareQueriesKernel = std::move(k.value());
    } else {
        return k.status();
    }

    if (auto k = createKernel("postprocess_logits", "postprocessLogitsMain", 6u, sizeof(PostprocessPushConstants)); k.ok()) {
        impl->postprocessLogitsKernel = std::move(k.value());
    } else {
        return k.status();
    }

    if (info.enableTraining) {
        if (auto k = createKernel("prepare_train_samples", "prepareTrainSamplesMain", 5u, sizeof(PreparePushConstants)); k.ok()) {
            impl->prepareTrainSamplesKernel = std::move(k.value());
        } else {
            return k.status();
        }
        if (auto k = createKernel("compute_bce_grad", "computeBceGradMain", 6u, sizeof(PreparePushConstants)); k.ok()) {
            impl->computeBceGradKernel = std::move(k.value());
        } else {
            return k.status();
        }
        if (auto k = createKernel("record_train_samples", "recordTrainSamplesMain", 4u, sizeof(SubsamplePushConstants)); k.ok()) {
            impl->recordTrainSamplesKernel = std::move(k.value());
        } else {
            return k.status();
        }
    }

    // Allocate GPU buffers
    const VkBufferUsageFlags bdaBit = useBda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u;
    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags devMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    auto allocBuf = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes,
                        VkBufferUsageFlags usage, VkMemoryPropertyFlags mem) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, std::max<VkDeviceSize>(bytes, 16u), usage, mem);
        if (!r.ok()) {
            return r.status();
        }
        if ((mem & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
            impl->ownDeviceBytes += r.value().size();
        }
        dst = std::move(r.value());
        return Status::success();
    };

    // Constants that shaders read for every query, sample or pixel. They go to the device-local memory
    // the host can write (BAR): a discrete GPU does not fetch them over the bus, and they are ready
    // without a command buffer, for a host that only evaluates inline. Host memory when there is none.
    auto allocConstants = [&](cynnl::vk::GpuBuffer& dst, const void* data, VkDeviceSize bytes,
                              VkBufferUsageFlags usage) -> Status {
        if (!allocBuf(dst, bytes, usage, devMem | hostMem).ok()) {
            if (auto st = allocBuf(dst, bytes, usage, hostMem); !st.ok()) {
                return st;
            }
        }
        return dst.uploadHost(data, bytes);
    };

    if (auto st = allocConstants(impl->paramsBuf, &impl->gpuParams, sizeof(NvcGpuParams),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | bdaBit);
        !st.ok()) {
        return st;
    }
    for (const bool useEma : {true, false}) {
        auto desc = cynnl::vk::makeInlineEvalDesc(impl->network, useEma);
        if (!desc.ok()) {
            return desc.status();
        }
        if (auto st = allocConstants(useEma ? impl->inlineDescEma : impl->inlineDescMaster,
                                     &desc.value(), sizeof(cynnl::vk::InlineEvalDesc),
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            !st.ok()) {
            return st;
        }
    }

    const uint64_t inDim = impl->gpuParams.inputDim;
    const uint64_t outDim = impl->gpuParams.outputDim;

    if (auto st = allocBuf(impl->queryInputBuf,
                           static_cast<VkDeviceSize>(info.maxQueryBatchSize) * inDim * sizeof(float),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devMem); !st.ok()) {
        return st;
    }
    if (auto st = allocBuf(impl->queryLogitsBuf,
                           static_cast<VkDeviceSize>(info.maxQueryBatchSize) * outDim * sizeof(float),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devMem); !st.ok()) {
        return st;
    }
    if (auto st = allocBuf(impl->dispatchCmdBuf, sizeof(VkDispatchIndirectCommand),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, devMem); !st.ok()) {
        return st;
    }
    if (auto st = allocBuf(impl->dummyCountBuf, sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           hostMem); !st.ok()) {
        return st;
    }
    if (const auto words = impl->lights.words(); !words.empty()) {
        if (auto st = allocBuf(impl->lightStateBuf, words.size_bytes(),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | bdaBit,
                               devMem); !st.ok()) {
            return st;
        }
    }
    const uint32_t zero = 0u;
    if (auto st = impl->dummyCountBuf.uploadHost(&zero, sizeof(uint32_t)); !st.ok()) {
        return st;
    }

    if (info.enableTraining) {
        if (auto st = allocBuf(impl->trainInputBuf,
                               static_cast<VkDeviceSize>(info.maxTrainBatchSize) * inDim * sizeof(float),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devMem); !st.ok()) {
            return st;
        }
        if (auto st = allocBuf(impl->trainDLogitsBuf,
                               static_cast<VkDeviceSize>(info.maxTrainBatchSize) * outDim * sizeof(float),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devMem); !st.ok()) {
            return st;
        }
        if (auto st = allocBuf(impl->clampedCountBuf, sizeof(uint32_t),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               devMem); !st.ok()) {
            return st;
        }
        if (auto st = allocBuf(impl->bceLossBuf, sizeof(uint32_t),
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               devMem); !st.ok()) {
            return st;
        }
        if (auto st = allocBuf(impl->bceLossReadbackBuf, sizeof(uint32_t),
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostMem); !st.ok()) {
            return st;
        }
    }

    VkNvcSession sess;
    sess.impl_ = std::move(impl);
    return sess;
}

void VkNvcSession::beginFrame(uint32_t frameSlot) noexcept {
    if (!impl_) return;
    impl_->arena.beginFrame(frameSlot);
    impl_->network.beginFrame(frameSlot);
}

void VkNvcSession::setSyncScope(const cynnl::vk::SyncScope& scope) noexcept {
    if (!impl_) return;
    impl_->syncScope = scope;
    impl_->network.setSyncScope(scope);
}

cynnl::vk::SyncScope VkNvcSession::syncScope() const noexcept {
    return impl_ ? impl_->syncScope : cynnl::vk::SyncScope{};
}

Status VkNvcSession::recordQuery(VkCommandBuffer cmd,
                                 cynnl::vk::BufferSlice queriesBuf,
                                 cynnl::vk::BufferSlice visOutBuf,
                                 uint32_t queryCount,
                                 bool applyDefensiveFloor,
                                 bool useEmaWeights,
                                 bool allClusters) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (queryCount == 0u) return Status::success();
    if (queryCount > impl_->maxQueryBatchSize) {
        return Status::error(StatusCode::OutOfRange, "queryCount exceeds maxQueryBatchSize");
    }
    if (!queriesBuf.valid() || !visOutBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid query/output buffer slice");
    }

    impl_->entryBarrier(cmd);
    impl_->recordWorldState(cmd);
    impl_->recordLightState(cmd);

    // 1. Pack NvcQuery[] -> FP32 network input buffer
    const std::array<cynnl::vk::BufferSlice, 4> prepBufs = {
        impl_->paramsBuf.slice(),
        queriesBuf,
        impl_->dummyCountBuf.slice(),
        impl_->queryInputBuf.slice()
    };
    const PreparePushConstants prepPc{queryCount, 0u};
    if (auto st = impl_->prepareQueriesKernel.bind(cmd, prepBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->prepareQueriesKernel.dispatchLinear(cmd, (static_cast<uint64_t>(queryCount) + 255ull) / 256ull);

    // 2. Fused Encoding + MLP inference via CyNNL 0.4.0 (CyNNL inserts its own entry barrier)
    if (auto st = impl_->network.recordInfer(cmd, impl_->queryInputBuf.slice(), impl_->queryLogitsBuf.slice(),
                                             queryCount, useEmaWeights, 0u); !st.ok()) {
        return st;
    }

    impl_->ctx.barrierComputeToCompute(cmd);

    // 3. Postprocess raw logits -> sigmoid(z) + defensive lower floor v_min
    const std::array<cynnl::vk::BufferSlice, 6> postBufs = {
        impl_->paramsBuf.slice(),
        queriesBuf,
        impl_->queryLogitsBuf.slice(),
        impl_->dummyCountBuf.slice(),
        visOutBuf,
        impl_->lightStateSlice()
    };
    const PostprocessPushConstants postPc{
        queryCount, 0u, applyDefensiveFloor ? 1u : 0u, allClusters ? 1u : 0u,
        impl_->lights.words().empty() ? 0u : 1u
    };
    if (auto st = impl_->postprocessLogitsKernel.bind(cmd, postBufs, &postPc, sizeof(postPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->postprocessLogitsKernel.dispatchLinear(cmd, (static_cast<uint64_t>(queryCount) + 255ull) / 256ull);

    impl_->exitBarrier(cmd);
    return Status::success();
}

Status VkNvcSession::recordQueryIndirect(VkCommandBuffer cmd,
                                         cynnl::vk::BufferSlice queriesBuf,
                                         cynnl::vk::BufferSlice visOutBuf,
                                         cynnl::vk::BufferSlice indirectCountBuf,
                                         uint32_t maxQueries,
                                         bool applyDefensiveFloor,
                                         bool useEmaWeights,
                                         bool allClusters) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (maxQueries == 0u) return Status::success();
    if (maxQueries > impl_->maxQueryBatchSize) {
        return Status::error(StatusCode::OutOfRange, "maxQueries exceeds maxQueryBatchSize");
    }
    if (!queriesBuf.valid() || !visOutBuf.valid() || !indirectCountBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid buffer slice for recordQueryIndirect");
    }

    impl_->entryBarrier(cmd);
    impl_->recordWorldState(cmd);
    impl_->recordLightState(cmd);
    if (auto st = impl_->recordBuildDispatch(cmd, indirectCountBuf, maxQueries); !st.ok()) {
        return st;
    }

    // 1. Pack min(indirectCount, maxQueries) queries
    const std::array<cynnl::vk::BufferSlice, 4> prepBufs = {
        impl_->paramsBuf.slice(),
        queriesBuf,
        indirectCountBuf,
        impl_->queryInputBuf.slice()
    };
    const PreparePushConstants prepPc{maxQueries, 1u};
    if (auto st = impl_->prepareQueriesKernel.bind(cmd, prepBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->dispatchCounted(cmd);

    // 2. Indirect fused Encoding + MLP inference via CyNNL 0.4.0
    if (auto st = impl_->network.recordInferIndirect(cmd, impl_->queryInputBuf.slice(),
                                                     impl_->queryLogitsBuf.slice(),
                                                     indirectCountBuf, maxQueries,
                                                     useEmaWeights, 0u); !st.ok()) {
        return st;
    }

    impl_->ctx.barrierComputeToCompute(cmd);

    // 3. Postprocess logits -> visibility probabilities
    const std::array<cynnl::vk::BufferSlice, 6> postBufs = {
        impl_->paramsBuf.slice(),
        queriesBuf,
        impl_->queryLogitsBuf.slice(),
        indirectCountBuf,
        visOutBuf,
        impl_->lightStateSlice()
    };
    const PostprocessPushConstants postPc{
        maxQueries, 1u, applyDefensiveFloor ? 1u : 0u, allClusters ? 1u : 0u,
        impl_->lights.words().empty() ? 0u : 1u
    };
    if (auto st = impl_->postprocessLogitsKernel.bind(cmd, postBufs, &postPc, sizeof(postPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->dispatchCounted(cmd);

    impl_->exitBarrier(cmd);
    return Status::success();
}

Status VkNvcSession::recordQueryLogits(VkCommandBuffer cmd,
                                       cynnl::vk::BufferSlice queriesBuf,
                                       cynnl::vk::BufferSlice logitsOutBuf,
                                       uint32_t queryCount,
                                       bool useEmaWeights) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (queryCount == 0u) return Status::success();
    if (queryCount > impl_->maxQueryBatchSize) {
        return Status::error(StatusCode::OutOfRange, "queryCount exceeds maxQueryBatchSize");
    }

    impl_->entryBarrier(cmd);
    impl_->recordWorldState(cmd);

    const std::array<cynnl::vk::BufferSlice, 4> prepBufs = {
        impl_->paramsBuf.slice(),
        queriesBuf,
        impl_->dummyCountBuf.slice(),
        impl_->queryInputBuf.slice()
    };
    const PreparePushConstants prepPc{queryCount, 0u};
    if (auto st = impl_->prepareQueriesKernel.bind(cmd, prepBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->prepareQueriesKernel.dispatchLinear(cmd, (static_cast<uint64_t>(queryCount) + 255ull) / 256ull);

    return impl_->network.recordInfer(cmd, impl_->queryInputBuf.slice(), logitsOutBuf,
                                      queryCount, useEmaWeights, 0u);
}

Status VkNvcSession::recordTrain(VkCommandBuffer cmd,
                                 cynnl::vk::BufferSlice samplesBuf,
                                 uint32_t sampleCount) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::Unsupported, "Training is disabled on this VkNvcSession");
    }
    if (impl_->network.weightsFrozen() || sampleCount == 0u) {
        return Status::success();
    }
    if (sampleCount > impl_->maxTrainBatchSize) {
        return Status::error(StatusCode::OutOfRange, "sampleCount exceeds maxTrainBatchSize");
    }
    if (!samplesBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid samplesBuf slice");
    }

    impl_->entryBarrier(cmd);
    impl_->recordWorldState(cmd);

    // 1. Pack NvcTrainSample[] -> FP32 inputs
    const std::array<cynnl::vk::BufferSlice, 5> prepBufs = {
        impl_->paramsBuf.slice(),
        samplesBuf,
        impl_->dummyCountBuf.slice(),
        impl_->trainInputBuf.slice(),
        impl_->clampedCountBuf.slice()
    };
    const PreparePushConstants prepPc{sampleCount, 0u};
    if (auto st = impl_->prepareTrainSamplesKernel.bind(cmd, prepBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->prepareTrainSamplesKernel.dispatchLinear(cmd, (static_cast<uint64_t>(sampleCount) + 255ull) / 256ull);

    // Zero BCE loss accumulator while compute runs
    impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->bceLossBuf.handle(), 0u, sizeof(uint32_t), 0u);

    // 2. CyNNL 0.4.0 Split Forward -> writes logits into network.trainOutputsBuffer()
    if (auto st = impl_->network.recordTrainForward(cmd, impl_->trainInputBuf.slice(),
                                                    impl_->network.trainOutputsBuffer(),
                                                    sampleCount, 0u); !st.ok()) {
        return st;
    }

    impl_->ctx.memoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // 3. Compute exact BCE-on-logits gradient dL/dz = (sigmoid(z) - y) / N
    const std::array<cynnl::vk::BufferSlice, 6> bceBufs = {
        impl_->paramsBuf.slice(),
        samplesBuf,
        impl_->network.trainOutputsBuffer(),
        impl_->dummyCountBuf.slice(),
        impl_->trainDLogitsBuf.slice(),
        impl_->bceLossBuf.slice()
    };
    if (auto st = impl_->computeBceGradKernel.bind(cmd, bceBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->computeBceGradKernel.dispatchLinear(cmd, (static_cast<uint64_t>(sampleCount) + 255ull) / 256ull);

    // 4. CyNNL 0.4.0 Split Backward + Adam + EMA + FP16/CoopVec sync
    return impl_->finishTrain(impl_->network.recordTrainBackward(cmd, impl_->trainInputBuf.slice(),
                                                                 impl_->trainDLogitsBuf.slice(),
                                                                 sampleCount, 0u, /*gradScale=*/1.0f));
}

Status VkNvcSession::recordTrainIndirect(VkCommandBuffer cmd,
                                         cynnl::vk::BufferSlice samplesBuf,
                                         cynnl::vk::BufferSlice indirectCountBuf,
                                         uint32_t maxSamples) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (!impl_->enableTraining) {
        return Status::error(StatusCode::Unsupported, "Training is disabled on this VkNvcSession");
    }
    if (impl_->network.weightsFrozen() || maxSamples == 0u) {
        return Status::success();
    }
    if (maxSamples > impl_->maxTrainBatchSize) {
        return Status::error(StatusCode::OutOfRange, "maxSamples exceeds maxTrainBatchSize");
    }
    if (!samplesBuf.valid() || !indirectCountBuf.valid()) {
        return Status::error(StatusCode::InvalidArgument, "Invalid buffer slice for recordTrainIndirect");
    }

    impl_->entryBarrier(cmd);
    impl_->recordWorldState(cmd);

    if (auto st = impl_->recordBuildDispatch(cmd, indirectCountBuf, maxSamples); !st.ok()) {
        return st;
    }

    // 1. Pack samples + sanitize clamped count into clampedCountBuf
    const std::array<cynnl::vk::BufferSlice, 5> prepBufs = {
        impl_->paramsBuf.slice(),
        samplesBuf,
        indirectCountBuf,
        impl_->trainInputBuf.slice(),
        impl_->clampedCountBuf.slice()
    };
    const PreparePushConstants prepPc{maxSamples, 1u};
    if (auto st = impl_->prepareTrainSamplesKernel.bind(cmd, prepBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->dispatchCounted(cmd);

    impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->bceLossBuf.handle(), 0u, sizeof(uint32_t), 0u);

    // 2. CyNNL 0.4.0 Split Forward Indirect
    if (auto st = impl_->network.recordTrainForwardIndirect(cmd, impl_->trainInputBuf.slice(),
                                                            impl_->network.trainOutputsBuffer(),
                                                            impl_->clampedCountBuf.slice(),
                                                            maxSamples, 0u); !st.ok()) {
        return st;
    }

    impl_->ctx.memoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // 3. Compute BCE-on-logits gradient with indirect count
    const std::array<cynnl::vk::BufferSlice, 6> bceBufs = {
        impl_->paramsBuf.slice(),
        samplesBuf,
        impl_->network.trainOutputsBuffer(),
        impl_->clampedCountBuf.slice(),
        impl_->trainDLogitsBuf.slice(),
        impl_->bceLossBuf.slice()
    };
    if (auto st = impl_->computeBceGradKernel.bind(cmd, bceBufs, &prepPc, sizeof(prepPc), &impl_->arena); !st.ok()) {
        return st;
    }
    impl_->dispatchCounted(cmd);

    // 4. CyNNL 0.4.0 Split Backward Indirect + Adam + EMA + FP16/CoopVec sync
    return impl_->finishTrain(impl_->network.recordTrainBackwardIndirect(cmd, impl_->trainInputBuf.slice(),
                                                                         impl_->trainDLogitsBuf.slice(),
                                                                         impl_->clampedCountBuf.slice(),
                                                                         maxSamples, 0u, /*gradScale=*/1.0f));
}

Status VkNvcSession::recordSubsampleTrainBuffer(VkCommandBuffer cmd,
                                                cynnl::vk::BufferSlice rawSamplesBuf,
                                                cynnl::vk::BufferSlice rawCountBuf,
                                                uint32_t rawMaxSamples,
                                                bool useIndirectRawCount,
                                                cynnl::vk::BufferSlice outSamplesBuf,
                                                cynnl::vk::BufferSlice outCountBuf,
                                                uint32_t maxOutSamples,
                                                uint64_t seed) {
    if (!impl_ || !impl_->enableTraining) {
        return Status::error(StatusCode::Unsupported, "Training is disabled on this VkNvcSession");
    }
    if (maxOutSamples == 0u) return Status::success();

    impl_->entryBarrier(cmd);

    // The batch is never larger than the pool.
    const uint32_t maxKept = std::min(rawMaxSamples, maxOutSamples);
    if (useIndirectRawCount) {
        if (auto st = impl_->recordBuildDispatch(cmd, rawCountBuf, maxKept); !st.ok()) {
            return st;
        }
    }

    const std::array<cynnl::vk::BufferSlice, 4> bufs = {
        rawSamplesBuf,
        useIndirectRawCount ? rawCountBuf : impl_->dummyCountBuf.slice(),
        outSamplesBuf,
        outCountBuf
    };
    const SubsamplePushConstants pc{
        maxOutSamples,
        rawMaxSamples,
        useIndirectRawCount ? 1u : 0u,
        static_cast<uint32_t>(seed & 0xFFFFFFFFull),
        static_cast<uint32_t>(seed >> 32u)
    };
    if (auto st = impl_->recordTrainSamplesKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena); !st.ok()) {
        return st;
    }
    if (useIndirectRawCount) {
        impl_->dispatchCounted(cmd);
    } else {
        // At least one group: thread 0 writes the batch size, even for an empty pool.
        impl_->recordTrainSamplesKernel.dispatchLinear(cmd, std::max<uint64_t>((static_cast<uint64_t>(maxKept) + 255ull) / 256ull, 1ull));
    }
    impl_->exitBarrier(cmd);
    return Status::success();
}

Status VkNvcSession::recordBceLossReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst4Bytes) const {
    if (!impl_ || !impl_->enableTraining) {
        return Status::error(StatusCode::Unsupported, "Training is disabled on this VkNvcSession");
    }
    if (!dst4Bytes.valid() || dst4Bytes.size < sizeof(float)) {
        return Status::error(StatusCode::InvalidArgument, "dst4Bytes must be at least 4 bytes");
    }
    impl_->ctx.barrierComputeToTransfer(cmd);
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = dst4Bytes.offset;
    region.size = sizeof(float);
    impl_->ctx.table().vkCmdCopyBuffer(cmd, impl_->bceLossBuf.handle(), dst4Bytes.buffer, 1u, &region);
    impl_->ctx.barrierToHost(cmd);
    return Status::success();
}

Result<float> VkNvcSession::readLastBceLoss(VkQueue queue, VkCommandPool cmdPool) const {
    if (!impl_ || !impl_->enableTraining) {
        return Status::error(StatusCode::Unsupported, "Training is disabled on this VkNvcSession");
    }
    auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        (void)recordBceLossReadback(cmd, impl_->bceLossReadbackBuf.slice(0u, sizeof(float)));
    });
    if (!st.ok()) {
        return st;
    }
    float loss = 0.0f;
    if (auto dl = impl_->bceLossReadbackBuf.downloadHost(&loss, sizeof(float)); !dl.ok()) {
        return dl;
    }
    return loss;
}

Status VkNvcSession::notifyLightChanged(uint32_t lightId) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->lights.markChanged(lightId); !st.ok()) {
        return st;
    }
    impl_->dirtyLights.push_back(lightId);
    return Status::success();
}

Status VkNvcSession::notifyLightRemoved(uint32_t lightId) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->lights.markRemoved(lightId); !st.ok()) {
        return st;
    }
    impl_->dirtyLights.push_back(lightId);
    return Status::success();
}

const LightChangeTracker& VkNvcSession::lightTracker() const noexcept {
    static const LightChangeTracker kNone{};
    return impl_ ? impl_->lights : kNone;
}

Status VkNvcSession::recordLightUpdates(VkCommandBuffer cmd) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (impl_->lightStateIsStale()) {
        impl_->entryBarrier(cmd);
        impl_->recordLightState(cmd);
    }
    return Status::success();
}

cynnl::vk::BufferSlice VkNvcSession::lightStateBuffer() const noexcept {
    return (impl_ && !impl_->lights.words().empty()) ? impl_->lightStateBuf.slice() : cynnl::vk::BufferSlice{};
}

Status VkNvcSession::setOrigin(const Vec3d& origin) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->world.setOrigin(origin); !st.ok()) {
        return st;
    }
    impl_->applyWorld();
    return Status::success();
}

Vec3d VkNvcSession::origin() const noexcept {
    return impl_ ? impl_->world.origin() : Vec3d{};
}

Status VkNvcSession::moveWorldBox(const Vec3d& worldMin) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (auto st = impl_->world.moveBox(worldMin); !st.ok()) {
        return st;
    }
    impl_->applyWorld();
    return Status::success();
}

Vec3d VkNvcSession::worldBoxMin() const noexcept {
    return impl_ ? impl_->world.boxMin() : Vec3d{};
}

Status VkNvcSession::recordWorldUpdates(VkCommandBuffer cmd) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    if (!impl_->paramsUploaded) {
        impl_->entryBarrier(cmd);
        impl_->recordWorldState(cmd);
    }
    return Status::success();
}

cynnl::vk::BufferSlice VkNvcSession::paramsBuffer() const noexcept {
    return impl_ ? impl_->paramsBuf.slice() : cynnl::vk::BufferSlice{};
}

Result<cynnl::vk::InlineEvalDesc> VkNvcSession::inlineEvalDesc(bool useEma) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return cynnl::vk::makeInlineEvalDesc(impl_->network, useEma);
}

cynnl::vk::BufferSlice VkNvcSession::inlineEvalDescBuffer(bool useEma) const noexcept {
    if (!impl_) return {};
    return useEma ? impl_->inlineDescEma.slice() : impl_->inlineDescMaster.slice();
}

cynnl::vk::InlineInferBindings VkNvcSession::inlineInferBindings(bool useEma) const {
    if (!impl_) return {};
    return cynnl::vk::inlineInferBindings(impl_->network, useEma);
}

Result<cynnl::vk::InlineInferAddresses> VkNvcSession::inlineInferAddresses(bool useEma) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return cynnl::vk::inlineInferAddresses(impl_->network, useEma);
}

bool VkNvcSession::deviceAddressBuffersEnabled() const noexcept {
    return impl_ && impl_->bdaEnabled;
}

void VkNvcSession::setWeightsFrozen(bool frozen) noexcept {
    if (!impl_) return;
    impl_->network.setWeightsFrozen(frozen);
}

bool VkNvcSession::weightsFrozen() const noexcept {
    return impl_ && impl_->network.weightsFrozen();
}

uint64_t VkNvcSession::uploadStagingBytes() const noexcept {
    return impl_ ? impl_->network.uploadStagingBytes() : 0ull;
}

Status VkNvcSession::recordUploadFromCpu(VkCommandBuffer cmd, const CpuNvcSession& cpuSession,
                                         const cynnl::vk::StagingRange& staging) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.recordUploadFromCpu(cmd, cpuSession.network(), staging);
}

uint64_t VkNvcSession::downloadStagingBytes() const noexcept {
    return impl_ ? impl_->network.downloadStagingBytes() : 0ull;
}

Status VkNvcSession::recordDownloadToCpu(VkCommandBuffer cmd, cynnl::vk::BufferSlice staging) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.recordDownloadToCpu(cmd, staging);
}

Status VkNvcSession::applyDownloadToCpu(const void* stagingData, uint64_t bytes, CpuNvcSession& cpuSession) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.applyDownloadToCpu(stagingData, bytes, cpuSession.network());
}

Status VkNvcSession::recordReinitialize(VkCommandBuffer cmd, const cynnl::vk::StagingRange& staging, uint64_t seed) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.recordReinitialize(cmd, staging, seed);
}

Status VkNvcSession::reinitialize(VkQueue queue, VkCommandPool cmdPool, uint64_t seed) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.reinitialize(queue, cmdPool, seed);
}

Status VkNvcSession::uploadFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuNvcSession& cpuSession) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.uploadFromCpu(queue, cmdPool, cpuSession.network());
}

Status VkNvcSession::downloadToCpu(VkQueue queue, VkCommandPool cmdPool, CpuNvcSession& cpuSession) const {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Session not initialized");
    return impl_->network.downloadToCpu(queue, cmdPool, cpuSession.network());
}

const NvcConfig& VkNvcSession::config() const noexcept {
    return impl_->cfg;
}

const NvcGpuParams& VkNvcSession::gpuParams() const noexcept {
    return impl_->gpuParams;
}

const cynnl::vk::VkNetwork& VkNvcSession::network() const noexcept {
    return impl_->network;
}

cynnl::vk::VkNetwork& VkNvcSession::network() noexcept {
    return impl_->network;
}

cynnl::ExecutionBackend VkNvcSession::activeInferBackend() const noexcept {
    return impl_ ? impl_->network.activeInferBackend() : cynnl::ExecutionBackend::GpuFp16;
}

cynnl::ExecutionBackend VkNvcSession::activeTrainBackend() const noexcept {
    return impl_ ? impl_->network.activeTrainBackend() : cynnl::ExecutionBackend::GpuFp16;
}

bool VkNvcSession::isFusedInferenceActive() const noexcept {
    return impl_ && impl_->network.isFusedInferenceActive();
}

uint64_t VkNvcSession::allocatedDeviceMemoryBytes() const noexcept {
    return impl_ ? (impl_->network.allocatedDeviceMemoryBytes() + impl_->ownDeviceBytes) : 0ull;
}

} // namespace cynvc::vk
