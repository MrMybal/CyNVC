// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/vk/multi_room_renderer.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/profiler.hpp"

#include "multi_room_gt_spv.hpp"
#include "multi_room_heatmap_fp16_spv.hpp"
#include "multi_room_wrs_coopvec_spv.hpp"
#include "multi_room_wrs_fp16_spv.hpp"

#include <algorithm>
#include <array>

namespace cynvc::vk {

namespace {

struct RenderPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t boxCount = 0;
    uint32_t lightCount = 0;
    uint32_t mode = 0;
    uint32_t candidateCount = 16;
    uint32_t frameIndex = 0;
    uint32_t maxTrainSamples = 16384;
    float trainAcceptProb = 0.25f;
    uint32_t recordTrain = 0;
    uint32_t heatmapRoomIdx = 0;
    uint32_t pad0 = 0;
};

} // namespace

struct MultiRoomVkRenderer::Impl {
    cynnl::vk::VkContext ctx;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t boxCount = 0;
    uint32_t maxBoxes = 32;
    uint32_t lightCount = 0;
    uint32_t maxTrainSamples = 16384;

    cynnl::vk::DescriptorArena arena;
    cynnl::vk::VkTimestampProfiler profiler;

    cynnl::vk::ComputeKernel gtKernel;
    cynnl::vk::ComputeKernel wrsFp16Kernel;
    cynnl::vk::ComputeKernel wrsCoopVecKernel;
    cynnl::vk::ComputeKernel heatmapKernel;
    bool hasCoopVecKernel = false;

    cynnl::vk::GpuBuffer boxesBuf;
    cynnl::vk::GpuBuffer lightsBuf;
    cynnl::vk::GpuBuffer outRgbBuf;
    cynnl::vk::GpuBuffer trainSamplesBuf;
    cynnl::vk::GpuBuffer statsBuf;       // uint32[4]: [0]=trainCount, [1]=totalRays, [2]=usefulHits
    cynnl::vk::GpuBuffer dummyParamsBuf; // 64 bytes
    cynnl::vk::GpuBuffer dummyDescBuf;   // 128 bytes
    cynnl::vk::GpuBuffer dummySmallBuf;  // 64 bytes for unused bindings in GT pass
};

MultiRoomVkRenderer::MultiRoomVkRenderer() = default;
MultiRoomVkRenderer::~MultiRoomVkRenderer() = default;
MultiRoomVkRenderer::MultiRoomVkRenderer(MultiRoomVkRenderer&&) noexcept = default;
MultiRoomVkRenderer& MultiRoomVkRenderer::operator=(MultiRoomVkRenderer&&) noexcept = default;

Result<MultiRoomVkRenderer> MultiRoomVkRenderer::create(const cynnl::vk::VkContext& ctx,
                                                        uint32_t width,
                                                        uint32_t height,
                                                        const MultiRoomScene& scene,
                                                        uint32_t maxTrainSamples) {
    if (!ctx.valid() || width == 0u || height == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Invalid renderer dimensions or VkContext");
    }

    auto impl = std::make_unique<Impl>();
    impl->ctx = ctx;
    impl->width = width;
    impl->height = height;
    impl->maxBoxes = std::max<uint32_t>(32u, static_cast<uint32_t>(scene.boxes().size()));
    impl->boxCount = static_cast<uint32_t>(scene.boxes().size());
    impl->lightCount = scene.lightCount();
    impl->maxTrainSamples = std::max(maxTrainSamples, 256u);

    cynnl::vk::DescriptorArenaDesc ad{};
    ad.frameSlots = 2u;
    ad.setsPerPool = 64u;
    ad.maxBuffersPerSet = 16u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, ad);
    if (!arenaRes.ok()) return arenaRes.status();
    impl->arena = std::move(arenaRes.value());

    auto profRes = cynnl::vk::VkTimestampProfiler::create(ctx, 8u);
    if (!profRes.ok()) return profRes.status();
    impl->profiler = std::move(profRes.value());

    auto buildKernel = [&](std::span<const uint32_t> spv, const char* entry) {
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spv;
        kd.entryPoint = entry;
        kd.storageBufferCount = 15u;
        kd.pushConstantBytes = sizeof(RenderPushConstants);
        return cynnl::vk::ComputeKernel::create(ctx, kd);
    };

    if (auto k = buildKernel(cynvc::test_shaders::getMultiRoomGtSpv(), "renderGroundTruthMain"); k.ok()) {
        impl->gtKernel = std::move(k.value());
    } else {
        return k.status();
    }
    if (auto k = buildKernel(cynvc::test_shaders::getMultiRoomWrsFp16Spv(), "renderWrsMain"); k.ok()) {
        impl->wrsFp16Kernel = std::move(k.value());
    } else {
        return k.status();
    }
    if (auto k = buildKernel(cynvc::test_shaders::getMultiRoomHeatmapFp16Spv(), "renderHeatmapMain"); k.ok()) {
        impl->heatmapKernel = std::move(k.value());
    } else {
        return k.status();
    }
    if (ctx.capabilities().supportsCoopVec) {
        if (auto k = buildKernel(cynvc::test_shaders::getMultiRoomWrsCoopvecSpv(), "renderWrsMain"); k.ok()) {
            impl->wrsCoopVecKernel = std::move(k.value());
            impl->hasCoopVecKernel = true;
        }
    }

    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags devMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    auto mkBuf = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes,
                     VkBufferUsageFlags usage, VkMemoryPropertyFlags mem) -> Status {
        auto r = cynnl::vk::GpuBuffer::create(ctx, std::max<VkDeviceSize>(bytes, 16u), usage, mem);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    if (auto st = mkBuf(impl->boxesBuf, impl->maxBoxes * sizeof(SceneBox),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->lightsBuf, impl->lightCount * sizeof(SceneLight),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->outRgbBuf, static_cast<VkDeviceSize>(width) * height * 3u * sizeof(float),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->trainSamplesBuf, static_cast<VkDeviceSize>(impl->maxTrainSamples) * sizeof(NvcTrainSample),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->statsBuf, 4u * sizeof(uint32_t),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->dummyParamsBuf, sizeof(NvcGpuParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->dummyDescBuf, sizeof(cynnl::vk::InlineEvalDesc), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem); !st.ok()) return st;
    if (auto st = mkBuf(impl->dummySmallBuf, 256u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem); !st.ok()) return st;

    if (auto st = impl->boxesBuf.uploadHost(scene.boxes().data(), scene.boxes().size() * sizeof(SceneBox)); !st.ok()) {
        return st;
    }
    if (auto st = impl->lightsBuf.uploadHost(scene.lights().data(), scene.lights().size() * sizeof(SceneLight)); !st.ok()) {
        return st;
    }

    MultiRoomVkRenderer r;
    r.impl_ = std::move(impl);
    return r;
}

Status MultiRoomVkRenderer::updateSceneGeometry(const MultiRoomScene& scene) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Renderer not initialized");
    if (scene.boxes().size() > impl_->maxBoxes) {
        return Status::error(StatusCode::OutOfRange, "Scene box count exceeds renderer capacity");
    }
    impl_->boxCount = static_cast<uint32_t>(scene.boxes().size());
    return impl_->boxesBuf.uploadHost(scene.boxes().data(), scene.boxes().size() * sizeof(SceneBox));
}

Status MultiRoomVkRenderer::renderGroundTruth(VkQueue queue, VkCommandPool cmdPool,
                                              std::vector<float>& outHdrRgb) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Renderer not initialized");

    const auto d = impl_->dummySmallBuf.slice();
    const std::array<cynnl::vk::BufferSlice, 15> bufs = {
        impl_->boxesBuf.slice(),
        impl_->lightsBuf.slice(),
        impl_->dummyParamsBuf.slice(),
        impl_->dummyDescBuf.slice(),
        impl_->outRgbBuf.slice(),
        impl_->trainSamplesBuf.slice(),
        impl_->statsBuf.slice(),
        d, d, d, d, d, d, d, d
    };
    RenderPushConstants pc{};
    pc.width = impl_->width;
    pc.height = impl_->height;
    pc.boxCount = impl_->boxCount;
    pc.lightCount = impl_->lightCount;

    auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        (void)impl_->gtKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena);
        impl_->gtKernel.dispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);
        impl_->ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    outHdrRgb.resize(static_cast<size_t>(impl_->width) * impl_->height * 3u);
    return impl_->outRgbBuf.downloadHost(outHdrRgb.data(), outHdrRgb.size() * sizeof(float));
}

Result<FrameRenderStats> MultiRoomVkRenderer::renderFrame(VkQueue queue,
                                                          VkCommandPool cmdPool,
                                                          VkNvcSession& session,
                                                          MultiRoomRenderMode mode,
                                                          uint32_t candidateCount,
                                                          uint32_t frameIndex,
                                                          uint32_t trainSteps,
                                                          bool useCoopVecIfAvailable,
                                                          std::vector<float>* outHdrRgb) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Renderer not initialized");

    const uint32_t totalPixels = impl_->width * impl_->height;
    const bool doTrain = (trainSteps > 0u && !session.weightsFrozen());
    // Oversample slightly (1.25x target) so the atomic append fills maxTrainSamples reliably across the screen
    const float acceptProb = std::clamp(
        (static_cast<float>(impl_->maxTrainSamples) * 1.35f) / static_cast<float>(std::max(totalPixels, 1u)),
        0.02f, 1.0f);

    const auto bindings = session.inlineInferBindings(/*useEma=*/true);
    const std::array<cynnl::vk::BufferSlice, 15> bufs = {
        impl_->boxesBuf.slice(),
        impl_->lightsBuf.slice(),
        session.paramsBuffer(),
        session.inlineEvalDescBuffer(/*useEma=*/true),
        impl_->outRgbBuf.slice(),
        impl_->trainSamplesBuf.slice(),
        impl_->statsBuf.slice(),
        bindings[cynnl::vk::InlineBinding::EncodingSlices],
        bindings[cynnl::vk::InlineBinding::GridLevels],
        bindings[cynnl::vk::InlineBinding::EncodingParamsFp16],
        bindings[cynnl::vk::InlineBinding::MlpLayers],
        bindings[cynnl::vk::InlineBinding::MlpFp16],
        bindings[cynnl::vk::InlineBinding::CoopLayers],
        bindings[cynnl::vk::InlineBinding::CoopWeights],
        bindings[cynnl::vk::InlineBinding::CoopBiases]
    };

    // The CoopVec kernel is compiled for one network: 32 padded inputs and 32 hidden neurons (LightPos,
    // Balanced preset). The matrices of any other one, LightCluster included, do not have its sizes.
    const uint32_t paddedInput = (session.network().encodedDim() + 15u) & ~15u;
    const bool useCoopVec = useCoopVecIfAvailable && impl_->hasCoopVecKernel &&
                            (session.activeInferBackend() == cynnl::ExecutionBackend::GpuCoopVec) &&
                            (paddedInput == 32u && session.network().config().mlp.hiddenWidth == 32u);
    auto& kernel = useCoopVec ? impl_->wrsCoopVecKernel : impl_->wrsFp16Kernel;

    RenderPushConstants pc{};
    pc.width = impl_->width;
    pc.height = impl_->height;
    pc.boxCount = impl_->boxCount;
    pc.lightCount = impl_->lightCount;
    pc.mode = static_cast<uint32_t>(mode);
    pc.candidateCount = std::max(candidateCount, 1u);
    pc.frameIndex = frameIndex;
    pc.maxTrainSamples = impl_->maxTrainSamples;
    pc.trainAcceptProb = acceptProb;
    pc.recordTrain = doTrain ? 1u : 0u;

    Status trainStatus = Status::success();
    auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        impl_->profiler.reset(cmd, 4u);
        impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->statsBuf.handle(), 0u, 4u * sizeof(uint32_t), 0u);
        impl_->ctx.barrierTransferToCompute(cmd);

        impl_->profiler.writeTimestamp(cmd, 0u);
        (void)kernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena);
        kernel.dispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);
        impl_->ctx.barrierComputeToCompute(cmd);
        impl_->profiler.writeTimestamp(cmd, 1u);

        if (doTrain) {
            impl_->profiler.writeTimestamp(cmd, 2u);
            for (uint32_t s = 0u; s < trainSteps; ++s) {
                auto ts = session.recordTrainIndirect(cmd,
                                                      impl_->trainSamplesBuf.slice(),
                                                      impl_->statsBuf.slice(0u, sizeof(uint32_t)),
                                                      impl_->maxTrainSamples);
                if (!ts.ok()) {
                    trainStatus = ts;
                    break;
                }
            }
            impl_->ctx.barrierComputeToCompute(cmd);
            impl_->profiler.writeTimestamp(cmd, 3u);
        } else {
            impl_->profiler.writeTimestamp(cmd, 2u);
            impl_->profiler.writeTimestamp(cmd, 3u);
        }

        impl_->ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;
    if (!trainStatus.ok()) return trainStatus;

    uint32_t rawStats[4] = {};
    if (auto dl = impl_->statsBuf.downloadHost(rawStats, sizeof(rawStats)); !dl.ok()) {
        return dl;
    }

    FrameRenderStats stats{};
    stats.trainSamplesRecorded = std::min(rawStats[0], impl_->maxTrainSamples);
    stats.totalShadowRays = rawStats[1];
    stats.usefulShadowHits = rawStats[2];

    if (auto ticks = impl_->profiler.readResults(4u); ticks.ok()) {
        stats.renderGpuMs = impl_->profiler.ticksToMs(ticks.value()[0], ticks.value()[1]);
        stats.trainGpuMs = doTrain ? impl_->profiler.ticksToMs(ticks.value()[2], ticks.value()[3]) : 0.0;
    }

    if (outHdrRgb != nullptr) {
        outHdrRgb->resize(static_cast<size_t>(impl_->width) * impl_->height * 3u);
        if (auto dl = impl_->outRgbBuf.downloadHost(outHdrRgb->data(), outHdrRgb->size() * sizeof(float)); !dl.ok()) {
            return dl;
        }
    }
    return stats;
}

Status MultiRoomVkRenderer::renderVisibilityHeatmap(VkQueue queue,
                                                    VkCommandPool cmdPool,
                                                    VkNvcSession& session,
                                                    uint32_t heatmapRoomIdx,
                                                    std::vector<float>& outRgb) {
    if (!impl_) return Status::error(StatusCode::InvalidArgument, "Renderer not initialized");

    const auto bindings = session.inlineInferBindings(/*useEma=*/true);
    const std::array<cynnl::vk::BufferSlice, 15> bufs = {
        impl_->boxesBuf.slice(),
        impl_->lightsBuf.slice(),
        session.paramsBuffer(),
        session.inlineEvalDescBuffer(/*useEma=*/true),
        impl_->outRgbBuf.slice(),
        impl_->trainSamplesBuf.slice(),
        impl_->statsBuf.slice(),
        bindings[cynnl::vk::InlineBinding::EncodingSlices],
        bindings[cynnl::vk::InlineBinding::GridLevels],
        bindings[cynnl::vk::InlineBinding::EncodingParamsFp16],
        bindings[cynnl::vk::InlineBinding::MlpLayers],
        bindings[cynnl::vk::InlineBinding::MlpFp16],
        bindings[cynnl::vk::InlineBinding::CoopLayers],
        bindings[cynnl::vk::InlineBinding::CoopWeights],
        bindings[cynnl::vk::InlineBinding::CoopBiases]
    };

    RenderPushConstants pc{};
    pc.width = impl_->width;
    pc.height = impl_->height;
    pc.boxCount = impl_->boxCount;
    pc.lightCount = impl_->lightCount;
    pc.heatmapRoomIdx = heatmapRoomIdx;

    auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, cmdPool, [&](VkCommandBuffer cmd) {
        (void)impl_->heatmapKernel.bind(cmd, bufs, &pc, sizeof(pc), &impl_->arena);
        impl_->heatmapKernel.dispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);
        impl_->ctx.barrierToHost(cmd);
    });
    if (!st.ok()) return st;

    outRgb.resize(static_cast<size_t>(impl_->width) * impl_->height * 3u);
    return impl_->outRgbBuf.downloadHost(outRgb.data(), outRgb.size() * sizeof(float));
}

uint32_t MultiRoomVkRenderer::width() const noexcept { return impl_ ? impl_->width : 0u; }
uint32_t MultiRoomVkRenderer::height() const noexcept { return impl_ ? impl_->height : 0u; }
bool MultiRoomVkRenderer::supportsCoopVecPipeline() const noexcept { return impl_ && impl_->hasCoopVecKernel; }

} // namespace cynvc::vk
