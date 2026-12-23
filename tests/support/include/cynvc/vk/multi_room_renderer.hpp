// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Support of the tests and benchmarks (tests/support), not part of the library.

#pragma once

#include "cynnl/vk/context.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/vk/session.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace cynvc::vk {

enum class MultiRoomRenderMode : uint32_t {
    Uniform        = 0,
    PowerOnlyWrs   = 1,
    CyNvcGuidedWrs = 2
};

struct FrameRenderStats {
    uint32_t trainSamplesRecorded = 0;
    uint32_t totalShadowRays = 0;
    uint32_t usefulShadowHits = 0;
    double hitRate() const noexcept {
        return (totalShadowRays > 0u)
            ? (static_cast<double>(usefulShadowHits) / static_cast<double>(totalShadowRays))
            : 0.0;
    }
    double renderGpuMs = 0.0;
    double trainGpuMs = 0.0;
};

// GPU Vulkan Compute renderer for the 2-story, 8-room, 1,024-light + dynamic door validation
// and benchmark suite. Uses `import cynvc;` (+ `import cynvc_coopvec;` when available) inline
// inside the WRS shading kernel and feeds real shadow rays directly into VkNvcSession::recordTrainIndirect.
class MultiRoomVkRenderer {
public:
    MultiRoomVkRenderer();
    ~MultiRoomVkRenderer();

    MultiRoomVkRenderer(const MultiRoomVkRenderer&) = delete;
    MultiRoomVkRenderer& operator=(const MultiRoomVkRenderer&) = delete;
    MultiRoomVkRenderer(MultiRoomVkRenderer&&) noexcept;
    MultiRoomVkRenderer& operator=(MultiRoomVkRenderer&&) noexcept;

    static Result<MultiRoomVkRenderer> create(const cynnl::vk::VkContext& ctx,
                                              uint32_t width,
                                              uint32_t height,
                                              const MultiRoomScene& scene,
                                              uint32_t maxTrainSamples = 16384u);

    // Updates the GPU geometry buffer when the dynamic door moves (doorOpenness changes).
    Status updateSceneGeometry(const MultiRoomScene& scene);

    // Renders exact ground truth (sum over ALL lights with exact shadow rays) into outHdrRgb [W*H*3].
    Status renderGroundTruth(VkQueue queue, VkCommandPool cmdPool, std::vector<float>& outHdrRgb);

    // Renders 1 frame (1 shadow ray/pixel) with Uniform, PowerOnlyWrs, or CyNvcGuidedWrs.
    // When trainSteps > 0 (and mode == CyNvcGuidedWrs), runs `trainSteps` online CyNVC training steps
    // on the GPU directly from the shadow rays traced during this frame!
    Result<FrameRenderStats> renderFrame(VkQueue queue,
                                         VkCommandPool cmdPool,
                                         VkNvcSession& session,
                                         MultiRoomRenderMode mode,
                                         uint32_t candidateCount,
                                         uint32_t frameIndex,
                                         uint32_t trainSteps,
                                         bool useCoopVecIfAvailable = true,
                                         std::vector<float>* outHdrRgb = nullptr);

    // Renders false-color predicted visibility heatmap (heatmapRoomIdx = 0..7 or 0xFFFFFFFF).
    Status renderVisibilityHeatmap(VkQueue queue,
                                   VkCommandPool cmdPool,
                                   VkNvcSession& session,
                                   uint32_t heatmapRoomIdx,
                                   std::vector<float>& outRgb);

    [[nodiscard]] uint32_t width() const noexcept;
    [[nodiscard]] uint32_t height() const noexcept;
    [[nodiscard]] bool supportsCoopVecPipeline() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynvc::vk
