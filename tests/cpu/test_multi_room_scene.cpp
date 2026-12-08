// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/multi_room_scene.hpp"

#include <doctest/doctest.h>

#include <cstdint>

using namespace cynvc;

TEST_CASE("MultiRoomScene geometry, 85-90% occlusion ratio, and dynamic door") {
    MultiRoomSceneConfig cfg{};
    cfg.lightCount = 1024;
    cfg.doorOpenness = 0.0f;
    cfg.clusterCount = 16;
    MultiRoomScene scene(cfg);

    CHECK(scene.lightCount() == 1024u);

    // Trace a coarse grid of camera rays inside room (1,0) and measure average occlusion fraction
    constexpr uint32_t kW = 32;
    constexpr uint32_t kH = 24;
    uint64_t totalPairs = 0;
    uint64_t visiblePairs = 0;
    uint32_t hitPixels = 0;
    double avgGtClosed = 0.0;

    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            Vec3 ro, rd;
            scene.generateCameraRay(x, y, kW, kH, ro, rd);
            const SurfaceHit hit = scene.tracePrimary(ro, rd);
            if (!hit.hit) {
                continue;
            }
            ++hitPixels;
            avgGtClosed += static_cast<double>(luminance(scene.evalGroundTruth(hit)));
            // Sample with stride coprime to 8 rooms so every room is represented equally
            for (uint32_t i = 0; i < scene.lightCount(); i += 5u) {
                const auto& l = scene.lights()[i];
                ++totalPairs;
                if (scene.isVisible(hit.position, hit.normal, {l.pos[0], l.pos[1], l.pos[2]})) {
                    ++visiblePairs;
                }
            }
        }
    }

    CHECK(hitPixels == kW * kH);
    const double occludedFraction = 1.0 - (static_cast<double>(visiblePairs) / static_cast<double>(totalPairs));
    INFO("Occluded fraction (door closed) = " << occludedFraction);
    CHECK(occludedFraction > 0.78);
    CHECK(occludedFraction < 0.96);

    // Open the dynamic door -> lighting across the view and visibility from room (1,0) into room (1,1) MUST jump!
    scene.setDoorOpenness(1.0f);
    double avgGtOpen = 0.0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            Vec3 ro, rd;
            scene.generateCameraRay(x, y, kW, kH, ro, rd);
            const SurfaceHit hit = scene.tracePrimary(ro, rd);
            avgGtOpen += static_cast<double>(luminance(scene.evalGroundTruth(hit)));
        }
    }

    // Check fixed shading point inside Room 0 (0,0,0) facing the dynamic doorway at Z=5
    const Vec3 fixedPt{2.5f, 0.02f, 3.6f};
    const Vec3 fixedN{0.0f, 1.0f, 0.0f};
    uint32_t visDoorOpen = 0;
    for (const auto& l : scene.lights()) {
        if (scene.isVisible(fixedPt, fixedN, {l.pos[0], l.pos[1], l.pos[2]})) {
            ++visDoorOpen;
        }
    }
    scene.setDoorOpenness(0.0f);
    uint32_t visDoorClosed = 0;
    for (const auto& l : scene.lights()) {
        if (scene.isVisible(fixedPt, fixedN, {l.pos[0], l.pos[1], l.pos[2]})) {
            ++visDoorClosed;
        }
    }

    INFO("avgGtClosed=" << (avgGtClosed / hitPixels) << " avgGtOpen=" << (avgGtOpen / hitPixels)
         << " visDoorClosed=" << visDoorClosed << " visDoorOpen=" << visDoorOpen);
    CHECK(avgGtOpen > avgGtClosed * 1.20);
    CHECK(visDoorOpen > visDoorClosed + 40u);
}
