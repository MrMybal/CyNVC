// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Support of the tests and benchmarks (tests/support), not part of the library.

#pragma once

#include "cynvc/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynvc {

// Analytical point light in the multi-room building scene (32 bytes, matches Slang CynvcSceneLight).
struct SceneLight {
    float pos[3] = {0.0f, 0.0f, 0.0f};
    uint32_t clusterId = 0; // Room / spatial cluster ID in [0, 7] (or up to 63)
    float color[3] = {1.0f, 1.0f, 1.0f}; // Radiant intensity (W/sr)
    float power = 1.0f;                  // Luminance * 4*pi (for power-proportional proposal sampling)
};
static_assert(sizeof(SceneLight) == 32, "SceneLight must match Slang CynvcSceneLight (32 bytes)");

// Axis-aligned wall / pillar / door slab (32 bytes, matches Slang CynvcSceneBox).
struct SceneBox {
    float bmin[3] = {0.0f, 0.0f, 0.0f};
    uint32_t materialId = 0;
    float bmax[3] = {0.0f, 0.0f, 0.0f};
    uint32_t flags = 0; // bit 0 = dynamic door slab
};
static_assert(sizeof(SceneBox) == 32, "SceneBox must match Slang CynvcSceneBox (32 bytes)");

struct SurfaceHit {
    bool hit = false;
    float t = 1e30f;
    Vec3 position{};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    Vec3 albedo{0.7f, 0.7f, 0.7f};
    uint32_t materialId = 0;
};

struct MultiRoomSceneConfig {
    uint32_t lightCount = 1024; // Configurable: 256 .. 2048+ lights across 8 rooms
    float doorOpenness = 0.0f;  // 0.0 = closed (solid wall), 1.0 = fully open doorway
    uint32_t clusterCount = 16; // Light clusters (e.g. 8 rooms or 16 sub-clusters)
    uint64_t seed = 2026;
};

// Analytical 8-room building (4x2 rooms in [0, 16] x [0, 4] x [0, 8]) with 256-2048 point lights,
// interior shadow-casting pillars, a permanent doorway between room (0,0) and (1,0), and a
// dynamic sliding door between room (1,0) and the brightly lit room (1,1).
// From room (1,0) with the door closed, ~85-90% of lights are occluded by walls.
class MultiRoomScene {
public:
    explicit MultiRoomScene(const MultiRoomSceneConfig& cfg = {});

    void setDoorOpenness(float openness) noexcept;
    [[nodiscard]] float doorOpenness() const noexcept { return cfg_.doorOpenness; }

    [[nodiscard]] Vec3 worldMin() const noexcept { return {0.0f, 0.0f, 0.0f}; }
    [[nodiscard]] Vec3 worldMax() const noexcept { return {10.0f, 6.0f, 10.0f}; }

    [[nodiscard]] const std::vector<SceneLight>& lights() const noexcept { return lights_; }
    [[nodiscard]] const std::vector<SceneBox>& boxes() const noexcept { return boxes_; }
    [[nodiscard]] const std::vector<float>& lightPowerCdf() const noexcept { return powerCdf_; }
    [[nodiscard]] float totalLightPower() const noexcept { return totalPower_; }
    [[nodiscard]] uint32_t lightCount() const noexcept { return static_cast<uint32_t>(lights_.size()); }
    [[nodiscard]] uint32_t clusterCount() const noexcept { return cfg_.clusterCount; }

    // Primary camera ray intersection against room shell + interior walls + pillars + dynamic door.
    [[nodiscard]] SurfaceHit tracePrimary(const Vec3& origin, const Vec3& dir) const noexcept;

    // Exact shadow ray test between shading point (offset along normal) and light position.
    // Returns true (1.0) if unoccluded, false (0.0) if occluded by any wall/pillar/closed door.
    [[nodiscard]] bool isVisible(const Vec3& shadingPos, const Vec3& normal, const Vec3& lightPos) const noexcept;

    // Unoccluded diffuse Lambertian direct lighting contribution F(x, l) = albedo/pi * I * max(N.L, 0) / (d^2 + eps).
    [[nodiscard]] Vec3 evalUnoccludedContribution(const SurfaceHit& hit, const SceneLight& light) const noexcept;

    // Exact ground-truth direct illumination (sum over ALL lights with exact shadow rays).
    [[nodiscard]] Vec3 evalGroundTruth(const SurfaceHit& hit) const noexcept;

    // Samples a light index proportional to power using binary search over powerCdf_.
    [[nodiscard]] uint32_t sampleLightByPower(float u, float& outPdf) const noexcept;

    // Generates a primary camera ray for pixel (px, py) in an image of (width, height).
    void generateCameraRay(uint32_t px, uint32_t py, uint32_t width, uint32_t height,
                           Vec3& outOrigin, Vec3& outDir) const noexcept;

private:
    void rebuildGeometry();
    void buildLights();

    MultiRoomSceneConfig cfg_{};
    std::vector<SceneBox> boxes_;
    std::vector<SceneLight> lights_;
    std::vector<float> powerCdf_;
    float totalPower_ = 0.0f;
};

// Image quality & PPM export utilities (tone-mapped ACES-like sRGB).
struct ImageErrorMetrics {
    double mse = 0.0;
    double relMse = 0.0;
    double psnrDb = 0.0;
};

[[nodiscard]] ImageErrorMetrics computeImageError(std::span<const float> imgRgb,
                                                  std::span<const float> refRgb,
                                                  uint32_t pixelCount) noexcept;

[[nodiscard]] Status writePpmImage(const std::filesystem::path& path,
                                   std::span<const float> hdrRgb,
                                   uint32_t width,
                                   uint32_t height,
                                   float exposure = 1.0f,
                                   bool applyTonemap = true);

// Maps a scalar in [0, 1] to an intuitive turbo/inferno-inspired false-color RGB heatmap.
[[nodiscard]] Vec3 visibilityHeatmapColor(float v) noexcept;

} // namespace cynvc
