// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/types.hpp"

#include <array>
#include <cmath>
#include <cstdint>

namespace cynvc {

using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    [[nodiscard]] constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    [[nodiscard]] constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    [[nodiscard]] constexpr Vec3 operator*(const Vec3& o) const noexcept { return {x * o.x, y * o.y, z * o.z}; }
    [[nodiscard]] constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return {s * v.x, s * v.y, s * v.z}; }
[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr float lengthSq(const Vec3& v) noexcept { return dot(v, v); }
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(lengthSq(v)); }
[[nodiscard]] inline Vec3 normalize(const Vec3& v) noexcept {
    const float len = length(v);
    return (len > 1e-8f) ? (v / len) : Vec3{0.0f, 0.0f, 1.0f};
}
[[nodiscard]] constexpr float luminance(const Vec3& rgb) noexcept {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

// Double precision, for places in a large world: the step of a float is 0.06 mm 1 km away from its
// zero, 1 mm at 10 km and 8 mm at 100 km. The sessions compute in float around an origin given in
// double (setOrigin); these two functions go from one to the other.
struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};
[[nodiscard]] constexpr Vec3d toWorld(const Vec3d& origin, const Vec3& p) noexcept {
    return {origin.x + static_cast<double>(p.x), origin.y + static_cast<double>(p.y), origin.z + static_cast<double>(p.z)};
}
[[nodiscard]] constexpr Vec3 fromWorld(const Vec3d& origin, const Vec3d& world) noexcept {
    return {static_cast<float>(world.x - origin.x), static_cast<float>(world.y - origin.y), static_cast<float>(world.z - origin.z)};
}

// Quality / performance presets for the visibility network.
enum class NvcPreset : uint32_t {
    Ultra    = 0, // HashGrid3D(10L x 2F, T=2^15) + SH3(dir) + OneBlob8(dist) -> MLP 3x64
    Balanced = 1, // HashGrid3D(8L x 2F,  T=2^14) + SH2(dir) + OneBlob4(dist) -> MLP 2x32
    Lite     = 2  // HashGrid3D(6L x 2F,  T=2^12) or TriangleWave + SH2(dir)  -> MLP 2x16 / 2x32
};

// Encoding mode:
//   LightPos     : scalable to 100 - 10,000+ dynamic/moving lights (1 scalar logit output).
//   LightCluster : 1 single MLP evaluation predicts M in [1, 64] cluster visibilities at once.
enum class EncodingMode : uint32_t {
    LightPos     = 0,
    LightCluster = 1
};

// Feature parameterization for EncodingMode::LightPos:
//   DirDist      : HashGrid3D(shadingPos) + SH(dir_x_to_l) + OneBlob(dist)  [inputDim = 7]
//   DualHashGrid : HashGrid3D(shadingPos) + HashGrid3D(lightPos)            [inputDim = 6]
enum class LightPosFeature : uint32_t {
    DirDist      = 0,
    DualHashGrid = 1
};

// Single visibility query (32 bytes, scalar/std430-compatible with Slang CynvcQuery).
struct NvcQuery {
    float shadingPos[3] = {0.0f, 0.0f, 0.0f};
    uint32_t clusterId = 0; // Active cluster index in LightCluster mode (metadata in LightPos)
    float lightPos[3] = {0.0f, 0.0f, 0.0f};
    // LightPos mode with light tracking: trackedLight(id), so that the visibility floor follows the
    // changes of that light. 0 = no light.
    uint32_t flags = 0;

    [[nodiscard]] static constexpr uint32_t trackedLight(uint32_t lightId) noexcept { return lightId + 1u; }
};
static_assert(sizeof(NvcQuery) == 32, "NvcQuery must match Slang CynvcQuery (32 bytes)");

// Single online training sample captured from a real shadow ray (32 bytes, matches CynvcTrainSample).
struct NvcTrainSample {
    float shadingPos[3] = {0.0f, 0.0f, 0.0f};
    uint32_t clusterId = 0; // Active cluster index in LightCluster mode (0 in LightPos)
    float lightPos[3] = {0.0f, 0.0f, 0.0f};
    float visibility = 0.0f; // Ground-truth shadow ray outcome y in [0, 1] (0 = occluded, 1 = visible)
};
static_assert(sizeof(NvcTrainSample) == 32, "NvcTrainSample must match Slang CynvcTrainSample (32 bytes)");

// Compact 64-byte parameter block shared verbatim with Slang shaders (CynvcParams).
struct NvcGpuParams {
    float worldMin[3] = {0.0f, 0.0f, 0.0f}; // relative to the origin of the session
    float invMaxDistance = 1.0f;
    float worldInvExtent[3] = {1.0f, 1.0f, 1.0f};
    float minVisibility = 0.025f;
    uint32_t encodingMode = 0;    // static_cast<uint32_t>(EncodingMode)
    uint32_t lightPosFeature = 0; // static_cast<uint32_t>(LightPosFeature)
    uint32_t inputDim = 7;
    uint32_t outputDim = 1;
    uint32_t clusterCount = 1;
    float worldWrap[3] = {0.0f, 0.0f, 0.0f}; // in [0, 1), 0 until the box moves (WorldFrame)
};
static_assert(sizeof(NvcGpuParams) == 64, "NvcGpuParams must match Slang CynvcParams (64 bytes)");

// Summary metrics for evaluating predicted visibility probabilities against ground truth.
struct VisibilityMetrics {
    double brierScore = 0.0;      // Mean squared error E[(p - y)^2], lower is better (0 = perfect)
    double bceLoss = 0.0;         // Mean binary cross-entropy, lower is better
    double accuracy = 0.0;        // Fraction where (p >= 0.5) == (y >= 0.5)
    double rocAuc = 0.5;          // Area under ROC curve (1.0 = perfect ranking, 0.5 = random)
    double truePositiveRate = 0.0;
    double falsePositiveRate = 0.0;
    uint64_t sampleCount = 0;
};

} // namespace cynvc
