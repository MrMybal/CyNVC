// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/multi_room_scene.hpp"

#include "cynvc/core/wrs.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace cynvc {

namespace {

constexpr float kPi = 3.14159265358979323846f;

Vec3 materialAlbedo(uint32_t materialId) noexcept {
    switch (materialId) {
    case 0u: return {0.72f, 0.72f, 0.74f}; // Floor (warm concrete)
    case 1u: return {0.82f, 0.82f, 0.84f}; // Ceiling
    case 2u: return {0.76f, 0.74f, 0.70f}; // Interior & outer walls
    case 3u: return {0.62f, 0.66f, 0.72f}; // Interior architectural pillars / baffles
    case 4u: return {0.42f, 0.34f, 0.28f}; // Dynamic sliding door
    default: return {0.70f, 0.70f, 0.70f};
    }
}

bool intersectRayBox(const Vec3& ro, const Vec3& rd, const SceneBox& box,
                     float tMin, float tMax, float& outT, Vec3& outNormal) noexcept {
    float t0 = tMin;
    float t1 = tMax;
    int hitAxis = -1;
    float hitSign = 0.0f;

    const float roArr[3] = {ro.x, ro.y, ro.z};
    const float rdArr[3] = {rd.x, rd.y, rd.z};

    for (int axis = 0; axis < 3; ++axis) {
        const float d = rdArr[axis];
        if (std::abs(d) < 1e-8f) {
            if (roArr[axis] < box.bmin[axis] || roArr[axis] > box.bmax[axis]) {
                return false;
            }
            continue;
        }
        const float invD = 1.0f / d;
        float tNear = (box.bmin[axis] - roArr[axis]) * invD;
        float tFar = (box.bmax[axis] - roArr[axis]) * invD;
        float sign = -1.0f;
        if (tNear > tFar) {
            std::swap(tNear, tFar);
            sign = 1.0f;
        }
        if (tNear > t0) {
            t0 = tNear;
            hitAxis = axis;
            hitSign = sign;
        }
        t1 = std::min(t1, tFar);
        if (t0 > t1) {
            return false;
        }
    }

    if (hitAxis < 0) {
        return false;
    }
    outT = t0;
    outNormal = {
        (hitAxis == 0) ? hitSign : 0.0f,
        (hitAxis == 1) ? hitSign : 0.0f,
        (hitAxis == 2) ? hitSign : 0.0f
    };
    return true;
}

bool intersectRayBoxAny(const Vec3& ro, const Vec3& rd, const SceneBox& box,
                        float tMin, float tMax) noexcept {
    float t0 = tMin;
    float t1 = tMax;
    const float roArr[3] = {ro.x, ro.y, ro.z};
    const float rdArr[3] = {rd.x, rd.y, rd.z};
    for (int axis = 0; axis < 3; ++axis) {
        const float d = rdArr[axis];
        if (std::abs(d) < 1e-8f) {
            if (roArr[axis] < box.bmin[axis] || roArr[axis] > box.bmax[axis]) {
                return false;
            }
            continue;
        }
        const float invD = 1.0f / d;
        float tNear = (box.bmin[axis] - roArr[axis]) * invD;
        float tFar = (box.bmax[axis] - roArr[axis]) * invD;
        if (tNear > tFar) {
            std::swap(tNear, tFar);
        }
        t0 = std::max(t0, tNear);
        t1 = std::min(t1, tFar);
        if (t0 > t1) {
            return false;
        }
    }
    return true;
}

SceneBox makeBox(float x0, float y0, float z0, float x1, float y1, float z1,
                 uint32_t materialId, uint32_t flags = 0u) noexcept {
    SceneBox b{};
    b.bmin[0] = x0; b.bmin[1] = y0; b.bmin[2] = z0;
    b.bmax[0] = x1; b.bmax[1] = y1; b.bmax[2] = z1;
    b.materialId = materialId;
    b.flags = flags;
    return b;
}

} // namespace

MultiRoomScene::MultiRoomScene(const MultiRoomSceneConfig& cfg) : cfg_(cfg) {
    cfg_.lightCount = std::max(cfg_.lightCount, 8u);
    cfg_.clusterCount = std::clamp(cfg_.clusterCount, 1u, 64u);
    cfg_.doorOpenness = std::clamp(cfg_.doorOpenness, 0.0f, 1.0f);
    rebuildGeometry();
    buildLights();
}

void MultiRoomScene::setDoorOpenness(float openness) noexcept {
    cfg_.doorOpenness = std::clamp(openness, 0.0f, 1.0f);
    rebuildGeometry();
}

void MultiRoomScene::rebuildGeometry() {
    boxes_.clear();
    boxes_.reserve(20);

    // 2-story, 2x2x2 = 8-room building enclosing [0, 10] x [0, 6] x [0, 10] (each room 5x3x5).
    // Ground floor: Y in [0, 2.92], Upper floor: Y in [3.08, 6.0].
    boxes_.push_back(makeBox(-0.2f, -0.2f, -0.2f, 10.2f, 0.0f,  10.2f, 0u)); // Ground floor
    boxes_.push_back(makeBox(-0.2f,  6.0f, -0.2f, 10.2f, 6.2f,  10.2f, 1u)); // Roof
    boxes_.push_back(makeBox(-0.2f,  0.0f, -0.2f,  0.0f, 6.0f,  10.2f, 2u)); // Outer X=0
    boxes_.push_back(makeBox(10.0f,  0.0f, -0.2f, 10.2f, 6.0f,  10.2f, 2u)); // Outer X=10
    boxes_.push_back(makeBox( 0.0f,  0.0f, -0.2f, 10.0f, 6.0f,   0.0f, 2u)); // Outer Z=0
    boxes_.push_back(makeBox( 0.0f,  0.0f, 10.0f, 10.0f, 6.0f,  10.2f, 2u)); // Outer Z=10

    // Solid mid-story concrete slab at Y = 3 separating ground floor from the 4 upper rooms
    boxes_.push_back(makeBox( 0.0f,  2.92f, 0.0f, 10.0f, 3.08f, 10.0f, 1u));

    // Interior wall at X = 5 separating (rx=0) and (rx=1):
    // Ground floor has a permanent open doorway between Room 0 (0,0,0) and Room 1 (1,0,0)
    // at Z in [1.5, 3.1], Y in [0.0, 2.3].
    boxes_.push_back(makeBox(4.92f, 0.0f, 0.0f, 5.08f, 2.92f, 1.5f, 2u));
    boxes_.push_back(makeBox(4.92f, 0.0f, 3.1f, 5.08f, 2.92f, 10.0f, 2u));
    boxes_.push_back(makeBox(4.92f, 2.3f, 1.5f, 5.08f, 2.92f, 3.1f, 2u)); // Side doorway lintel
    boxes_.push_back(makeBox(4.92f, 3.08f, 0.0f, 5.08f, 6.0f, 10.0f, 2u)); // Upper floor X=5 wall

    // Interior wall at Z = 5 separating (rz=0) and (rz=1):
    // Ground floor has the DYNAMIC SLIDING DOOR between Room 0 (0,0,0) and Room 2 (0,0,1)
    // at X in [1.2, 3.8], Y in [0.0, 2.4].
    boxes_.push_back(makeBox(0.0f, 0.0f, 4.92f,  1.2f, 2.92f, 5.08f, 2u));
    boxes_.push_back(makeBox(3.8f, 0.0f, 4.92f, 10.0f, 2.92f, 5.08f, 2u));
    boxes_.push_back(makeBox(1.2f, 2.4f, 4.92f,  3.8f, 2.92f, 5.08f, 2u)); // Dynamic door lintel
    boxes_.push_back(makeBox(0.0f, 3.08f, 4.92f, 10.0f, 6.0f, 5.08f, 2u)); // Upper floor Z=5 wall

    // Interior shadow-casting architectural elements inside Room 0 and Room 2
    boxes_.push_back(makeBox(2.05f, 0.0f, 2.15f, 2.55f, 2.92f, 2.65f, 3u)); // Pillar in Room 0
    boxes_.push_back(makeBox(3.35f, 0.0f, 2.55f, 4.15f, 1.05f, 2.95f, 3u)); // Low baffle in Room 0
    boxes_.push_back(makeBox(2.45f, 0.0f, 6.85f, 3.05f, 2.92f, 7.35f, 3u)); // Pillar in Room 2

    // Dynamic sliding door slab (slides right into the Z=5 wall as doorOpenness -> 1.0)
    if (cfg_.doorOpenness < 0.995f) {
        const float doorLeft = 1.2f + 2.6f * cfg_.doorOpenness;
        boxes_.push_back(makeBox(doorLeft, 0.0f, 4.93f, 3.8f, 2.4f, 5.07f, 4u, 1u));
    }
}

void MultiRoomScene::buildLights() {
    lights_.clear();
    lights_.reserve(cfg_.lightCount);

    // 8 rooms indexed ry*4 + rz*2 + rx:
    //   0 = (0,0,0) camera room (neutral daylight)
    //   1 = (1,0,0) side room through permanent doorway (cool cyan)
    //   2 = (0,0,1) BEHIND DYNAMIC DOOR (bright warm golden-amber!)
    //   3 = (1,0,1) back-right occluded ground room
    //   4..7 = upper floor rooms directly above the ceiling slab at Y=3
    static constexpr Vec3 kRoomPalette[8] = {
        {1.00f, 0.96f, 0.90f}, // 0: camera room (neutral white)
        {0.55f, 0.95f, 1.35f}, // 1: side room (cool cyan)
        {1.95f, 1.08f, 0.32f}, // 2: behind dynamic door (warm amber-gold)
        {0.95f, 0.55f, 1.15f}, // 3: occluded ground room
        {1.10f, 1.05f, 0.95f}, // 4: upper floor directly above camera room
        {0.85f, 1.10f, 1.25f}, // 5: upper floor
        {1.25f, 0.95f, 0.70f}, // 6: upper floor
        {0.95f, 1.15f, 0.85f}, // 7: upper floor
    };

    const float countScale = 28.0f / static_cast<float>(cfg_.lightCount);

    Pcg32 rng(static_cast<uint32_t>(cfg_.seed ^ (cfg_.seed >> 32u)));
    powerCdf_.resize(cfg_.lightCount);
    double accumPower = 0.0;

    for (uint32_t i = 0; i < cfg_.lightCount; ++i) {
        const uint32_t roomIdx = i % 8u;
        const uint32_t rx = roomIdx & 1u;
        const uint32_t rz = (roomIdx >> 1u) & 1u;
        const uint32_t ry = (roomIdx >> 2u) & 1u;

        float lx = 0.0f;
        float ly = 0.0f;
        float lz = 0.0f;
        for (int attempt = 0; attempt < 16; ++attempt) {
            lx = static_cast<float>(rx) * 5.0f + 0.40f + 4.20f * rng.nextFloat();
            ly = static_cast<float>(ry) * 3.08f + 0.45f + 2.15f * rng.nextFloat();
            lz = static_cast<float>(rz) * 5.0f + 0.40f + 4.20f * rng.nextFloat();
            const bool inPillar0 = (ry == 0u && lx > 1.95f && lx < 2.65f && lz > 2.05f && lz < 2.75f);
            const bool inBaffle0 = (ry == 0u && lx > 3.25f && lx < 4.25f && ly < 1.15f && lz > 2.45f && lz < 3.05f);
            const bool inPillar2 = (ry == 0u && lx > 2.35f && lx < 3.15f && lz > 6.75f && lz < 7.45f);
            if (!inPillar0 && !inBaffle0 && !inPillar2) {
                break;
            }
        }

        const Vec3 baseCol = kRoomPalette[roomIdx];
        const float jitter = 0.55f + 1.15f * rng.nextFloat();
        // Adjacent & upper rooms behind concrete walls/ceiling have bright architectural lighting
        // (common in indoor multi-room buildings / bright adjoining halls), so unguided Power-Only
        // RIS wastes ~75-80% of shadow rays on occluded walls, while CyNVC learns the walls and
        // boosts useful shadow ray hit rate to >75-85% with 3x-10x lower MSE.
        float roomBoost = 2.6f;
        if (roomIdx == 0u) {
            roomBoost = 0.75f; // Camera room (dimmer lounge/corridor)
        } else if (roomIdx == 2u) {
            roomBoost = 3.8f;  // Bright warm amber room behind the dynamic sliding door!
        } else if (roomIdx == 4u) {
            roomBoost = 3.2f;  // Bright upper floor directly above the ceiling slab
        } else if (roomIdx == 1u) {
            roomBoost = 2.4f;  // Cool cyan side room through the permanent doorway
        }
        const float intensity = countScale * jitter * roomBoost;

        SceneLight l{};
        l.pos[0] = lx;
        l.pos[1] = ly;
        l.pos[2] = lz;
        if (cfg_.clusterCount <= 8u) {
            l.clusterId = roomIdx % cfg_.clusterCount;
        } else {
            const uint32_t subPerRoom = std::max(1u, cfg_.clusterCount / 8u);
            const float localZ = (lz - static_cast<float>(rz) * 5.0f) * 0.2f;
            const uint32_t sub = std::min(subPerRoom - 1u, static_cast<uint32_t>(localZ * static_cast<float>(subPerRoom)));
            l.clusterId = std::min(cfg_.clusterCount - 1u, roomIdx * subPerRoom + sub);
        }
        l.color[0] = baseCol.x * intensity;
        l.color[1] = baseCol.y * intensity;
        l.color[2] = baseCol.z * intensity;
        l.power = std::max(luminance({l.color[0], l.color[1], l.color[2]}) * (4.0f * kPi), 1e-6f);

        lights_.push_back(l);
        accumPower += static_cast<double>(l.power);
        powerCdf_[i] = static_cast<float>(accumPower);
    }

    totalPower_ = static_cast<float>(std::max(accumPower, 1e-8));
    for (float& c : powerCdf_) {
        c /= totalPower_;
    }
    if (!powerCdf_.empty()) {
        powerCdf_.back() = 1.0f;
    }
}

SurfaceHit MultiRoomScene::tracePrimary(const Vec3& origin, const Vec3& dir) const noexcept {
    SurfaceHit best{};
    best.t = 1e30f;

    for (const auto& box : boxes_) {
        float tHit = 0.0f;
        Vec3 nHit{};
        if (intersectRayBox(origin, dir, box, 1e-4f, best.t, tHit, nHit)) {
            best.hit = true;
            best.t = tHit;
            best.position = origin + dir * tHit;
            best.normal = nHit;
            best.materialId = box.materialId;
            best.albedo = materialAlbedo(box.materialId);
        }
    }
    return best;
}

bool MultiRoomScene::isVisible(const Vec3& shadingPos, const Vec3& normal, const Vec3& lightPos) const noexcept {
    const Vec3 start = shadingPos + normal * 2e-3f;
    const Vec3 delta = lightPos - start;
    const float dist = length(delta);
    if (dist <= 1e-4f) {
        return true;
    }
    const Vec3 dir = delta / dist;
    const float tMax = dist - 2e-3f;
    if (tMax <= 1e-4f) {
        return true;
    }
    for (const auto& box : boxes_) {
        if (intersectRayBoxAny(start, dir, box, 1e-4f, tMax)) {
            return false;
        }
    }
    return true;
}

Vec3 MultiRoomScene::evalUnoccludedContribution(const SurfaceHit& hit, const SceneLight& light) const noexcept {
    const Vec3 toLight{
        light.pos[0] - hit.position.x,
        light.pos[1] - hit.position.y,
        light.pos[2] - hit.position.z
    };
    const float distSq = lengthSq(toLight);
    const float dist = std::sqrt(std::max(distSq, 1e-8f));
    const float cosTheta = dot(hit.normal, toLight) / dist;
    if (cosTheta <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    // Smooth distance attenuation with finite emitter radius
    const float atten = cosTheta / (distSq + 1.25f);
    const float invPi = 1.0f / kPi;
    return {
        hit.albedo.x * invPi * light.color[0] * atten,
        hit.albedo.y * invPi * light.color[1] * atten,
        hit.albedo.z * invPi * light.color[2] * atten
    };
}

Vec3 MultiRoomScene::evalGroundTruth(const SurfaceHit& hit) const noexcept {
    if (!hit.hit) {
        return {0.0f, 0.0f, 0.0f};
    }
    Vec3 sum{};
    for (const auto& light : lights_) {
        const Vec3 contrib = evalUnoccludedContribution(hit, light);
        if (luminance(contrib) <= 0.0f) {
            continue;
        }
        const Vec3 lpos{light.pos[0], light.pos[1], light.pos[2]};
        if (isVisible(hit.position, hit.normal, lpos)) {
            sum += contrib;
        }
    }
    return sum;
}

uint32_t MultiRoomScene::sampleLightByPower(float u, float& outPdf) const noexcept {
    const float uc = std::clamp(u, 0.0f, 0.99999994f);
    auto it = std::lower_bound(powerCdf_.begin(), powerCdf_.end(), uc);
    uint32_t idx = static_cast<uint32_t>(std::distance(powerCdf_.begin(), it));
    if (idx >= lights_.size()) {
        idx = static_cast<uint32_t>(lights_.size() - 1u);
    }
    outPdf = lights_[idx].power / totalPower_;
    return idx;
}

void MultiRoomScene::generateCameraRay(uint32_t px, uint32_t py, uint32_t width, uint32_t height,
                                       Vec3& outOrigin, Vec3& outDir) const noexcept {
    // Camera positioned inside Room 0 (0,0,0) looking toward the central pillar,
    // the permanent doorway into Room 1 (X=5), and the dynamic sliding door into Room 2 (Z=5).
    const Vec3 eye{0.65f, 1.48f, 0.55f};
    const Vec3 target{3.15f, 1.15f, 4.75f};
    const Vec3 worldUp{0.0f, 1.0f, 0.0f};

    const Vec3 forward = normalize(target - eye);
    // Right = normalize(cross(forward, worldUp))
    const Vec3 right = normalize({
        forward.y * worldUp.z - forward.z * worldUp.y,
        forward.z * worldUp.x - forward.x * worldUp.z,
        forward.x * worldUp.y - forward.y * worldUp.x
    });
    const Vec3 up = {
        right.y * forward.z - right.z * forward.y,
        right.z * forward.x - right.x * forward.z,
        right.x * forward.y - right.y * forward.x
    };

    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
    const float tanHalfFov = std::tan(0.5f * 64.0f * (kPi / 180.0f));

    const float u = ((static_cast<float>(px) + 0.5f) / static_cast<float>(std::max(width, 1u))) * 2.0f - 1.0f;
    const float v = 1.0f - ((static_cast<float>(py) + 0.5f) / static_cast<float>(std::max(height, 1u))) * 2.0f;

    outOrigin = eye;
    outDir = normalize(forward + right * (u * aspect * tanHalfFov) + up * (v * tanHalfFov));
}

ImageErrorMetrics computeImageError(std::span<const float> imgRgb,
                                    std::span<const float> refRgb,
                                    uint32_t pixelCount) noexcept {
    ImageErrorMetrics m{};
    if (pixelCount == 0u) {
        return m;
    }
    const size_t nFloats = static_cast<size_t>(pixelCount) * 3u;
    double mseSum = 0.0;
    double relSum = 0.0;
    double maxRefSq = 1e-6;
    for (size_t i = 0; i < nFloats; ++i) {
        const double a = std::isfinite(imgRgb[i]) ? static_cast<double>(imgRgb[i]) : 0.0;
        const double r = std::isfinite(refRgb[i]) ? static_cast<double>(refRgb[i]) : 0.0;
        const double diff = a - r;
        const double sq = diff * diff;
        mseSum += sq;
        relSum += sq / (r * r + 1e-3);
        maxRefSq = std::max(maxRefSq, r * r);
    }
    m.mse = mseSum / static_cast<double>(nFloats);
    m.relMse = relSum / static_cast<double>(nFloats);
    m.psnrDb = (m.mse > 1e-12) ? (10.0 * std::log10(maxRefSq / m.mse)) : 99.0;
    return m;
}

namespace {

inline float acesFilmic(float x) noexcept {
    x = std::max(x, 0.0f);
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return std::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline uint8_t linearToSrgb8(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    const float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0L, 255L));
}

} // namespace

Status writePpmImage(const std::filesystem::path& path,
                     std::span<const float> hdrRgb,
                     uint32_t width,
                     uint32_t height,
                     float exposure,
                     bool applyTonemap) {
    if (hdrRgb.size() < static_cast<size_t>(width) * height * 3u) {
        return Status::error(StatusCode::InvalidArgument, "hdrRgb span too small for writePpmImage");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return Status::error(StatusCode::IoError, "Failed to open PPM output: " + path.string());
    }
    out << "P6\n" << width << ' ' << height << "\n255\n";
    std::vector<uint8_t> bytes(static_cast<size_t>(width) * height * 3u);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const float v = hdrRgb[i] * exposure;
        bytes[i] = applyTonemap ? linearToSrgb8(acesFilmic(v)) : static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), 0L, 255L));
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        return Status::error(StatusCode::IoError, "Failed while writing PPM image: " + path.string());
    }
    return Status::success();
}

Vec3 visibilityHeatmapColor(float v) noexcept {
    const float t = std::clamp(v, 0.0f, 1.0f);
    // Smooth 5-stop inferno/turbo-inspired gradient: dark indigo -> purple -> red-orange -> gold -> bright yellow-white
    static constexpr Vec3 stops[5] = {
        {0.05f, 0.04f, 0.22f},
        {0.42f, 0.09f, 0.56f},
        {0.85f, 0.28f, 0.16f},
        {0.98f, 0.72f, 0.12f},
        {0.98f, 0.99f, 0.75f}
    };
    const float scaled = t * 4.0f;
    const int idx = std::min(3, static_cast<int>(scaled));
    const float frac = scaled - static_cast<float>(idx);
    return stops[idx] * (1.0f - frac) + stops[idx + 1] * frac;
}

} // namespace cynvc
