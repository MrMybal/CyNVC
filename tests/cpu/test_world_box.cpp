// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// The world box can follow the camera, and positions can be relative to an origin.

#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/encoding.hpp"
#include "cynvc/core/wrs.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <vector>

using namespace cynvc;

namespace {

constexpr uint32_t kClusters = 4u;
constexpr double kSize[3] = {16.0, 6.0, 16.0};

// Visibility of a world without end: a random answer per cell of 2 m and per cluster.
float truth(const Vec3d& p, uint32_t cluster) {
    const auto cell = [](double v) { return static_cast<uint32_t>(static_cast<int64_t>(std::floor(v * 0.5))); };
    const uint32_t h = Pcg32::hash(cell(p.x) + Pcg32::hash(cell(p.z) + Pcg32::hash(cluster + 1u)));
    return (h & 1u) != 0u ? 1.0f : 0.0f;
}

NvcConfig worldConfig(EncodingMode mode) {
    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, mode, kClusters);
    cfg.worldMin = {0.0f, 0.0f, 0.0f};
    cfg.worldMax = {static_cast<float>(kSize[0]), static_cast<float>(kSize[1]), static_cast<float>(kSize[2])};
    return cfg;
}

Vec3d randomPoint(Pcg32& rng, const Vec3d& lo, const Vec3d& hi) {
    return {lo.x + (hi.x - lo.x) * rng.nextFloat(), lo.y + (hi.y - lo.y) * rng.nextFloat(),
            lo.z + (hi.z - lo.z) * rng.nextFloat()};
}

NvcQuery makeQuery(const Vec3d& world, uint32_t cluster, const Vec3d& origin) {
    const Vec3 p = fromWorld(origin, world);
    const Vec3 l = fromWorld(origin, {world.x + 1.0, world.y + 2.0, world.z + 0.5});
    NvcQuery q{};
    q.shadingPos[0] = p.x; q.shadingPos[1] = p.y; q.shadingPos[2] = p.z;
    q.lightPos[0] = l.x; q.lightPos[1] = l.y; q.lightPos[2] = l.z;
    q.clusterId = cluster;
    return q;
}

Vec3d boxMax(const CpuNvcSession& s) {
    const Vec3d m = s.worldBoxMin();
    return {m.x + kSize[0], m.y + kSize[1], m.z + kSize[2]};
}

// Trains on random points of [lo, hi].
void train(CpuNvcSession& s, const Vec3d& lo, const Vec3d& hi, uint32_t steps, uint32_t seed) {
    Pcg32 rng(seed);
    std::vector<NvcTrainSample> batch(4096u);
    for (uint32_t step = 0; step < steps; ++step) {
        for (auto& smp : batch) {
            const Vec3d p = randomPoint(rng, lo, hi);
            const uint32_t c = rng.nextUint() % kClusters;
            const NvcQuery q = makeQuery(p, c, s.origin());
            std::copy_n(q.shadingPos, 3, smp.shadingPos);
            std::copy_n(q.lightPos, 3, smp.lightPos);
            smp.clusterId = c;
            smp.visibility = truth(p, s.config().encodingMode == EncodingMode::LightCluster ? c : 0u);
        }
        REQUIRE(s.trainStep(batch).ok());
    }
}

struct Probe {
    std::vector<Vec3d> points;
    std::vector<uint32_t> clusters;
};

Probe makeProbe(const Vec3d& lo, const Vec3d& hi, uint32_t seed) {
    Probe pr;
    Pcg32 rng(seed);
    for (uint32_t i = 0; i < 4000u; ++i) {
        pr.points.push_back(randomPoint(rng, lo, hi));
        pr.clusters.push_back(i % kClusters);
    }
    return pr;
}

std::vector<float> predict(const CpuNvcSession& s, const Probe& pr) {
    std::vector<NvcQuery> q(pr.points.size());
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = makeQuery(pr.points[i], pr.clusters[i], s.origin());
    }
    std::vector<float> v(q.size());
    REQUIRE(s.queryVisibility(q, v, false).ok());
    return v;
}

double accuracy(const CpuNvcSession& s, const Probe& pr) {
    const auto v = predict(s, pr);
    size_t right = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        const uint32_t c = (s.config().encodingMode == EncodingMode::LightCluster) ? pr.clusters[i] : 0u;
        right += ((v[i] >= 0.5f) == (truth(pr.points[i], c) >= 0.5f)) ? 1u : 0u;
    }
    return static_cast<double>(right) / static_cast<double>(v.size());
}

double largestDifference(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return d;
}

} // namespace

TEST_CASE("A2: a box that does not move packs the same inputs as before, bit for bit") {
    for (const auto feature : {LightPosFeature::DirDist, LightPosFeature::DualHashGrid}) {
        auto cfg = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
        cfg.lightPosFeature = feature;
        cfg.worldMin = {-3.7f, 1.3f, 100.1f};
        cfg.worldMax = {9.1f, 4.9f, 131.7f};
        auto res = CpuNvcSession::create(cfg);
        REQUIRE(res.ok());
        const auto& p = res.value().gpuParams();
        const auto old = [&](const float* pos, int a) {
            const float t = (pos[a] - p.worldMin[a]) * p.worldInvExtent[a];
            return std::isfinite(t) ? std::clamp(t, 0.0f, 1.0f) : 0.0f;
        };
        Pcg32 rng(3u);
        bool same = p.worldMin[0] == cfg.worldMin.x && p.worldMin[1] == cfg.worldMin.y && p.worldMin[2] == cfg.worldMin.z;
        for (uint32_t i = 0; i < 20000u; ++i) {
            float pos[3];
            float light[3];
            const float lo[3] = {cfg.worldMin.x, cfg.worldMin.y, cfg.worldMin.z};
            const float hi[3] = {cfg.worldMax.x, cfg.worldMax.y, cfg.worldMax.z};
            for (int a = 0; a < 3; ++a) {
                // Inside, outside, and exactly on the faces.
                pos[a] = (i % 7u == 0u) ? hi[a] : (i % 7u == 1u) ? lo[a] : lo[a] + (hi[a] - lo[a]) * (1.4f * rng.nextFloat() - 0.2f);
                light[a] = lo[a] + (hi[a] - lo[a]) * (1.4f * rng.nextFloat() - 0.2f);
            }
            float in[8] = {};
            packQueryInput(p, pos, light, in);
            for (int a = 0; a < 3; ++a) {
                same = same && in[a] == old(pos, a);
                same = same && (feature == LightPosFeature::DirDist || in[3 + a] == old(light, a));
            }
        }
        CHECK(same);
    }
}

TEST_CASE("A2: a box that moves keeps what was learned in the part it still covers") {
    for (const auto mode : {EncodingMode::LightCluster, EncodingMode::LightPos}) {
        CAPTURE(static_cast<int>(mode));
        auto res = CpuNvcSession::create(worldConfig(mode));
        REQUIRE(res.ok());
        auto& s = res.value();
        train(s, s.worldBoxMin(), boxMax(s), 200u, 1u);

        // The box follows a camera: 5.3 m on x and -3.1 m on z, in uneven steps.
        const Vec3d moved{5.3, 0.0, -3.1};
        const Probe kept = makeProbe({5.3, 0.0, 0.0}, {16.0, 6.0, 12.9}, 7u);
        const Probe entered = makeProbe({16.0, 0.0, -3.1}, {21.3, 6.0, 12.9}, 8u);
        const auto before = predict(s, kept);
        const double accuracyBefore = accuracy(s, kept);
        CHECK(accuracyBefore > 0.9);
        for (const double t : {0.013, 0.2, 0.21, 0.77, 1.0}) {
            REQUIRE(s.moveWorldBox({moved.x * t, 0.0, moved.z * t}).ok());
        }
        CHECK(s.worldBoxMin().x == moved.x);
        CHECK(largestDifference(before, predict(s, kept)) < 2e-3);

        // The weights go with the config: a session of the same config, moved to the same place, reads
        // them. The only way there was before, a session created around the new place, does not.
        {
            const auto file = std::filesystem::temp_directory_path() / "cynvc_test_world_box.cynnl";
            REQUIRE(s.saveWeights(file).ok());
            auto sameConfig = CpuNvcSession::create(worldConfig(mode));
            REQUIRE(sameConfig.ok());
            REQUIRE(sameConfig.value().loadWeights(file).ok());
            REQUIRE(sameConfig.value().moveWorldBox(s.worldBoxMin()).ok());
            CHECK(predict(sameConfig.value(), kept) == predict(s, kept));

            auto cfg = worldConfig(mode);
            cfg.worldMin = {5.3f, 0.0f, -3.1f};
            cfg.worldMax = {21.3f, 6.0f, 12.9f};
            auto newBox = CpuNvcSession::create(cfg);
            REQUIRE(newBox.ok());
            REQUIRE(newBox.value().loadWeights(file).ok());
            std::error_code ignored;
            std::filesystem::remove(file, ignored);
            const double lost = accuracy(newBox.value(), kept);
            MESSAGE("kept part: ", accuracyBefore, " before the move, ", accuracy(s, kept), " after, ", lost,
                    " in a box created there; part that entered: ", accuracy(s, entered));
            CHECK(lost < 0.7);
        }

        // The part that entered is learned like any other, and the rest is not forgotten.
        train(s, s.worldBoxMin(), boxMax(s), 100u, 2u);
        MESSAGE("100 steps later: kept ", accuracy(s, kept), ", entered ", accuracy(s, entered));
        CHECK(accuracy(s, kept) > 0.9);
        CHECK(accuracy(s, entered) > 0.9);

        // Back where it was: the coordinates come back too, there is no drift.
        const NvcGpuParams there = s.gpuParams();
        REQUIRE(s.moveWorldBox({0.0, 0.0, 0.0}).ok());
        CHECK(s.gpuParams().worldWrap[0] == 0.0f);
        REQUIRE(s.moveWorldBox(moved).ok());
        CHECK(s.gpuParams().worldWrap[0] == there.worldWrap[0]);
        CHECK(s.gpuParams().worldWrap[2] == there.worldWrap[2]);
    }
}

TEST_CASE("A2: far from the zero of the world, positions relative to an origin keep their precision") {
    auto res = CpuNvcSession::create(worldConfig(EncodingMode::LightCluster));
    REQUIRE(res.ok());
    auto& s = res.value();
    const Vec3d far{4.0e7 + 3.3, 250.0, -6.0e7 - 8.7}; // a float has steps of 4 m there
    REQUIRE(s.setOrigin(far).ok());
    REQUIRE(s.moveWorldBox({far.x - 8.0, far.y, far.z - 8.0}).ok());
    train(s, s.worldBoxMin(), boxMax(s), 200u, 3u);
    const Probe pr = makeProbe(s.worldBoxMin(), boxMax(s), 9u);
    CHECK(accuracy(s, pr) > 0.9);

    // Another origin: the box, and what it learned, do not move in the world.
    const auto before = predict(s, pr);
    const Vec3d corner = s.worldBoxMin();
    for (const Vec3d& o : {Vec3d{far.x + 700.37, 0.0, far.z - 311.9}, Vec3d{far.x - 1.1, far.y, far.z}}) {
        REQUIRE(s.setOrigin(o).ok());
        CHECK(s.worldBoxMin().x == corner.x);
        CHECK(largestDifference(before, predict(s, pr)) < 1e-2);
    }
}

TEST_CASE("A2: invalid places are refused, and points outside of the box are recognised") {
    auto res = CpuNvcSession::create(worldConfig(EncodingMode::LightPos));
    REQUIRE(res.ok());
    auto& s = res.value();
    REQUIRE(s.setOrigin({10.0, 0.0, 0.0}).ok());
    REQUIRE(s.moveWorldBox({12.0, 0.0, 0.0}).ok());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const Vec3d& bad : {Vec3d{nan, 0.0, 0.0}, Vec3d{0.0, inf, 0.0}, Vec3d{0.0, 0.0, -2e12}}) {
        CHECK_FALSE(s.setOrigin(bad).ok());
        CHECK_FALSE(s.moveWorldBox(bad).ok());
    }
    CHECK(s.origin().x == 10.0);
    CHECK(s.worldBoxMin().x == 12.0);
    CHECK(s.gpuParams().worldMin[0] == 2.0f);

    const auto inside = [&](float x, float y, float z) {
        const float p[3] = {x, y, z};
        return insideWorldBox(s.gpuParams(), p);
    };
    CHECK(inside(2.0f, 0.0f, 0.0f));
    CHECK(inside(18.0f, 6.0f, 16.0f));
    CHECK_FALSE(inside(1.9f, 1.0f, 1.0f));
    CHECK_FALSE(inside(18.1f, 1.0f, 1.0f));
    CHECK_FALSE(inside(5.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()));
}
