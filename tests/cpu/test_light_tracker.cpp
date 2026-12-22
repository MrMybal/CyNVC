// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/light_tracker.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/core/wrs.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cynvc;

namespace {

NvcConfig trackedConfig(uint32_t lights, float visibility, uint32_t steps) {
    auto cfg = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    cfg.maxTrackedLights = lights;
    cfg.changedLightVisibility = visibility;
    cfg.changedLightSteps = steps;
    return cfg;
}

// One strong light moves from a closed room into the camera's room. The session learns online from
// the shadow rays its own guided selection traces, two steps per frame, as a renderer would.
// Returns the mean squared error of the first frames after the move.
double errorAfterMove(EncodingMode mode, bool notify, uint32_t frames) {
    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 32u;
    scfg.clusterCount = 16u;
    MultiRoomScene scene(scfg);

    std::vector<SceneLight> lights = scene.lights();
    for (auto& l : lights) { // leave the camera's room dark: no neighbour to generalise from
        if (l.pos[0] < 5.0f && l.pos[1] < 3.0f && l.pos[2] < 5.0f) {
            l.pos[1] += 3.08f;
        }
    }
    const uint32_t movingId = static_cast<uint32_t>(lights.size());
    SceneLight moving{};
    moving.pos[0] = 2.5f; moving.pos[1] = 2.0f; moving.pos[2] = 8.5f; // behind the closed door
    moving.color[0] = moving.color[1] = moving.color[2] = 6.0f;
    moving.clusterId = 16u;
    lights.push_back(moving);
    const uint32_t lightCount = static_cast<uint32_t>(lights.size());

    std::vector<SurfaceHit> hits;
    for (uint32_t y = 0; y < 14u; ++y) {
        for (uint32_t x = 0; x < 18u; ++x) {
            Vec3 ro, rd;
            scene.generateCameraRay(x, y, 18u, 14u, ro, rd);
            const SurfaceHit hit = scene.tracePrimary(ro, rd);
            if (hit.hit) hits.push_back(hit);
        }
    }

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, mode, 17u);
    cfg.worldMin = scene.worldMin();
    cfg.worldMax = scene.worldMax();
    cfg.maxTrackedLights = lightCount;
    auto res = CpuNvcSession::create(cfg);
    REQUIRE(res.ok());
    auto& sess = res.value();

    auto visible = [&](const SurfaceHit& h, const SceneLight& l) {
        return scene.isVisible(h.position, h.normal, {l.pos[0], l.pos[1], l.pos[2]});
    };

    constexpr uint32_t kFramesBefore = 40u;
    Pcg32 rng(77u);
    std::vector<NvcQuery> queries(hits.size() * lightCount);
    std::vector<float> vis(queries.size());
    std::vector<NvcTrainSample> batch;
    double sumSq = 0.0;
    for (uint32_t frame = 0; frame < kFramesBefore + frames; ++frame) {
        if (frame == kFramesBefore) {
            lights[movingId].pos[0] = 1.2f;
            lights[movingId].pos[1] = 2.2f;
            lights[movingId].pos[2] = 3.6f;
            if (notify) {
                REQUIRE(sess.notifyLightChanged(mode == EncodingMode::LightCluster ? 16u : movingId).ok());
            }
        }
        for (size_t p = 0; p < hits.size(); ++p) {
            for (uint32_t l = 0; l < lightCount; ++l) {
                NvcQuery& q = queries[p * lightCount + l];
                q.shadingPos[0] = hits[p].position.x;
                q.shadingPos[1] = hits[p].position.y;
                q.shadingPos[2] = hits[p].position.z;
                std::copy_n(lights[l].pos, 3, q.lightPos);
                q.clusterId = lights[l].clusterId;
                q.flags = NvcQuery::trackedLight(l);
            }
        }
        REQUIRE(sess.queryVisibility(queries, vis).ok());

        batch.clear();
        for (size_t p = 0; p < hits.size(); ++p) {
            WrsReservoir r{};
            Vec3 truth{};
            for (uint32_t l = 0; l < lightCount; ++l) {
                const Vec3 f = scene.evalUnoccludedContribution(hits[p], lights[l]);
                r.update(l, guidedTargetPdf(luminance(f), vis[p * lightCount + l], cfg.minVisibility),
                         1.0f / static_cast<float>(lightCount), rng.nextFloat());
                if (frame >= kFramesBefore && visible(hits[p], lights[l])) truth += f;
            }
            Vec3 estimate{};
            if (r.hasValidSample()) {
                const SceneLight& l = lights[r.lightIndex];
                const bool v = visible(hits[p], l);
                if (v) estimate = scene.evalUnoccludedContribution(hits[p], l) * r.unbiasedWeight();
                NvcTrainSample s{};
                s.shadingPos[0] = hits[p].position.x;
                s.shadingPos[1] = hits[p].position.y;
                s.shadingPos[2] = hits[p].position.z;
                std::copy_n(l.pos, 3, s.lightPos);
                s.clusterId = l.clusterId;
                s.visibility = v ? 1.0f : 0.0f;
                batch.push_back(s);
            }
            if (frame >= kFramesBefore) sumSq += static_cast<double>(lengthSq(estimate - truth));
        }
        REQUIRE(sess.trainStep(batch).ok());
        REQUIRE(sess.trainStep(batch).ok());
    }
    return sumSq / static_cast<double>(hits.size() * frames);
}

} // namespace

TEST_CASE("A1: a changed light gets a higher floor, which fades with training") {
    LightChangeTracker t(trackedConfig(8u, 0.5f, 4u));
    CHECK(t.capacity() == 8u);
    CHECK(t.floor(3u, 0.025f) == 0.025f);

    REQUIRE(t.markChanged(3u).ok());
    CHECK(t.boost(3u) == 1.0f);
    CHECK(t.floor(3u, 0.025f) == doctest::Approx(0.5f));
    CHECK(t.floor(2u, 0.025f) == 0.025f); // the other lights keep theirs

    t.advance();
    REQUIRE(t.markChanged(5u).ok()); // each light has its own clock
    CHECK(t.boost(3u) == doctest::Approx(0.75f));
    CHECK(t.boost(5u) == 1.0f);
    REQUIRE(t.markRemoved(5u).ok());
    CHECK(t.boost(5u) == 0.0f);

    for (int i = 0; i < 3; ++i) t.advance();
    CHECK(t.boost(3u) == 0.0f);
    CHECK(t.floor(3u, 0.025f) == 0.025f);

    // A light that keeps moving keeps its boost; long after, an old mark does not come back.
    for (int i = 0; i < 50; ++i) t.advance();
    REQUIRE(t.markChanged(0u).ok());
    CHECK(t.boost(0u) == 1.0f);
    CHECK(t.boost(3u) == 0.0f);
    t.advance();
    REQUIRE(t.markChanged(0u).ok());
    CHECK(t.boost(0u) == 1.0f);

    // A floor below minVisibility never lowers it.
    LightChangeTracker low(trackedConfig(1u, 0.01f, 4u));
    REQUIRE(low.markChanged(0u).ok());
    CHECK(low.floor(0u, 0.05f) == 0.05f);

    CHECK(t.markChanged(8u).code == StatusCode::OutOfRange);
    LightChangeTracker off;
    CHECK(off.markChanged(0u).code == StatusCode::Unsupported);
    CHECK(off.floor(0u, 0.025f) == 0.025f);

    CHECK(boostedAcceptProb(0.25f, 0.0f) == 0.25f);
    CHECK(boostedAcceptProb(0.25f, 0.5f) == doctest::Approx(0.625f));
    CHECK(boostedAcceptProb(0.25f, 1.0f) == 1.0f);
}

TEST_CASE("A1: light tracking settings are validated, and off by default") {
    NvcConfig cfg = NvcConfig::fromPreset(NvcPreset::Lite);
    CHECK(trackedLightCapacity(cfg) == 0u);
    CHECK(validateConfig(cfg).ok());
    cfg.maxTrackedLights = 1000u;
    CHECK(trackedLightCapacity(cfg) == 1000u);
    cfg.encodingMode = EncodingMode::LightCluster;
    CHECK(trackedLightCapacity(cfg) == cfg.clusterCount);
    cfg.changedLightSteps = 0u;
    CHECK(!validateConfig(cfg).ok());
    cfg.changedLightSteps = 32u;
    cfg.changedLightVisibility = std::nanf("");
    CHECK(!validateConfig(cfg).ok());
    cfg.changedLightVisibility = 1.5f;
    CHECK(!validateConfig(cfg).ok());
    cfg.changedLightVisibility = 0.5f;
    cfg.maxTrackedLights = kMaxTrackedLights + 1u;
    CHECK(!validateConfig(cfg).ok());
}

TEST_CASE("A1: queryVisibility applies the floor of the changed light only") {
    // Trained on hidden lights only, the network answers below the floors.
    auto hidden = [](const NvcConfig& cfg) {
        auto res = CpuNvcSession::create(cfg);
        REQUIRE(res.ok());
        std::vector<NvcTrainSample> batch(512u);
        Pcg32 rng(3u);
        for (uint32_t i = 0; i < batch.size(); ++i) {
            for (int a = 0; a < 3; ++a) {
                batch[i].shadingPos[a] = 6.0f * rng.nextFloat();
                batch[i].lightPos[a] = 6.0f * rng.nextFloat();
            }
            batch[i].clusterId = i % cfg.clusterCount;
        }
        for (int s = 0; s < 80; ++s) REQUIRE(res.value().trainStep(batch).ok());
        return std::move(res.value());
    };

    SUBCASE("LightPos: the light named by NvcQuery::flags") {
        const NvcConfig cfg = trackedConfig(4u, 0.5f, 10u);
        auto sess = hidden(cfg);
        REQUIRE(sess.notifyLightChanged(2u).ok());
        std::vector<NvcQuery> q(3u);
        for (auto& e : q) e.shadingPos[0] = e.shadingPos[1] = e.shadingPos[2] = e.lightPos[0] = 3.0f;
        q[0].flags = NvcQuery::trackedLight(2u);
        q[1].flags = NvcQuery::trackedLight(1u);
        q[2].flags = 0u; // no light given
        std::vector<float> v(3u);
        REQUIRE(sess.queryVisibility(q, v).ok());
        CHECK(v[0] == doctest::Approx(0.5f));
        CHECK(v[1] < 0.2f);
        CHECK(v[2] == v[1]);
        CHECK(sess.lightVisibilityFloor(2u) == doctest::Approx(0.5f));

        // Raw predictions are left alone, and frozen weights keep the boost.
        REQUIRE(sess.queryVisibility(q, v, /*applyDefensiveFloor=*/false).ok());
        CHECK(v[0] == v[1]);
        const std::vector<NvcTrainSample> one(1u);
        sess.setWeightsFrozen(true);
        REQUIRE(sess.trainStep(one).ok());
        CHECK(sess.lightTracker().boost(2u) == 1.0f);
        sess.setWeightsFrozen(false);
        REQUIRE(sess.trainStep(one).ok());
        CHECK(sess.lightTracker().boost(2u) == doctest::Approx(0.9f));
    }

    SUBCASE("LightCluster: the cluster") {
        NvcConfig cfg = trackedConfig(1u, 0.5f, 10u);
        cfg.encodingMode = EncodingMode::LightCluster;
        cfg.clusterCount = 8u;
        auto sess = hidden(cfg);
        REQUIRE(sess.notifyLightChanged(5u).ok());
        std::vector<NvcQuery> q(8u);
        for (uint32_t c = 0; c < 8u; ++c) q[c].clusterId = c;
        std::vector<float> v(8u), all(8u);
        REQUIRE(sess.queryVisibility(q, v).ok());
        const std::vector<Vec3> pos(1u);
        REQUIRE(sess.queryAllClusters(pos, all).ok());
        for (uint32_t c = 0; c < 8u; ++c) {
            CAPTURE(c);
            CHECK((v[c] >= 0.499f) == (c == 5u));
            CHECK(all[c] == doctest::Approx(v[c]));
        }
    }
}

TEST_CASE("A1: per-light floors keep the reservoir unbiased, even with wrong predictions") {
    constexpr uint32_t kLights = 6u;
    LightChangeTracker t(trackedConfig(kLights, 0.5f, 8u));
    REQUIRE(t.markChanged(4u).ok());
    t.advance();
    REQUIRE(t.markChanged(1u).ok());
    const float f[kLights] = {1.0f, 3.0f, 0.5f, 2.0f, 4.0f, 0.25f};
    const float predicted[kLights] = {0.9f, 0.0f, 0.4f, 0.0f, 0.0f, 1.0f};
    const float trueVis[kLights] = {0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f};
    double exact = 0.0;
    for (uint32_t l = 0; l < kLights; ++l) exact += static_cast<double>(f[l]) * trueVis[l];

    Pcg32 rng(2027u);
    double sum = 0.0;
    constexpr uint32_t kTrials = 400000u;
    for (uint32_t i = 0; i < kTrials; ++i) {
        WrsReservoir r{};
        for (uint32_t l = 0; l < kLights; ++l) {
            r.update(l, guidedTargetPdf(f[l], predicted[l], t.floor(l, 0.05f)), 1.0f / kLights, rng.nextFloat());
        }
        sum += static_cast<double>(f[r.lightIndex] * trueVis[r.lightIndex] * r.unbiasedWeight());
    }
    CHECK(sum / kTrials == doctest::Approx(exact).epsilon(0.02));
}

TEST_CASE("A1: after a light moves into view, telling the cache divides the error (LightCluster)") {
    const double without = errorAfterMove(EncodingMode::LightCluster, false, 6u);
    const double with = errorAfterMove(EncodingMode::LightCluster, true, 6u);
    INFO("MSE of the 6 frames after the move: without=" << without << " with=" << with);
    CHECK(with < without * 0.3);
}

TEST_CASE("A1: after a light moves into view, telling the cache divides the error (LightPos)") {
    const double without = errorAfterMove(EncodingMode::LightPos, false, 6u);
    const double with = errorAfterMove(EncodingMode::LightPos, true, 6u);
    INFO("MSE of the 6 frames after the move: without=" << without << " with=" << with);
    CHECK(with < without * 0.6);
}
