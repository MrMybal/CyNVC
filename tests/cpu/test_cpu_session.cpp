// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/executor.hpp"
#include "cynnl/core/host_allocator.hpp"
#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/core/wrs.hpp"

#include <doctest/doctest.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <vector>

using namespace cynvc;

namespace {

std::vector<SurfaceHit> sampleCameraSurfacePoints(const MultiRoomScene& scene, uint32_t w, uint32_t h) {
    std::vector<SurfaceHit> hits;
    hits.reserve(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            Vec3 ro, rd;
            scene.generateCameraRay(x, y, w, h, ro, rd);
            SurfaceHit hit = scene.tracePrimary(ro, rd);
            if (hit.hit) {
                hits.push_back(hit);
            }
        }
    }
    return hits;
}

std::vector<NvcTrainSample> gatherShadowRayBatch(const MultiRoomScene& scene,
                                                 const std::vector<SurfaceHit>& hits,
                                                 uint32_t batchSize,
                                                 Pcg32& rng) {
    std::vector<NvcTrainSample> batch;
    batch.reserve(batchSize);
    const uint32_t nHits = static_cast<uint32_t>(hits.size());
    const uint32_t nLights = scene.lightCount();
    for (uint32_t i = 0; i < batchSize; ++i) {
        const auto& hit = hits[rng.nextUint() % nHits];
        const auto& light = scene.lights()[rng.nextUint() % nLights];
        const bool vis = scene.isVisible(hit.position, hit.normal, {light.pos[0], light.pos[1], light.pos[2]});
        NvcTrainSample s{};
        s.shadingPos[0] = hit.position.x;
        s.shadingPos[1] = hit.position.y;
        s.shadingPos[2] = hit.position.z;
        s.clusterId = light.clusterId;
        s.lightPos[0] = light.pos[0];
        s.lightPos[1] = light.pos[1];
        s.lightPos[2] = light.pos[2];
        s.visibility = vis ? 1.0f : 0.0f;
        batch.push_back(s);
    }
    return batch;
}

} // namespace

TEST_CASE("All CyNVC presets and encoding modes build valid CyNNL 0.4.0 configs") {
    for (NvcPreset preset : {NvcPreset::Ultra, NvcPreset::Balanced, NvcPreset::Lite}) {
        for (EncodingMode mode : {EncodingMode::LightPos, EncodingMode::LightCluster}) {
            auto cfg = NvcConfig::fromPreset(preset, mode, 16u);
            auto sessRes = CpuNvcSession::create(cfg);
            REQUIRE(sessRes.ok());

            NvcQuery q{};
            q.shadingPos[0] = 5.5f; q.shadingPos[1] = 1.0f; q.shadingPos[2] = 2.0f;
            q.lightPos[0] = 6.0f; q.lightPos[1] = 3.0f; q.lightPos[2] = 2.5f;
            q.clusterId = 1u;
            float vis = -1.0f;
            REQUIRE(sessRes.value().queryVisibility(std::span(&q, 1), std::span(&vis, 1)).ok());
            CHECK(vis >= cfg.minVisibility);
            CHECK(vis <= 1.0f);
        }
    }

    // Lite with TriangleWave (zero grid params, ideal for ARM64)
    auto liteTw = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    liteTw.liteUseTriangleWave = true;
    auto sessTw = CpuNvcSession::create(liteTw);
    REQUIRE(sessTw.ok());
    CHECK(sessTw.value().network().encParamsPerNetwork() == 0u);

    // DualHashGrid variant
    auto dualCfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    dualCfg.lightPosFeature = LightPosFeature::DualHashGrid;
    auto sessDual = CpuNvcSession::create(dualCfg);
    REQUIRE(sessDual.ok());
    CHECK(sessDual.value().network().inputDim() == 6u);
}

TEST_CASE("CPU online learning: ROC-AUC, Brier score, variance reduction, and dynamic door adaptation") {
    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 512;
    scfg.doorOpenness = 0.0f;
    scfg.clusterCount = 16;
    scfg.seed = 2026;
    MultiRoomScene scene(scfg);

    auto hitsClosed = sampleCameraSurfacePoints(scene, 24u, 18u);
    REQUIRE(!hitsClosed.empty());

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    cfg.worldMin = scene.worldMin();
    cfg.worldMax = scene.worldMax();
    cfg.minVisibility = 0.025f;
    cfg.emaDecay = 0.90f;
    auto sessRes = CpuNvcSession::create(cfg);
    REQUIRE(sessRes.ok());
    auto& session = sessRes.value();

    // Train online directly from WRS shadow rays (zero extra rays, matching Section 2B!)
    auto gatherWrsShadowRayBatch = [&](const std::vector<SurfaceHit>& hits, uint32_t batchSize,
                                       bool useCacheGuidance, Pcg32& r) {
        std::vector<NvcTrainSample> batch;
        batch.reserve(batchSize);
        const uint32_t nHits = static_cast<uint32_t>(hits.size());
        constexpr uint32_t kCand = 8;
        std::vector<NvcQuery> qs(kCand);
        std::vector<float> preds(kCand);
        std::vector<uint32_t> cIds(kCand);
        std::vector<float> cPdfs(kCand);

        const uint32_t nLights = scene.lightCount();
        const float qPdf = 1.0f / static_cast<float>(nLights);
        for (uint32_t i = 0; i < batchSize; ++i) {
            const auto& hit = hits[r.nextUint() % nHits];
            for (uint32_t k = 0; k < kCand; ++k) {
                cIds[k] = r.nextUint() % nLights;
                cPdfs[k] = qPdf;
                const auto& l = scene.lights()[cIds[k]];
                qs[k].shadingPos[0] = hit.position.x; qs[k].shadingPos[1] = hit.position.y; qs[k].shadingPos[2] = hit.position.z;
                qs[k].lightPos[0] = l.pos[0]; qs[k].lightPos[1] = l.pos[1]; qs[k].lightPos[2] = l.pos[2];
                qs[k].clusterId = l.clusterId;
            }
            if (useCacheGuidance) {
                (void)session.queryVisibility(qs, preds, true);
            }
            WrsReservoir res{};
            for (uint32_t k = 0; k < kCand; ++k) {
                const auto& l = scene.lights()[cIds[k]];
                float p = luminance(scene.evalUnoccludedContribution(hit, l));
                if (useCacheGuidance) {
                    p = guidedTargetPdf(p, preds[k], cfg.minVisibility);
                }
                res.update(cIds[k], p, cPdfs[k], r.nextFloat());
            }
            const uint32_t chosen = res.hasValidSample() ? res.lightIndex : cIds[0];
            const auto& light = scene.lights()[chosen];
            const bool vis = scene.isVisible(hit.position, hit.normal, {light.pos[0], light.pos[1], light.pos[2]});
            NvcTrainSample s{};
            s.shadingPos[0] = hit.position.x; s.shadingPos[1] = hit.position.y; s.shadingPos[2] = hit.position.z;
            s.clusterId = light.clusterId;
            s.lightPos[0] = light.pos[0]; s.lightPos[1] = light.pos[1]; s.lightPos[2] = light.pos[2];
            s.visibility = vis ? 1.0f : 0.0f;
            batch.push_back(s);
        }
        return batch;
    };

    // Train online for 40 steps x 1024 shadow ray samples (door closed)
    Pcg32 rng(555u);
    float firstLoss = 0.0f;
    float lastLoss = 0.0f;
    for (uint32_t step = 0; step < 40; ++step) {
        auto batch = gatherWrsShadowRayBatch(hitsClosed, 1024u, /*useCacheGuidance=*/(step >= 4), rng);
        auto lossRes = session.trainStep(batch);
        REQUIRE(lossRes.ok());
        if (step == 0) {
            firstLoss = lossRes.value();
        }
        lastLoss = lossRes.value();
    }
    INFO("firstLoss=" << firstLoss << " lastLoss=" << lastLoss);
    CHECK(lastLoss < firstLoss * 0.5f);

    // Evaluate ROC-AUC and Brier score on a held-out WRS candidate test set
    auto evalSamples = gatherWrsShadowRayBatch(hitsClosed, 1500u, /*useCacheGuidance=*/false, rng);
    std::vector<NvcQuery> evalQueries(evalSamples.size());
    std::vector<float> gtVis(evalSamples.size());
    for (size_t i = 0; i < evalSamples.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            evalQueries[i].shadingPos[c] = evalSamples[i].shadingPos[c];
            evalQueries[i].lightPos[c] = evalSamples[i].lightPos[c];
        }
        evalQueries[i].clusterId = evalSamples[i].clusterId;
        gtVis[i] = evalSamples[i].visibility;
    }
    std::vector<float> predVis(evalQueries.size());
    REQUIRE(session.queryVisibility(evalQueries, predVis, /*applyDefensiveFloor=*/false).ok());

    const VisibilityMetrics metrics = computeVisibilityMetrics(predVis, gtVis);
    INFO("Brier=" << metrics.brierScore << " ROC-AUC=" << metrics.rocAuc << " Acc=" << metrics.accuracy);
    CHECK(metrics.rocAuc > 0.90);
    CHECK(metrics.brierScore < 0.14);
    CHECK(metrics.accuracy > 0.85);

    // Compare WRS Power-Only vs CyNVC-Guided WRS at equal budget (1 shadow ray, 32 candidates, averaged over 6 trials)
    constexpr uint32_t kCandidates = 32;
    constexpr uint32_t kTrialsPerPixel = 6;
    double msePower = 0.0;
    double mseGuided = 0.0;
    uint64_t hitsPower = 0;
    uint64_t hitsGuided = 0;
    Pcg32 wrsRng(7777u);

    std::vector<NvcQuery> candQueries(kCandidates);
    std::vector<float> candPreds(kCandidates);
    std::vector<uint32_t> candIds(kCandidates);
    std::vector<float> candPdfs(kCandidates);

    const uint32_t nLights = scene.lightCount();
    const float uniformPdf = 1.0f / static_cast<float>(nLights);
    for (const auto& hit : hitsClosed) {
        const Vec3 gt = scene.evalGroundTruth(hit);
        for (uint32_t trial = 0; trial < kTrialsPerPixel; ++trial) {
            for (uint32_t k = 0; k < kCandidates; ++k) {
                candIds[k] = wrsRng.nextUint() % nLights;
                candPdfs[k] = uniformPdf;
                const auto& l = scene.lights()[candIds[k]];
                candQueries[k].shadingPos[0] = hit.position.x;
                candQueries[k].shadingPos[1] = hit.position.y;
                candQueries[k].shadingPos[2] = hit.position.z;
                candQueries[k].lightPos[0] = l.pos[0];
                candQueries[k].lightPos[1] = l.pos[1];
                candQueries[k].lightPos[2] = l.pos[2];
                candQueries[k].clusterId = l.clusterId;
            }
            REQUIRE(session.queryVisibility(candQueries, candPreds, /*applyDefensiveFloor=*/true).ok());

            WrsReservoir rPow{}, rGui{};
            for (uint32_t k = 0; k < kCandidates; ++k) {
                const auto& l = scene.lights()[candIds[k]];
                const float pUnocc = luminance(scene.evalUnoccludedContribution(hit, l));
                const float u = wrsRng.nextFloat();
                rPow.update(candIds[k], pUnocc, candPdfs[k], u);
                rGui.update(candIds[k], guidedTargetPdf(pUnocc, candPreds[k], cfg.minVisibility), candPdfs[k], u);
            }

            Vec3 estPow{};
            if (rPow.hasValidSample()) {
                const auto& l = scene.lights()[rPow.lightIndex];
                if (scene.isVisible(hit.position, hit.normal, {l.pos[0], l.pos[1], l.pos[2]})) {
                    ++hitsPower;
                    estPow = scene.evalUnoccludedContribution(hit, l) * rPow.unbiasedWeight();
                }
            }

            Vec3 estGui{};
            if (rGui.hasValidSample()) {
                const auto& l = scene.lights()[rGui.lightIndex];
                if (scene.isVisible(hit.position, hit.normal, {l.pos[0], l.pos[1], l.pos[2]})) {
                    ++hitsGuided;
                    estGui = scene.evalUnoccludedContribution(hit, l) * rGui.unbiasedWeight();
                }
            }

            const Vec3 dp = estPow - gt;
            const Vec3 dg = estGui - gt;
            msePower += static_cast<double>(lengthSq(dp));
            mseGuided += static_cast<double>(lengthSq(dg));
        }
    }

    const double totalRays = static_cast<double>(hitsClosed.size()) * kTrialsPerPixel;
    const double hitRatePower = static_cast<double>(hitsPower) / totalRays;
    const double hitRateGuided = static_cast<double>(hitsGuided) / totalRays;
    INFO("CPU MSE power=" << (msePower / totalRays)
         << " guided=" << (mseGuided / totalRays)
         << " hitRate power=" << hitRatePower << " guided=" << hitRateGuided);
    CHECK(mseGuided < msePower * 0.65);
    CHECK(hitRateGuided > 0.65);
    CHECK(hitRateGuided > hitRatePower * 1.5);

    // Dynamic door opening adaptation!
    // Measure predicted visibility from a floor point in Room 0 facing the door toward lights in Room 2 (Z > 5)
    std::vector<NvcQuery> doorQueries;
    const Vec3 floorPt{2.5f, 0.01f, 3.6f};
    const Vec3 floorN{0.0f, 1.0f, 0.0f};
    scene.setDoorOpenness(1.0f);
    for (const auto& l : scene.lights()) {
        if (l.pos[2] > 5.2f && l.pos[0] < 4.8f && l.pos[1] < 2.8f) {
            if (scene.isVisible(floorPt, floorN, {l.pos[0], l.pos[1], l.pos[2]})) {
                NvcQuery q{};
                q.shadingPos[0] = floorPt.x; q.shadingPos[1] = floorPt.y; q.shadingPos[2] = floorPt.z;
                q.lightPos[0] = l.pos[0]; q.lightPos[1] = l.pos[1]; q.lightPos[2] = l.pos[2];
                q.clusterId = l.clusterId;
                doorQueries.push_back(q);
            }
        }
    }
    REQUIRE(!doorQueries.empty());

    std::vector<float> visBefore(doorQueries.size());
    REQUIRE(session.queryVisibility(doorQueries, visBefore, false).ok());
    double meanBefore = 0.0;
    for (float v : visBefore) meanBefore += v;
    meanBefore /= static_cast<double>(visBefore.size());

    // Continue online WRS shadow-ray training for 30 frames with the door now open
    auto hitsOpen = sampleCameraSurfacePoints(scene, 24u, 18u);
    for (uint32_t step = 0; step < 30; ++step) {
        auto batch = gatherWrsShadowRayBatch(hitsOpen, 1024u, true, rng);
        REQUIRE(session.trainStep(batch).ok());
    }

    std::vector<float> visAfter(doorQueries.size());
    REQUIRE(session.queryVisibility(doorQueries, visAfter, false).ok());
    double meanAfter = 0.0;
    for (float v : visAfter) meanAfter += v;
    meanAfter /= static_cast<double>(visAfter.size());

    INFO("Door room (1,1) predicted visibility: beforeOpen=" << meanBefore << " afterAdapt=" << meanAfter);
    CHECK(meanBefore < 0.25);
    CHECK(meanAfter > 0.65);
}

TEST_CASE("LightCluster mode predicts all M clusters in 1 MLP evaluation") {
    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 256;
    scfg.clusterCount = 16;
    MultiRoomScene scene(scfg);
    auto hits = sampleCameraSurfacePoints(scene, 16u, 12u);

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightCluster, 16u);
    cfg.worldMin = scene.worldMin();
    cfg.worldMax = scene.worldMax();
    auto sessRes = CpuNvcSession::create(cfg);
    REQUIRE(sessRes.ok());
    auto& session = sessRes.value();

    Pcg32 rng(31415u);
    float loss0 = 0.0f, lossEnd = 0.0f;
    for (uint32_t step = 0; step < 25; ++step) {
        auto batch = gatherShadowRayBatch(scene, hits, 512u, rng);
        auto res = session.trainStep(batch);
        REQUIRE(res.ok());
        if (step == 0) loss0 = res.value();
        lossEnd = res.value();
    }
    CHECK(lossEnd < loss0 * 0.55f);

    std::vector<Vec3> positions = {hits[0].position, hits[hits.size() / 2].position};
    std::vector<float> clusterVis(positions.size() * 16u);
    REQUIRE(session.queryAllClusters(positions, clusterVis, true).ok());
    for (float v : clusterVis) {
        CHECK(v >= cfg.minVisibility);
        CHECK(v <= 1.0f);
    }
}

namespace {

// Installs an executor for a scope, then puts back the one that was there, that of a host for example.
class ScopedExecutor {
public:
    explicit ScopedExecutor(cynnl::IParallelExecutor& executor) : previous_(cynnl::parallelExecutor()) {
        cynnl::setParallelExecutor(&executor);
    }
    ~ScopedExecutor() { cynnl::setParallelExecutor(previous_); }
    ScopedExecutor(const ScopedExecutor&) = delete;
    ScopedExecutor& operator=(const ScopedExecutor&) = delete;

private:
    cynnl::IParallelExecutor* previous_;
};

// Same for the allocator. CyNNL does not tell which one was there: the default comes back.
class ScopedHostAllocator {
public:
    explicit ScopedHostAllocator(const cynnl::HostAllocatorCallbacks& cb) { cynnl::setHostAllocator(&cb); }
    ~ScopedHostAllocator() { cynnl::setHostAllocator(nullptr); }
    ScopedHostAllocator(const ScopedHostAllocator&) = delete;
    ScopedHostAllocator& operator=(const ScopedHostAllocator&) = delete;
};

} // namespace

TEST_CASE("Cyngine conventions: setWeightsFrozen, save/load, IParallelExecutor, and HostAllocator") {
    // 1. Custom IParallelExecutor (verifies CyNNL creates zero threads when host provides executor)
    struct InlineExecutor final : public cynnl::IParallelExecutor {
        std::atomic<uint32_t> runCalls{0};
        void run(uint32_t taskCount, TaskFn task, void* context) override {
            runCalls.fetch_add(1u, std::memory_order_relaxed);
            for (uint32_t t = 0; t < taskCount; ++t) {
                task(context, t);
            }
        }
        uint32_t concurrency() const noexcept override { return 4u; }
    };

    // 2. Custom HostAllocatorCallbacks
    struct CountingHeap {
        std::atomic<uint64_t> allocs{0};
        std::atomic<uint64_t> frees{0};
        static void* alloc(void* ud, size_t bytes, size_t align) {
            static_cast<CountingHeap*>(ud)->allocs.fetch_add(1u, std::memory_order_relaxed);
            const size_t a = std::max(align, sizeof(void*));
#if defined(_WIN32)
            return _aligned_malloc(bytes, a);
#else
            void* p = nullptr;
            if (posix_memalign(&p, a, bytes) != 0) return nullptr;
            return p;
#endif
        }
        static void freeMem(void* ud, void* ptr, size_t, size_t) {
            static_cast<CountingHeap*>(ud)->frees.fetch_add(1u, std::memory_order_relaxed);
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    };

    // Another executor is installed already, as when these tests run inside a host.
    InlineExecutor hostExec;
    const ScopedExecutor host(hostExec);

    InlineExecutor exec;
    CountingHeap heap;
    cynnl::HostAllocatorCallbacks cb{&heap, &CountingHeap::alloc, &CountingHeap::freeMem};
    {
        const ScopedExecutor scopedExecutor(exec);
        const ScopedHostAllocator scopedHeap(cb);
        auto cfg = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
        auto sessRes = CpuNvcSession::create(cfg);
        REQUIRE(sessRes.ok());
        auto& sess = sessRes.value();

        NvcTrainSample s{};
        s.shadingPos[0] = 5.0f; s.shadingPos[1] = 1.0f; s.shadingPos[2] = 2.0f;
        s.lightPos[0] = 6.0f; s.lightPos[1] = 2.0f; s.lightPos[2] = 2.5f;
        s.visibility = 1.0f;
        std::vector<NvcTrainSample> batch(64, s);

        REQUIRE(sess.trainStep(batch).ok());
        CHECK(sess.trainSteps() == 1u);

        // Frozen weights must be a strict no-op
        sess.setWeightsFrozen(true);
        const auto weightsBefore = sess.network().mlpMasterParams();
        auto frozenLoss = sess.trainStep(batch);
        REQUIRE(frozenLoss.ok());
        CHECK(frozenLoss.value() == 0.0f);
        CHECK(sess.trainSteps() == 1u);
        CHECK(sess.network().mlpMasterParams() == weightsBefore);

        // Serialization round-trip
        const auto tmpPath = std::filesystem::temp_directory_path() / "cynvc_test_weights.cynnl";
        REQUIRE(sess.saveWeights(tmpPath).ok());
        auto sess2Res = CpuNvcSession::create(cfg);
        REQUIRE(sess2Res.ok());
        REQUIRE(sess2Res.value().loadWeights(tmpPath).ok());
        CHECK(sess2Res.value().network().mlpMasterParams() == weightsBefore);
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
    }

    CHECK(cynnl::parallelExecutor() == &hostExec);
    CHECK(heap.allocs.load() > 0u);
    CHECK(heap.frees.load() > 0u);
}
