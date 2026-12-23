// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// A CPU query does not touch the heap once a query of the same size went through, whatever the thread
// it comes from, and answers what the network answers.

#include "cynvc/core/cpu_session.hpp"

#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/encoding.hpp"
#include "cynvc/core/wrs.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>

namespace {
std::atomic<uint64_t> gAllocations{0};

void* countedAlloc(size_t bytes) {
    gAllocations.fetch_add(1u, std::memory_order_relaxed);
    if (void* p = std::malloc(bytes != 0u ? bytes : 1u)) {
        return p;
    }
    throw std::bad_alloc();
}
void* countedAlignedAlloc(size_t bytes, std::align_val_t al) {
    gAllocations.fetch_add(1u, std::memory_order_relaxed);
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes != 0u ? bytes : 1u, static_cast<size_t>(al));
#else
    const size_t a = std::max(static_cast<size_t>(al), sizeof(void*));
    void* p = std::aligned_alloc(a, (std::max<size_t>(bytes, 1u) + a - 1u) / a * a);
#endif
    if (p != nullptr) {
        return p;
    }
    throw std::bad_alloc();
}
void alignedFree(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

// Every heap allocation of the test program goes through these.
void* operator new(size_t bytes) { return countedAlloc(bytes); }
void* operator new[](size_t bytes) { return countedAlloc(bytes); }
void* operator new(size_t bytes, std::align_val_t al) { return countedAlignedAlloc(bytes, al); }
void* operator new[](size_t bytes, std::align_val_t al) { return countedAlignedAlloc(bytes, al); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { alignedFree(p); }
void operator delete[](void* p, std::align_val_t) noexcept { alignedFree(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { alignedFree(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { alignedFree(p); }

using namespace cynvc;

namespace {

template <typename Fn>
uint64_t allocationsOf(Fn&& fn) {
    const uint64_t before = gAllocations.load();
    fn();
    return gAllocations.load() - before;
}

struct Batch {
    std::vector<NvcQuery> queries;
    std::vector<Vec3> positions;
    std::vector<NvcTrainSample> samples;
};

Batch makeBatch(uint32_t n, uint32_t seed) {
    Batch b;
    b.queries.resize(n);
    b.positions.resize(n);
    b.samples.resize(n);
    Pcg32 rng(seed);
    for (uint32_t i = 0; i < n; ++i) {
        for (int a = 0; a < 3; ++a) {
            b.queries[i].shadingPos[a] = b.samples[i].shadingPos[a] = 10.0f * rng.nextFloat();
            b.queries[i].lightPos[a] = b.samples[i].lightPos[a] = 10.0f * rng.nextFloat();
        }
        b.queries[i].clusterId = b.samples[i].clusterId = i % 5u;
        b.samples[i].visibility = (b.samples[i].shadingPos[0] < 5.0f) ? 1.0f : 0.0f;
        b.positions[i] = Vec3{b.queries[i].shadingPos[0], b.queries[i].shadingPos[1], b.queries[i].shadingPos[2]};
    }
    return b;
}

CpuNvcSession trainedSession(EncodingMode mode) {
    auto cfg = NvcConfig::fromPreset(NvcPreset::Lite, mode);
    cfg.worldMin = {0.0f, 0.0f, 0.0f};
    cfg.worldMax = {10.0f, 10.0f, 10.0f};
    if (mode == EncodingMode::LightCluster) {
        cfg.clusterCount = 5u;
    }
    auto res = CpuNvcSession::create(cfg);
    REQUIRE(res.ok());
    auto sess = std::move(res.value());
    const Batch b = makeBatch(512u, 11u);
    for (int s = 0; s < 8; ++s) {
        REQUIRE(sess.trainStep(b.samples).ok());
    }
    return sess;
}

// The logits as CyNNL gives them, without the session's own path.
std::vector<float> referenceLogits(const CpuNvcSession& sess, std::span<const NvcQuery> queries) {
    std::vector<float> packed(queries.size() * sess.gpuParams().inputDim);
    packQueries(sess.gpuParams(), queries, packed);
    std::vector<float> logits(queries.size() * sess.gpuParams().outputDim);
    REQUIRE(sess.network().tryInfer(packed, logits, static_cast<uint32_t>(queries.size()), true,
                                    cynnl::CpuPrecisionMode::Fp32, 0u).ok());
    return logits;
}

} // namespace

TEST_CASE("O3: CPU queries and training steps reuse their memory") {
    for (const auto mode : {EncodingMode::LightPos, EncodingMode::LightCluster}) {
        CAPTURE(static_cast<int>(mode));
        auto sess = trainedSession(mode);
        const uint32_t outDim = sess.gpuParams().outputDim;

        // Below and above the size of the chunks a large call is processed in.
        for (const uint32_t n : {1u, 100u, 5000u, 40000u}) {
            CAPTURE(n);
            const Batch b = makeBatch(n, 21u + n);
            std::vector<float> logits(size_t(n) * outDim);
            std::vector<float> vis(n);
            std::vector<float> all(size_t(n) * outDim);
            bool ok = true;
            auto callAll = [&](cynnl::CpuPrecisionMode precision) {
                ok = ok && sess.inferLogits(b.queries, logits, true, precision).ok();
                ok = ok && sess.queryVisibility(b.queries, vis, true, true, precision).ok();
                if (mode == EncodingMode::LightCluster) {
                    ok = ok && sess.queryAllClusters(b.positions, all, true, true, precision).ok();
                }
            };
            callAll(cynnl::CpuPrecisionMode::Fp32); // the first call of a size may allocate
            for (const auto precision : {cynnl::CpuPrecisionMode::Fp32, cynnl::CpuPrecisionMode::Fp16Emulated,
                                         cynnl::CpuPrecisionMode::Int8Dp4aEmulated}) {
                CAPTURE(static_cast<int>(precision));
                CHECK(allocationsOf([&] { callAll(precision); }) == 0u);
            }
            CHECK(ok);

            // Same values as the network, bit for bit.
            callAll(cynnl::CpuPrecisionMode::Fp32);
            const auto expected = referenceLogits(sess, b.queries);
            size_t wrong = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t ch = (mode == EncodingMode::LightCluster) ? b.queries[i].clusterId : 0u;
                const float floor = sess.config().minVisibility;
                wrong += (vis[i] != effectiveVisibilityFromLogit(expected[size_t(i) * outDim + ch], floor));
                for (uint32_t c = 0; c < outDim; ++c) {
                    const size_t k = size_t(i) * outDim + c;
                    wrong += (logits[k] != expected[k]);
                    wrong += (mode == EncodingMode::LightCluster && all[k] != effectiveVisibilityFromLogit(expected[k], floor));
                }
            }
            CHECK(wrong == 0u);
        }

        // A training step infers too. What is left is what CyNNL allocates to update the weights.
        const Batch b = makeBatch(2048u, 31u);
        std::vector<float> packed(b.samples.size() * sess.gpuParams().inputDim);
        packTrainSamples(sess.gpuParams(), b.samples, packed);
        const std::vector<float> zeroGrad(b.samples.size() * outDim, 0.0f);
        REQUIRE(sess.trainStep(b.samples).ok()); // the first step of a size may allocate
        const uint64_t update = allocationsOf([&] {
            (void)sess.network().trainStepFromOutputGrad(packed, zeroGrad, 2048u, 0u, 1.0f, 0.0f);
        });
        bool trained = true;
        CHECK(allocationsOf([&] { trained = sess.trainStep(b.samples).ok(); }) <= update);
        CHECK(trained);
    }
}

TEST_CASE("O3: queries from several threads at once stay independent") {
    const auto sess = trainedSession(EncodingMode::LightPos);
    constexpr uint32_t kThreads = 8u;
    std::vector<Batch> batches;
    std::vector<std::vector<float>> expected;
    for (uint32_t t = 0; t < kThreads; ++t) {
        batches.push_back(makeBatch(50u + 137u * t, 100u + t));
        expected.push_back(referenceLogits(sess, batches.back().queries));
    }

    std::atomic<uint64_t> wrong{0};
    std::vector<std::thread> threads;
    for (uint32_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::vector<float> logits(batches[t].queries.size());
            for (int repeat = 0; repeat < 50; ++repeat) {
                if (!sess.inferLogits(batches[t].queries, logits).ok()) {
                    ++wrong;
                }
                for (size_t i = 0; i < logits.size(); ++i) {
                    wrong += (logits[i] != expected[t][i]) ? 1u : 0u;
                }
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    CHECK(wrong.load() == 0u);
}

TEST_CASE("O3: a session that is moved, or whose network is replaced, keeps answering") {
    auto sess = trainedSession(EncodingMode::LightPos);
    const Batch b = makeBatch(300u, 5u);
    const auto expected = referenceLogits(sess, b.queries);
    std::vector<float> logits(b.queries.size());
    REQUIRE(sess.inferLogits(b.queries, logits).ok());

    CpuNvcSession moved = std::move(sess);
    std::fill(logits.begin(), logits.end(), 0.0f);
    REQUIRE(moved.inferLogits(b.queries, logits).ok());
    CHECK(logits == expected);

    // A wider network with the same inputs and outputs, put in through the public accessor.
    auto netCfg = moved.network().config();
    netCfg.mlp.hiddenWidth *= 2u;
    auto wider = cynnl::CpuNetwork::create(netCfg);
    REQUIRE(wider.ok());
    moved.network() = std::move(wider.value());
    REQUIRE(moved.inferLogits(b.queries, logits).ok());
    CHECK(logits == referenceLogits(moved, b.queries));
}
