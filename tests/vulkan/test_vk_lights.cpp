// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Lights that move, appear or disappear: the GPU applies the floors of LightChangeTracker.

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/light_tracker.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/session.hpp"

#include "test_light_state_spv.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;

namespace {

constexpr VkMemoryPropertyFlags kHostMem =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

struct LightStatePushConstants {
    uint32_t idCount;
    float minVisibility;
    float acceptProb;
};

cynnl::vk::GpuBuffer makeBuffer(cynnl::vk::HeadlessHost& host, uint64_t bytes) {
    auto b = cynnl::vk::GpuBuffer::create(host.ctx(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostMem);
    REQUIRE(b.ok());
    return std::move(b.value());
}

std::vector<NvcTrainSample> makeSamples(uint32_t count, uint32_t clusterCount) {
    Pcg32 rng(11u);
    std::vector<NvcTrainSample> ss(count);
    for (uint32_t i = 0; i < count; ++i) {
        for (int a = 0; a < 3; ++a) {
            const float extent = (a == 1) ? 6.0f : 10.0f;
            ss[i].shadingPos[a] = extent * rng.nextFloat();
            ss[i].lightPos[a] = extent * rng.nextFloat();
        }
        ss[i].clusterId = i % clusterCount;
        ss[i].visibility = 0.0f; // everything hidden: predictions fall below every floor
    }
    return ss;
}

} // namespace

TEST_CASE("A1: queries and host shaders see the floor of a changed light, on the GPU as on the CPU") {
    auto& host = cynvc::test_vk::sharedHost();

    for (const EncodingMode mode : {EncodingMode::LightPos, EncodingMode::LightCluster}) {
        CAPTURE(static_cast<uint32_t>(mode));
        constexpr uint32_t kIds = 40u;
        auto cfg = NvcConfig::fromPreset(NvcPreset::Lite, mode, kIds);
        cfg.maxTrackedLights = kIds;
        cfg.changedLightVisibility = 0.6f;
        cfg.changedLightSteps = 8u;

        constexpr uint32_t kBatch = 1024u;
        auto cpuRes = CpuNvcSession::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpu = cpuRes.value();
        const auto samples = makeSamples(kBatch, kIds);
        for (int s = 0; s < 60; ++s) {
            REQUIRE(cpu.trainStep(samples).ok());
        }

        cynvc::vk::VkNvcSessionCreateInfo info{};
        info.config = cfg;
        info.maxQueryBatchSize = kBatch;
        info.maxTrainBatchSize = kBatch;
        info.maxFramesInFlight = 1u;
        auto vkRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
        REQUIRE(vkRes.ok());
        auto& gpu = vkRes.value();
        REQUIRE(gpu.uploadFromCpu(host.queue(), host.commandPool(), cpu).ok());

        std::vector<NvcQuery> queries(kBatch);
        for (uint32_t i = 0; i < kBatch; ++i) {
            std::copy_n(samples[i].shadingPos, 3, queries[i].shadingPos);
            std::copy_n(samples[i].lightPos, 3, queries[i].lightPos);
            queries[i].clusterId = i % kIds;
            queries[i].flags = (i % 5u == 0u) ? 0u : NvcQuery::trackedLight(i % kIds); // some without a light
        }
        auto queryBuf = makeBuffer(host, kBatch * sizeof(NvcQuery));
        auto visBuf = makeBuffer(host, static_cast<uint64_t>(kBatch) * kIds * sizeof(float));
        auto sampleBuf = makeBuffer(host, kBatch * sizeof(NvcTrainSample));
        auto stateOut = makeBuffer(host, 3u * (kIds + 5u) * sizeof(float));
        REQUIRE(queryBuf.uploadHost(queries.data(), kBatch * sizeof(NvcQuery)).ok());
        REQUIRE(sampleBuf.uploadHost(samples.data(), kBatch * sizeof(NvcTrainSample)).ok());

        auto submit = [&](const std::function<Status(VkCommandBuffer)>& record) {
            gpu.beginFrame(0u);
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                REQUIRE(record(cmd).ok());
                host.ctx().barrierToHost(cmd);
            }).ok());
        };

        // The floor a query must get, whatever the network says (its predictions are far below).
        auto expected = [&](const NvcQuery& q) {
            const LightChangeTracker& t = gpu.lightTracker();
            return t.floor(trackedLightId(gpu.gpuParams(), q), cfg.minVisibility);
        };
        auto checkQueries = [&](bool indirect) {
            auto countBuf = makeBuffer(host, sizeof(uint32_t));
            REQUIRE(countBuf.uploadHost(&kBatch, sizeof(uint32_t)).ok());
            submit([&](VkCommandBuffer cmd) {
                return indirect
                    ? gpu.recordQueryIndirect(cmd, queryBuf.slice(), visBuf.slice(), countBuf.slice(), kBatch)
                    : gpu.recordQuery(cmd, queryBuf.slice(), visBuf.slice(), kBatch);
            });
            std::vector<float> vis(kBatch), raw(kBatch);
            REQUIRE(visBuf.downloadHost(vis.data(), kBatch * sizeof(float)).ok());
            submit([&](VkCommandBuffer cmd) {
                return gpu.recordQuery(cmd, queryBuf.slice(), visBuf.slice(), kBatch, /*applyDefensiveFloor=*/false);
            });
            REQUIRE(visBuf.downloadHost(raw.data(), kBatch * sizeof(float)).ok());
            uint32_t raised = 0u;
            for (uint32_t i = 0; i < kBatch; ++i) {
                const float f = expected(queries[i]);
                CHECK(vis[i] == doctest::Approx(std::max(raw[i], f)).epsilon(1e-5));
                raised += (vis[i] > raw[i] && f > cfg.minVisibility) ? 1u : 0u;
            }
            return raised;
        };

        // Nothing marked: same floor everywhere.
        CHECK(checkQueries(false) == 0u);

        // Marks before the first use, on both sessions, then on a session already in use.
        REQUIRE(gpu.notifyLightChanged(7u).ok());
        REQUIRE(gpu.notifyLightChanged(8u).ok());
        REQUIRE(gpu.notifyLightChanged(33u).ok());
        CHECK(checkQueries(false) > 30u);
        CHECK(checkQueries(true) > 30u);
        CHECK(!gpu.notifyLightChanged(kIds).ok());

        // Fades with GPU training, and the lights keep their own clocks.
        for (int s = 0; s < 3; ++s) {
            submit([&](VkCommandBuffer cmd) { return gpu.recordTrain(cmd, sampleBuf.slice(), kBatch); });
        }
        REQUIRE(gpu.notifyLightChanged(12u).ok());
        REQUIRE(gpu.notifyLightRemoved(8u).ok());
        CHECK(gpu.lightTracker().boost(7u) == doctest::Approx(5.0f / 8.0f));
        CHECK(gpu.lightTracker().boost(12u) == 1.0f);
        CHECK(gpu.lightTracker().boost(8u) == 0.0f);
        CHECK(checkQueries(false) > 20u);

        // What a host shader reads: recorded in the same command buffer, before its own pass.
        for (int s = 0; s < 2; ++s) {
            submit([&](VkCommandBuffer cmd) { return gpu.recordTrain(cmd, sampleBuf.slice(), kBatch); });
        }
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = cynvc::test_shaders::getTestLightStateSpv();
        kd.entryPoint = "readLightStateMain";
        kd.storageBufferCount = 2u;
        kd.pushConstantBytes = sizeof(LightStatePushConstants);
        auto kernel = cynnl::vk::ComputeKernel::create(host.ctx(), kd);
        REQUIRE(kernel.ok());
        auto arena = cynnl::vk::DescriptorArena::create(host.ctx());
        REQUIRE(arena.ok());
        const uint32_t idCount = kIds + 5u; // ids past the last one answer "no boost"
        const LightStatePushConstants pc{idCount, cfg.minVisibility, 0.25f};
        const std::array<cynnl::vk::BufferSlice, 2> bufs = {gpu.lightStateBuffer(), stateOut.slice()};
        submit([&](VkCommandBuffer cmd) -> Status {
            if (auto st = gpu.recordLightUpdates(cmd); !st.ok()) return st;
            if (auto st = kernel.value().bind(cmd, bufs, &pc, sizeof(pc), &arena.value()); !st.ok()) return st;
            kernel.value().dispatchLinear(cmd, (idCount + 63u) / 64u);
            return Status::success();
        });
        std::vector<float> state(3u * idCount);
        REQUIRE(stateOut.downloadHost(state.data(), state.size() * sizeof(float)).ok());
        for (uint32_t id = 0; id < idCount; ++id) {
            CAPTURE(id);
            const float boost = gpu.lightTracker().boost(id);
            CHECK(state[3u * id + 0u] == doctest::Approx(boost));
            CHECK(state[3u * id + 1u] == doctest::Approx(gpu.lightTracker().floor(id, cfg.minVisibility)));
            CHECK(state[3u * id + 2u] == doctest::Approx(boostedAcceptProb(0.25f, boost)));
        }
        CHECK(state[3u * 7u] > 0.0f);
        CHECK(state[3u * 12u] > state[3u * 7u]);

        // Frozen weights learn nothing: the boost stays.
        gpu.setWeightsFrozen(true);
        const float before = gpu.lightTracker().boost(12u);
        submit([&](VkCommandBuffer cmd) { return gpu.recordTrain(cmd, sampleBuf.slice(), kBatch); });
        CHECK(gpu.lightTracker().boost(12u) == before);
        gpu.setWeightsFrozen(false);

        // Every cluster of a position in one evaluation: each channel has its own floor.
        if (mode == EncodingMode::LightCluster) {
            submit([&](VkCommandBuffer cmd) {
                return gpu.recordQuery(cmd, queryBuf.slice(), visBuf.slice(), 64u, true, true, /*allClusters=*/true);
            });
            std::vector<float> all(64u * kIds);
            REQUIRE(visBuf.downloadHost(all.data(), all.size() * sizeof(float)).ok());
            uint32_t atFloor = 0u;
            for (uint32_t i = 0; i < all.size(); ++i) {
                const float f = gpu.lightTracker().floor(i % kIds, cfg.minVisibility);
                CHECK(all[i] >= f - 1e-5f);
                atFloor += (std::abs(all[i] - f) < 1e-5f) ? 1u : 0u;
            }
            CHECK(atFloor > all.size() / 2u);
        }

        // Fully faded: back to the plain floor.
        for (uint32_t s = 0; s < cfg.changedLightSteps; ++s) {
            submit([&](VkCommandBuffer cmd) { return gpu.recordTrain(cmd, sampleBuf.slice(), kBatch); });
        }
        CHECK(!gpu.lightTracker().anyBoost());
        CHECK(checkQueries(false) == 0u);
    }
}

TEST_CASE("A1: without light tracking, a session refuses the marks and answers as before") {
    auto& host = cynvc::test_vk::sharedHost();
    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    info.maxQueryBatchSize = 64u;
    info.maxTrainBatchSize = 64u;
    auto res = cynvc::vk::VkNvcSession::create(host.ctx(), info);
    REQUIRE(res.ok());
    auto& sess = res.value();
    CHECK(sess.notifyLightChanged(0u).code == StatusCode::Unsupported);
    CHECK(!sess.lightStateBuffer().valid());
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) { CHECK(sess.recordLightUpdates(cmd).ok()); }).ok());
}
