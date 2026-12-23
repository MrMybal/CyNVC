// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Preset-specialized CoopVec path (cynvcEvaluateVisibilityCoopVecFixed): right for every output
// width and only used for the networks it was compiled for.

#include "cynnl/core/parity.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/multi_room_renderer.hpp"
#include "cynvc/vk/session.hpp"

#include "test_inline_fixed_coopvec_spv.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;

namespace {

constexpr VkMemoryPropertyFlags kHostMem =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

struct FixedPushConstants {
    uint32_t queryCount;
    uint32_t applyDefensiveFloor;
};

struct FixedCase {
    EncodingMode mode;
    uint32_t clusterCount;
};

} // namespace

TEST_CASE("B2: the preset-specialized CoopVec path answers for every light cluster, up to 64") {
    auto& host = cynvc::test_vk::sharedHost();
    if (!host.ctx().capabilities().supportsCoopVec) {
        MESSAGE("No cooperative vectors on this GPU: nothing to check");
        return;
    }

    cynnl::vk::ComputeKernelDesc kd{};
    kd.spirv = cynvc::test_shaders::getTestInlineFixedCoopvecSpv();
    kd.entryPoint = "evalInlineFixedMain";
    kd.storageBufferCount = 12u;
    kd.pushConstantBytes = sizeof(FixedPushConstants);
    auto kernel = cynnl::vk::ComputeKernel::create(host.ctx(), kd);
    REQUIRE(kernel.ok());

    const FixedCase cases[] = {
        {EncodingMode::LightPos, 1u},      {EncodingMode::LightCluster, 5u},  {EncodingMode::LightCluster, 16u},
        {EncodingMode::LightCluster, 17u}, {EncodingMode::LightCluster, 32u}, {EncodingMode::LightCluster, 40u},
        {EncodingMode::LightCluster, 48u}, {EncodingMode::LightCluster, 64u},
    };
    for (const FixedCase& c : cases) {
        CAPTURE(static_cast<uint32_t>(c.mode));
        CAPTURE(c.clusterCount);
        const auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, c.mode, c.clusterCount);
        auto cpuRes = CpuNvcSession::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpu = cpuRes.value();

        // Neighbouring clusters learn opposite answers: reading the wrong channel cannot go unnoticed.
        constexpr uint32_t kN = 1024u;
        Pcg32 rng(5u);
        std::vector<NvcTrainSample> samples(kN);
        std::vector<NvcQuery> queries(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            for (int a = 0; a < 3; ++a) {
                const float extent = (a == 1) ? 6.0f : 10.0f;
                samples[i].shadingPos[a] = queries[i].shadingPos[a] = extent * rng.nextFloat();
                samples[i].lightPos[a] = queries[i].lightPos[a] = extent * rng.nextFloat();
            }
            samples[i].clusterId = queries[i].clusterId = i % c.clusterCount;
            const bool side = samples[i].shadingPos[0] < 5.0f;
            samples[i].visibility = (side == ((i % c.clusterCount) % 2u == 0u)) ? 1.0f : 0.0f;
        }
        for (int s = 0; s < 60; ++s) {
            REQUIRE(cpu.trainStep(samples).ok());
        }
        // Past the last cluster, every path answers for the last one.
        for (uint32_t i = 0; i < 8u; ++i) {
            queries[i].clusterId = c.clusterCount + i * 9u;
        }

        cynvc::vk::VkNvcSessionCreateInfo info{};
        info.config = cfg;
        info.maxQueryBatchSize = kN;
        info.maxTrainBatchSize = kN;
        info.inferBackend = cynnl::ExecutionBackend::GpuCoopVec;
        auto vkRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
        REQUIRE(vkRes.ok());
        auto& gpu = vkRes.value();
        REQUIRE(gpu.uploadFromCpu(host.queue(), host.commandPool(), cpu).ok());

        std::vector<float> cpuVis(kN);
        REQUIRE(cpu.queryVisibility(queries, cpuVis, true, true, cynnl::CpuPrecisionMode::Fp16Emulated).ok());

        auto queryBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kN * sizeof(NvcQuery), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostMem);
        auto visBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kN * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostMem);
        REQUIRE(queryBuf.ok());
        REQUIRE(visBuf.ok());
        REQUIRE(queryBuf.value().uploadHost(queries.data(), kN * sizeof(NvcQuery)).ok());

        const auto b = gpu.inlineInferBindings(true);
        const std::array<cynnl::vk::BufferSlice, 12> bufs = {
            gpu.paramsBuffer(),
            gpu.inlineEvalDescBuffer(true),
            queryBuf.value().slice(),
            visBuf.value().slice(),
            b[cynnl::vk::InlineBinding::EncodingSlices],
            b[cynnl::vk::InlineBinding::GridLevels],
            b[cynnl::vk::InlineBinding::EncodingParamsFp16],
            b[cynnl::vk::InlineBinding::MlpLayers],
            b[cynnl::vk::InlineBinding::MlpFp16],
            b[cynnl::vk::InlineBinding::CoopLayers],
            b[cynnl::vk::InlineBinding::CoopWeights],
            b[cynnl::vk::InlineBinding::CoopBiases],
        };
        auto arena = cynnl::vk::DescriptorArena::create(host.ctx());
        REQUIRE(arena.ok());
        const FixedPushConstants pc{kN, 1u};
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            REQUIRE(kernel.value().bind(cmd, bufs, &pc, sizeof(pc), &arena.value()).ok());
            kernel.value().dispatchLinear(cmd, (kN + 127u) / 128u);
            host.ctx().barrierToHost(cmd);
        }).ok());
        std::vector<float> gpuVis(kN);
        REQUIRE(visBuf.value().downloadHost(gpuVis.data(), kN * sizeof(float)).ok());

        const float tol = cynnl::parityTolerance(cynnl::ExecutionBackend::GpuCoopVec);
        float maxErr = 0.0f;
        uint32_t wrong = 0u;
        for (uint32_t i = 0; i < kN; ++i) {
            const float err = cynnl::parityError(cpuVis[i], gpuVis[i]);
            maxErr = std::max(maxErr, err);
            wrong += (err <= tol) ? 0u : 1u; // counts NaN too
        }
        CAPTURE(maxErr);
        CHECK(wrong == 0u);
    }
}

TEST_CASE("B2: the multi-room renderer uses its CoopVec kernel only for the network it was compiled for") {
    auto& host = cynvc::test_vk::sharedHost();
    if (!host.ctx().capabilities().supportsCoopVec) {
        MESSAGE("No cooperative vectors on this GPU: nothing to check");
        return;
    }
    constexpr uint32_t kW = 128u, kH = 72u, kCandidates = 16u;
    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 256u;
    scfg.clusterCount = 32u;
    MultiRoomScene scene(scfg);
    auto rendRes = cynvc::vk::MultiRoomVkRenderer::create(host.ctx(), kW, kH, scene, 4096u);
    REQUIRE(rendRes.ok());
    auto& renderer = rendRes.value();

    for (const EncodingMode mode : {EncodingMode::LightPos, EncodingMode::LightCluster}) {
        CAPTURE(static_cast<uint32_t>(mode));
        auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, mode, scfg.clusterCount);
        cfg.worldMin = scene.worldMin();
        cfg.worldMax = scene.worldMax();
        cynvc::vk::VkNvcSessionCreateInfo info{};
        info.config = cfg;
        info.maxQueryBatchSize = 4096u;
        info.maxTrainBatchSize = 4096u;
        info.inferBackend = cynnl::ExecutionBackend::GpuCoopVec;
        auto sessRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
        REQUIRE(sessRes.ok());
        auto& sess = sessRes.value();
        REQUIRE(sess.reinitialize(host.queue(), host.commandPool(), 1ull).ok());

        auto render = [&](uint32_t frame, uint32_t trainSteps, bool coopVec, std::vector<float>* image) {
            REQUIRE(renderer.renderFrame(host.queue(), host.commandPool(), sess,
                                         cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                         kCandidates, frame, trainSteps, coopVec, image).ok());
        };
        for (uint32_t f = 0; f < 20u; ++f) {
            render(f, 2u, /*coopVec=*/false, nullptr);
        }
        // Same weights, same random numbers: the two kernels pick the same light almost everywhere.
        std::vector<float> fp16, coopVec;
        render(100u, 0u, false, &fp16);
        render(100u, 0u, true, &coopVec);
        uint32_t different = 0u;
        for (size_t i = 0; i < fp16.size(); i += 3u) {
            const float d = std::abs(fp16[i] - coopVec[i]) + std::abs(fp16[i + 1u] - coopVec[i + 1u]) + std::abs(fp16[i + 2u] - coopVec[i + 2u]);
            const float s = fp16[i] + fp16[i + 1u] + fp16[i + 2u] + 1e-3f;
            different += (d <= 0.05f * s) ? 0u : 1u;
        }
        CHECK(different < kW * kH / 50u);
    }
}
