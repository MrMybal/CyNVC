// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/core/parity.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/session.hpp"

#include "test_inline_bda_coopvec_spv.hpp"
#include "test_inline_bda_fp16_spv.hpp"
#include "test_inline_bound_coopvec_spv.hpp"
#include "test_inline_bound_fp16_spv.hpp"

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

std::vector<NvcQuery> makeTestQueries(uint32_t count, uint32_t clusterCount) {
    Pcg32 rng(202604u);
    std::vector<NvcQuery> qs(count);
    for (uint32_t i = 0; i < count; ++i) {
        qs[i].shadingPos[0] = 0.5f + 9.0f * rng.nextFloat();
        qs[i].shadingPos[1] = 0.2f + 5.6f * rng.nextFloat();
        qs[i].shadingPos[2] = 0.5f + 9.0f * rng.nextFloat();
        qs[i].lightPos[0] = 0.5f + 9.0f * rng.nextFloat();
        qs[i].lightPos[1] = 0.2f + 5.6f * rng.nextFloat();
        qs[i].lightPos[2] = 0.5f + 9.0f * rng.nextFloat();
        qs[i].clusterId = i % std::max(clusterCount, 1u);
    }
    return qs;
}

std::vector<NvcTrainSample> makeTestTrainSamples(uint32_t count, uint32_t clusterCount) {
    Pcg32 rng(9001u);
    std::vector<NvcTrainSample> ss(count);
    for (uint32_t i = 0; i < count; ++i) {
        ss[i].shadingPos[0] = 0.5f + 9.0f * rng.nextFloat();
        ss[i].shadingPos[1] = 0.2f + 5.6f * rng.nextFloat();
        ss[i].shadingPos[2] = 0.5f + 9.0f * rng.nextFloat();
        ss[i].lightPos[0] = 0.5f + 9.0f * rng.nextFloat();
        ss[i].lightPos[1] = 0.2f + 5.6f * rng.nextFloat();
        ss[i].lightPos[2] = 0.5f + 9.0f * rng.nextFloat();
        ss[i].clusterId = i % std::max(clusterCount, 1u);
        // Simple spatial rule: visible if in same X-half
        ss[i].visibility = ((ss[i].shadingPos[0] < 5.0f) == (ss[i].lightPos[0] < 5.0f)) ? 1.0f : 0.0f;
    }
    return ss;
}

struct BoundPushConstants {
    uint32_t queryCount;
    uint32_t applyDefensiveFloor;
};

struct BdaPushConstants {
    cynnl::vk::InlineInferAddresses net;
    uint32_t queryCount;
    uint32_t applyDefensiveFloor;
};

void runBackendParityTest(cynnl::vk::HeadlessHost& host,
                          const NvcConfig& cfg,
                          cynnl::ExecutionBackend backend) {
    auto cpuRes = CpuNvcSession::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpuSess = cpuRes.value();

    // Train a few steps on CPU so weights & HashGrid3D entries are non-trivial
    auto trainBatch = makeTestTrainSamples(256u, cfg.clusterCount);
    for (int s = 0; s < 4; ++s) {
        REQUIRE(cpuSess.trainStep(trainBatch).ok());
    }

    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = cfg;
    info.maxQueryBatchSize = 512u;
    info.maxTrainBatchSize = 512u;
    info.inferBackend = backend;
    info.enableFusedInference = true;
    info.enableDeviceAddressBuffers = true;

    auto vkRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
    REQUIRE(vkRes.ok());
    auto& vkSess = vkRes.value();
    REQUIRE(vkSess.uploadFromCpu(host.queue(), host.commandPool(), cpuSess).ok());

    const uint32_t kN = 256u;
    auto queries = makeTestQueries(kN, cfg.clusterCount);
    std::vector<float> cpuVis(kN);
    const auto cpuMode = (vkSess.activeInferBackend() == cynnl::ExecutionBackend::GpuDp4a)
        ? cynnl::CpuPrecisionMode::Int8Dp4aEmulated
        : cynnl::CpuPrecisionMode::Fp16Emulated;
    REQUIRE(cpuSess.queryVisibility(queries, cpuVis, /*applyDefensiveFloor=*/true, /*useEma=*/true, cpuMode).ok());

    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto qBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kN * sizeof(NvcQuery),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    auto outBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kN * sizeof(float),
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    REQUIRE(qBuf.ok());
    REQUIRE(outBuf.ok());
    REQUIRE(qBuf.value().uploadHost(queries.data(), kN * sizeof(NvcQuery)).ok());

    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(vkSess.recordQuery(cmd, qBuf.value().slice(), outBuf.value().slice(), kN, true, true).ok());
        host.ctx().barrierToHost(cmd);
    }).ok());

    std::vector<float> gpuVis(kN);
    REQUIRE(outBuf.value().downloadHost(gpuVis.data(), kN * sizeof(float)).ok());

    const float tol = cynnl::parityTolerance(vkSess.activeInferBackend());
    float maxErr = 0.0f;
    for (uint32_t i = 0; i < kN; ++i) {
        CHECK(std::isfinite(gpuVis[i]));
        CHECK(gpuVis[i] >= cfg.minVisibility - 1e-5f);
        CHECK(gpuVis[i] <= 1.0001f);
        maxErr = std::max(maxErr, cynnl::parityError(cpuVis[i], gpuVis[i]));
    }
    INFO("Backend=" << cynnl::executionBackendName(vkSess.activeInferBackend())
         << " maxErr=" << maxErr << " tol=" << tol);
    CHECK(maxErr <= tol);
}

} // namespace

TEST_CASE("Vulkan CPU vs GPU parity across FP16, DP4a, CoopMat, and CoopVec backends") {
    auto& host = cynvc::test_vk::sharedHost();
    const auto& caps = host.ctx().capabilities();

    auto cfgBalanced = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    auto cfgCluster = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightCluster, 16u);
    auto cfgDual = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    cfgDual.lightPosFeature = LightPosFeature::DualHashGrid;

    SUBCASE("GpuFp16 (LightPos DirDist, LightCluster, DualHashGrid)") {
        runBackendParityTest(host, cfgBalanced, cynnl::ExecutionBackend::GpuFp16);
        runBackendParityTest(host, cfgCluster, cynnl::ExecutionBackend::GpuFp16);
        runBackendParityTest(host, cfgDual, cynnl::ExecutionBackend::GpuFp16);
    }

    if (caps.supportsDp4a) {
        SUBCASE("GpuDp4a (LightPos DirDist)") {
            runBackendParityTest(host, cfgBalanced, cynnl::ExecutionBackend::GpuDp4a);
        }
    }

    if (caps.canUseCoopMat16x16x16) {
        SUBCASE("GpuCoopMat (LightPos DirDist & LightCluster)") {
            runBackendParityTest(host, cfgBalanced, cynnl::ExecutionBackend::GpuCoopMat);
            runBackendParityTest(host, cfgCluster, cynnl::ExecutionBackend::GpuCoopMat);
        }
    }

    if (caps.supportsCoopVec) {
        SUBCASE("GpuCoopVec (LightPos DirDist & LightCluster)") {
            runBackendParityTest(host, cfgBalanced, cynnl::ExecutionBackend::GpuCoopVec);
            runBackendParityTest(host, cfgCluster, cynnl::ExecutionBackend::GpuCoopVec);
        }
    }
}

TEST_CASE("Inline Slang `import cynvc;` parity: Bound buffers & BDA addresses (FP16 & CoopVec)") {
    auto& host = cynvc::test_vk::sharedHost();
    const auto& caps = host.ctx().capabilities();

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    auto cpuRes = CpuNvcSession::create(cfg);
    REQUIRE(cpuRes.ok());
    auto& cpuSess = cpuRes.value();

    auto trainBatch = makeTestTrainSamples(256u, 1u);
    for (int s = 0; s < 5; ++s) {
        REQUIRE(cpuSess.trainStep(trainBatch).ok());
    }

    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = cfg;
    info.maxQueryBatchSize = 512u;
    info.maxTrainBatchSize = 512u;
    info.inferBackend = caps.supportsCoopVec ? cynnl::ExecutionBackend::GpuCoopVec
                                             : cynnl::ExecutionBackend::GpuFp16;
    info.enableDeviceAddressBuffers = true;

    auto vkRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
    REQUIRE(vkRes.ok());
    auto& vkSess = vkRes.value();
    REQUIRE(vkSess.uploadFromCpu(host.queue(), host.commandPool(), cpuSess).ok());

    const uint32_t kN = 256u;
    auto queries = makeTestQueries(kN, 1u);
    std::vector<float> cpuVis(kN);
    REQUIRE(cpuSess.queryVisibility(queries, cpuVis, true, true, cynnl::CpuPrecisionMode::Fp16Emulated).ok());

    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto qBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kN * sizeof(NvcQuery),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    auto outBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kN * sizeof(float),
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    REQUIRE(qBuf.ok());
    REQUIRE(outBuf.ok());
    REQUIRE(qBuf.value().uploadHost(queries.data(), kN * sizeof(NvcQuery)).ok());

    auto arenaRes = cynnl::vk::DescriptorArena::create(host.ctx());
    REQUIRE(arenaRes.ok());
    auto& arena = arenaRes.value();

    auto bindings = vkSess.inlineInferBindings(true);
    const float tol = cynnl::parityTolerance(vkSess.activeInferBackend());

    auto testBound = [&](std::span<const uint32_t> spv, const char* label) {
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = spv;
        kd.entryPoint = "evalInlineBoundMain";
        kd.storageBufferCount = 12u;
        kd.pushConstantBytes = sizeof(BoundPushConstants);
        auto kRes = cynnl::vk::ComputeKernel::create(host.ctx(), kd);
        REQUIRE(kRes.ok());

        const std::array<cynnl::vk::BufferSlice, 12> bufs = {
            vkSess.paramsBuffer(),
            vkSess.inlineEvalDescBuffer(true),
            qBuf.value().slice(),
            outBuf.value().slice(),
            bindings[cynnl::vk::InlineBinding::EncodingSlices],
            bindings[cynnl::vk::InlineBinding::GridLevels],
            bindings[cynnl::vk::InlineBinding::EncodingParamsFp16],
            bindings[cynnl::vk::InlineBinding::MlpLayers],
            bindings[cynnl::vk::InlineBinding::MlpFp16],
            bindings[cynnl::vk::InlineBinding::CoopLayers],
            bindings[cynnl::vk::InlineBinding::CoopWeights],
            bindings[cynnl::vk::InlineBinding::CoopBiases]
        };
        const BoundPushConstants pc{kN, 1u};
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            REQUIRE(kRes.value().bind(cmd, bufs, &pc, sizeof(pc), &arena).ok());
            kRes.value().dispatchLinear(cmd, (kN + 127u) / 128u);
            host.ctx().barrierToHost(cmd);
        }).ok());

        std::vector<float> gpuVis(kN);
        REQUIRE(outBuf.value().downloadHost(gpuVis.data(), kN * sizeof(float)).ok());
        float maxErr = 0.0f;
        for (uint32_t i = 0; i < kN; ++i) {
            maxErr = std::max(maxErr, cynnl::parityError(cpuVis[i], gpuVis[i]));
        }
        INFO(label << " maxErr=" << maxErr << " tol=" << tol);
        CHECK(maxErr <= tol);
    };

    testBound(cynvc::test_shaders::getTestInlineBoundFp16Spv(), "InlineBoundFP16");
    if (caps.supportsCoopVec) {
        testBound(cynvc::test_shaders::getTestInlineBoundCoopvecSpv(), "InlineBoundCoopVec");
    }

    if (vkSess.deviceAddressBuffersEnabled()) {
        auto addrsRes = vkSess.inlineInferAddresses(true);
        REQUIRE(addrsRes.ok());

        auto testBda = [&](std::span<const uint32_t> spv, const char* label) {
            cynnl::vk::ComputeKernelDesc kd{};
            kd.spirv = spv;
            kd.entryPoint = "evalInlineBdaMain";
            kd.storageBufferCount = 4u;
            kd.pushConstantBytes = sizeof(BdaPushConstants);
            auto kRes = cynnl::vk::ComputeKernel::create(host.ctx(), kd);
            REQUIRE(kRes.ok());

            const std::array<cynnl::vk::BufferSlice, 4> bufs = {
                vkSess.paramsBuffer(),
                vkSess.inlineEvalDescBuffer(true),
                qBuf.value().slice(),
                outBuf.value().slice()
            };
            const BdaPushConstants pc{addrsRes.value(), kN, 1u};
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                REQUIRE(kRes.value().bind(cmd, bufs, &pc, sizeof(pc), &arena).ok());
                kRes.value().dispatchLinear(cmd, (kN + 127u) / 128u);
                host.ctx().barrierToHost(cmd);
            }).ok());

            std::vector<float> gpuVis(kN);
            REQUIRE(outBuf.value().downloadHost(gpuVis.data(), kN * sizeof(float)).ok());
            float maxErr = 0.0f;
            for (uint32_t i = 0; i < kN; ++i) {
                maxErr = std::max(maxErr, cynnl::parityError(cpuVis[i], gpuVis[i]));
            }
            INFO(label << " maxErr=" << maxErr << " tol=" << tol);
            CHECK(maxErr <= tol);
        };

        testBda(cynvc::test_shaders::getTestInlineBdaFp16Spv(), "InlineBdaFP16");
        if (caps.supportsCoopVec) {
            testBda(cynvc::test_shaders::getTestInlineBdaCoopvecSpv(), "InlineBdaCoopVec");
        }
    }
}
