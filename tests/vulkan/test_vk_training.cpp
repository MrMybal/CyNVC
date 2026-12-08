// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/headless_host.hpp"
#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/session.hpp"
#include "cynvc/vk/shader_source.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;

TEST_CASE("Vulkan online BCE training (direct + indirect), StagingRange transfers, setWeightsFrozen, and SpirvLibrary") {
    auto& host = cynvc::test_vk::sharedHost();
    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // 1. Load CyNVC SPIR-V explicitly from disk via SpirvLibrary (verifies CYNVC_EMBED_SPIRV=OFF path!)
    cynvc::vk::SpirvLibrary spirvLib;
    auto loadedRes = spirvLib.loadDirectory(CYNVC_SPIRV_DIR, /*requireAll=*/true);
    REQUIRE(loadedRes.ok());
    CHECK(loadedRes.value() == cynvc::vk::spirvPrograms().size());

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = cfg;
    info.maxQueryBatchSize = 4096u;
    info.maxTrainBatchSize = 4096u;
    info.maxFramesInFlight = 2u;
    info.shaderSource = &spirvLib;

    auto vkRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
    REQUIRE(vkRes.ok());
    auto& sess = vkRes.value();
    REQUIRE(sess.reinitialize(host.queue(), host.commandPool(), cfg.seed).ok());

    // Generate synthetic shadow-ray dataset on the 2-story multi-room scene
    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 256u;
    scfg.doorOpenness = 0.0f;
    MultiRoomScene scene(scfg);

    constexpr uint32_t kBatch = 2048u;
    std::vector<NvcTrainSample> samples(kBatch);
    std::vector<NvcQuery> queries(kBatch);
    std::vector<float> gtVis(kBatch);
    Pcg32 rng(424242u);

    for (uint32_t i = 0; i < kBatch; ++i) {
        Vec3 ro, rd;
        scene.generateCameraRay(i % 64u, (i / 64u) % 32u, 64u, 32u, ro, rd);
        const SurfaceHit hit = scene.tracePrimary(ro, rd);
        const auto& l = scene.lights()[rng.nextUint() % scene.lightCount()];
        const bool vis = hit.hit && scene.isVisible(hit.position, hit.normal, {l.pos[0], l.pos[1], l.pos[2]});

        samples[i].shadingPos[0] = hit.position.x;
        samples[i].shadingPos[1] = hit.position.y;
        samples[i].shadingPos[2] = hit.position.z;
        samples[i].lightPos[0] = l.pos[0];
        samples[i].lightPos[1] = l.pos[1];
        samples[i].lightPos[2] = l.pos[2];
        samples[i].clusterId = l.clusterId;
        samples[i].visibility = vis ? 1.0f : 0.0f;

        queries[i].shadingPos[0] = hit.position.x;
        queries[i].shadingPos[1] = hit.position.y;
        queries[i].shadingPos[2] = hit.position.z;
        queries[i].lightPos[0] = l.pos[0];
        queries[i].lightPos[1] = l.pos[1];
        queries[i].lightPos[2] = l.pos[2];
        queries[i].clusterId = l.clusterId;
        gtVis[i] = samples[i].visibility;
    }

    auto sampleBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kBatch * sizeof(NvcTrainSample),
                                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    auto countBuf = cynnl::vk::GpuBuffer::create(host.ctx(), sizeof(uint32_t),
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    auto queryBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kBatch * sizeof(NvcQuery),
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    auto visOutBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kBatch * sizeof(float),
                                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
    REQUIRE(sampleBuf.ok());
    REQUIRE(countBuf.ok());
    REQUIRE(queryBuf.ok());
    REQUIRE(visOutBuf.ok());

    REQUIRE(sampleBuf.value().uploadHost(samples.data(), kBatch * sizeof(NvcTrainSample)).ok());
    REQUIRE(countBuf.value().uploadHost(&kBatch, sizeof(uint32_t)).ok());
    REQUIRE(queryBuf.value().uploadHost(queries.data(), kBatch * sizeof(NvcQuery)).ok());

    // 2. Train 20 steps: alternating direct recordTrain and indirect recordTrainIndirect
    float firstLoss = 0.0f;
    float lastLoss = 0.0f;
    for (uint32_t step = 0; step < 20u; ++step) {
        sess.beginFrame(step % 2u);
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            if ((step & 1u) == 0u) {
                REQUIRE(sess.recordTrain(cmd, sampleBuf.value().slice(), kBatch).ok());
            } else {
                REQUIRE(sess.recordTrainIndirect(cmd, sampleBuf.value().slice(), countBuf.value().slice(), kBatch).ok());
            }
        }).ok());

        auto lossRes = sess.readLastBceLoss(host.queue(), host.commandPool());
        REQUIRE(lossRes.ok());
        CHECK(std::isfinite(lossRes.value()));
        if (step == 0u) firstLoss = lossRes.value();
        lastLoss = lossRes.value();
    }
    INFO("GPU BCE firstLoss=" << firstLoss << " lastLoss=" << lastLoss);
    CHECK(lastLoss < firstLoss * 0.45f);

    // 3. Query indirect and check ROC-AUC & Brier score
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordQueryIndirect(cmd, queryBuf.value().slice(), visOutBuf.value().slice(),
                                         countBuf.value().slice(), kBatch, false, true).ok());
        host.ctx().barrierToHost(cmd);
    }).ok());

    std::vector<float> predVis(kBatch);
    REQUIRE(visOutBuf.value().downloadHost(predVis.data(), kBatch * sizeof(float)).ok());
    const VisibilityMetrics m = computeVisibilityMetrics(predVis, gtVis);
    INFO("GPU Brier=" << m.brierScore << " ROC-AUC=" << m.rocAuc << " Acc=" << m.accuracy);
    CHECK(m.rocAuc > 0.90);
    CHECK(m.brierScore < 0.14);

    // 4. Test setWeightsFrozen(true): training step must leave outputs bit-identical!
    sess.setWeightsFrozen(true);
    CHECK(sess.weightsFrozen());
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordTrain(cmd, sampleBuf.value().slice(), kBatch).ok());
        REQUIRE(sess.recordQuery(cmd, queryBuf.value().slice(), visOutBuf.value().slice(), kBatch, false, true).ok());
        host.ctx().barrierToHost(cmd);
    }).ok());
    std::vector<float> predFrozen(kBatch);
    REQUIRE(visOutBuf.value().downloadHost(predFrozen.data(), kBatch * sizeof(float)).ok());
    CHECK(predFrozen == predVis);
    sess.setWeightsFrozen(false);

    // 5. Test non-blocking StagingRange download -> CPU -> StagingRange reinitialize -> upload round-trip!
    const uint64_t dlBytes = sess.downloadStagingBytes();
    const uint64_t ulBytes = sess.uploadStagingBytes();
    auto dlStage = cynnl::vk::GpuBuffer::create(host.ctx(), dlBytes,
                                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostMem);
    auto ulStage = cynnl::vk::GpuBuffer::create(host.ctx(), ulBytes,
                                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostMem);
    REQUIRE(dlStage.ok());
    REQUIRE(ulStage.ok());

    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordDownloadToCpu(cmd, dlStage.value().slice()).ok());
    }).ok());

    std::vector<uint8_t> dlHost(dlBytes);
    REQUIRE(dlStage.value().downloadHost(dlHost.data(), dlBytes).ok());

    auto cpuCopyRes = CpuNvcSession::create(cfg);
    REQUIRE(cpuCopyRes.ok());
    REQUIRE(sess.applyDownloadToCpu(dlHost.data(), dlBytes, cpuCopyRes.value()).ok());

    // Reinitialize GPU weights via StagingRange, then re-upload saved weights via StagingRange
    void* mappedUl = nullptr;
    REQUIRE(host.ctx().table().vkMapMemory(host.device(), ulStage.value().memory(), 0, ulBytes, 0, &mappedUl) == VK_SUCCESS);
    const cynnl::vk::StagingRange ulRange{ulStage.value().slice(), mappedUl};

    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordReinitialize(cmd, ulRange, 9999ull).ok());
    }).ok());
    REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
        REQUIRE(sess.recordUploadFromCpu(cmd, cpuCopyRes.value(), ulRange).ok());
        REQUIRE(sess.recordQuery(cmd, queryBuf.value().slice(), visOutBuf.value().slice(), kBatch, false, true).ok());
        host.ctx().barrierToHost(cmd);
    }).ok());
    host.ctx().table().vkUnmapMemory(host.device(), ulStage.value().memory());

    std::vector<float> predAfterRoundTrip(kBatch);
    REQUIRE(visOutBuf.value().downloadHost(predAfterRoundTrip.data(), kBatch * sizeof(float)).ok());
    float maxDiff = 0.0f;
    for (uint32_t i = 0; i < kBatch; ++i) {
        maxDiff = std::max(maxDiff, std::abs(predAfterRoundTrip[i] - predVis[i]));
    }
    CHECK(maxDiff < 1e-3f);
}
