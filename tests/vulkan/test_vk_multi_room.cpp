// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynnl/vk/headless_host.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/vk/multi_room_renderer.hpp"
#include "cynvc/vk/session.hpp"

#include <doctest/doctest.h>

#include <iostream>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;

TEST_CASE("1,024-Light Multi-Room Building + Dynamic Door: Uniform vs Power-Only RIS vs CyNVC-Guided WRS") {
    auto& host = cynvc::test_vk::sharedHost();

    // Use compact resolution so both discrete GPUs (RTX 3090) and low-CU iGPUs (AMD Radeon)
    // complete the full 45-frame online 1,024-light test rapidly.
    const bool isFastCoopVec = host.ctx().capabilities().supportsCoopVec;
    const uint32_t kW = isFastCoopVec ? 256u : 128u;
    const uint32_t kH = isFastCoopVec ? 144u : 72u;
    const uint32_t kPixels = kW * kH;
    constexpr uint32_t kCandidates = 32;
    const uint32_t kTrainBatch = isFastCoopVec ? 16384u : 4096u;

    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 1024;
    scfg.doorOpenness = 0.0f;
    scfg.clusterCount = 16;
    scfg.seed = 2026;
    MultiRoomScene scene(scfg);

    auto rendRes = cynvc::vk::MultiRoomVkRenderer::create(host.ctx(), kW, kH, scene, kTrainBatch);
    REQUIRE(rendRes.ok());
    auto& renderer = rendRes.value();

    // Exact Ground Truth with door closed
    std::vector<float> gtClosed;
    REQUIRE(renderer.renderGroundTruth(host.queue(), host.commandPool(), gtClosed).ok());

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    cfg.worldMin = scene.worldMin();
    cfg.worldMax = scene.worldMax();
    cfg.minVisibility = 0.025f;
    cfg.emaDecay = 0.90f;

    cynvc::vk::VkNvcSessionCreateInfo sinfo{};
    sinfo.config = cfg;
    sinfo.maxQueryBatchSize = 65536;
    sinfo.maxTrainBatchSize = kTrainBatch;
    sinfo.enableFusedInference = true;
    auto sessRes = cynvc::vk::VkNvcSession::create(host.ctx(), sinfo);
    REQUIRE(sessRes.ok());
    auto& session = sessRes.value();
    REQUIRE(session.reinitialize(host.queue(), host.commandPool(), cfg.seed).ok());

    // 1. Baseline: Uniform Light Sampling (1 shadow ray / pixel)
    std::vector<float> imgUniform;
    auto statUniform = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                            cynvc::vk::MultiRoomRenderMode::Uniform,
                                            1u, 100u, 0u, true, &imgUniform);
    REQUIRE(statUniform.ok());
    const auto errUniform = computeImageError(imgUniform, gtClosed, kPixels);

    // 2. Baseline: Power-Only WRS / RIS (1 shadow ray / pixel, K=32 candidates, averaged over 4 1-spp frames)
    constexpr uint32_t kEvalFrames = 4u;
    ImageErrorMetrics errPower{};
    double hitRatePowerSum = 0.0;
    for (uint32_t e = 0; e < kEvalFrames; ++e) {
        std::vector<float> imgPowerRis;
        auto statPower = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                              cynvc::vk::MultiRoomRenderMode::PowerOnlyWrs,
                                              kCandidates, 200u + e, 0u, true, &imgPowerRis);
        REQUIRE(statPower.ok());
        const auto m = computeImageError(imgPowerRis, gtClosed, kPixels);
        errPower.mse += m.mse / kEvalFrames;
        errPower.relMse += m.relMse / kEvalFrames;
        hitRatePowerSum += statPower.value().hitRate() / kEvalFrames;
    }

    // 3. Online CyNVC-Guided WRS: train online for 30 frames (2 steps/frame from real shadow rays!),
    //    then evaluate mean 1-spp error over 4 frames for repeatable variance measurement.
    for (uint32_t f = 0; f < 30u; ++f) {
        auto r = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                      cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                      kCandidates, f, /*trainSteps=*/2u, true, nullptr);
        REQUIRE(r.ok());
    }
    ImageErrorMetrics errGuidedF30{};
    double hitRateGuidedSum = 0.0;
    for (uint32_t e = 0; e < kEvalFrames; ++e) {
        std::vector<float> imgGuided;
        auto r = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                      cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                      kCandidates, 300u + e, /*trainSteps=*/0u, true, &imgGuided);
        REQUIRE(r.ok());
        const auto m = computeImageError(imgGuided, gtClosed, kPixels);
        errGuidedF30.mse += m.mse / kEvalFrames;
        errGuidedF30.relMse += m.relMse / kEvalFrames;
        hitRateGuidedSum += r.value().hitRate() / kEvalFrames;
    }

    const double mseReductionVsPower = errPower.mse / std::max(errGuidedF30.mse, 1e-12);
    const double relMseReductionVsPower = errPower.relMse / std::max(errGuidedF30.relMse, 1e-12);

    std::cout << "[CyNVC MultiRoom 1024L Closed f30] "
              << "Uniform: MSE=" << errUniform.mse << " hitRate=" << (statUniform.value().hitRate() * 100.0) << "% | "
              << "PowerRIS: MSE=" << errPower.mse << " RelMSE=" << errPower.relMse
              << " hitRate=" << (hitRatePowerSum * 100.0) << "% | "
              << "CyNVC: MSE=" << errGuidedF30.mse << " RelMSE=" << errGuidedF30.relMse
              << " hitRate=" << (hitRateGuidedSum * 100.0) << "% | "
              << "Gain: MSE " << mseReductionVsPower << "x, RelMSE " << relMseReductionVsPower << "x\n";

    CHECK(hitRateGuidedSum > 0.65);
    CHECK(hitRateGuidedSum > hitRatePowerSum * 2.0);
    CHECK(mseReductionVsPower > 1.8);
    CHECK(relMseReductionVsPower > 1.6);
    CHECK(errUniform.mse / std::max(errGuidedF30.mse, 1e-12) > 8.0);

    // 4. Dynamic Door Opening at Frame 30! Measure immediate shock at frame 30 vs reconvergence at frame 45
    scene.setDoorOpenness(1.0f);
    REQUIRE(renderer.updateSceneGeometry(scene).ok());

    std::vector<float> gtOpen;
    REQUIRE(renderer.renderGroundTruth(host.queue(), host.commandPool(), gtOpen).ok());

    std::vector<float> imgPowerOpen;
    auto statPowerOpen = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                              cynvc::vk::MultiRoomRenderMode::PowerOnlyWrs,
                                              kCandidates, 300u, 0u, true, &imgPowerOpen);
    REQUIRE(statPowerOpen.ok());
    const auto errPowerOpen = computeImageError(imgPowerOpen, gtOpen, kPixels);

    std::vector<float> imgDoorOpenF30;
    auto statShockF30 = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                             cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                             kCandidates, 30u, /*trainSteps=*/2u, true, &imgDoorOpenF30);
    REQUIRE(statShockF30.ok());
    const auto errShockF30 = computeImageError(imgDoorOpenF30, gtOpen, kPixels);

    std::vector<float> imgDoorOpenF45;
    cynvc::vk::FrameRenderStats statOpenF45{};
    for (uint32_t f = 31u; f <= 45u; ++f) {
        std::vector<float>* capture = (f == 45u) ? &imgDoorOpenF45 : nullptr;
        auto r = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                      cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                      kCandidates, f, /*trainSteps=*/2u, true, capture);
        REQUIRE(r.ok());
        statOpenF45 = r.value();
    }
    const auto errOpenF45 = computeImageError(imgDoorOpenF45, gtOpen, kPixels);

    std::cout << "[CyNVC MultiRoom 1024L DoorOpen] "
              << "PowerRIS: MSE=" << errPowerOpen.mse << " hitRate=" << (statPowerOpen.value().hitRate() * 100.0) << "% | "
              << "CyNVC f30 (shock): MSE=" << errShockF30.mse << " hitRate=" << (statShockF30.value().hitRate() * 100.0) << "% | "
              << "CyNVC f45 (reconverged): MSE=" << errOpenF45.mse << " hitRate=" << (statOpenF45.hitRate() * 100.0) << "%\n";

    // Must recover rapidly after the door opens and beat Power-Only RIS by frame 45!
    CHECK(errOpenF45.mse < errShockF30.mse * 0.60);
    CHECK(errOpenF45.mse < errPowerOpen.mse * 0.88);
    CHECK(statOpenF45.hitRate() > 0.65);
}
