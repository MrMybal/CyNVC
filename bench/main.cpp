// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// CyNVC Vulkan Benchmark & Visual Validation Tool:
//   - Measures GPU ms/frame for 1080p & 1440p visibility queries (batched CoopMat/CoopVec/FP16 &
//     inline CoopVec/FP16) and online training (1-2 steps x 16,384 shadow rays) across Ultra,
//     Balanced, and Lite presets.
//   - Runs the 1,024-light 8-room + dynamic door benchmark (Uniform vs Power-Only RIS vs
//     CyNVC-Guided WRS vs Ground Truth) and optionally dumps PPM images with `--dump-images <dir>`.

#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/multi_room_renderer.hpp"
#include "cynvc/vk/session.hpp"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace cynvc;

namespace {

const char* presetName(NvcPreset p) noexcept {
    switch (p) {
    case NvcPreset::Ultra:    return "Ultra   ";
    case NvcPreset::Balanced: return "Balanced";
    case NvcPreset::Lite:     return "Lite    ";
    }
    return "Unknown ";
}

struct PresetBenchRow {
    NvcPreset preset;
    std::string inferBackend;
    std::string trainBackend;
    double query1080pMs = 0.0;
    double query1440pMs = 0.0;
    double train1Step16kMs = 0.0;
    double train2Step16kMs = 0.0;
    double vramMb = 0.0;
};

PresetBenchRow benchmarkPreset(cynnl::vk::HeadlessHost& host,
                               VkPipelineCache pipelineCache,
                               NvcPreset preset,
                               EncodingMode mode,
                               cynnl::ExecutionBackend inferBackend,
                               cynnl::ExecutionBackend trainBackend) {
    PresetBenchRow row{};
    row.preset = preset;

    constexpr uint32_t kPixels1080p = 1920u * 1080u; // 2,073,600
    constexpr uint32_t kPixels1440p = 2560u * 1440u; // 3,686,400
    constexpr uint32_t kQueryChunk  = 262144u;       // 256k chunked dispatch (zero VRAM bloat)
    constexpr uint32_t kTrainBatch  = 16384u;

    auto cfg = NvcConfig::fromPreset(preset, mode, 16u);
    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = cfg;
    info.maxQueryBatchSize = kQueryChunk;
    info.maxTrainBatchSize = kTrainBatch;
    info.inferBackend = inferBackend;
    info.trainBackend = trainBackend;
    info.enableFusedInference = true;
    info.pipelineCache = pipelineCache;

    auto sessRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
    if (!sessRes.ok()) {
        std::cerr << "Failed to create session for " << presetName(preset)
                  << ": " << sessRes.status().message << "\n";
        return row;
    }
    auto& sess = sessRes.value();
    (void)sess.reinitialize(host.queue(), host.commandPool(), cfg.seed);

    row.inferBackend = cynnl::executionBackendName(sess.activeInferBackend());
    row.trainBackend = cynnl::executionBackendName(sess.activeTrainBackend());
    row.vramMb = static_cast<double>(sess.allocatedDeviceMemoryBytes()) / (1024.0 * 1024.0);

    const VkMemoryPropertyFlags devMem = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto qBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kQueryChunk * sizeof(NvcQuery),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devMem);
    auto outBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kQueryChunk * sizeof(float),
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devMem);
    auto trainBuf = cynnl::vk::GpuBuffer::create(host.ctx(), kTrainBatch * sizeof(NvcTrainSample),
                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devMem);
    auto stageQ = cynnl::vk::GpuBuffer::create(host.ctx(), kQueryChunk * sizeof(NvcQuery),
                                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostMem);
    auto stageT = cynnl::vk::GpuBuffer::create(host.ctx(), kTrainBatch * sizeof(NvcTrainSample),
                                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostMem);
    auto profRes = cynnl::vk::VkTimestampProfiler::create(host.ctx(), 8u);
    if (!qBuf.ok() || !outBuf.ok() || !trainBuf.ok() || !stageQ.ok() || !stageT.ok() || !profRes.ok()) {
        return row;
    }

    // Populate deterministic test queries & training samples
    {
        Pcg32 rng(1337u);
        std::vector<NvcQuery> qs(kQueryChunk);
        for (auto& q : qs) {
            q.shadingPos[0] = 10.0f * rng.nextFloat();
            q.shadingPos[1] = 6.0f * rng.nextFloat();
            q.shadingPos[2] = 10.0f * rng.nextFloat();
            q.lightPos[0] = 10.0f * rng.nextFloat();
            q.lightPos[1] = 6.0f * rng.nextFloat();
            q.lightPos[2] = 10.0f * rng.nextFloat();
            q.clusterId = rng.nextUint() % 16u;
        }
        (void)stageQ.value().uploadHost(qs.data(), qs.size() * sizeof(NvcQuery));

        std::vector<NvcTrainSample> ts(kTrainBatch);
        for (auto& s : ts) {
            s.shadingPos[0] = 10.0f * rng.nextFloat();
            s.shadingPos[1] = 6.0f * rng.nextFloat();
            s.shadingPos[2] = 10.0f * rng.nextFloat();
            s.lightPos[0] = 10.0f * rng.nextFloat();
            s.lightPos[1] = 6.0f * rng.nextFloat();
            s.lightPos[2] = 10.0f * rng.nextFloat();
            s.clusterId = rng.nextUint() % 16u;
            s.visibility = (rng.nextFloat() > 0.85f) ? 1.0f : 0.0f;
        }
        (void)stageT.value().uploadHost(ts.data(), ts.size() * sizeof(NvcTrainSample));

        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            VkBufferCopy cq{0, 0, kQueryChunk * sizeof(NvcQuery)};
            host.ctx().table().vkCmdCopyBuffer(cmd, stageQ.value().handle(), qBuf.value().handle(), 1u, &cq);
            VkBufferCopy ct{0, 0, kTrainBatch * sizeof(NvcTrainSample)};
            host.ctx().table().vkCmdCopyBuffer(cmd, stageT.value().handle(), trainBuf.value().handle(), 1u, &ct);
        });
    }

    auto measureQueryTotal = [&](uint32_t totalQueries) -> double {
        constexpr int kWarmup = 2;
        constexpr int kIters = 6;
        std::vector<double> times;
        for (int it = 0; it < kWarmup + kIters; ++it) {
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                profRes.value().reset(cmd, 2u);
                profRes.value().writeTimestamp(cmd, 0u);
                uint32_t rem = totalQueries;
                while (rem > 0u) {
                    const uint32_t chunk = std::min(rem, kQueryChunk);
                    (void)sess.recordQuery(cmd, qBuf.value().slice(), outBuf.value().slice(), chunk, true, true);
                    rem -= chunk;
                }
                profRes.value().writeTimestamp(cmd, 1u);
            });
            if (it >= kWarmup) {
                if (auto r = profRes.value().readResults(2u); r.ok()) {
                    times.push_back(profRes.value().ticksToMs(r.value()[0], r.value()[1]));
                }
            }
        }
        std::sort(times.begin(), times.end());
        return times.empty() ? 0.0 : times[times.size() / 2];
    };

    auto measureTrain = [&](uint32_t steps) -> double {
        constexpr int kWarmup = 2;
        constexpr int kIters = 6;
        std::vector<double> times;
        for (int it = 0; it < kWarmup + kIters; ++it) {
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                profRes.value().reset(cmd, 2u);
                profRes.value().writeTimestamp(cmd, 0u);
                for (uint32_t s = 0u; s < steps; ++s) {
                    (void)sess.recordTrain(cmd, trainBuf.value().slice(), kTrainBatch);
                }
                profRes.value().writeTimestamp(cmd, 1u);
            });
            if (it >= kWarmup) {
                if (auto r = profRes.value().readResults(2u); r.ok()) {
                    times.push_back(profRes.value().ticksToMs(r.value()[0], r.value()[1]));
                }
            }
        }
        std::sort(times.begin(), times.end());
        return times.empty() ? 0.0 : times[times.size() / 2];
    };

    row.query1080pMs = measureQueryTotal(kPixels1080p);
    row.query1440pMs = measureQueryTotal(kPixels1440p);
    row.train1Step16kMs = measureTrain(1u);
    row.train2Step16kMs = measureTrain(2u);
    return row;
}

} // namespace

int main(int argc, char** argv) {
    std::string dumpDir;
    std::string deviceFilter;
    uint32_t renderW = 640;
    uint32_t renderH = 360;
    uint32_t lightCount = 1024;
    uint32_t candidates = 32;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump-images" && i + 1 < argc) {
            dumpDir = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            deviceFilter = argv[++i];
        } else if (arg == "--width" && i + 1 < argc) {
            renderW = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--height" && i + 1 < argc) {
            renderH = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--lights" && i + 1 < argc) {
            lightCount = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--candidates" && i + 1 < argc) {
            candidates = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
    }

    cynnl::vk::HeadlessHostOptions hostOpts{};
    hostOpts.deviceNameFilter = deviceFilter;
    hostOpts.printDeviceSummary = true;
    auto hostRes = cynnl::vk::HeadlessHost::create(hostOpts);
    if (!hostRes.ok()) {
        std::cerr << "Failed to initialize Vulkan HeadlessHost: " << hostRes.status().message << "\n";
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& caps = host.ctx().capabilities();

    std::cout << "\n=========================================================================================\n";
    std::cout << " CyNVC Benchmark | Device: " << caps.deviceName << "\n";
    std::cout << "=========================================================================================\n";
    std::cout << std::fixed << std::setprecision(3);

    // 1. Batched & CoopVec/CoopMat Query + Online Training Timings across Ultra / Balanced / Lite
    std::cout << "\n[1] Batched Query (1080p / 1440p, 1 query/px) & Online Training (16,384 shadow rays)\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";
    std::cout << "Mode         | Preset   | Infer    | Train    | 1080p (ms) | 1440p (ms) | 1x16k (ms) | 2x16k (ms) | VRAM (MB)\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";

    auto printRow = [](const char* modeLabel, const PresetBenchRow& r) {
        std::cout << std::left << std::setw(12) << modeLabel << " | "
                  << std::setw(8) << presetName(r.preset) << " | "
                  << std::setw(8) << r.inferBackend << " | "
                  << std::setw(8) << r.trainBackend << " | "
                  << std::right << std::setw(10) << r.query1080pMs << " | "
                  << std::setw(10) << r.query1440pMs << " | "
                  << std::setw(10) << r.train1Step16kMs << " | "
                  << std::setw(10) << r.train2Step16kMs << " | "
                  << std::setw(8) << r.vramMb << std::endl;
    };

    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    {
        VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        (void)host.ctx().table().vkCreatePipelineCache(host.device(), &pci, nullptr, &pipelineCache);
    }

    for (NvcPreset p : {NvcPreset::Ultra, NvcPreset::Balanced, NvcPreset::Lite}) {
        auto rAuto = benchmarkPreset(host, pipelineCache, p, EncodingMode::LightPos,
                                     cynnl::ExecutionBackend::Auto, cynnl::ExecutionBackend::Auto);
        printRow("LightPos", rAuto);

        if (caps.canUseCoopMat16x16x16 && rAuto.inferBackend != "coopmat") {
            auto rCm = benchmarkPreset(host, pipelineCache, p, EncodingMode::LightPos,
                                       cynnl::ExecutionBackend::GpuCoopMat, cynnl::ExecutionBackend::Auto);
            printRow("LightPos(CM)", rCm);
        }
    }
    {
        auto rCluster = benchmarkPreset(host, pipelineCache, NvcPreset::Balanced, EncodingMode::LightCluster,
                                        cynnl::ExecutionBackend::Auto, cynnl::ExecutionBackend::Auto);
        printRow("Cluster16", rCluster);
    }

    // 2. Full Multi-Room 1,024-Light Building + Dynamic Door (Equal Budget: 1 shadow ray/px)
    std::cout << "\n[2] Multi-Room 8-Room Building (" << lightCount << " lights, "
              << renderW << "x" << renderH << ", 1 shadow ray/px, K=" << candidates << " WRS candidates)\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";

    MultiRoomSceneConfig scfg{};
    scfg.lightCount = lightCount;
    scfg.doorOpenness = 0.0f;
    scfg.clusterCount = 16;
    scfg.seed = 2026;
    MultiRoomScene scene(scfg);

    auto rendRes = cynvc::vk::MultiRoomVkRenderer::create(host.ctx(), renderW, renderH, scene, 16384u);
    if (!rendRes.ok()) {
        std::cerr << "Failed to create MultiRoomVkRenderer: " << rendRes.status().message << "\n";
        return 1;
    }
    auto& renderer = rendRes.value();

    std::vector<float> gtClosed;
    if (auto st = renderer.renderGroundTruth(host.queue(), host.commandPool(), gtClosed); !st.ok()) {
        std::cerr << "GT render failed: " << st.message << "\n";
        return 1;
    }

    auto cfg = NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos);
    cfg.worldMin = scene.worldMin();
    cfg.worldMax = scene.worldMax();
    cfg.minVisibility = 0.025f;
    cfg.emaDecay = 0.90f;

    cynvc::vk::VkNvcSessionCreateInfo sinfo{};
    sinfo.config = cfg;
    sinfo.maxQueryBatchSize = 65536u;
    sinfo.maxTrainBatchSize = 16384u;
    sinfo.enableFusedInference = true;
    auto sessRes = cynvc::vk::VkNvcSession::create(host.ctx(), sinfo);
    if (!sessRes.ok()) {
        std::cerr << "Session creation failed: " << sessRes.status().message << "\n";
        return 1;
    }
    auto& session = sessRes.value();
    (void)session.reinitialize(host.queue(), host.commandPool(), cfg.seed);

    const uint32_t pixels = renderW * renderH;

    std::vector<float> imgUniform, imgPowerRis, imgGuidedF30, imgDoorOpenF45, imgHeatmap;
    auto statUniform = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                            cynvc::vk::MultiRoomRenderMode::Uniform,
                                            1u, 100u, 0u, true, &imgUniform);
    auto statPower = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                          cynvc::vk::MultiRoomRenderMode::PowerOnlyWrs,
                                          candidates, 200u, 0u, true, &imgPowerRis);

    cynvc::vk::FrameRenderStats statGuidedF30{};
    for (uint32_t f = 0; f < 30u; ++f) {
        std::vector<float>* cap = (f == 29u) ? &imgGuidedF30 : nullptr;
        auto r = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                      cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                      candidates, f, /*trainSteps=*/2u, true, cap);
        if (r.ok()) statGuidedF30 = r.value();
    }

    const auto errUniform = computeImageError(imgUniform, gtClosed, pixels);
    const auto errPower   = computeImageError(imgPowerRis, gtClosed, pixels);
    const auto errGuided  = computeImageError(imgGuidedF30, gtClosed, pixels);

    std::cout << "Door CLOSED (frames 0..29):\n"
              << "  Uniform (1 ray)       : MSE=" << errUniform.mse << "  RelMSE=" << errUniform.relMse
              << "  HitRate=" << (statUniform.value().hitRate() * 100.0) << "%  Render=" << statUniform.value().renderGpuMs << " ms\n"
              << "  Power-Only RIS (K=" << candidates << ") : MSE=" << errPower.mse << "  RelMSE=" << errPower.relMse
              << "  HitRate=" << (statPower.value().hitRate() * 100.0) << "%  Render=" << statPower.value().renderGpuMs << " ms\n"
              << "  CyNVC-Guided   (f30)  : MSE=" << errGuided.mse << "  RelMSE=" << errGuided.relMse
              << "  HitRate=" << (statGuidedF30.hitRate() * 100.0) << "%  Render=" << statGuidedF30.renderGpuMs
              << " ms  Train(2x16k)=" << statGuidedF30.trainGpuMs << " ms\n"
              << "  >>> CyNVC vs Power-Only RIS: MSE " << (errPower.mse / std::max(errGuided.mse, 1e-12))
              << "x lower | RelMSE " << (errPower.relMse / std::max(errGuided.relMse, 1e-12)) << "x lower\n";

    // Open dynamic door at frame 30!
    scene.setDoorOpenness(1.0f);
    (void)renderer.updateSceneGeometry(scene);
    std::vector<float> gtOpen;
    (void)renderer.renderGroundTruth(host.queue(), host.commandPool(), gtOpen);

    std::vector<float> imgPowerOpen;
    auto statPowerOpen = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                              cynvc::vk::MultiRoomRenderMode::PowerOnlyWrs,
                                              candidates, 300u, 0u, true, &imgPowerOpen);
    const auto errPowerOpen = computeImageError(imgPowerOpen, gtOpen, pixels);

    std::vector<float> imgShockF30;
    auto statShockF30 = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                             cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                             candidates, 30u, 2u, true, &imgShockF30);
    const auto errShockF30 = computeImageError(imgShockF30, gtOpen, pixels);

    cynvc::vk::FrameRenderStats statOpenF45{};
    for (uint32_t f = 31u; f <= 45u; ++f) {
        std::vector<float>* cap = (f == 45u) ? &imgDoorOpenF45 : nullptr;
        auto r = renderer.renderFrame(host.queue(), host.commandPool(), session,
                                      cynvc::vk::MultiRoomRenderMode::CyNvcGuidedWrs,
                                      candidates, f, 2u, true, cap);
        if (r.ok()) statOpenF45 = r.value();
    }
    const auto errOpenF45 = computeImageError(imgDoorOpenF45, gtOpen, pixels);

    std::cout << "\nDoor OPENED at Frame 30 -> Reconvergence by Frame 45:\n"
              << "  Power-Only RIS (open) : MSE=" << errPowerOpen.mse << "  RelMSE=" << errPowerOpen.relMse
              << "  HitRate=" << (statPowerOpen.value().hitRate() * 100.0) << "%\n"
              << "  CyNVC f30 (shock)     : MSE=" << errShockF30.mse << "  RelMSE=" << errShockF30.relMse
              << "  HitRate=" << (statShockF30.value().hitRate() * 100.0) << "%\n"
              << "  CyNVC f45 (adapted)   : MSE=" << errOpenF45.mse << "  RelMSE=" << errOpenF45.relMse
              << "  HitRate=" << (statOpenF45.hitRate() * 100.0) << "%  Render=" << statOpenF45.renderGpuMs
              << " ms  Train(2x16k)=" << statOpenF45.trainGpuMs << " ms\n"
              << "  >>> CyNVC f45 vs Power-Only RIS (open): MSE " << (errPowerOpen.mse / std::max(errOpenF45.mse, 1e-12))
              << "x lower | RelMSE " << (errPowerOpen.relMse / std::max(errOpenF45.relMse, 1e-12)) << "x lower\n";

    // Render visibility heatmap toward Room 2 (the bright warm room behind the opened door!)
    (void)renderer.renderVisibilityHeatmap(host.queue(), host.commandPool(), session, 2u, imgHeatmap);

    if (!dumpDir.empty()) {
        const std::filesystem::path dir(dumpDir);
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        constexpr float kExposure = 3.2f;
        (void)writePpmImage(dir / "gt_1024lights.ppm", gtClosed, renderW, renderH, kExposure, true);
        (void)writePpmImage(dir / "gt_1024lights_door_open.ppm", gtOpen, renderW, renderH, kExposure, true);
        (void)writePpmImage(dir / "ris_power_only_1ray.ppm", imgPowerRis, renderW, renderH, kExposure, true);
        (void)writePpmImage(dir / "cynvc_guided_1ray_f30.ppm", imgGuidedF30, renderW, renderH, kExposure, true);
        (void)writePpmImage(dir / "cynvc_door_open_f45.ppm", imgDoorOpenF45, renderW, renderH, kExposure, true);
        (void)writePpmImage(dir / "visibility_heatmap.ppm", imgHeatmap, renderW, renderH, 1.0f, false);
        std::cout << "\nDumped PPM images to: " << std::filesystem::absolute(dir).string() << "\n";
    }

    if (pipelineCache != VK_NULL_HANDLE) {
        host.ctx().table().vkDestroyPipelineCache(host.device(), pipelineCache, nullptr);
    }
    return 0;
}
