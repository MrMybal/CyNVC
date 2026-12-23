// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// The world box and the origin can move between two calls of one command buffer: each call answers with
// the values it was recorded with, like the CPU session, and host shaders read them too.

#include "cynnl/core/parity.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/encoding.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/session.hpp"

#include "test_world_box_spv.hpp"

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
constexpr uint32_t kCount = 512u;
constexpr uint32_t kClusters = 8u;

struct Place {
    Vec3d origin;
    Vec3d box;
};
// Where the box was created, further, and further again from another origin.
constexpr Place kPlaces[] = {
    {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
    {{0.0, 0.0, 0.0}, {3.7, -1.1, -4.9}},
    {{51000.25, 12.0, -80000.5}, {51003.0, 11.3, -80004.4}},
    {{-2.5, 0.0, 7.0}, {3.7, -1.1, -4.9}},
};

cynnl::vk::GpuBuffer makeBuffer(cynnl::vk::HeadlessHost& host, uint64_t bytes) {
    auto b = cynnl::vk::GpuBuffer::create(host.ctx(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHostMem);
    REQUIRE(b.ok());
    return std::move(b.value());
}

// Points of the box at `place`, a few of them outside, relative to its origin.
std::vector<NvcTrainSample> makeSamples(const Place& place, uint32_t seed) {
    Pcg32 rng(seed);
    const Vec3 corner = fromWorld(place.origin, place.box);
    const float lo[3] = {corner.x, corner.y, corner.z};
    const float size[3] = {10.0f, 6.0f, 10.0f};
    std::vector<NvcTrainSample> ss(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        for (int a = 0; a < 3; ++a) {
            ss[i].shadingPos[a] = lo[a] + size[a] * (1.1f * rng.nextFloat() - 0.05f);
            ss[i].lightPos[a] = lo[a] + size[a] * rng.nextFloat();
        }
        ss[i].clusterId = i % kClusters;
        ss[i].visibility = (ss[i].shadingPos[0] - lo[0] < 5.0f) ? 1.0f : 0.0f;
    }
    return ss;
}

std::vector<NvcQuery> toQueries(const std::vector<NvcTrainSample>& ss) {
    std::vector<NvcQuery> qs(ss.size());
    for (size_t i = 0; i < ss.size(); ++i) {
        std::copy_n(ss[i].shadingPos, 3, qs[i].shadingPos);
        std::copy_n(ss[i].lightPos, 3, qs[i].lightPos);
        qs[i].clusterId = ss[i].clusterId;
    }
    return qs;
}

struct PackPushConstants {
    uint32_t queryCount;
    uint32_t firstOut;
};

} // namespace

TEST_CASE("A2: every call uses the world box and the origin it was recorded with") {
    auto& host = cynvc::test_vk::sharedHost();

    auto dual = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    dual.lightPosFeature = LightPosFeature::DualHashGrid;
    for (const NvcConfig& cfg : {NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos), dual,
                                 NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightCluster, kClusters)}) {
        CAPTURE(static_cast<int>(cfg.encodingMode));
        CAPTURE(static_cast<int>(cfg.lightPosFeature));
        auto cpuRes = CpuNvcSession::create(cfg);
        REQUIRE(cpuRes.ok());
        auto& cpu = cpuRes.value();
        for (int s = 0; s < 80; ++s) {
            REQUIRE(cpu.trainStep(makeSamples(kPlaces[0], 100u + static_cast<uint32_t>(s))).ok());
        }

        cynvc::vk::VkNvcSessionCreateInfo info{};
        info.config = cfg;
        info.maxQueryBatchSize = kCount;
        info.maxTrainBatchSize = kCount;
        info.maxFramesInFlight = 1u;
        info.inferBackend = cynnl::ExecutionBackend::GpuFp16;
        info.trainBackend = cynnl::ExecutionBackend::GpuFp16;
        info.deterministicReductions = true;
        auto vkRes = cynvc::vk::VkNvcSession::create(host.ctx(), info);
        REQUIRE(vkRes.ok());
        auto& gpu = vkRes.value();
        REQUIRE(gpu.uploadFromCpu(host.queue(), host.commandPool(), cpu).ok());

        auto moveTo = [&](auto& session, const Place& place) {
            REQUIRE(session.setOrigin(place.origin).ok());
            REQUIRE(session.moveWorldBox(place.box).ok());
        };
        auto submit = [&](const std::function<void(VkCommandBuffer)>& record) {
            gpu.beginFrame(0u);
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                record(cmd);
                host.ctx().barrierToHost(cmd);
            }).ok());
        };

        // One command buffer that goes through all the places, with a different call first at each one.
        constexpr uint32_t kPlaceCount = static_cast<uint32_t>(std::size(kPlaces));
        const uint32_t outDim = gpu.gpuParams().outputDim;
        std::vector<std::vector<NvcQuery>> queries;
        std::vector<cynnl::vk::GpuBuffer> queryBufs;
        std::vector<cynnl::vk::GpuBuffer> outBufs;
        for (uint32_t p = 0; p < kPlaceCount; ++p) {
            queries.push_back(toQueries(makeSamples(kPlaces[p], 7u + p)));
            queryBufs.push_back(makeBuffer(host, kCount * sizeof(NvcQuery)));
            REQUIRE(queryBufs.back().uploadHost(queries.back().data(), kCount * sizeof(NvcQuery)).ok());
            outBufs.push_back(makeBuffer(host, uint64_t(kCount) * outDim * sizeof(float)));
        }
        auto countBuf = makeBuffer(host, sizeof(uint32_t));
        REQUIRE(countBuf.uploadHost(&kCount, sizeof(uint32_t)).ok());
        auto packedBuf = makeBuffer(host, uint64_t(kPlaceCount) * kCount * 8u * sizeof(float));

        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = cynvc::test_shaders::getTestWorldBoxSpv();
        kd.entryPoint = "packWorldBoxMain";
        kd.storageBufferCount = 3u;
        kd.pushConstantBytes = sizeof(PackPushConstants);
        auto kernel = cynnl::vk::ComputeKernel::create(host.ctx(), kd);
        REQUIRE(kernel.ok());
        auto arena = cynnl::vk::DescriptorArena::create(host.ctx());
        REQUIRE(arena.ok());

        submit([&](VkCommandBuffer cmd) {
            for (uint32_t p = 0; p < kPlaceCount; ++p) {
                moveTo(gpu, kPlaces[p]);
                const auto q = queryBufs[p].slice();
                const auto out = outBufs[p].slice();
                if (p == 1u) {
                    REQUIRE(gpu.recordQueryIndirect(cmd, q, out, countBuf.slice(), kCount, false).ok());
                } else if (p == 2u) {
                    REQUIRE(gpu.recordQueryLogits(cmd, q, out, kCount).ok());
                } else {
                    REQUIRE(gpu.recordQuery(cmd, q, out, kCount, false).ok());
                }
            }
        });
        for (uint32_t p = 0; p < kPlaceCount; ++p) {
            CAPTURE(p);
            moveTo(cpu, kPlaces[p]);
            CHECK(std::equal(gpu.gpuParams().worldMin, gpu.gpuParams().worldMin + 3, cpu.gpuParams().worldMin) ==
                  (p == kPlaceCount - 1u)); // the GPU session is at the last place
            const bool isLogits = (p == 2u);
            const size_t n = size_t(kCount) * (isLogits ? outDim : 1u);
            std::vector<float> expected(n), got(n);
            REQUIRE((isLogits ? cpu.inferLogits(queries[p], expected, true, cynnl::CpuPrecisionMode::Fp16Emulated)
                              : cpu.queryVisibility(queries[p], expected, false, true, cynnl::CpuPrecisionMode::Fp16Emulated)).ok());
            REQUIRE(outBufs[p].downloadHost(got.data(), n * sizeof(float)).ok());
            float maxErr = 0.0f;
            float spread = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                maxErr = std::max(maxErr, cynnl::parityError(expected[i], got[i]));
                spread = std::max(spread, std::abs(expected[i] - expected[0]));
            }
            CHECK(maxErr <= cynnl::parityTolerance(cynnl::ExecutionBackend::GpuFp16));
            CHECK(spread > 0.3f); // the network did learn something to compare
        }

        // Host shaders, through recordWorldUpdates().
        submit([&](VkCommandBuffer cmd) {
            for (uint32_t p = 0; p < kPlaceCount; ++p) {
                moveTo(gpu, kPlaces[p]);
                REQUIRE(gpu.recordWorldUpdates(cmd).ok());
                const std::array<cynnl::vk::BufferSlice, 3> bufs = {gpu.paramsBuffer(), queryBufs[p].slice(), packedBuf.slice()};
                const PackPushConstants pc{kCount, p * kCount};
                REQUIRE(kernel.value().bind(cmd, bufs, &pc, sizeof(pc), &arena.value()).ok());
                kernel.value().dispatchLinear(cmd, (kCount + 63u) / 64u);
            }
        });
        std::vector<float> packed(size_t(kPlaceCount) * kCount * 8u);
        REQUIRE(packedBuf.downloadHost(packed.data(), packed.size() * sizeof(float)).ok());
        for (uint32_t p = 0; p < kPlaceCount; ++p) {
            CAPTURE(p);
            moveTo(cpu, kPlaces[p]);
            float maxErr = 0.0f;
            uint32_t wrongInside = 0u;
            uint32_t outside = 0u;
            for (uint32_t i = 0; i < kCount; ++i) {
                float in[8] = {};
                packQueryInput(cpu.gpuParams(), queries[p][i].shadingPos, queries[p][i].lightPos, in);
                const float* got = packed.data() + (size_t(p) * kCount + i) * 8u;
                for (uint32_t d = 0; d < cpu.gpuParams().inputDim; ++d) {
                    const float e = std::abs(got[d] - in[d]);
                    maxErr = std::max(maxErr, std::min(e, std::abs(1.0f - e))); // 0 and 1 are one place on the torus
                }
                const bool inside = insideWorldBox(cpu.gpuParams(), queries[p][i].shadingPos);
                wrongInside += ((got[7] != 0.0f) != inside) ? 1u : 0u;
                outside += inside ? 0u : 1u;
            }
            CHECK(maxErr < 1e-5f);
            CHECK(wrongInside == 0u);
            CHECK(outside > 0u);
        }

        // Training right after a move, direct then indirect: the losses are those of the CPU session.
        auto sampleBuf = makeBuffer(host, kCount * sizeof(NvcTrainSample));
        for (uint32_t s = 0; s < 8u; ++s) {
            CAPTURE(s);
            const Place& place = kPlaces[s % kPlaceCount];
            const auto samples = makeSamples(place, 300u + s);
            REQUIRE(sampleBuf.uploadHost(samples.data(), kCount * sizeof(NvcTrainSample)).ok());
            moveTo(gpu, place);
            moveTo(cpu, place);
            submit([&](VkCommandBuffer cmd) {
                REQUIRE((s & 1u ? gpu.recordTrainIndirect(cmd, sampleBuf.slice(), countBuf.slice(), kCount)
                                : gpu.recordTrain(cmd, sampleBuf.slice(), kCount)).ok());
            });
            const auto gpuLoss = gpu.readLastBceLoss(host.queue(), host.commandPool());
            const auto cpuLoss = cpu.trainStep(samples);
            REQUIRE(gpuLoss.ok());
            REQUIRE(cpuLoss.ok());
            CHECK(gpuLoss.value() == doctest::Approx(cpuLoss.value()).epsilon(0.02));
        }

        CHECK_FALSE(gpu.setOrigin({std::nan(""), 0.0, 0.0}).ok());
        CHECK_FALSE(gpu.moveWorldBox({0.0, 1e13, 0.0}).ok());
        CHECK(gpu.origin().x == cpu.origin().x);
        CHECK(gpu.worldBoxMin().z == cpu.worldBoxMin().z);
    }
}
