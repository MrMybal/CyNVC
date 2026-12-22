// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Indirect calls cost what the GPU count asks for, and answer exactly like the direct calls.

#include "command_spy.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/session.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <functional>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;
using cynvc::test_vk::CommandEvent;
using cynvc::test_vk::CommandSpy;

namespace {

constexpr uint32_t kMax = 4096u;
constexpr float kUntouched = -7.0f;

struct MaxGroupsOverride {
    explicit MaxGroupsOverride(uint32_t groups) { cynnl::vk::setMaxGroupCountXOverrideForTesting(groups); }
    ~MaxGroupsOverride() { cynnl::vk::setMaxGroupCountXOverrideForTesting(0u); }
};

} // namespace

TEST_CASE("O1: indirect queries and training dispatch for the GPU count, not for the capacity") {
    auto& host = cynvc::test_vk::sharedHost();
    CommandSpy spy(host);

    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    info.maxQueryBatchSize = kMax;
    info.maxTrainBatchSize = kMax;
    info.deterministicReductions = true;
    auto sessRes = cynvc::vk::VkNvcSession::create(spy.ctx(), info);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    REQUIRE(sess.reinitialize(host.queue(), host.commandPool(), 3ull).ok());

    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto make = [&](uint64_t bytes) {
        auto b = cynnl::vk::GpuBuffer::create(spy.ctx(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        REQUIRE(b.ok());
        return std::move(b.value());
    };
    auto queryBuf = make(kMax * sizeof(NvcQuery));
    auto visBuf = make(kMax * sizeof(float));
    auto sampleBuf = make(kMax * sizeof(NvcTrainSample));
    auto outSampleBuf = make(kMax * sizeof(NvcTrainSample));
    auto countBuf = make(sizeof(uint32_t));
    auto outCountBuf = make(sizeof(uint32_t));

    Pcg32 rng(5u);
    std::vector<NvcQuery> queries(kMax);
    std::vector<NvcTrainSample> samples(kMax);
    for (uint32_t i = 0; i < kMax; ++i) {
        for (int a = 0; a < 3; ++a) {
            const float extent = (a == 1) ? 6.0f : 10.0f;
            queries[i].shadingPos[a] = samples[i].shadingPos[a] = extent * rng.nextFloat();
            queries[i].lightPos[a] = samples[i].lightPos[a] = extent * rng.nextFloat();
        }
        samples[i].visibility = (samples[i].shadingPos[0] < 5.0f) ? 1.0f : 0.0f;
    }
    REQUIRE(queryBuf.uploadHost(queries.data(), kMax * sizeof(NvcQuery)).ok());
    REQUIRE(sampleBuf.uploadHost(samples.data(), kMax * sizeof(NvcTrainSample)).ok());

    auto setCount = [&](uint32_t n) { REQUIRE(countBuf.uploadHost(&n, sizeof(n)).ok()); };
    auto submit = [&](const std::function<Status(VkCommandBuffer)>& record) {
        std::vector<CommandEvent> ev;
        sess.beginFrame(0u);
        REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
            const size_t begin = CommandSpy::mark();
            REQUIRE(record(cmd).ok());
            ev = CommandSpy::range(begin, CommandSpy::mark());
            host.ctx().barrierToHost(cmd);
        }).ok());
        return ev;
    };
    auto runQuery = [&](bool indirect, uint32_t n) {
        const std::vector<float> sentinel(kMax, kUntouched);
        REQUIRE(visBuf.uploadHost(sentinel.data(), kMax * sizeof(float)).ok());
        submit([&](VkCommandBuffer cmd) {
            return indirect ? sess.recordQueryIndirect(cmd, queryBuf.slice(), visBuf.slice(), countBuf.slice(), kMax)
                            : sess.recordQuery(cmd, queryBuf.slice(), visBuf.slice(), n);
        });
        std::vector<float> out(kMax);
        REQUIRE(visBuf.downloadHost(out.data(), kMax * sizeof(float)).ok());
        return out;
    };

    SUBCASE("no pass is sized by the capacity") {
        // Largest direct dispatch of a call. Work on the weights does not depend on the capacity, so
        // it is measured with a direct call of one sample.
        auto maxDirect = [](const std::vector<CommandEvent>& ev) {
            uint64_t m = 0u;
            for (const auto& e : ev) {
                if (e.kind == CommandEvent::Kind::Dispatch) m = std::max(m, e.groups);
            }
            return m;
        };
        auto directCount = [](const std::vector<CommandEvent>& ev, uint64_t groups) {
            return std::count_if(ev.begin(), ev.end(), [&](const CommandEvent& e) {
                return e.kind == CommandEvent::Kind::Dispatch && e.groups == groups;
            });
        };
        constexpr uint64_t kCapacityGroups = kMax / 256u;
        setCount(10u);

        const auto query = submit([&](VkCommandBuffer cmd) {
            return sess.recordQueryIndirect(cmd, queryBuf.slice(), visBuf.slice(), countBuf.slice(), kMax);
        });
        CHECK(maxDirect(query) == 1u);

        const auto train = submit([&](VkCommandBuffer cmd) {
            return sess.recordTrainIndirect(cmd, sampleBuf.slice(), countBuf.slice(), kMax);
        });
        const auto trainOne = submit([&](VkCommandBuffer cmd) { return sess.recordTrain(cmd, sampleBuf.slice(), 1u); });
        CHECK(directCount(train, kCapacityGroups) == directCount(trainOne, kCapacityGroups));

        const auto subsample = submit([&](VkCommandBuffer cmd) {
            return sess.recordSubsampleTrainBuffer(cmd, sampleBuf.slice(), countBuf.slice(), kMax, true,
                                                   outSampleBuf.slice(), outCountBuf.slice(), kMax, 1ull);
        });
        CHECK(maxDirect(subsample) == 1u);
    }

    SUBCASE("same answers as the direct call, and nothing written past the count") {
        // The second pass folds the groups in two dimensions, as on a device with a low limit.
        for (const uint32_t maxGroupsX : {0u, 3u}) {
            const MaxGroupsOverride guard(maxGroupsX);
            CAPTURE(maxGroupsX);
            for (const uint32_t n : {0u, 1u, 256u, 257u, 3000u, kMax, kMax + 500u}) {
                CAPTURE(n);
                const uint32_t kept = std::min(n, kMax);
                const auto direct = (kept > 0u) ? runQuery(false, kept) : std::vector<float>(kMax, kUntouched);
                setCount(n);
                CHECK(runQuery(true, n) == direct);
            }
        }
    }

    SUBCASE("training on an empty frame changes nothing, even after a full one") {
        setCount(2000u);
        submit([&](VkCommandBuffer cmd) {
            return sess.recordTrainIndirect(cmd, sampleBuf.slice(), countBuf.slice(), kMax);
        });
        const auto before = runQuery(false, kMax);
        setCount(0u);
        submit([&](VkCommandBuffer cmd) {
            return sess.recordTrainIndirect(cmd, sampleBuf.slice(), countBuf.slice(), kMax);
        });
        CHECK(runQuery(false, kMax) == before);
        const auto loss = sess.readLastBceLoss(host.queue(), host.commandPool());
        REQUIRE(loss.ok());
        CHECK(loss.value() == 0.0f);

        // The subsampled count follows the pool too.
        submit([&](VkCommandBuffer cmd) {
            return sess.recordSubsampleTrainBuffer(cmd, sampleBuf.slice(), countBuf.slice(), kMax, true,
                                                   outSampleBuf.slice(), outCountBuf.slice(), kMax, 1ull);
        });
        uint32_t outCount = 99u;
        REQUIRE(outCountBuf.downloadHost(&outCount, sizeof(outCount)).ok());
        CHECK(outCount == 0u);
    }

    SUBCASE("indirect and direct training steps give the same network") {
        const uint32_t n = 1500u;
        setCount(n);
        std::vector<std::vector<float>> after;
        for (const bool indirect : {false, true}) {
            REQUIRE(sess.reinitialize(host.queue(), host.commandPool(), 3ull).ok());
            for (int step = 0; step < 4; ++step) {
                submit([&](VkCommandBuffer cmd) {
                    return indirect ? sess.recordTrainIndirect(cmd, sampleBuf.slice(), countBuf.slice(), kMax)
                                    : sess.recordTrain(cmd, sampleBuf.slice(), n);
                });
            }
            after.push_back(runQuery(false, kMax));
        }
        float maxDiff = 0.0f;
        for (uint32_t i = 0; i < kMax; ++i) {
            maxDiff = std::max(maxDiff, std::abs(after[0][i] - after[1][i]));
        }
        CHECK(maxDiff < 2e-3f);
    }
}
