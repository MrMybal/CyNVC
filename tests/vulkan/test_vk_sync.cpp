// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Synchronisation contract of VkNvcSession: whatever the host's SyncScope, consecutive record* calls
// are ordered, and the exit barrier the host asked for is recorded.

#include "command_spy.hpp"

#include "cynvc/core/wrs.hpp"
#include "cynvc/vk/session.hpp"

#include <doctest/doctest.h>

#include <functional>
#include <string>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;
using cynvc::test_vk::CommandEvent;
using cynvc::test_vk::CommandSpy;

namespace {

constexpr uint32_t kCount = 1024u;
constexpr VkAccessFlags2 kShaderWrite = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

struct NamedCall {
    std::string name;
    std::function<Status(VkCommandBuffer)> record;
};

} // namespace

TEST_CASE("B1: a narrow SyncScope still orders the session's own calls") {
    auto& host = cynvc::test_vk::sharedHost();
    CommandSpy spy(host);

    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    info.maxQueryBatchSize = kCount;
    info.maxTrainBatchSize = kCount;
    auto sessRes = cynvc::vk::VkNvcSession::create(spy.ctx(), info);
    REQUIRE(sessRes.ok());
    auto& sess = sessRes.value();
    REQUIRE(sess.reinitialize(host.queue(), host.commandPool(), 1ull).ok());

    const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto make = [&](uint64_t bytes) {
        auto b = cynnl::vk::GpuBuffer::create(spy.ctx(), bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        REQUIRE(b.ok());
        const std::vector<uint8_t> zeros(bytes, 0u);
        REQUIRE(b.value().uploadHost(zeros.data(), bytes).ok());
        return std::move(b.value());
    };
    auto queries = make(kCount * sizeof(NvcQuery));
    auto vis = make(kCount * sizeof(float));
    auto logits = make(kCount * sizeof(float));
    auto rawSamples = make(kCount * sizeof(NvcTrainSample));
    auto samples = make(kCount * sizeof(NvcTrainSample));
    auto count = make(sizeof(uint32_t));
    auto outCount = make(sizeof(uint32_t));
    REQUIRE(count.uploadHost(&kCount, sizeof(uint32_t)).ok());

    // The host only announces its own writes: here, buffers it filled from the CPU.
    cynnl::vk::SyncScope scope{};
    scope.entrySrcStage = VK_PIPELINE_STAGE_2_HOST_BIT;
    scope.entrySrcAccess = VK_ACCESS_2_HOST_WRITE_BIT;

    const std::vector<NamedCall> calls = {
        {"recordQuery", [&](VkCommandBuffer c) { return sess.recordQuery(c, queries.slice(), vis.slice(), kCount); }},
        {"recordQueryIndirect",
         [&](VkCommandBuffer c) {
             return sess.recordQueryIndirect(c, queries.slice(), vis.slice(), count.slice(), kCount);
         }},
        {"recordQueryLogits",
         [&](VkCommandBuffer c) { return sess.recordQueryLogits(c, queries.slice(), logits.slice(), kCount); }},
        {"recordSubsampleTrainBuffer",
         [&](VkCommandBuffer c) {
             return sess.recordSubsampleTrainBuffer(c, rawSamples.slice(), count.slice(), kCount, true,
                                                    samples.slice(), outCount.slice(), kCount, 7ull);
         }},
        {"recordTrain", [&](VkCommandBuffer c) { return sess.recordTrain(c, samples.slice(), kCount); }},
        {"recordTrainIndirect",
         [&](VkCommandBuffer c) {
             return sess.recordTrainIndirect(c, samples.slice(), outCount.slice(), kCount);
         }},
    };

    SUBCASE("entry: the previous call's compute and transfer writes, and the host's") {
        sess.setSyncScope(scope);
        for (const auto& first : calls) {
            for (const auto& second : calls) {
                CAPTURE(first.name);
                CAPTURE(second.name);
                std::vector<CommandEvent> ev;
                sess.beginFrame(0u);
                REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                    REQUIRE(first.record(cmd).ok());
                    const size_t begin = CommandSpy::mark();
                    REQUIRE(second.record(cmd).ok());
                    ev = CommandSpy::range(begin, CommandSpy::mark());
                }).ok());
                CHECK(cynvc::test_vk::waitsBeforeFirstWork(ev, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kShaderWrite));
                CHECK(cynvc::test_vk::waitsBeforeFirstWork(ev, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                                           VK_ACCESS_2_TRANSFER_WRITE_BIT));
                CHECK(cynvc::test_vk::waitsBeforeFirstWork(ev, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT));
            }
        }
    }

    SUBCASE("exit: every call ends with the barrier the host asked for") {
        scope.emitExitBarrier = true;
        scope.exitDstStage = VK_PIPELINE_STAGE_2_HOST_BIT;
        scope.exitDstAccess = VK_ACCESS_2_HOST_READ_BIT;
        sess.setSyncScope(scope);
        for (const auto& call : calls) {
            CAPTURE(call.name);
            std::vector<CommandEvent> ev;
            sess.beginFrame(0u);
            REQUIRE(host.submitAndWait([&](VkCommandBuffer cmd) {
                const size_t begin = CommandSpy::mark();
                REQUIRE(call.record(cmd).ok());
                ev = CommandSpy::range(begin, CommandSpy::mark());
            }).ok());
            REQUIRE(!ev.empty());
            const CommandEvent& last = ev.back();
            CHECK(last.kind == CommandEvent::Kind::Barrier);
            CHECK((last.srcStage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0u);
            CHECK((last.srcAccess & kShaderWrite) != 0u);
            CHECK(last.dstStage == VK_PIPELINE_STAGE_2_HOST_BIT);
            CHECK(last.dstAccess == VK_ACCESS_2_HOST_READ_BIT);
        }
    }
}
