// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// The constants every query, pixel and training sample reads live in the memory of the GPU.

#include "command_spy.hpp"

#include "cynvc/vk/session.hpp"

#include <doctest/doctest.h>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;
using cynvc::test_vk::CommandSpy;

TEST_CASE("O2: the constants read by the shaders are in device-local memory") {
    auto& host = cynvc::test_vk::sharedHost();
    CommandSpy spy(host);

    // The host writes them when it creates the session, without a command buffer: the memory has to
    // be visible to it. Every discrete card has such a type (BAR); without one there is nothing to check.
    const VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const auto expected = spy.ctx().findMemoryType(~0u, wanted);
    if (!expected.ok()) {
        MESSAGE("no device-local memory the host can write on this GPU: skipped");
        return;
    }

    for (const auto mode : {EncodingMode::LightPos, EncodingMode::LightCluster}) {
        cynvc::vk::VkNvcSessionCreateInfo info{};
        info.config = NvcConfig::fromPreset(NvcPreset::Lite, mode);
        info.maxQueryBatchSize = 256u;
        info.maxTrainBatchSize = 256u;
        auto sessRes = cynvc::vk::VkNvcSession::create(spy.ctx(), info);
        REQUIRE(sessRes.ok());
        const auto& sess = sessRes.value();

        CHECK(CommandSpy::memoryType(sess.paramsBuffer().buffer) == expected.value());
        CHECK(CommandSpy::memoryType(sess.inlineEvalDescBuffer(true).buffer) == expected.value());
        CHECK(CommandSpy::memoryType(sess.inlineEvalDescBuffer(false).buffer) == expected.value());
        CHECK(sess.paramsBuffer().size == sizeof(NvcGpuParams));
        CHECK(sess.inlineEvalDescBuffer(true).size == sizeof(cynnl::vk::InlineEvalDesc));
    }
}
