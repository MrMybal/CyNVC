// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "cynnl/vk/headless_host.hpp"

#include <iostream>
#include <memory>

namespace cynvc::test_vk {

cynnl::vk::HeadlessHost& sharedHost() {
    static std::unique_ptr<cynnl::vk::HeadlessHost> sHost;
    if (!sHost) {
        cynnl::vk::HeadlessHostOptions opts{};
        opts.printDeviceSummary = true;
        auto res = cynnl::vk::HeadlessHost::create(opts);
        if (!res.ok()) {
            std::cerr << "Failed to create HeadlessHost: " << res.status().message << "\n";
            std::abort();
        }
        sHost = std::move(res.value());
    }
    return *sHost;
}

} // namespace cynvc::test_vk

int main(int argc, char** argv) {
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int res = context.run();
    return res;
}
