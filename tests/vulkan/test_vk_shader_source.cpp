// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// One shader source can serve CyNNL, CyNVC and the other libraries of a host.

#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/shader_source.hpp"
#include "cynvc/vk/session.hpp"
#include "cynvc/vk/shader_source.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace cynvc::test_vk {
cynnl::vk::HeadlessHost& sharedHost();
}

using namespace cynvc;

namespace {

// The words of a program that is never run: valid header, `mark` as generator.
std::vector<uint32_t> fakeProgram(uint32_t mark) {
    return {0x07230203u, 0x00010600u, mark, 1u, 0u};
}

// Notes the names it is asked for.
struct LoggingSource final : public cynnl::vk::IShaderBinarySource {
    explicit LoggingSource(const cynnl::vk::IShaderBinarySource& programs) : programs_(programs) {}
    std::span<const uint32_t> spirv(std::string_view name) const override {
        asked.emplace_back(name);
        return programs_.spirv(name);
    }
    [[nodiscard]] bool wasAsked(std::string_view name) const {
        return std::find(asked.begin(), asked.end(), name) != asked.end();
    }
    mutable std::vector<std::string> asked;
    const cynnl::vk::IShaderBinarySource& programs_;
};

} // namespace

TEST_CASE("A3: a CyNVC shader library forwards the other names to the next source") {
    static_assert(std::is_same_v<cynvc::vk::IShaderBinarySource, cynnl::vk::IShaderBinarySource>,
                  "a source written for CyNNL serves CyNVC, and the other way round");

    cynnl::vk::SpirvLibrary forCyNNL;
    REQUIRE(forCyNNL.add("mlp_infer_fp16", fakeProgram(1u)).ok());

    cynvc::vk::SpirvLibrary lib(&forCyNNL);
    CHECK(lib.next() == &forCyNNL);
    REQUIRE(lib.add("prepare_queries", fakeProgram(2u)).ok());
    CHECK(lib.size() == 1u);

    REQUIRE(lib.spirv("prepare_queries").size() == 5u);
    CHECK(lib.spirv("prepare_queries")[2] == 2u);
    REQUIRE(lib.spirv("mlp_infer_fp16").size() == 5u);
    CHECK(lib.spirv("mlp_infer_fp16")[2] == 1u);
    CHECK(lib.spirv("mlp_infer_dp4a").empty());

    // A program of CyNVC it lacks is not asked to the next source: the caller looks further.
    const LoggingSource log(forCyNNL);
    lib.setNext(&log);
    CHECK(lib.spirv("compute_bce_grad").empty());
    CHECK(log.asked.empty());
    CHECK(lib.spirv("optim_adam_ema").empty());
    CHECK(log.wasAsked("optim_adam_ema"));

    // Names of other libraries and broken programs are still refused.
    CHECK_FALSE(lib.add("mlp_infer_fp16", fakeProgram(3u)).ok());
    CHECK_FALSE(lib.add("prepare_queries", std::vector<uint32_t>{1u, 2u, 3u, 4u, 5u}).ok());

    // Moving keeps both the programs and the next source.
    cynvc::vk::SpirvLibrary moved(std::move(lib));
    CHECK(moved.next() == &log);
    CHECK(moved.spirv("prepare_queries").size() == 5u);
    moved.setNext(nullptr);
    CHECK(moved.spirv("mlp_infer_fp16").empty());
    moved.clear();
    CHECK(moved.size() == 0u);
}

TEST_CASE("A3: a file that is there but cannot be read is an error, not a missing one") {
    const auto dir = std::filesystem::temp_directory_path() / "cynvc_test_spirv";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir / "prepare_queries.spv"); // a folder in place of the file
    cynvc::vk::SpirvLibrary lib;
    CHECK_FALSE(lib.loadDirectory(dir).ok());
    std::filesystem::remove_all(dir, ignored);
    REQUIRE(std::filesystem::create_directories(dir));
    const auto none = lib.loadDirectory(dir);
    REQUIRE(none.ok());
    CHECK(none.value() == 0u);
    CHECK_FALSE(lib.loadDirectory(dir, /*requireAll=*/true).ok());
    std::filesystem::remove_all(dir, ignored);
}

TEST_CASE("A3: a session looks for its programs in the source of the context") {
    auto& host = cynvc::test_vk::sharedHost();
    cynvc::vk::SpirvLibrary programs;
    REQUIRE(programs.loadDirectory(CYNVC_SPIRV_DIR, /*requireAll=*/true).ok());
    const LoggingSource ofContext(programs);
    const LoggingSource ofSession(programs);

    // CyNNL already asks this source for its own programs.
    auto external = host.externalContext();
    external.shaderSource = &ofContext;
    auto ctx = cynnl::vk::VkContext::create(external);
    REQUIRE(ctx.ok());

    cynvc::vk::VkNvcSessionCreateInfo info{};
    info.config = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
    info.maxQueryBatchSize = 64u;
    info.maxTrainBatchSize = 64u;
    REQUIRE(cynvc::vk::VkNvcSession::create(ctx.value(), info).ok());
    for (const auto& p : cynvc::vk::spirvPrograms()) {
        CAPTURE(p.name);
        CHECK(ofContext.wasAsked(p.name));
    }

    // The source of the session comes first.
    ofContext.asked.clear();
    info.shaderSource = &ofSession;
    REQUIRE(cynvc::vk::VkNvcSession::create(ctx.value(), info).ok());
    CHECK(ofSession.wasAsked("prepare_queries"));
    CHECK_FALSE(ofContext.wasAsked("prepare_queries"));
}
