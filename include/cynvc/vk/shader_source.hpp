// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Where the compute programs of cynvc_vk come from (the contract of CyNNL, cynnl/vk/shader_source.hpp).
//
// A program is looked up in VkNvcSessionCreateInfo::shaderSource, then in the shaderSource of the
// context, then in the SPIR-V embedded in cynvc_vk (CYNVC_EMBED_SPIRV=ON). A host that ships the .spv
// files can serve CyNNL and CyNVC with one source:
//
//     cynnl::vk::SpirvLibrary forCyNNL;            forCyNNL.loadDirectory("Shaders/CyNNL", true);
//     cynvc::vk::SpirvLibrary programs(&forCyNNL); programs.loadDirectory("Shaders/CyNVC", true);
//     cynnl::vk::ExternalVkContext ext{...};
//     ext.shaderSource = &programs;                // must outlive every object of this context

#pragma once

#include "cynnl/vk/shader_source.hpp"
#include "cynvc/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>

namespace cynvc::vk {

using cynnl::vk::IShaderBinarySource;
using cynnl::vk::SpirvProgramInfo; // name, source (shaders/kernels/), entryPoint, profile, capabilities, defines
using cynnl::vk::validateSpirv;

// Every program cynvc_vk may load, in the order of src/vk/programs.inc.
[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
// True when this build of cynvc_vk embeds the SPIR-V of every program.
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

// Owns copies of CyNVC's programs (memory or files) and forwards every other name to `next`, so that one
// source serves several libraries. Not thread-safe to modify; spirv() may be called from several threads
// once loaded.
class SpirvLibrary final : public IShaderBinarySource {
public:
    explicit SpirvLibrary(const IShaderBinarySource* next = nullptr);
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    // Copies a program (replaces one of the same name). The name must be one of spirvPrograms().
    Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of spirvPrograms(); returns how many were read. A
    // file that is there but unreadable or invalid is an error; requireAll: a missing one too (nothing is
    // kept from this call then).
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    // CyNVC's own program, empty when this library does not have it; another name: next->spirv(name).
    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept; // CyNVC programs held
    void clear() noexcept;
    void setNext(const IShaderBinarySource* next) noexcept { next_ = next; }
    [[nodiscard]] const IShaderBinarySource* next() const noexcept { return next_; }

private:
    cynnl::vk::SpirvLibrary programs_;
    const IShaderBinarySource* next_ = nullptr;
};

} // namespace cynvc::vk
