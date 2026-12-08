// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// SPIR-V program source abstraction for cynvc_vk (mirrors CyNNL 0.4.0 shader_source.hpp).
// When built with CYNVC_EMBED_SPIRV=OFF, cynvc_vk carries no embedded SPIR-V and loads its
// compute programs from a host-provided IShaderBinarySource / SpirvLibrary.

#pragma once

#include "cynvc/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cynvc::vk {

struct SpirvProgramInfo {
    const char* name;         // <name>.spv
    const char* source;       // file under shaders/kernels/
    const char* entryPoint;   // compute entry point
    const char* profile;      // slangc -profile (spirv_1_6)
    const char* capabilities; // slangc -capability (space separated)
    const char* defines;      // slangc -D (space separated)
};

[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;
[[nodiscard]] Status validateSpirv(std::span<const uint32_t> words, std::string_view what = {});

class IShaderBinarySource {
public:
    virtual ~IShaderBinarySource() = default;
    [[nodiscard]] virtual std::span<const uint32_t> spirv(std::string_view name) const = 0;
};

class SpirvLibrary final : public IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    Status add(std::string_view name, std::span<const uint32_t> words);
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynvc::vk
