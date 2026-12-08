// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/vk/shader_source.hpp"

#if CYNVC_EMBEDDED_SPIRV
#include "cynvc_builtin_spirv.hpp"
#endif

#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace cynvc::vk {

namespace {

inline constexpr SpirvProgramInfo kPrograms[] = {
#define CYNVC_PROGRAM(name, src, entry, prof, caps, defs) { #name, src, entry, prof, caps, defs },
#include "programs.inc"
#undef CYNVC_PROGRAM
};

inline constexpr uint32_t kSpirvMagic = 0x07230203u;

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    for (const auto& p : kPrograms) {
        if (name == p.name) {
            return &p;
        }
    }
    return nullptr;
}

bool hasEmbeddedSpirv() noexcept {
#if CYNVC_EMBEDDED_SPIRV
    return true;
#else
    return false;
#endif
}

std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept {
#if CYNVC_EMBEDDED_SPIRV
    for (const auto& e : detail::kBuiltinSpirv) {
        if (name == e.name) {
            return e.words;
        }
    }
#else
    (void)name;
#endif
    return {};
}

Status validateSpirv(std::span<const uint32_t> words, std::string_view what) {
    if (words.size() < 5u) {
        return Status::error(StatusCode::InvalidFormat,
            "SPIR-V module '" + std::string(what) + "' is empty or truncated (< 5 words)");
    }
    if (words[0] != kSpirvMagic) {
        return Status::error(StatusCode::InvalidFormat,
            "SPIR-V module '" + std::string(what) + "' has invalid magic number");
    }
    return Status::success();
}

struct SpirvLibrary::Impl {
    std::map<std::string, std::vector<uint32_t>, std::less<>> programs;
};

SpirvLibrary::SpirvLibrary() : impl_(std::make_unique<Impl>()) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&&) noexcept = default;
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&&) noexcept = default;

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    if (findSpirvProgram(name) == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
            "Unknown CyNVC SPIR-V program: '" + std::string(name) + "'");
    }
    if (auto st = validateSpirv(words, name); !st.ok()) {
        return st;
    }
    impl_->programs[std::string(name)] = std::vector<uint32_t>(words.begin(), words.end());
    return Status::success();
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.size() % 4u != 0u) {
        return Status::error(StatusCode::InvalidFormat,
            "SPIR-V byte size is not a multiple of 4 for '" + std::string(name) + "'");
    }
    std::vector<uint32_t> words(bytes.size() / 4u);
    if (!words.empty()) {
        std::memcpy(words.data(), bytes.data(), bytes.size());
    }
    return add(name, words);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    std::map<std::string, std::vector<uint32_t>, std::less<>> staged;
    uint32_t loaded = 0u;
    for (const auto& prog : kPrograms) {
        const auto filePath = directory / (std::string(prog.name) + ".spv");
        std::ifstream in(filePath, std::ios::binary | std::ios::ate);
        if (!in) {
            if (requireAll) {
                return Status::error(StatusCode::IoError,
                    "Missing required CyNVC SPIR-V file: " + filePath.string());
            }
            continue;
        }
        const auto size = in.tellg();
        if (size <= 0 || (static_cast<uint64_t>(size) % 4ull) != 0ull) {
            return Status::error(StatusCode::InvalidFormat,
                "Invalid SPIR-V file size: " + filePath.string());
        }
        std::vector<uint32_t> words(static_cast<size_t>(size) / 4u);
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(words.data()), size)) {
            return Status::error(StatusCode::IoError, "Failed to read SPIR-V file: " + filePath.string());
        }
        if (auto st = validateSpirv(words, prog.name); !st.ok()) {
            return st;
        }
        staged[prog.name] = std::move(words);
        ++loaded;
    }

    for (auto& [k, v] : staged) {
        impl_->programs[k] = std::move(v);
    }
    return loaded;
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    auto it = impl_->programs.find(name);
    if (it == impl_->programs.end()) {
        return {};
    }
    return it->second;
}

uint32_t SpirvLibrary::size() const noexcept {
    return static_cast<uint32_t>(impl_->programs.size());
}

void SpirvLibrary::clear() noexcept {
    impl_->programs.clear();
}

} // namespace cynvc::vk
