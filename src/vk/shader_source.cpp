// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/vk/shader_source.hpp"

#if CYNVC_EMBEDDED_SPIRV
#include "cynvc_builtin_spirv.hpp"
#endif

#include <utility>

namespace cynvc::vk {

namespace {

inline constexpr SpirvProgramInfo kPrograms[] = {
#define CYNVC_PROGRAM(name, src, entry, prof, caps, defs) { #name, src, entry, prof, caps, defs },
#include "programs.inc"
#undef CYNVC_PROGRAM
};

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    return cynnl::vk::findSpirvProgram(kPrograms, name);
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

SpirvLibrary::SpirvLibrary(const IShaderBinarySource* next) : programs_(spirvPrograms()), next_(next) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&& o) noexcept
    : programs_(std::move(o.programs_)), next_(std::exchange(o.next_, nullptr)) {}
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&& o) noexcept {
    programs_ = std::move(o.programs_);
    next_ = std::exchange(o.next_, nullptr);
    return *this;
}

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    return programs_.add(name, words);
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    return programs_.addBytes(name, bytes);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    return programs_.loadDirectory(directory, requireAll);
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    // A missing CyNVC program is not asked to `next`: the caller looks in its other sources.
    if (next_ == nullptr || findSpirvProgram(name) != nullptr) {
        return programs_.spirv(name);
    }
    return next_->spirv(name);
}

uint32_t SpirvLibrary::size() const noexcept {
    return programs_.size();
}

void SpirvLibrary::clear() noexcept {
    programs_.clear();
}

} // namespace cynvc::vk
