// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Test helper: records the barriers, dispatches and transfer commands a session emits, and the memory
// type of its buffers, by wrapping the device function table of a VkContext of its own. Every call
// still reaches the driver, so the same command buffer can be submitted. Works without the Khronos
// validation layer.

#pragma once

#include "cynnl/vk/context.hpp"
#include "cynnl/vk/headless_host.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cynvc::test_vk {

struct CommandEvent {
    enum class Kind { Barrier, Dispatch, DispatchIndirect, Transfer };
    Kind kind = Kind::Barrier;
    // Barrier
    VkPipelineStageFlags2 srcStage = 0;
    VkAccessFlags2 srcAccess = 0;
    VkPipelineStageFlags2 dstStage = 0;
    VkAccessFlags2 dstAccess = 0;
    // Dispatch: x * y * z workgroups
    uint64_t groups = 0;
};

class CommandSpy {
public:
    explicit CommandSpy(const cynnl::vk::HeadlessHost& host) {
        auto res = cynnl::vk::VkContext::create(host.externalContext());
        REQUIRE(res.ok());
        ctx_ = res.value();
        // The table belongs to the state of this context only: the shared host is left alone.
        auto& table = const_cast<VolkDeviceTable&>(ctx_.table());
        real() = table;
        events().clear();
        memoryTypes().clear();
        bufferTypes().clear();
        table.vkAllocateMemory = &onAllocate;
        table.vkBindBufferMemory = &onBind;
        table.vkCmdPipelineBarrier2 = &onBarrier;
        table.vkCmdDispatch = &onDispatch;
        table.vkCmdDispatchIndirect = &onDispatchIndirect;
        table.vkCmdFillBuffer = &onFill;
        table.vkCmdUpdateBuffer = &onUpdate;
        table.vkCmdCopyBuffer = &onCopy;
    }
    ~CommandSpy() { const_cast<VolkDeviceTable&>(ctx_.table()) = real(); }
    CommandSpy(const CommandSpy&) = delete;
    CommandSpy& operator=(const CommandSpy&) = delete;

    [[nodiscard]] const cynnl::vk::VkContext& ctx() const noexcept { return ctx_; }
    [[nodiscard]] static size_t mark() noexcept { return events().size(); }
    static void clear() noexcept { events().clear(); }

    // Events recorded in [begin, end).
    [[nodiscard]] static std::vector<CommandEvent> range(size_t begin, size_t end) {
        const auto& all = events();
        return {all.begin() + static_cast<std::ptrdiff_t>(begin), all.begin() + static_cast<std::ptrdiff_t>(end)};
    }

    // Memory type index of a buffer created through ctx(), VK_MAX_MEMORY_TYPES when unknown.
    [[nodiscard]] static uint32_t memoryType(VkBuffer buffer) {
        const auto it = bufferTypes().find(buffer);
        return (it != bufferTypes().end()) ? it->second : VK_MAX_MEMORY_TYPES;
    }

    [[nodiscard]] static bool isWork(const CommandEvent& e) noexcept { return e.kind != CommandEvent::Kind::Barrier; }

private:
    static std::vector<CommandEvent>& events() {
        static std::vector<CommandEvent> sEvents;
        return sEvents;
    }
    static VolkDeviceTable& real() {
        static VolkDeviceTable sTable{};
        return sTable;
    }
    static std::unordered_map<VkDeviceMemory, uint32_t>& memoryTypes() {
        static std::unordered_map<VkDeviceMemory, uint32_t> sTypes;
        return sTypes;
    }
    static std::unordered_map<VkBuffer, uint32_t>& bufferTypes() {
        static std::unordered_map<VkBuffer, uint32_t> sTypes;
        return sTypes;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL onAllocate(VkDevice device, const VkMemoryAllocateInfo* info,
                                                     const VkAllocationCallbacks* cb, VkDeviceMemory* memory) {
        const VkResult r = real().vkAllocateMemory(device, info, cb, memory);
        if (r == VK_SUCCESS) {
            memoryTypes()[*memory] = info->memoryTypeIndex;
        }
        return r;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL onBind(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                                                 VkDeviceSize offset) {
        bufferTypes()[buffer] = memoryTypes()[memory];
        return real().vkBindBufferMemory(device, buffer, memory, offset);
    }

    static VKAPI_ATTR void VKAPI_CALL onBarrier(VkCommandBuffer cmd, const VkDependencyInfo* dep) {
        for (uint32_t i = 0; i < dep->memoryBarrierCount; ++i) {
            const auto& b = dep->pMemoryBarriers[i];
            CommandEvent e{};
            e.kind = CommandEvent::Kind::Barrier;
            e.srcStage = b.srcStageMask;
            e.srcAccess = b.srcAccessMask;
            e.dstStage = b.dstStageMask;
            e.dstAccess = b.dstAccessMask;
            events().push_back(e);
        }
        real().vkCmdPipelineBarrier2(cmd, dep);
    }
    static VKAPI_ATTR void VKAPI_CALL onDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
        CommandEvent e{};
        e.kind = CommandEvent::Kind::Dispatch;
        e.groups = static_cast<uint64_t>(x) * y * z;
        events().push_back(e);
        real().vkCmdDispatch(cmd, x, y, z);
    }
    static VKAPI_ATTR void VKAPI_CALL onDispatchIndirect(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize off) {
        CommandEvent e{};
        e.kind = CommandEvent::Kind::DispatchIndirect;
        events().push_back(e);
        real().vkCmdDispatchIndirect(cmd, buf, off);
    }
    static void pushTransfer() {
        CommandEvent e{};
        e.kind = CommandEvent::Kind::Transfer;
        events().push_back(e);
    }
    static VKAPI_ATTR void VKAPI_CALL onFill(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize off,
                                             VkDeviceSize size, uint32_t data) {
        pushTransfer();
        real().vkCmdFillBuffer(cmd, buf, off, size, data);
    }
    static VKAPI_ATTR void VKAPI_CALL onUpdate(VkCommandBuffer cmd, VkBuffer buf, VkDeviceSize off,
                                               VkDeviceSize size, const void* data) {
        pushTransfer();
        real().vkCmdUpdateBuffer(cmd, buf, off, size, data);
    }
    static VKAPI_ATTR void VKAPI_CALL onCopy(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst,
                                             uint32_t regionCount, const VkBufferCopy* regions) {
        pushTransfer();
        real().vkCmdCopyBuffer(cmd, src, dst, regionCount, regions);
    }

    cynnl::vk::VkContext ctx_{};
};

// True when `events` contains, before its first dispatch or transfer, a barrier that makes the writes
// of (stage, access) visible to compute shaders that read and write. `events` must start right after
// the last command of the previous call.
[[nodiscard]] inline bool waitsBeforeFirstWork(const std::vector<CommandEvent>& events,
                                               VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
    constexpr VkAccessFlags2 kRead = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                     VK_ACCESS_2_MEMORY_READ_BIT;
    constexpr VkAccessFlags2 kWrite = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                      VK_ACCESS_2_MEMORY_WRITE_BIT;
    for (const auto& e : events) {
        if (CommandSpy::isWork(e)) {
            return false;
        }
        const bool src = ((e.srcStage & stage) != 0u || (e.srcStage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0u) &&
                         ((e.srcAccess & access) != 0u || (e.srcAccess & VK_ACCESS_2_MEMORY_WRITE_BIT) != 0u);
        const bool dst = (e.dstStage & (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) != 0u &&
                         (e.dstAccess & kRead) != 0u && (e.dstAccess & kWrite) != 0u;
        if (src && dst) {
            return true;
        }
    }
    return false;
}

} // namespace cynvc::test_vk
