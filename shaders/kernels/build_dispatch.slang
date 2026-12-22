// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Turns a GPU sample count into the VkDispatchIndirectCommand of CyNVC's 256-wide kernels, so that
// packing and finishing cost what the count asks for, not what the buffers can hold.
// Group counts above maxGroupsX are folded into (x, y) exactly like cynnl::vk::dispatchLinear().

[[vk::binding(0, 0)]] StructuredBuffer<uint> gIndirectCount;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gDispatchCmd; // VkDispatchIndirectCommand

struct PushConstants {
    uint maxSamples;
    uint maxGroupsX; // device maxComputeWorkGroupCount[0]
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void buildDispatchMain() {
    uint count = min(gIndirectCount[0], pc.maxSamples);
    // Never 0: thread 0 of prepare_train_samples and record_train_samples also writes the count the
    // next pass reads. Without that group, an empty frame would train on the previous frame's count.
    uint groups = max((count + 255u) / 256u, 1u);
    uint x = min(groups, max(pc.maxGroupsX, 1u));
    gDispatchCmd[0] = x;
    gDispatchCmd[1] = (groups + x - 1u) / x;
    gDispatchCmd[2] = 1u;
}
