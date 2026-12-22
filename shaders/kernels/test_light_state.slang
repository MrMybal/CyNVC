// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Reads the light state of a VkNvcSession the way a host shading shader does: for every light id,
// the boost, the visibility floor and the probability of keeping its shadow ray for training.

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<uint> gLightState;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gOut; // 3 floats per id

struct PushConstants {
    uint idCount;
    float minVisibility;
    float acceptProb;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void readLightStateMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint id = cynnlLinearThreadIndex(groupId, localId, 64u);
    if (id >= pc.idCount) {
        return;
    }
    float boost = cynvcLightBoost(gLightState, id);
    gOut[id * 3u + 0u] = boost;
    gOut[id * 3u + 1u] = cynvcLightVisibilityFloor(gLightState, id, pc.minVisibility);
    gOut[id * 3u + 2u] = cynvcBoostedAcceptProb(pc.acceptProb, boost);
}
