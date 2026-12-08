// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Deterministic stratified subsampling of a pool of shadow ray samples into a compact
// online training batch (uses CyNNL's PCG gather permutation).

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcTrainSample> gSrcSamples;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gSrcCount;
[[vk::binding(2, 0)]] RWStructuredBuffer<CynvcTrainSample> gDstSamples;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gDstCount;

struct PushConstants {
    uint maxOutSamples;
    uint srcMaxSamples;
    uint useIndirectSrcCount;
    uint seedLo;
    uint seedHi;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void recordTrainSamplesMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint poolCount = (pc.useIndirectSrcCount != 0u) ? min(gSrcCount[0], pc.srcMaxSamples) : pc.srcMaxSamples;
    uint outCount = min(poolCount, pc.maxOutSamples);
    if (idx == 0u) {
        gDstCount[0] = outCount;
    }
    if (idx >= outCount) {
        return;
    }

    uint srcIdx = (poolCount <= pc.maxOutSamples)
        ? idx
        : cynnlGatherIndex(pc.seedLo, pc.seedHi, idx, poolCount);
    gDstSamples[idx] = gSrcSamples[srcIdx];
}
