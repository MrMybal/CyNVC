// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Packs CynvcQuery[N] -> flat FP32 network input buffer [N][inputDim].
// Supports both fixed count and GPU indirect count (clamped to maxSamples).

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<CynvcQuery> gQueries;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gIndirectCount;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gNetInputs;

struct PushConstants {
    uint maxSamples;
    uint useIndirectCount;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void prepareQueriesMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint count = (pc.useIndirectCount != 0u) ? min(gIndirectCount[0], pc.maxSamples) : pc.maxSamples;
    if (idx >= count) {
        return;
    }

    CynvcParams p = gParams[0];
    CynvcQuery q = gQueries[idx];
    float inVec[CYNNL_MAX_HIDDEN];
    cynvcPackQueryInput(p, q.shadingPos, q.lightPos, inVec);

    uint baseOff = idx * p.inputDim;
    for (uint d = 0u; d < p.inputDim; ++d) {
        gNetInputs[baseOff + d] = inVec[d];
    }
}
