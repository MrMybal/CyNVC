// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Reads the parameters of a VkNvcSession the way a host shader does, and packs the inputs of a few
// positions with them: 8 floats per query, the last one says whether the position is in the box.

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<CynvcQuery> gQueries;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gOut;

struct PushConstants {
    uint queryCount;
    uint firstOut; // first record written
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void packWorldBoxMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(groupId, localId, 64u);
    if (i >= pc.queryCount) {
        return;
    }
    CynvcParams p = gParams[0];
    CynvcQuery q = gQueries[i];
    float inVec[CYNNL_MAX_HIDDEN];
    cynvcPackQueryInput(p, q.shadingPos, q.lightPos, inVec);
    uint base = (pc.firstOut + i) * 8u;
    for (uint d = 0u; d < 7u; ++d) {
        gOut[base + d] = (d < p.inputDim) ? inVec[d] : 0.0;
    }
    gOut[base + 7u] = cynvcInsideWorldBox(p, q.shadingPos) ? 1.0 : 0.0;
}
