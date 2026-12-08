// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Converts raw network logits -> visibility probabilities in [0, 1] (or [v_min, 1]).
// In LightCluster mode, extracts query.clusterId channel (1 float/query) unless allClusters != 0.

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<CynvcQuery> gQueries;
[[vk::binding(2, 0)]] StructuredBuffer<float> gLogits;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gIndirectCount;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gVisOut;

struct PushConstants {
    uint maxSamples;
    uint useIndirectCount;
    uint applyDefensiveFloor;
    uint allClusters;
};
[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void postprocessLogitsMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint count = (pc.useIndirectCount != 0u) ? min(gIndirectCount[0], pc.maxSamples) : pc.maxSamples;
    if (idx >= count) {
        return;
    }

    CynvcParams p = gParams[0];
    float vMin = (pc.applyDefensiveFloor != 0u) ? p.minVisibility : 0.0;

    if (pc.allClusters != 0u && p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        uint baseOff = idx * p.outputDim;
        for (uint c = 0u; c < p.outputDim; ++c) {
            gVisOut[baseOff + c] = cynvcEffectiveVisibility(gLogits[baseOff + c], vMin);
        }
        return;
    }

    uint ch = 0u;
    if (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        ch = min(gQueries[idx].clusterId, max(p.outputDim, 1u) - 1u);
    }
    float z = gLogits[idx * p.outputDim + ch];
    gVisOut[idx] = cynvcEffectiveVisibility(z, vMin);
}
