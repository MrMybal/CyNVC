// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Converts raw network logits -> visibility probabilities in [0, 1] (or [v_min, 1]).
// In LightCluster mode, extracts query.clusterId channel (1 float/query) unless allClusters != 0.
// With light tracking, the floor of a light that changed recently is raised (cynvcLightVisibilityFloor).

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<CynvcQuery> gQueries;
[[vk::binding(2, 0)]] StructuredBuffer<float> gLogits;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gIndirectCount;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gVisOut;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gLightState; // only read when trackLights != 0

struct PushConstants {
    uint maxSamples;
    uint useIndirectCount;
    uint applyDefensiveFloor;
    uint allClusters;
    uint trackLights;
};
[[vk::push_constant]] PushConstants pc;

float visibilityFloor(CynvcParams p, uint lightId) {
    if (pc.applyDefensiveFloor == 0u) {
        return 0.0;
    }
    return (pc.trackLights != 0u) ? cynvcLightVisibilityFloor(gLightState, lightId, p.minVisibility)
                                  : p.minVisibility;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void postprocessLogitsMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint count = (pc.useIndirectCount != 0u) ? min(gIndirectCount[0], pc.maxSamples) : pc.maxSamples;
    if (idx >= count) {
        return;
    }

    CynvcParams p = gParams[0];

    if (pc.allClusters != 0u && p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        uint baseOff = idx * p.outputDim;
        for (uint c = 0u; c < p.outputDim; ++c) {
            gVisOut[baseOff + c] = cynvcEffectiveVisibility(gLogits[baseOff + c], visibilityFloor(p, c));
        }
        return;
    }

    uint ch = 0u;
    if (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        ch = min(gQueries[idx].clusterId, max(p.outputDim, 1u) - 1u);
    }
    float z = gLogits[idx * p.outputDim + ch];
    gVisOut[idx] = cynvcEffectiveVisibility(z, visibilityFloor(p, cynvcTrackedLightId(p, gQueries[idx])));
}
