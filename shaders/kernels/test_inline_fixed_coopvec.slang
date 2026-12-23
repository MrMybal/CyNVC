// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Evaluates the preset-specialized CoopVec path (cynvcEvaluateVisibilityCoopVecFixed) of the Balanced
// preset: 16 encoded features in LightCluster mode, 32 in LightPos mode, 32 neurons per hidden layer.

import cynvc;
import cynvc_coopvec;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(2, 0)]] StructuredBuffer<CynvcQuery> gQueries;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gOutVis;
[[vk::binding(4, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(5, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(6, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(7, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(8, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(9, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(10, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(11, 0)]] ByteAddressBuffer gCoopBiases;

struct PushConstants {
    uint queryCount;
    uint applyDefensiveFloor;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void evalInlineFixedMain(uint3 groupId : SV_GroupID,
                         uint3 localId : SV_GroupThreadID,
                         uniform PushConstants pc)
{
    uint idx = cynnlLinearThreadIndex(groupId, localId, 128u);
    if (idx >= pc.queryCount) {
        return;
    }

    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;

    CynvcParams p = gParams[0];
    CynnlInlineEvalDesc desc = gEvalDesc[0];
    CynvcQuery q = gQueries[idx];
    bool floorOn = pc.applyDefensiveFloor != 0u;
    if (desc.paddedEncodedDim == 16u) {
        gOutVis[idx] = cynvcEvaluateVisibilityCoopVecFixed<16, 32>(p, desc, net, q.shadingPos, q.lightPos, q.clusterId, floorOn);
    } else {
        gOutVis[idx] = cynvcEvaluateVisibilityCoopVecFixed<32, 32>(p, desc, net, q.shadingPos, q.lightPos, q.clusterId, floorOn);
    }
}
