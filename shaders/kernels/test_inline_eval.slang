// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Evaluates visibility inline via `import cynvc;` (+ optional `import cynvc_coopvec;`),
// supporting BOTH CynnlInlineAddresses (BDA) and CynnlInlineBuffers (bound descriptors).

import cynvc;
#if defined(CYNVC_COOPVEC)
import cynvc_coopvec;
#endif

// ---- Variant A: Bound buffers (CynnlInlineBuffers) ----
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

struct BoundPushConstants {
    uint queryCount;
    uint applyDefensiveFloor;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void evalInlineBoundMain(uint3 groupId : SV_GroupID,
                         uint3 localId : SV_GroupThreadID,
                         uniform BoundPushConstants pc)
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
    gOutVis[idx] = cynvcEvaluateVisibility(p, desc, net, q.shadingPos, q.lightPos,
                                           q.clusterId, pc.applyDefensiveFloor != 0u);
}

// ---- Variant B: Buffer Device Address (CynnlInlineAddresses, zero network descriptors!) ----
struct BdaPushConstants {
    CynnlInlineAddresses net; // 88 bytes
    uint queryCount;
    uint applyDefensiveFloor;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void evalInlineBdaMain(uint3 groupId : SV_GroupID,
                       uint3 localId : SV_GroupThreadID,
                       uniform BdaPushConstants pc)
{
    uint idx = cynnlLinearThreadIndex(groupId, localId, 128u);
    if (idx >= pc.queryCount) {
        return;
    }

    CynvcParams p = gParams[0];
    CynnlInlineEvalDesc desc = gEvalDesc[0];
    CynvcQuery q = gQueries[idx];
    gOutVis[idx] = cynvcEvaluateVisibility(p, desc, pc.net, q.shadingPos, q.lightPos,
                                           q.clusterId, pc.applyDefensiveFloor != 0u);
}
