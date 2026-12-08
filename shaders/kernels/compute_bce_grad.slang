// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Computes exact Binary Cross-Entropy on logits gradient for CyNNL 0.4.0 Split Backward:
//   dL/dz = (sigmoid(z) - y) / N
// In LightCluster mode, masks gradient cleanly to the active clusterId (all other channels = 0).
// Also accumulates the mean BCE loss into gLossOut[0] (cleared to 0 before dispatch).

import cynnl_common;
import cynvc_common;

[[vk::binding(0, 0)]] StructuredBuffer<CynvcParams> gParams;
[[vk::binding(1, 0)]] StructuredBuffer<CynvcTrainSample> gSamples;
[[vk::binding(2, 0)]] StructuredBuffer<float> gLogits;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gIndirectCount;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gDLogits;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gLossOutBits;

struct PushConstants {
    uint maxSamples;
    uint useIndirectCount;
};
[[vk::push_constant]] PushConstants pc;

groupshared float sLossPartial[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void computeBceGradMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID) {
    uint idx = cynnlLinearThreadIndex(groupId, localId, 256u);
    uint count = (pc.useIndirectCount != 0u) ? min(gIndirectCount[0], pc.maxSamples) : pc.maxSamples;

    float myLoss = 0.0;
    if (idx < count && count > 0u) {
        CynvcParams p = gParams[0];
        CynvcTrainSample s = gSamples[idx];
        float invN = 1.0 / float(count);
        uint outDim = max(p.outputDim, 1u);
        uint baseOff = idx * outDim;

        if (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER && outDim > 1u) {
            uint activeCh = min(s.clusterId, outDim - 1u);
            for (uint c = 0u; c < outDim; ++c) {
                if (c == activeCh) {
                    float z = gLogits[baseOff + c];
                    myLoss = cynvcBceLogitsLoss(z, s.visibility) * invN;
                    gDLogits[baseOff + c] = cynvcBceLogitsGrad(z, s.visibility) * invN;
                } else {
                    gDLogits[baseOff + c] = 0.0;
                }
            }
        } else {
            float z = gLogits[baseOff];
            myLoss = cynvcBceLogitsLoss(z, s.visibility) * invN;
            gDLogits[baseOff] = cynvcBceLogitsGrad(z, s.visibility) * invN;
        }
    }

    // Workgroup reduction to minimize atomic contention on gLossOutBits[0]
    sLossPartial[localId.x] = myLoss;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (localId.x < stride) {
            sLossPartial[localId.x] += sLossPartial[localId.x + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (localId.x == 0u && sLossPartial[0] != 0.0) {
        cynnlAtomicAddFloat(gLossOutBits, 0u, sLossPartial[0]);
    }
}
