// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// CyNVC public inline Slang module (FP16 path, any Vulkan 1.3 GPU).
//
// Usage inside a host shading / WRS / ReSTIR compute or ray-tracing shader:
//
//   import cynvc;
//   #if defined(CYNVC_COOPVEC)
//   import cynvc_coopvec; // optional VK_NV_cooperative_vector acceleration (same call sites!)
//   #endif
//
//   // Works identically with CynnlInlineAddresses (BDA) or CynnlInlineBuffers (bound buffers):
//   float vis = cynvcEvaluateVisibility(nvcParams, evalDesc, net, shadingPos, lightPos, clusterId);
//   float pGuided = cynvcGuidedTargetPdf(pUnocc, vis, nvcParams.minVisibility);
//   cynvcWeightedReservoirUpdate(reservoir, lightIdx, pGuided, proposalPdf, rngU);

module cynvc;

__exported import cynnl;
__exported import cynvc_common;

// Evaluates the raw visibility logit z(x, l) for one query using CyNNL 0.4.0 cynnlEvalInline.
public float cynvcEvaluateVisibilityLogit<TNet : ICynnlInlineNetwork>(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    TNet net,
    float3 shadingPos,
    float3 lightPos,
    uint clusterId = 0u)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynvcPackQueryInput(p, shadingPos, lightPos, inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, 0u, net, inVec, outVec);
    if (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        uint c = min(clusterId, max(p.outputDim, 1u) - 1u);
        return outVec[c];
    }
    return outVec[0];
}

// Evaluates visibility probability in [0, 1] (or [p.minVisibility, 1] with defensive floor).
public float cynvcEvaluateVisibility<TNet : ICynnlInlineNetwork>(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    TNet net,
    float3 shadingPos,
    float3 lightPos,
    uint clusterId = 0u,
    bool applyDefensiveFloor = true)
{
    float z = cynvcEvaluateVisibilityLogit(p, desc, net, shadingPos, lightPos, clusterId);
    return applyDefensiveFloor ? cynvcEffectiveVisibility(z, p.minVisibility)
                               : cynvcStableSigmoid(z);
}

// LightCluster fast path: 1 single MLP evaluation predicts all M <= 64 cluster visibilities at once!
public void cynvcEvaluateClusterVisibilities<TNet : ICynnlInlineNetwork>(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    TNet net,
    float3 shadingPos,
    out float outVis[CYNVC_MAX_CLUSTERS],
    bool applyDefensiveFloor = true)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynvcPackQueryInput(p, shadingPos, float3(0.0, 0.0, 0.0), inVec);
    float outVec[CYNNL_MAX_HIDDEN];
    cynnlEvalInline(desc, 0u, net, inVec, outVec);

    float vMin = applyDefensiveFloor ? p.minVisibility : 0.0;
    uint count = min(p.outputDim, CYNVC_MAX_CLUSTERS);
    for (uint c = 0u; c < CYNVC_MAX_CLUSTERS; ++c) {
        outVis[c] = (c < count) ? cynvcEffectiveVisibility(outVec[c], vMin) : vMin;
    }
}
