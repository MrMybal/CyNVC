// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// CoopVec flavour of CyNVC's public inline module (VK_NV_cooperative_vector, SPIR-V 1.6).
// Non-generic overloads for CynnlInlineBuffers and CynnlInlineAddresses take precedence over
// cynvc.slang's generic templates so host shaders switch between FP16 and CoopVec via a single
// #if defined(CYNVC_COOPVEC) import cynvc_coopvec; #endif.

module cynvc_coopvec;

__exported import cynnl_inline_eval_coopvec;
__exported import cynvc_common;
import cynnl_mlp_inline;

public float cynvcEvaluateVisibilityLogit(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net,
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

public float cynvcEvaluateVisibilityLogit(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineAddresses net,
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

public float cynvcEvaluateVisibility(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net,
    float3 shadingPos,
    float3 lightPos,
    uint clusterId = 0u,
    bool applyDefensiveFloor = true)
{
    float z = cynvcEvaluateVisibilityLogit(p, desc, net, shadingPos, lightPos, clusterId);
    return applyDefensiveFloor ? cynvcEffectiveVisibility(z, p.minVisibility)
                               : cynvcStableSigmoid(z);
}

public float cynvcEvaluateVisibility(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineAddresses net,
    float3 shadingPos,
    float3 lightPos,
    uint clusterId = 0u,
    bool applyDefensiveFloor = true)
{
    float z = cynvcEvaluateVisibilityLogit(p, desc, net, shadingPos, lightPos, clusterId);
    return applyDefensiveFloor ? cynvcEffectiveVisibility(z, p.minVisibility)
                               : cynvcStableSigmoid(z);
}

public void cynvcEvaluateClusterVisibilities(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net,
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

public void cynvcEvaluateClusterVisibilities(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineAddresses net,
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

// Fast preset-specialized CoopVec MLP evaluation from a pre-encoded feature vector
// (avoids duplicating cynnlInlineEncodeFp16 when dispatching between presets).
// PadIn must be desc.paddedEncodedDim and HidN desc.hiddenWidth. Every cluster count works (1 to 64).
public float cynvcEvalCoopVecMlpFixed<int PadIn, int HidN>(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net,
    float enc[CYNNL_MAX_HIDDEN],
    uint clusterId = 0u,
    bool applyDefensiveFloor = true)
{
    bool opt = (desc.coopVecOptimalLayout != 0u);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);

    CoopVec<half, PadIn> x;
    [ForceUnroll]
    for (int i = 0; i < PadIn; ++i) {
        x[i] = half(enc[i]);
    }

    CoopVec<half, HidN> h = cynnlCoopVecLayer<PadIn, HidN>(
        x, net.coopLayers[0u], 0u, 0u, 0u, opt, net.coopWeights, net.coopBiases, ap);
    for (uint l = 1u; l + 1u < desc.numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(
            h, net.coopLayers[l], 0u, 0u, 0u, opt, net.coopWeights, net.coopBiases, ap);
    }

    // Last layer: the row of one channel, from the FP16 weights. The matrix of a CoopVec layer can only
    // be read with the width it was written with, which depends on the cluster count, and choosing
    // that width at run time makes a WRS loop much slower (20 -> 33 ms for 32 candidates at 720p).
    uint ch = (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) ? min(clusterId, max(desc.outputDim, 1u) - 1u) : 0u;
    CynnlLayerDesc last = net.mlpLayers[desc.numLayers - 1u];
    float acc = (last.useBias != 0u) ? cynnlLoadHalfAsFloat(net.mlpFp16, last.biasOffset + ch) : 0.0;
    uint row = last.weightOffset + ch * uint(HidN);
    [ForceUnroll]
    for (int i = 0; i < HidN; i += 2) {
        float2 w = cynnlLoadHalf2AsFloat2(net.mlpFp16, row + uint(i));
        acc += w.x * float(h[i]) + w.y * float(h[i + 1]);
    }
    float logit = cynnlActivateForward(last.activation, acc, ap);
    return applyDefensiveFloor ? cynvcEffectiveVisibility(logit, p.minVisibility)
                               : cynvcStableSigmoid(logit);
}

// Fast preset-specialized CoopVec evaluator (zero combinatorial width branching inside WRS loops).
public float cynvcEvaluateVisibilityCoopVecFixed<int PadIn, int HidN>(
    CynvcParams p,
    CynnlInlineEvalDesc desc,
    CynnlInlineBuffers net,
    float3 shadingPos,
    float3 lightPos,
    uint clusterId = 0u,
    bool applyDefensiveFloor = true)
{
    float inVec[CYNNL_MAX_HIDDEN];
    cynvcPackQueryInput(p, shadingPos, lightPos, inVec);
    float enc[CYNNL_MAX_HIDDEN];
    cynnlInlineEncodeFp16(desc, 0u, net.encodingSlices, net.gridLevels, net.encodingParamsFp16, inVec, enc);
    return cynvcEvalCoopVecMlpFixed<PadIn, HidN>(p, desc, net, enc, clusterId, applyDefensiveFloor);
}
