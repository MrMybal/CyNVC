// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

module cynvc_common;

import cynnl_common;

public static const uint CYNVC_MODE_LIGHT_POS      = 0u;
public static const uint CYNVC_MODE_LIGHT_CLUSTER  = 1u;

public static const uint CYNVC_FEAT_DIR_DIST       = 0u;
public static const uint CYNVC_FEAT_DUAL_HASH_GRID = 1u;

public static const uint CYNVC_MAX_CLUSTERS        = 64u;

// 64-byte parameter block matching C++ cynvc::NvcGpuParams (scalar / std430 identical).
public struct CynvcParams {
    public float3 worldMin;      // relative to the origin of the session (setOrigin)
    public float invMaxDistance;
    public float3 worldInvExtent;
    public float minVisibility;
    public uint encodingMode;    // CYNVC_MODE_*
    public uint lightPosFeature; // CYNVC_FEAT_*
    public uint inputDim;
    public uint outputDim;
    public uint clusterCount;
    public float worldWrapX;     // in [0, 1), 0 until the box moves (moveWorldBox)
    public float worldWrapY;
    public float worldWrapZ;
};

// 32-byte visibility query matching C++ cynvc::NvcQuery.
public struct CynvcQuery {
    public float3 shadingPos;
    public uint clusterId;
    public float3 lightPos;
    public uint flags; // LightPos mode with light tracking: light id + 1, 0 = no light
};

// 32-byte online training sample matching C++ cynvc::NvcTrainSample.
public struct CynvcTrainSample {
    public float3 shadingPos;
    public uint clusterId;
    public float3 lightPos;
    public float visibility; // True shadow ray visibility y in [0, 1]
};

// 16-byte unbiased WRS / RIS reservoir matching C++ cynvc::WrsReservoir.
public struct CynvcReservoir {
    public uint lightIndex;
    public float weightSum;
    public float selectedTargetPdf;
    public uint candidateCount;
};

public CynvcReservoir cynvcEmptyReservoir() {
    CynvcReservoir r;
    r.lightIndex = 0u;
    r.weightSum = 0.0;
    r.selectedTargetPdf = 0.0;
    r.candidateCount = 0u;
    return r;
}

public float cynvcClamp01(float v) {
    return isfinite(v) ? clamp(v, 0.0, 1.0) : 0.0;
}

// Numerically stable logistic sigmoid: sigma(z) in [0, 1].
public float cynvcStableSigmoid(float z) {
    if (!isfinite(z)) {
        return (z > 0.0) ? 1.0 : 0.0;
    }
    return cynnlSigmoid(z);
}

// Defensive visibility probability guaranteed >= minVisibility (strictly unbiased WRS).
public float cynvcEffectiveVisibility(float logit, float minVisibility) {
    float p = cynvcStableSigmoid(logit);
    return clamp(max(p, minVisibility), 0.0, 1.0);
}

// Overflow-free Binary Cross-Entropy on raw logit z and binary target y in [0, 1]:
//   L(z, y) = max(z, 0) - z * y + log(1 + exp(-|z|))
public float cynvcBceLogitsLoss(float logit, float target) {
    float y = clamp(target, 0.0, 1.0);
    return max(logit, 0.0) - logit * y + log(1.0 + exp(-abs(logit)));
}

// Exact non-saturating BCE logit gradient: dL/dz = sigma(z) - y.
public float cynvcBceLogitsGrad(float logit, float target) {
    float y = clamp(target, 0.0, 1.0);
    return cynvcStableSigmoid(logit) - y;
}

// Coordinates in [0, 1] of a position in the world box. The box is a torus: a point keeps its
// coordinates when the box moves. Without a move the wrap is 0 and changes nothing.
float3 cynvcBoxCoordinates(CynvcParams p, float3 pos) {
    float3 t = (pos - p.worldMin) * p.worldInvExtent;
    float3 u = float3(cynvcClamp01(t.x) + p.worldWrapX,
                      cynvcClamp01(t.y) + p.worldWrapY,
                      cynvcClamp01(t.z) + p.worldWrapZ);
    return select(u > 1.0, u - 1.0, u);
}

// False for a position outside of the world box. The network answers there for the nearest point of the
// box, and a training sample would teach that point the visibility of another place: a host whose scene
// is larger than the box should keep neither.
public bool cynvcInsideWorldBox(CynvcParams p, float3 pos) {
    float3 t = (pos - p.worldMin) * p.worldInvExtent;
    return all(t >= 0.0) && all(t <= 1.0);
}

// Deterministic input feature packing matching C++ cynvc::packQueryInput().
public void cynvcPackQueryInput(CynvcParams p,
                                float3 shadingPos,
                                float3 lightPos,
                                out float inVec[CYNNL_MAX_HIDDEN])
{
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        inVec[i] = 0.0;
    }

    float3 posNorm = cynvcBoxCoordinates(p, shadingPos);
    inVec[0] = posNorm.x;
    inVec[1] = posNorm.y;
    inVec[2] = posNorm.z;

    if (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        return;
    }

    if (p.lightPosFeature == CYNVC_FEAT_DUAL_HASH_GRID) {
        float3 lightNorm = cynvcBoxCoordinates(p, lightPos);
        inVec[3] = lightNorm.x;
        inVec[4] = lightNorm.y;
        inVec[5] = lightNorm.z;
        return;
    }

    // LightPos + DirDist: [posNorm.xyz, unitDir.xyz, distNorm]
    float3 delta = lightPos - shadingPos;
    float distSq = dot(delta, delta);
    float dist = sqrt(max(distSq, 0.0));
    if (dist > 1e-6) {
        float invDist = 1.0 / dist;
        inVec[3] = delta.x * invDist;
        inVec[4] = delta.y * invDist;
        inVec[5] = delta.z * invDist;
    } else {
        inVec[3] = 0.0;
        inVec[4] = 0.0;
        inVec[5] = 1.0;
    }
    inVec[6] = cynvcClamp01(dist * p.invMaxDistance);
}

// Guided target PDF with defensive floor: p_guided = p_unocc * max(predVis, v_min).
public float cynvcGuidedTargetPdf(float unoccludedTargetPdf, float predictedVis, float minVisibility) {
    if (!(unoccludedTargetPdf > 0.0) || !isfinite(unoccludedTargetPdf)) {
        return 0.0;
    }
    float v = isfinite(predictedVis) ? clamp(predictedVis, 0.0, 1.0) : 0.0;
    float vFloor = clamp(minVisibility, 1e-4, 1.0);
    return unoccludedTargetPdf * max(v, vFloor);
}

// ---------------------------------------------------------------------------------------------
// Lights that moved, appeared or disappeared (NvcConfig::maxTrackedLights > 0). lightState is
// VkNvcSession::lightStateBuffer(), a StructuredBuffer<uint> or CynnlArrayAt<uint>; ids are the
// host's light ids in LightPos mode, cluster ids in LightCluster mode. Same arithmetic as C++
// cynvc::LightChangeTracker. Typical use in a guided selection loop:
//   nvcParams.minVisibility = cynvcLightVisibilityFloor(lightState, lightIdx, gNvcParams[0].minVisibility);
// before cynvcEvaluateVisibility* and cynvcGuidedTargetPdf, and for the shadow ray of the winner:
//   acceptProb = cynvcBoostedAcceptProb(acceptProb, cynvcLightBoost(lightState, winnerIdx));
// ---------------------------------------------------------------------------------------------
public static const uint CYNVC_LIGHT_STATE_HEADER = 4u; // step, boost duration, raised floor, id count

// 1 right after a change, then linearly down to 0 over the training steps that follow.
public float cynvcLightBoost<TWords : ICynnlArray<uint>>(TWords lightState, uint lightId) {
    if (lightId >= lightState[3u]) {
        return 0.0;
    }
    uint stamp = lightState[CYNVC_LIGHT_STATE_HEADER + lightId];
    if (stamp == 0u) {
        return 0.0;
    }
    uint age = lightState[0u] + 1u - stamp;
    uint duration = lightState[1u];
    return (age < duration) ? 1.0 - float(age) / float(duration) : 0.0;
}

// Visibility floor of a light: minVisibility, or more while the network has to learn it again.
public float cynvcLightVisibilityFloor<TWords : ICynnlArray<uint>>(TWords lightState, uint lightId, float minVisibility) {
    float boost = cynvcLightBoost(lightState, lightId);
    if (!(boost > 0.0)) {
        return minVisibility;
    }
    float top = max(asfloat(lightState[2u]), minVisibility);
    return minVisibility + (top - minVisibility) * boost;
}

// Probability of keeping a shadow ray for training: acceptProb without boost, 1 at full boost.
public float cynvcBoostedAcceptProb(float acceptProb, float boost) {
    float p = clamp(acceptProb, 0.0, 1.0);
    return p + (1.0 - p) * clamp(boost, 0.0, 1.0);
}

// Id whose boost applies to a query (0xFFFFFFFF = none), see C++ cynvc::trackedLightId().
public uint cynvcTrackedLightId(CynvcParams p, CynvcQuery q) {
    if (p.encodingMode == CYNVC_MODE_LIGHT_CLUSTER) {
        return min(q.clusterId, max(p.outputDim, 1u) - 1u);
    }
    return q.flags - 1u;
}

// Streams one candidate light into an unbiased WRS/RIS reservoir.
// Returns true if this candidate won the reservoir slot.
public bool cynvcWeightedReservoirUpdate(inout CynvcReservoir r,
                                         uint candidateLight,
                                         float targetPdf,
                                         float proposalPdf,
                                         float randomU)
{
    r.candidateCount += 1u;
    if (!(targetPdf > 0.0) || !(proposalPdf > 0.0) || !isfinite(targetPdf) || !isfinite(proposalPdf)) {
        return false;
    }
    float w = targetPdf / proposalPdf;
    r.weightSum += w;
    if (randomU * r.weightSum < w) {
        r.lightIndex = candidateLight;
        r.selectedTargetPdf = targetPdf;
        return true;
    }
    return false;
}

// Final unbiased RIS weight W = weightSum / (M * selectedTargetPdf).
public float cynvcReservoirUnbiasedWeight(CynvcReservoir r) {
    if (r.candidateCount == 0u || !(r.weightSum > 0.0) || !(r.selectedTargetPdf > 0.0)) {
        return 0.0;
    }
    return r.weightSum / (float(r.candidateCount) * r.selectedTargetPdf);
}

// Appends a shadow ray observation into the online training buffer (lock-free atomic append
// capped at maxSamples, with optional stride/hash thinning via acceptProb in (0, 1]).
public bool cynvcAppendTrainSample(RWStructuredBuffer<CynvcTrainSample> dstSamples,
                                   RWStructuredBuffer<uint> dstCount,
                                   uint maxSamples,
                                   uint rngState,
                                   float acceptProb,
                                   float3 shadingPos,
                                   float3 lightPos,
                                   uint clusterId,
                                   float trueVisibility)
{
    if (maxSamples == 0u) {
        return false;
    }
    if (acceptProb < 1.0) {
        float u = float(cynnlPcgHash(rngState) >> 8u) * (1.0 / 16777216.0);
        if (u >= acceptProb) {
            return false;
        }
    }
    uint slot = 0u;
    InterlockedAdd(dstCount[0], 1u, slot);
    if (slot >= maxSamples) {
        // Clamp counter on overflow or simply drop excess samples (consumer clamps count to maxSamples).
        return false;
    }
    CynvcTrainSample s;
    s.shadingPos = shadingPos;
    s.clusterId = clusterId;
    s.lightPos = lightPos;
    s.visibility = clamp(trueVisibility, 0.0, 1.0);
    dstSamples[slot] = s;
    return true;
}
