// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Vulkan Compute shaders for the 8-room, 1,024-light + dynamic door validation & benchmark:
//   - renderGroundTruthMain : exact sum over all lights with exact shadow rays
//   - renderWrsMain         : Uniform (mode=0), Power-Only WRS (mode=1), or CyNVC-Guided WRS
//                             (mode=2) using `import cynvc;` (+ optional `import cynvc_coopvec;`),
//                             simultaneously appending shadow-ray observations for online training!
//   - renderHeatmapMain     : visualizes CyNVC predicted visibility over the scene as a heatmap.

import cynvc;
#if defined(CYNVC_COOPVEC)
import cynvc_coopvec;
#endif
import multi_room_scene;

// Shared descriptor layout (15 storage buffers so bound inline buffers work on every GPU,
// including GPUs without CoopVec; CoopVec variant reads bindings 12..14 when COOPVEC_READY).
[[vk::binding(0, 0)]] StructuredBuffer<CynvcSceneBox> gBoxes;
[[vk::binding(1, 0)]] StructuredBuffer<CynvcSceneLight> gLights;
[[vk::binding(2, 0)]] StructuredBuffer<CynvcParams> gNvcParams;
[[vk::binding(3, 0)]] StructuredBuffer<CynnlInlineEvalDesc> gEvalDesc;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gOutRgb;              // [W * H * 3] FP32 HDR RGB
[[vk::binding(5, 0)]] RWStructuredBuffer<CynvcTrainSample> gTrainBuf; // online training buffer
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gStats;                // [0]=trainCount, [1]=totalRays, [2]=usefulHits
[[vk::binding(7, 0)]] StructuredBuffer<CynnlEncodingSliceDesc> gEncSlices;
[[vk::binding(8, 0)]] StructuredBuffer<CynnlGridLevelDesc> gGridLevels;
[[vk::binding(9, 0)]] ByteAddressBuffer gEncParamsFp16;
[[vk::binding(10, 0)]] StructuredBuffer<CynnlLayerDesc> gMlpLayers;
[[vk::binding(11, 0)]] ByteAddressBuffer gMlpFp16;
[[vk::binding(12, 0)]] StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;
[[vk::binding(13, 0)]] ByteAddressBuffer gCoopWeights;
[[vk::binding(14, 0)]] ByteAddressBuffer gCoopBiases;

struct RenderPushConstants {
    uint width;
    uint height;
    uint boxCount;
    uint lightCount;
    uint mode;            // 0 = Uniform, 1 = PowerOnlyWRS, 2 = CyNvcGuidedWRS
    uint candidateCount;  // K candidates per pixel (e.g. 16 or 32)
    uint frameIndex;
    uint maxTrainSamples; // e.g. 16384
    float trainAcceptProb;
    uint recordTrain;     // 1 = append shadow ray outcome to gTrainBuf
    uint heatmapRoomIdx;  // room index (0..7) or 0xFFFFFFFF for all lights
    uint pad0;
};

struct PixelRng {
    uint state;
    [mutating] uint nextUint() {
        state = state * 747796405u + 2891336453u;
        uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (w >> 22u) ^ w;
    }
    [mutating] float nextFloat() {
        return float(nextUint() >> 8u) * (1.0 / 16777216.0);
    }
};

CynnlInlineBuffers buildInlineBuffers() {
    CynnlInlineBuffers net;
    net.encodingSlices = gEncSlices;
    net.gridLevels = gGridLevels;
    net.encodingParamsFp16 = gEncParamsFp16;
    net.mlpLayers = gMlpLayers;
    net.mlpFp16 = gMlpFp16;
    net.coopLayers = gCoopLayers;
    net.coopWeights = gCoopWeights;
    net.coopBiases = gCoopBiases;
    return net;
}

// ---------------------------------------------------------------------------
// 1. Ground Truth (exact sum over all lights)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void renderGroundTruthMain(uint3 tid : SV_DispatchThreadID, uniform RenderPushConstants pc) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    float3 ro, rd;
    mrGenerateCameraRay(tid.x, tid.y, pc.width, pc.height, ro, rd);
    MrSurfaceHit hit = mrTracePrimary(ro, rd, gBoxes, pc.boxCount);

    float3 color = float3(0.0, 0.0, 0.0);
    if (hit.hit) {
        for (uint i = 0u; i < pc.lightCount; ++i) {
            CynvcSceneLight l = gLights[i];
            float3 contrib = mrEvalUnoccluded(hit, l);
            if (mrLuminance(contrib) > 0.0) {
                if (mrIsVisible(hit.position, hit.normal, l.pos, gBoxes, pc.boxCount)) {
                    color += contrib;
                }
            }
        }
    }

    uint base = (tid.y * pc.width + tid.x) * 3u;
    gOutRgb[base + 0u] = color.x;
    gOutRgb[base + 1u] = color.y;
    gOutRgb[base + 2u] = color.z;
}

// ---------------------------------------------------------------------------
// 2. Equal-Budget 1-Shadow-Ray-Per-Pixel Renderer:
//    Uniform (mode=0) | Power-Only WRS (mode=1) | CyNVC-Guided WRS inline (mode=2)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void renderWrsMain(uint3 tid : SV_DispatchThreadID, uniform RenderPushConstants pc) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    float3 ro, rd;
    mrGenerateCameraRay(tid.x, tid.y, pc.width, pc.height, ro, rd);
    MrSurfaceHit hit = mrTracePrimary(ro, rd, gBoxes, pc.boxCount);

    uint pixelIdx = tid.y * pc.width + tid.x;
    uint base = pixelIdx * 3u;
    if (!hit.hit) {
        gOutRgb[base + 0u] = 0.0;
        gOutRgb[base + 1u] = 0.0;
        gOutRgb[base + 2u] = 0.0;
        return;
    }

    PixelRng rng;
    rng.state = cynnlPcgHash(pixelIdx ^ cynnlPcgHash(pc.frameIndex * 1664525u + 1013904223u));

    float invLightCount = 1.0 / float(max(pc.lightCount, 1u));
    float3 color = float3(0.0, 0.0, 0.0);

    uint chosenLight = 0u;
    float finalWeight = 0.0;
    bool hasSample = false;

    if (pc.mode == 0u) {
        // Uniform light sampling: 1 candidate, 1 shadow ray
        chosenLight = rng.nextUint() % pc.lightCount;
        finalWeight = float(pc.lightCount);
        hasSample = true;
    } else {
        CynvcParams nvcP = gNvcParams[0];
        CynnlInlineEvalDesc evalDesc = gEvalDesc[0];
        CynnlInlineBuffers net = buildInlineBuffers();

        CynvcReservoir r = cynvcEmptyReservoir();
        for (uint k = 0u; k < pc.candidateCount; ++k) {
            uint candIdx = rng.nextUint() % pc.lightCount;
            CynvcSceneLight candLight = gLights[candIdx];
            float pUnocc = mrLuminance(mrEvalUnoccluded(hit, candLight));
            float targetPdf = pUnocc;

            if (pc.mode == 2u && pUnocc > 0.0) {
#if defined(CYNVC_COOPVEC)
                // Fast Balanced CoopVec path (PadIn=32, HidN=32) inside WRS loop
                float vPred = cynvcEvaluateVisibilityCoopVecFixed<32, 32>(
                    nvcP, evalDesc, net, hit.position, candLight.pos, candLight.clusterId, true);
#else
                // Inline CyNNL 0.4.0 FP16 visibility prediction (any Vulkan 1.3 GPU)
                float vPred = cynvcEvaluateVisibility(nvcP, evalDesc, net, hit.position,
                                                      candLight.pos, candLight.clusterId, true);
#endif
                targetPdf = cynvcGuidedTargetPdf(pUnocc, vPred, nvcP.minVisibility);
            }

            cynvcWeightedReservoirUpdate(r, candIdx, targetPdf, invLightCount, rng.nextFloat());
        }

        if (r.candidateCount > 0u && r.weightSum > 0.0 && r.selectedTargetPdf > 0.0) {
            chosenLight = r.lightIndex;
            finalWeight = cynvcReservoirUnbiasedWeight(r);
            hasSample = true;
        }
    }

    if (hasSample) {
        CynvcSceneLight winner = gLights[chosenLight];
        float3 unocc = mrEvalUnoccluded(hit, winner);
        bool vis = false;
        // Trace 1 true shadow ray to validate the winner (100% mathematically unbiased!)
        InterlockedAdd(gStats[1], 1u);
        if (mrLuminance(unocc) > 0.0) {
            vis = mrIsVisible(hit.position, hit.normal, winner.pos, gBoxes, pc.boxCount);
            if (vis) {
                InterlockedAdd(gStats[2], 1u);
                color = unocc * finalWeight;
            }
        }

        // Zero extra rays for training: record a stratified subset of real shadow rays!
        if (pc.recordTrain != 0u && mrLuminance(unocc) > 0.0) {
            cynvcAppendTrainSample(gTrainBuf, gStats, pc.maxTrainSamples,
                                   rng.nextUint(), pc.trainAcceptProb,
                                   hit.position, winner.pos, winner.clusterId,
                                   vis ? 1.0 : 0.0);
        }
    }

    gOutRgb[base + 0u] = color.x;
    gOutRgb[base + 1u] = color.y;
    gOutRgb[base + 2u] = color.z;
}

// ---------------------------------------------------------------------------
// 3. Visibility Heatmap (visualizes predicted visibility toward target room lights)
// ---------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void renderHeatmapMain(uint3 tid : SV_DispatchThreadID, uniform RenderPushConstants pc) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    float3 ro, rd;
    mrGenerateCameraRay(tid.x, tid.y, pc.width, pc.height, ro, rd);
    MrSurfaceHit hit = mrTracePrimary(ro, rd, gBoxes, pc.boxCount);

    uint base = (tid.y * pc.width + tid.x) * 3u;
    if (!hit.hit) {
        gOutRgb[base + 0u] = 0.0;
        gOutRgb[base + 1u] = 0.0;
        gOutRgb[base + 2u] = 0.0;
        return;
    }

    CynvcParams nvcP = gNvcParams[0];
    CynnlInlineEvalDesc evalDesc = gEvalDesc[0];
    CynnlInlineBuffers net = buildInlineBuffers();

    // Average predicted visibility across 16 representative lights (either from heatmapRoomIdx
    // such as Room 2 behind the dynamic door, or across Room 0 camera room lights).
    uint startIdx = (pc.heatmapRoomIdx < 8u) ? pc.heatmapRoomIdx : 0u;
    uint stride = (pc.heatmapRoomIdx < 8u) ? 8u : 1u;
    float sumVis = 0.0;
    uint count = 0u;
    for (uint s = 0u; s < 16u; ++s) {
        uint idx = (startIdx + s * stride * 7u) % pc.lightCount;
        CynvcSceneLight l = gLights[idx];
        float v = cynvcEvaluateVisibility(nvcP, evalDesc, net, hit.position, l.pos, l.clusterId, false);
        sumVis += v;
        count += 1u;
    }
    float meanVis = sumVis / float(max(count, 1u));
    float3 rgb = mrHeatmapColor(meanVis);

    gOutRgb[base + 0u] = rgb.x;
    gOutRgb[base + 1u] = rgb.y;
    gOutRgb[base + 2u] = rgb.z;
}
