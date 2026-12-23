// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT
//
// Analytical 2-story, 8-room 1,024-light + dynamic door building in Slang,
// mirroring C++ cynvc::MultiRoomScene bit-for-bit.

module multi_room_scene;

public static const float MR_PI = 3.14159265358979323846;

// Matches C++ cynvc::SceneLight (32 bytes)
public struct CynvcSceneLight {
    public float3 pos;
    public uint clusterId;
    public float3 color;
    public float power;
};

// Matches C++ cynvc::SceneBox (32 bytes)
public struct CynvcSceneBox {
    public float3 bmin;
    public uint materialId;
    public float3 bmax;
    public uint flags;
};

public struct MrSurfaceHit {
    public bool hit;
    public float t;
    public float3 position;
    public float3 normal;
    public float3 albedo;
    public uint materialId;
};

public float3 mrMaterialAlbedo(uint materialId) {
    switch (materialId) {
    case 0u: return float3(0.72, 0.72, 0.74);
    case 1u: return float3(0.82, 0.82, 0.84);
    case 2u: return float3(0.76, 0.74, 0.70);
    case 3u: return float3(0.62, 0.66, 0.72);
    case 4u: return float3(0.42, 0.34, 0.28);
    default: return float3(0.70, 0.70, 0.70);
    }
}

public float mrLuminance(float3 rgb) {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

bool mrIntersectBox(float3 ro, float3 rd, CynvcSceneBox box, float tMin, float tMax,
                    out float outT, out float3 outNormal) {
    float t0 = tMin;
    float t1 = tMax;
    int hitAxis = -1;
    float hitSign = 0.0;

    float roA[3] = { ro.x, ro.y, ro.z };
    float rdA[3] = { rd.x, rd.y, rd.z };
    float bminA[3] = { box.bmin.x, box.bmin.y, box.bmin.z };
    float bmaxA[3] = { box.bmax.x, box.bmax.y, box.bmax.z };

    [unroll]
    for (int axis = 0; axis < 3; ++axis) {
        float d = rdA[axis];
        if (abs(d) < 1e-8) {
            if (roA[axis] < bminA[axis] || roA[axis] > bmaxA[axis]) {
                outT = tMax;
                outNormal = float3(0.0, 1.0, 0.0);
                return false;
            }
            continue;
        }
        float invD = 1.0 / d;
        float tNear = (bminA[axis] - roA[axis]) * invD;
        float tFar = (bmaxA[axis] - roA[axis]) * invD;
        float sgn = -1.0;
        if (tNear > tFar) {
            float tmp = tNear;
            tNear = tFar;
            tFar = tmp;
            sgn = 1.0;
        }
        if (tNear > t0) {
            t0 = tNear;
            hitAxis = axis;
            hitSign = sgn;
        }
        t1 = min(t1, tFar);
        if (t0 > t1) {
            outT = tMax;
            outNormal = float3(0.0, 1.0, 0.0);
            return false;
        }
    }

    if (hitAxis < 0) {
        outT = tMax;
        outNormal = float3(0.0, 1.0, 0.0);
        return false;
    }
    outT = t0;
    outNormal = float3((hitAxis == 0) ? hitSign : 0.0,
                       (hitAxis == 1) ? hitSign : 0.0,
                       (hitAxis == 2) ? hitSign : 0.0);
    return true;
}

bool mrIntersectBoxAny(float3 ro, float3 rd, CynvcSceneBox box, float tMin, float tMax) {
    float t0 = tMin;
    float t1 = tMax;
    float roA[3] = { ro.x, ro.y, ro.z };
    float rdA[3] = { rd.x, rd.y, rd.z };
    float bminA[3] = { box.bmin.x, box.bmin.y, box.bmin.z };
    float bmaxA[3] = { box.bmax.x, box.bmax.y, box.bmax.z };

    [unroll]
    for (int axis = 0; axis < 3; ++axis) {
        float d = rdA[axis];
        if (abs(d) < 1e-8) {
            if (roA[axis] < bminA[axis] || roA[axis] > bmaxA[axis]) {
                return false;
            }
            continue;
        }
        float invD = 1.0 / d;
        float tNear = (bminA[axis] - roA[axis]) * invD;
        float tFar = (bmaxA[axis] - roA[axis]) * invD;
        if (tNear > tFar) {
            float tmp = tNear;
            tNear = tFar;
            tFar = tmp;
        }
        t0 = max(t0, tNear);
        t1 = min(t1, tFar);
        if (t0 > t1) {
            return false;
        }
    }
    return true;
}

public MrSurfaceHit mrTracePrimary(float3 ro, float3 rd,
                                   StructuredBuffer<CynvcSceneBox> boxes, uint boxCount) {
    MrSurfaceHit best;
    best.hit = false;
    best.t = 1e30;
    best.position = float3(0.0, 0.0, 0.0);
    best.normal = float3(0.0, 1.0, 0.0);
    best.albedo = float3(0.7, 0.7, 0.7);
    best.materialId = 0u;

    for (uint i = 0u; i < boxCount; ++i) {
        float tHit;
        float3 nHit;
        if (mrIntersectBox(ro, rd, boxes[i], 1e-4, best.t, tHit, nHit)) {
            best.hit = true;
            best.t = tHit;
            best.position = ro + rd * tHit;
            best.normal = nHit;
            best.materialId = boxes[i].materialId;
            best.albedo = mrMaterialAlbedo(best.materialId);
        }
    }
    return best;
}

public bool mrIsVisible(float3 shadingPos, float3 normal, float3 lightPos,
                        StructuredBuffer<CynvcSceneBox> boxes, uint boxCount) {
    float3 start = shadingPos + normal * 2e-3;
    float3 delta = lightPos - start;
    float dist = length(delta);
    if (dist <= 1e-4) {
        return true;
    }
    float3 dir = delta / dist;
    float tMax = dist - 2e-3;
    if (tMax <= 1e-4) {
        return true;
    }
    for (uint i = 0u; i < boxCount; ++i) {
        if (mrIntersectBoxAny(start, dir, boxes[i], 1e-4, tMax)) {
            return false;
        }
    }
    return true;
}

public float3 mrEvalUnoccluded(MrSurfaceHit hit, CynvcSceneLight light) {
    float3 toLight = light.pos - hit.position;
    float distSq = dot(toLight, toLight);
    float dist = sqrt(max(distSq, 1e-8));
    float cosTheta = dot(hit.normal, toLight) / dist;
    if (cosTheta <= 0.0) {
        return float3(0.0, 0.0, 0.0);
    }
    float atten = cosTheta / (distSq + 1.25);
    float invPi = 1.0 / MR_PI;
    return hit.albedo * invPi * light.color * atten;
}

public void mrGenerateCameraRay(uint px, uint py, uint width, uint height,
                                out float3 outOrigin, out float3 outDir) {
    float3 eye = float3(0.65, 1.48, 0.55);
    float3 target = float3(3.15, 1.15, 4.75);
    float3 worldUp = float3(0.0, 1.0, 0.0);

    float3 forward = normalize(target - eye);
    float3 right = normalize(cross(forward, worldUp));
    float3 up = cross(right, forward);

    float aspect = float(width) / float(max(height, 1u));
    float tanHalfFov = tan(0.5 * 64.0 * (MR_PI / 180.0));

    float u = ((float(px) + 0.5) / float(max(width, 1u))) * 2.0 - 1.0;
    float v = 1.0 - ((float(py) + 0.5) / float(max(height, 1u))) * 2.0;

    outOrigin = eye;
    outDir = normalize(forward + right * (u * aspect * tanHalfFov) + up * (v * tanHalfFov));
}

public float3 mrHeatmapColor(float v) {
    float t = clamp(v, 0.0, 1.0);
    float3 stops[5] = {
        float3(0.05, 0.04, 0.22),
        float3(0.42, 0.09, 0.56),
        float3(0.85, 0.28, 0.16),
        float3(0.98, 0.72, 0.12),
        float3(0.98, 0.99, 0.75)
    };
    float scaled = t * 4.0;
    int idx = min(3, int(scaled));
    float frac = scaled - float(idx);
    return stops[idx] * (1.0 - frac) + stops[idx + 1] * frac;
}
