# CyNVC — Cy Neural Visibility Cache

[Source version 0.1.0](CMakeLists.txt) · [GitHub](https://github.com/MrMybal/CyNVC) · [License](LICENSE)

**CyNVC (Cy Neural Visibility Cache)** is a standalone, engine-agnostic, real-time **online neural light visibility cache** built on **[CyNNL 0.4.2](https://github.com/MrMybal/CyNNL)** in **100% C++20 + Slang + Vulkan 1.3/1.4**, under the **MIT License**.

Inspired by *Neural Visibility Cache for Real-Time Light Sampling* (Bokšanský & Meister, AMD Research 2025), CyNVC trains a compact `HashGrid3D + Tiny MLP` online every frame directly from the shadow rays already traced by the renderer—requiring **zero baking** and **zero extra training rays**—to predict $V(x, l) \in [0, 1]$ between any shading point $x$ and hundreds or thousands of dynamic lights.

By weighting WRS / ReSTIR DI candidates by $\max(V_{\text{ema}}(x, l), v_{\min})$ **before** tracing the shadow ray and validating the winning candidate with one real shadow ray, CyNVC eliminates wasted rays hitting occluded walls while staying **100% mathematically unbiased**.

---

## Key Features

- **Strict MIT Clean-Room License**: Zero Python, zero PyTorch, zero CUDA, zero GPL/LGPL dependencies.
- **Built on CyNNL 0.4.2 (zero duplication)**:
  - **Split Forward / Backward with exact Binary Cross-Entropy on logits**:
    $$\mathcal{L}_{\text{BCE}}(z, y) = \max(z, 0) - z y + \ln(1 + e^{-|z|}), \qquad \frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z} = \sigma(z) - y$$
    Overflow-free and non-saturating (a door suddenly opening produces a full gradient even from confident occluded predictions).
  - **Fused Encoding + MLP inference** (`enableFusedInference = true`, FP16 `half2` `HashGrid3D`) with direct & indirect dispatches (`recordQueryIndirect`, `recordTrainIndirect`). Every pass of an indirect call is dispatched for the GPU count, so a capacity sized for the worst frame costs nothing.
  - **Unified Inline Slang API (`import cynvc;` / `import cynvc_coopvec;`)**: wraps CyNNL's `cynnlEvalInline` over both **Buffer Device Address** (`CynnlInlineAddresses`, zero network descriptors!) and bound descriptors (`CynnlInlineBuffers`), plus a preset-specialized `cynvcEvaluateVisibilityCoopVecFixed<PadIn, HidN>` fast path for inner WRS/ReSTIR loops (any cluster count; it also reads the bound `MlpLayers` and `MlpFp16` buffers).
  - **Cyngine-native non-blocking conventions**: `ExternalVkContext`, `IParallelExecutor`, `setHostAllocator`, `StagingRange` non-blocking upload/download/reinit, `setWeightsFrozen`, `SpirvLibrary` (`CYNVC_EMBED_SPIRV=OFF`), and Slang flags `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`.
- **Two Encoding Modes**:
  - **`EncodingMode::LightPos`** *(recommended for 100–10,000+ moving/dynamic lights)*:
    - `LightPosFeature::DirDist` (default): `HashGrid3D(shadingPos)` + `SH(dir)` + `OneBlob(dist)` → 1 scalar logit.
    - `LightPosFeature::DualHashGrid`: `HashGrid3D(shadingPos)` + `HashGrid3D(lightPos)` → 1 scalar logit.
  - **`EncodingMode::LightCluster`** *(16–64 clusters/key lights)*:
    - `HashGrid3D(shadingPos)` → **1 single MLP evaluation** predicts all $M \in [1, 64]$ cluster visibilities at once, trained with exact sparse masked BCE on the observed `clusterId`.
- **Strict Mathematical Unbiasedness**:
  - Defensive lower floor $V_{\text{eff}}(x, l) = \max(\sigma(z), v_{\min})$ ($v_{\min} \in [0.02, 0.1]$, default `0.025`) guarantees strictly positive target PDFs and instant adaptation when doors or occluders move.
- **Dynamic lights** (`maxTrackedLights > 0`): `notifyLightChanged(id)` when a light moves, appears or gets uncovered; its visibility floor rises, then falls back as the network learns it again. See [Dynamic Lights](#dynamic-lights).
- **Moving and large worlds**: `moveWorldBox()` lets the covered box follow the camera and keeps what was learned in the part it still covers; `setOrigin()` makes positions relative, for precision far from zero. See [Moving and Large Worlds](#moving-and-large-worlds).
- **Headless CPU CI**: Full C++20 reference (`cynvc::core` + `cynvc-tests-cpu`) builds and tests with `-DCYNVC_ENABLE_VULKAN=OFF`.

---

## Presets

| Preset | `LightPos` Encoding (`DirDist`) | MLP (`ReLU`, raw logit output) | Target Role |
| :--- | :--- | :--- | :--- |
| **`Ultra`** | `HashGrid3D(10L×2F, T=2^15)` + `SH3(dir)` + `OneBlob8(dist)` | `3 × 64` | High-end desktop / maximum accuracy |
| **`Balanced`** | `HashGrid3D(8L×2F, T=2^14)` + `SH2(dir)` + `OneBlob4(dist)` | `2 × 32` | Default real-time budget (< 0.3 ms train) |
| **`Lite`** | `HashGrid3D(6L×2F, T=2^12)` *(or `TriangleWave`)* + `SH2(dir)` | `2 × 16` | Mobile / ARM64 / integrated GPU |

---

## Repository Layout

```
CyNVC/
├── CMakeLists.txt                   # cynvc::core, cynvc::vk, tests, bench
├── CMakePresets.json                # cpu-release, cpu-debug, vk-release, vk-external-spirv
├── include/cynvc/
│   ├── core/                        # types, config, encoding, bce_loss, wrs, light_tracker, world_frame, cpu_session
│   └── vk/                          # shader_source (SpirvLibrary), session (VkNvcSession)
├── shaders/
│   ├── public/                      # cynvc_common.slang, cynvc.slang, cynvc_coopvec.slang
│   └── kernels/                     # build_dispatch, prepare_queries, postprocess_logits, prepare_train_samples,
│                                    # compute_bce_grad, record_train_samples, test_inline_*, test_light_state, test_world_box
├── src/
│   ├── core/                        # Pure C++20 reference implementation
│   └── vk/                          # Vulkan 1.3/1.4 runtime + programs.inc + Slang compilation
├── tests/
│   ├── support/                     # multi_room_scene, multi_room_renderer and their shaders (tests and bench only)
│   ├── cmake/                       # CyNVC in one build with other libraries based on CyNNL
│   ├── cpu/                         # BCE finite-diff grad check, strict WRS unbiasedness, ROC/Brier, door adapt, moving box, allocations
│   └── vulkan/                      # CPU/GPU parity (FP16/DP4a/CoopMat/CoopVec, BDA & Bound), sync, indirect calls, changed lights, moving box, cluster counts, 1024-light building
└── bench/                           # cynvc-bench (--dump-images <dir>, 1080p/1440p & 1024-light benchmarks)
```

---

## Building & Testing

### Headless CPU-Only (CI Mode, Zero Vulkan)

```bash
cmake -S . -B build/cpu-release -DCYNVC_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu-release --config Release --parallel
ctest --test-dir build/cpu-release -C Release --output-on-failure
```

### Vulkan 1.3/1.4 + Slang (Tests & Benchmarks)

```bash
cmake -S . -B build/vk-release -DCYNVC_ENABLE_VULKAN=ON -DCYNNL_DIR=../CyNNL
cmake --build build/vk-release --config Release --parallel
./build/vk-release/tests/vulkan/Release/cynvc-tests-vulkan
./build/vk-release/bench/Release/cynvc-bench --dump-images dumps
```

### External SPIR-V Loading (`CYNVC_EMBED_SPIRV=OFF`)

```bash
cmake -S . -B build/vk-external -DCYNVC_ENABLE_VULKAN=ON -DCYNVC_EMBED_SPIRV=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/vk-external --config Release --parallel
```

The programs then come from `VkNvcSessionCreateInfo::shaderSource`, or else from the `shaderSource` of the CyNNL context. One source can serve both libraries: a `cynvc::vk::SpirvLibrary` forwards the names it does not own to the next source.

```cpp
cynnl::vk::SpirvLibrary forCyNNL;            // Shaders/CyNNL/*.spv
cynvc::vk::SpirvLibrary programs(&forCyNNL); // Shaders/CyNVC/*.spv
forCyNNL.loadDirectory("Shaders/CyNNL", true);
programs.loadDirectory("Shaders/CyNVC", true);
externalContext.shaderSource = &programs;    // must outlive every object of this context
```

### Dependencies

CyNNL >= 0.4.2 is the only dependency. It is added with CyNNL's own `cynnl_import()`, so several libraries based on CyNNL fit in one build and share it: `-DCYNNL_DIR=<path>` for its sources (default `../CyNNL`), or `-DCYNVC_USE_INSTALLED_CYNNL=ON` for an installed package. The tests take doctest from CyNNL's `third_party`; nothing is downloaded.

Select a specific GPU at runtime using `CYNNL_VK_DEVICE="RTX 3090"` or `CYNNL_VK_DEVICE="Radeon"` (or `--device` in `cynvc-bench`).

---

## Inline Slang Integration (`import cynvc;`)

Evaluate visibility directly inside your WRS / ReSTIR shading shader with zero intermediate query buffers:

```slang
import cynvc;
#if defined(CYNVC_COOPVEC)
import cynvc_coopvec;
#endif

// Works identically with CynnlInlineAddresses (BDA) or CynnlInlineBuffers (bound descriptors):
CynvcReservoir r = cynvcEmptyReservoir();
for (uint k = 0u; k < candidateCount; ++k) {
    uint lightIdx = sampleCandidateLight(rng);
    float pUnocc = evalUnoccludedTargetPdf(hit, gLights[lightIdx]);
    float vis = cynvcEvaluateVisibility(gNvcParams[0], gEvalDesc[0], net,
                                        hit.position, gLights[lightIdx].pos, gLights[lightIdx].clusterId);
    float pGuided = cynvcGuidedTargetPdf(pUnocc, vis, gNvcParams[0].minVisibility);
    cynvcWeightedReservoirUpdate(r, lightIdx, pGuided, proposalPdf, rng.nextFloat());
}

// Trace 1 real shadow ray to the winning candidate -> 100% unbiased + free online training sample!
bool visible = traceShadowRay(hit.position, hit.normal, gLights[r.lightIndex].pos);
float3 directLight = visible ? evalUnoccludedRgb(hit, gLights[r.lightIndex]) * cynvcReservoirUnbiasedWeight(r) : 0.0;
cynvcAppendTrainSample(gTrainBuf, gTrainCount, maxTrainSamples, rng.nextUint(), acceptProb,
                       hit.position, gLights[r.lightIndex].pos, gLights[r.lightIndex].clusterId,
                       visible ? 1.0 : 0.0);
```

---

## Dynamic Lights

When a light moves or appears, the network keeps predicting the visibility it learned before, until enough shadow rays have shown otherwise. The guided estimator stays unbiased, but a light wrongly believed hidden is rarely selected: noise first, and few training samples to correct it. The host knows which light changed, so it can say so:

```cpp
cfg.maxTrackedLights = 4096;             // LightPos: number of light ids. LightCluster: any value > 0 tracks every cluster
session.notifyLightChanged(lightId);     // moved, switched on, id given to another light, or a door opened in front of it
session.notifyLightRemoved(lightId);     // gone: no floor to raise any more
```

The visibility floor of that light goes up to `changedLightVisibility` (0.5, what an untrained network answers) and back down to `minVisibility` over the next `changedLightSteps` (32) training steps. `recordQuery*` and `CpuNvcSession::queryVisibility` apply it by themselves; in `LightPos` mode the query names its light with `flags = NvcQuery::trackedLight(id)`.

Shaders that evaluate the network inline read the same state from `session.lightStateBuffer()`. Record `session.recordLightUpdates(cmd)` before them, every frame, then:

```slang
CynvcParams nvc = gNvcParams[0];
nvc.minVisibility = cynvcLightVisibilityFloor(gLightState, lightId, nvc.minVisibility); // LightCluster: the cluster id
float vis = cynvcEvaluateVisibility(nvc, gEvalDesc[0], net, hit.position, light.pos, light.clusterId);
float pGuided = cynvcGuidedTargetPdf(pUnocc, vis, nvc.minVisibility);
// ... and keep the shadow rays that teach the network the new light:
acceptProb = cynvcBoostedAcceptProb(acceptProb, cynvcLightBoost(gLightState, winnerId));
```

Mean squared error over the 8 frames after a light moved into a dark room of the test building (CPU): `LightCluster` 0.124 → 0.009, `LightPos` 0.13 → 0.035. In a room that other lights already light, `LightCluster` goes from 1.40 to 0.043 and `LightPos` does not change: it generalises from the neighbouring lights. The raised floor also spends shadow rays on points where the light really is hidden, so the 16 frames after that can be slightly noisier than without it.

---

## Moving and Large Worlds

`NvcConfig::worldMin` / `worldMax` give the size of the box the network covers and where it starts. It can then follow the camera, every frame if needed:

```cpp
session.moveWorldBox({cam.x - 32.0, cam.y - 8.0, cam.z - 32.0}); // new corner, world coordinates in double; the size is final
```

The box is addressed like a torus: a point keeps its hash-grid coordinates as long as it stays inside, so what was learned there is not lost. The part that enters the box starts with the answers of the part that left it, and is trained like the rest. On the CPU reference (box of 16 m moved by 5.3 m and 3.1 m, a random visibility every 2 m), the part that stays covered is predicted right at 98 to 99 % before and after the move, against 55 to 56 % for the same weights in a box created at the new place. The part that enters goes from chance to 92 to 98 % in 100 training steps.

Outside of the box, the network answers for the nearest point of the box. When the scene is larger than the box, test the hit position with `cynvcInsideWorldBox()` (`insideWorldBox()` in C++) and use neither the prediction nor the training sample of a point outside.

A `float` has steps of 1 mm at 10 km and 8 mm at 100 km. In a large world, give the session an origin near the camera, in double precision, and positions relative to it:

```cpp
session.setOrigin(origin);                               // the box and what was learned stay where they are in the world
const cynvc::Vec3 p = cynvc::fromWorld(origin, worldPos); // queries, training samples, inline shaders
```

Both take effect in the command buffer with the next `record*` call: work recorded before keeps its own values. Shaders that evaluate the network inline read them from `session.paramsBuffer()`: record `session.recordWorldUpdates(cmd)` before them, every frame.

Weights belong to a config, not to a place: load them into a session created with the same `worldMin` / `worldMax`, then move it to the `worldBoxMin()` of the session that saved them.

---

## Benchmarks & Multi-Room 1,024-Light Validation

### Hardware Benchmark Timings (`cynvc-bench`)

#### NVIDIA GeForce RTX 3090 (Vulkan 1.4, `CoopVec` + `CoopMat 16×16×16`)

| Mode | Preset | Infer | Train | 1080p Query (ms) | 1440p Query (ms) | Train 1×16k (ms) | Train 2×16k (ms) | VRAM (MB) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `LightPos` | `Ultra` | `coopvec` | `coopmat` | 4.739 | 8.795 | 0.433 | 0.862 | 50.34 |
| `LightPos (CM)` | `Ultra` | `coopmat` | `coopmat` | 6.657 | 10.931 | 0.396 | 0.790 | 50.34 |
| `LightPos` | `Balanced` | `coopvec` | `coopmat` | **1.888** | **4.178** | **0.253** | **0.504** | 26.69 |
| `LightPos (CM)` | `Balanced` | `coopmat` | `coopmat` | 2.472 | 5.177 | **0.241** | **0.480** | 26.69 |
| `LightPos` | `Lite` | `coopvec` | `coopmat` | 2.217 | 4.504 | 0.187 | 0.372 | 16.33 |
| `LightPos (CM)` | `Lite` | `coopmat` | `coopmat` | **1.684** | **3.114** | **0.174** | **0.346** | 16.33 |
| `Cluster16` | `Balanced` | `coopvec` | `coopmat` | **2.783** | **4.940** | **0.245** | **0.487** | 36.81 |

#### AMD Radeon(TM) Graphics iGPU (Vulkan 1.4, `CoopMat 16×16×16`)

| Mode | Preset | Infer | Train | 1080p Query (ms) | 1440p Query (ms) | Train 1×16k (ms) | Train 2×16k (ms) | VRAM (MB) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `LightPos` | `Ultra` | `coopmat` | `coopmat` | 378.80 | 672.35 | 20.75 | 48.61 | 50.34 |
| `LightPos` | `Balanced` | `coopmat` | `coopmat` | 157.80 | 293.39 | 12.15 | 29.42 | 26.69 |
| `LightPos` | `Lite` | `coopmat` | `coopmat` | 83.88 | 143.52 | 5.15 | 15.18 | 16.33 |
| `Cluster16` | `Balanced` | `coopmat` | `coopmat` | 158.57 | 293.03 | 15.19 | 22.61 | 36.81 |

### 8-Room Building, 1,024 Lights + Dynamic Door (Equal Budget: 1 Shadow Ray / Pixel, $K = 32$ WRS Candidates)

| Estimator (RTX 3090, 640×360) | MSE ↓ | RelMSE ↓ | Useful Shadow-Ray Hit Rate ↑ | Online Train (`2×16k`) |
| :--- | ---: | ---: | ---: | ---: |
| Uniform Light Sampling (1 ray) | 0.080 | 11.706 | 13.08% | — |
| Power-Only WRS / RIS ($K=32$) | 0.016 | 2.496 | 30.00% | — |
| **CyNVC-Guided WRS (online, f30)** | **0.007** | **1.251** | **71.92%** | **0.55 ms** |
| **Dynamic Door Open → Shock (f30)** | 0.077 | 3.500 | 75.26% | 0.54 ms |
| **Dynamic Door Open → Adapted (f45)** | **0.026** | **1.583** | **75.37%** | **0.54 ms** |

- **11.4× lower MSE** vs Uniform Sampling, **2.25×–2.78× lower MSE** vs Power-Only RIS (1 shadow ray/pixel).
- **Useful shadow ray hit rate** jumps from **13.1% (Uniform) / 30.0% (Power-Only RIS)** to **71.9%–75.5%**.
- **Dynamic door adaptation**: After opening the door to the bright adjacent room at frame 30, MSE drops **3.0×–3.2×** within 15 frames of online training from real shadow rays alone.
- **PPM Visual Dumps** (`--dump-images <dir>`): `gt_1024lights.ppm`, `gt_1024lights_door_open.ppm`, `ris_power_only_1ray.ppm`, `cynvc_guided_1ray_f30.ppm`, `cynvc_door_open_f45.ppm`, and `visibility_heatmap.ppm`.

---

## License

MIT License — see [LICENSE](LICENSE).
