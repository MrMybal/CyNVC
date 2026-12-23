<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Technical reference</a><br>
      <a href="https://github.com/MrMybal/CyNVC">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Visibility Cache</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source build</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNVC</h1>

**CyNVC** helps a renderer choose which light to sample when many lights are hidden behind walls or other objects. A small network learns from the shadow rays the renderer already traces and updates its predictions as the scene changes.

> **0.1.0** · The cache learns during rendering. The renderer still traces the selected shadow ray. See the [version notes and limitations](VERSION.md) and the [issue tracker](https://github.com/MrMybal/CyNVC/issues).

| Reference view with the door open and 1,024 lights | Estimated visibility toward the room beyond the door |
|:---:|:---:|
| [![Reference view with the door open and 1,024 lights](assets/screenshots/gt_1024lights_door_open.png)](assets/screenshots/gt_1024lights_door_open.png) | [![Estimated visibility toward the room beyond the door](assets/screenshots/visibility_heatmap.png)](assets/screenshots/visibility_heatmap.png) |

## How the cache guides a shadow ray

For each shading point, estimate visibility for the candidate lights. Use the estimate with a positive minimum weight when sampling candidates. Trace a shadow ray toward the winner, apply the reservoir weight and feed the observed visibility back into training.

- **Moving lights.** `LightPos` encodes each light by position. Enable tracking and call `notifyLightChanged()` or `notifyLightRemoved()` as the scene evolves.
- **Grouped lights.** `LightCluster` predicts visibility for up to 64 clusters in one evaluation. Only the observed cluster supplies the training label.
- **Moving worlds.** `moveWorldBox()` keeps the overlapping part of the cache as the camera moves. `setOrigin()` lets an engine work with camera-relative coordinates.

---

## Installation

Build from source with a C++20 compiler, CMake 3.23 or newer and Ninja. On Windows, use an x64 Visual Studio developer shell. The CPU path runs without a GPU, Vulkan or Slang.

Use [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) in a sibling directory.

## Source, build and required libraries

### Build and test on CPU

Start in an empty directory. If you already have CyNNL, skip its clone and point `CYNNL_DIR` to the existing checkout.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNVC.git
cd CyNVC
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNVC_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Try the moving-door example

```sh
./build/cpu/cynvc-tests-cpu "--test-case=CPU online learning*"
```

This CPU test follows a door opening in a multi-room scene. It checks how the visibility estimate adapts and measures the variance of the sampled lighting. No pretrained file is needed.

### Integrate with your renderer

Link `cynvc::core` to call `CpuNvcSession::queryVisibility` and `trainStep`. For GPU work, link `cynvc::vk` and import `cynvc` in Slang. The multi-room scene lives in the test support code.

<details>
<summary><strong>Build the optional Vulkan backend</strong></summary>

Use a Vulkan 1.3 or newer device and driver with the features required by your chosen backend. Put `slangc` on `PATH` or set `CYNNL_SLANGC_PATH` to the executable. The commands below disable automatic compiler downloads.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNVC_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

By default the library embeds SPIR-V. Set `-DCYNVC_EMBED_SPIRV=OFF` to load shader binaries at runtime.

</details>

---

## License

CyNVC is distributed under the [MIT License](LICENSE). Keep the copyright and permission notices when redistributing the code.

### Libraries and tools

| Component · source | License · terms | Use and scope |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Neural network runtime on CPU and, optionally, Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OR MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Vulkan declarations for GPU builds. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Loads Vulkan entry points in GPU builds. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Test suites only. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compiles GPU shaders to SPIR-V at build time. |

## References and links

- [Technical reference, examples and measurements](docs/TechnicalReference.md)
- [CPU session](include/cynvc/core/cpu_session.hpp)
- [Sampling weights](include/cynvc/core/wrs.hpp)
- [Vulkan session](include/cynvc/vk/session.hpp)
- [Online learning example](tests/cpu/test_cpu_session.cpp)
- [Public Slang module](shaders/public/cynvc.slang)
- [CyNNL dependency notices](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNVC)
- [Issues](https://github.com/MrMybal/CyNVC/issues)
