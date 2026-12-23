# CyNVC 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md) · [MIT](LICENSE)

The [CMake project](CMakeLists.txt) declares source version **0.1.0**. The notes below cover the current source tree.

## Changes since the initial implementation

- The host can report lights that move, appear or disappear. Changed lights temporarily get a higher sampling floor so the network can observe them again.
- The world box can follow the camera, with double-precision origin updates for large worlds.
- CPU queries and training reuse memory. Indirect GPU passes follow the active count, and cooperative-vector evaluation supports up to 64 clusters.
- The library shares the CyNNL 0.4.2 import. The multi-room demo and its renderer are isolated in the test support targets.

## Integration limits

Newly exposed regions can retain old predictions until new samples arrive. Check `insideWorldBox()` before a query or a training update. Outside the box the cache returns the nearest boundary prediction, which may be unrelated to the actual light path.

See the [technical reference](docs/TechnicalReference.md) for examples and the [issue tracker](https://github.com/MrMybal/CyNVC/issues) for current reports.
