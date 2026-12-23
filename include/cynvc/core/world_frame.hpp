// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynvc/core/config.hpp"
#include "cynvc/core/types.hpp"

namespace cynvc {

// Where the box covered by the network is, and what the positions given to a session are relative to.
//
// The box is addressed like a torus: a point of the world keeps its coordinates in the hash grids when
// the box moves, as long as it stays inside. What was learned there stays valid; only the cells that
// leave the box on one side are given to the places that enter it on the other. Around the point where
// the box was created, the coordinates are those of a box that cannot move, bit for bit.
class WorldFrame {
public:
    static constexpr double kMaxCoordinate = 1e12; // a double still has steps of 0.1 mm there

    WorldFrame() = default;
    explicit WorldFrame(const NvcConfig& cfg) noexcept;

    // Both refuse a value that is not finite or beyond kMaxCoordinate, and then change nothing.
    Status setOrigin(const Vec3d& origin);
    Status moveBox(const Vec3d& boxMin);

    [[nodiscard]] const Vec3d& origin() const noexcept { return origin_; }
    [[nodiscard]] const Vec3d& boxMin() const noexcept { return boxMin_; }

    // Writes worldMin (relative to the origin) and worldWrap.
    void apply(NvcGpuParams& params) const noexcept;

private:
    Vec3d origin_{};
    Vec3d boxMin_{};
    Vec3d reference_{};            // boxMin at creation, where the wrap is 0
    Vec3d extent_{1.0, 1.0, 1.0};
};

} // namespace cynvc
