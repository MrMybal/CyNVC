// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/world_frame.hpp"

#include <cmath>

namespace cynvc {

namespace {

[[nodiscard]] Vec3d toDouble(const Vec3& v) noexcept {
    return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)};
}

[[nodiscard]] bool isUsable(const Vec3d& v) noexcept {
    // Written so that NaN fails too.
    return std::abs(v.x) <= WorldFrame::kMaxCoordinate && std::abs(v.y) <= WorldFrame::kMaxCoordinate &&
           std::abs(v.z) <= WorldFrame::kMaxCoordinate;
}

} // namespace

WorldFrame::WorldFrame(const NvcConfig& cfg) noexcept
    : boxMin_(toDouble(cfg.worldMin)), reference_(boxMin_) {
    const Vec3d boxMax = toDouble(cfg.worldMax);
    extent_ = {boxMax.x - boxMin_.x, boxMax.y - boxMin_.y, boxMax.z - boxMin_.z};
}

Status WorldFrame::setOrigin(const Vec3d& origin) {
    if (!isUsable(origin)) {
        return Status::error(StatusCode::InvalidArgument, "setOrigin: the origin must be finite, at most 1e12 on each axis");
    }
    origin_ = origin;
    return Status::success();
}

Status WorldFrame::moveBox(const Vec3d& boxMin) {
    if (!isUsable(boxMin)) {
        return Status::error(StatusCode::InvalidArgument, "moveWorldBox: the corner must be finite, at most 1e12 on each axis");
    }
    boxMin_ = boxMin;
    return Status::success();
}

void WorldFrame::apply(NvcGpuParams& params) const noexcept {
    const double boxMin[3] = {boxMin_.x, boxMin_.y, boxMin_.z};
    const double origin[3] = {origin_.x, origin_.y, origin_.z};
    const double reference[3] = {reference_.x, reference_.y, reference_.z};
    const double extent[3] = {extent_.x, extent_.y, extent_.z};
    for (int a = 0; a < 3; ++a) {
        params.worldMin[a] = static_cast<float>(boxMin[a] - origin[a]);
        // From the rounded corner, so that a point of the world keeps the same coordinates whatever
        // the origin.
        const double turns = (static_cast<double>(params.worldMin[a]) + origin[a] - reference[a]) / extent[a];
        const float wrap = static_cast<float>(turns - std::floor(turns));
        params.worldWrap[a] = (wrap < 1.0f) ? wrap : 0.0f;
    }
}

} // namespace cynvc
