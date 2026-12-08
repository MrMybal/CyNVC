// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynnl/core/grad_check.hpp"
#include "cynvc/core/types.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace cynvc {

// Numerically stable logistic sigmoid: sigma(z) in [0, 1].
[[nodiscard]] float stableSigmoid(float z) noexcept;

// Defensive visibility probability guaranteed >= v_min:
//   V_eff(z) = max(sigma(z), v_min)
[[nodiscard]] float effectiveVisibilityFromLogit(float logit, float minVisibility) noexcept;

// Numerically stable binary cross-entropy on a single logit z and target y in [0, 1]:
//   L(z, y) = max(z, 0) - z * y + log(1 + exp(-|z|))
// Exact derivative: dL/dz = sigma(z) - y.
[[nodiscard]] float bceLogitsLossScalar(float logit, float target) noexcept;
[[nodiscard]] float bceLogitsGradScalar(float logit, float target) noexcept;

// Computes mean BCE loss over sampleCount samples and writes d(meanLoss)/d(logits) into dLogits.
//   - When outputDim == 1 (LightPos mode): clusterIds may be empty; every sample uses channel 0.
//   - When outputDim > 1 (LightCluster mode):
//       * If clusterIds is non-empty (size >= sampleCount), sparse masked BCE is evaluated on
//         channel c = clusterIds[i] < outputDim, and all other channels receive gradient 0.
//       * If clusterIds is empty, targets must have sampleCount * outputDim elements (dense BCE,
//         mean over N * outputDim).
// dLogits may be empty if only the scalar loss is needed.
[[nodiscard]] float computeBceLogitsLossAndGrad(std::span<const float> logits,
                                                std::span<const float> targets,
                                                std::span<const uint32_t> clusterIds,
                                                std::span<float> dLogits,
                                                uint32_t sampleCount,
                                                uint32_t outputDim) noexcept;

// Central finite-difference verification of BCE logits gradient (supports both LightPos and
// sparse/dense LightCluster modes).
[[nodiscard]] cynnl::GradCheckReport checkBceLogitsGradient(std::span<const float> logits,
                                                            std::span<const float> targets,
                                                            std::span<const uint32_t> clusterIds,
                                                            uint32_t sampleCount,
                                                            uint32_t outputDim,
                                                            const cynnl::GradCheckOptions& opt = {});

// Computes Brier score, BCE, binary accuracy, TPR/FPR, and exact ROC-AUC on probabilities in [0, 1].
[[nodiscard]] VisibilityMetrics computeVisibilityMetrics(std::span<const float> predictedProbs,
                                                         std::span<const float> groundTruthVis);

} // namespace cynvc
