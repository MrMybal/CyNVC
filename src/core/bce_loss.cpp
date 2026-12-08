// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/bce_loss.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <vector>

namespace cynvc {

float stableSigmoid(float z) noexcept {
    if (!std::isfinite(z)) {
        return (z > 0.0f) ? 1.0f : 0.0f;
    }
    if (z >= 0.0f) {
        const float e = std::exp(-z);
        return 1.0f / (1.0f + e);
    }
    const float e = std::exp(z);
    return e / (1.0f + e);
}

float effectiveVisibilityFromLogit(float logit, float minVisibility) noexcept {
    const float p = stableSigmoid(logit);
    return std::clamp(std::max(p, minVisibility), 0.0f, 1.0f);
}

float bceLogitsLossScalar(float logit, float target) noexcept {
    const float y = std::clamp(target, 0.0f, 1.0f);
    const float maxZ0 = std::max(logit, 0.0f);
    const float absZ = std::abs(logit);
    // Exact overflow-free form: max(z, 0) - z*y + log1p(exp(-|z|))
    return maxZ0 - logit * y + std::log1p(std::exp(-absZ));
}

float bceLogitsGradScalar(float logit, float target) noexcept {
    const float y = std::clamp(target, 0.0f, 1.0f);
    return stableSigmoid(logit) - y;
}

float computeBceLogitsLossAndGrad(std::span<const float> logits,
                                  std::span<const float> targets,
                                  std::span<const uint32_t> clusterIds,
                                  std::span<float> dLogits,
                                  uint32_t sampleCount,
                                  uint32_t outputDim) noexcept {
    if (sampleCount == 0u || outputDim == 0u) {
        return 0.0f;
    }

    const bool writeGrad = !dLogits.empty();
    if (writeGrad) {
        std::fill_n(dLogits.data(), static_cast<size_t>(sampleCount) * outputDim, 0.0f);
    }

    const bool sparseCluster = (outputDim > 1u && !clusterIds.empty());

    double lossSum = 0.0;
    if (outputDim == 1u) {
        const float invN = static_cast<float>(1.0 / static_cast<double>(sampleCount));
        for (uint32_t i = 0; i < sampleCount; ++i) {
            const float z = logits[i];
            const float y = targets[i];
            lossSum += static_cast<double>(bceLogitsLossScalar(z, y));
            if (writeGrad) {
                dLogits[i] = bceLogitsGradScalar(z, y) * invN;
            }
        }
        return static_cast<float>(lossSum / static_cast<double>(sampleCount));
    }

    if (sparseCluster) {
        const float invN = static_cast<float>(1.0 / static_cast<double>(sampleCount));
        for (uint32_t i = 0; i < sampleCount; ++i) {
            const uint32_t c = clusterIds[i];
            if (c >= outputDim) {
                continue;
            }
            const size_t idx = static_cast<size_t>(i) * outputDim + c;
            const float z = logits[idx];
            const float y = targets[i];
            lossSum += static_cast<double>(bceLogitsLossScalar(z, y));
            if (writeGrad) {
                dLogits[idx] = bceLogitsGradScalar(z, y) * invN;
            }
        }
        return static_cast<float>(lossSum / static_cast<double>(sampleCount));
    }

    // Dense multi-output BCE (mean over N * outputDim)
    const size_t total = static_cast<size_t>(sampleCount) * outputDim;
    const float invTotal = static_cast<float>(1.0 / static_cast<double>(total));
    for (size_t idx = 0; idx < total; ++idx) {
        const float z = logits[idx];
        const float y = targets[idx];
        lossSum += static_cast<double>(bceLogitsLossScalar(z, y));
        if (writeGrad) {
            dLogits[idx] = bceLogitsGradScalar(z, y) * invTotal;
        }
    }
    return static_cast<float>(lossSum / static_cast<double>(total));
}

cynnl::GradCheckReport checkBceLogitsGradient(std::span<const float> logits,
                                              std::span<const float> targets,
                                              std::span<const uint32_t> clusterIds,
                                              uint32_t sampleCount,
                                              uint32_t outputDim,
                                              const cynnl::GradCheckOptions& opt) {
    cynnl::GradCheckReport rep{};
    const size_t total = static_cast<size_t>(sampleCount) * outputDim;
    if (total == 0 || opt.maxIndicesToCheck == 0 || logits.size() < total) {
        rep.passed = false;
        rep.detail = "nothing checked (empty input or maxIndicesToCheck == 0)";
        return rep;
    }

    std::vector<float> analytical(total, 0.0f);
    (void)computeBceLogitsLossAndGrad(logits, targets, clusterIds, analytical, sampleCount, outputDim);

    std::vector<float> perturbed(logits.begin(), logits.begin() + static_cast<std::ptrdiff_t>(total));

    // Check every index up to maxIndicesToCheck (strided deterministically if larger)
    const size_t count = std::min<size_t>(total, opt.maxIndicesToCheck);
    const double eps = static_cast<double>(opt.eps);

    bool allPass = true;
    for (size_t k = 0; k < count; ++k) {
        const size_t idx = (count == total) ? k : ((k * total) / count);
        const float orig = perturbed[idx];

        perturbed[idx] = static_cast<float>(static_cast<double>(orig) + eps);
        const double lp = static_cast<double>(
            computeBceLogitsLossAndGrad(perturbed, targets, clusterIds, {}, sampleCount, outputDim));

        perturbed[idx] = static_cast<float>(static_cast<double>(orig) - eps);
        const double lm = static_cast<double>(
            computeBceLogitsLossAndGrad(perturbed, targets, clusterIds, {}, sampleCount, outputDim));

        perturbed[idx] = orig;

        const double num = (lp - lm) / (2.0 * eps);
        const double ana = static_cast<double>(analytical[idx]);
        const double absErr = std::abs(ana - num);
        const double denom = std::max(std::abs(ana), std::abs(num));
        const double relErr = (denom > 1e-12) ? (absErr / denom) : 0.0;

        if (absErr > rep.maxAbsError) {
            rep.maxAbsError = absErr;
            rep.worstIndex = idx;
            rep.worstAnalytical = ana;
            rep.worstNumerical = num;
        }
        if (relErr > rep.maxRelError) {
            rep.maxRelError = relErr;
        }
        if (absErr > opt.absTol + opt.relTol * denom || !std::isfinite(ana) || !std::isfinite(num)) {
            allPass = false;
        }
        rep.checkedCount++;
    }

    rep.passed = allPass && rep.checkedCount > 0;
    std::ostringstream oss;
    oss << "checked=" << rep.checkedCount
        << " maxAbsErr=" << rep.maxAbsError
        << " maxRelErr=" << rep.maxRelError
        << " worstIdx=" << rep.worstIndex
        << " (ana=" << rep.worstAnalytical << ", num=" << rep.worstNumerical << ")";
    rep.detail = oss.str();
    return rep;
}

VisibilityMetrics computeVisibilityMetrics(std::span<const float> predictedProbs,
                                           std::span<const float> groundTruthVis) {
    VisibilityMetrics m{};
    const size_t n = std::min(predictedProbs.size(), groundTruthVis.size());
    if (n == 0) {
        return m;
    }

    double brierSum = 0.0;
    double bceSum = 0.0;
    uint64_t correct = 0;
    uint64_t tp = 0;
    uint64_t fp = 0;
    uint64_t pos = 0;
    uint64_t neg = 0;

    std::vector<std::pair<float, bool>> pairs;
    pairs.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        const float p = std::clamp(predictedProbs[i], 0.0f, 1.0f);
        const float y = std::clamp(groundTruthVis[i], 0.0f, 1.0f);
        const bool yBin = (y >= 0.5f);
        const bool pBin = (p >= 0.5f);

        const double diff = static_cast<double>(p) - static_cast<double>(y);
        brierSum += diff * diff;

        const double pc = std::clamp(static_cast<double>(p), 1e-6, 1.0 - 1e-6);
        bceSum += -(static_cast<double>(y) * std::log(pc) + (1.0 - static_cast<double>(y)) * std::log(1.0 - pc));

        if (yBin == pBin) {
            ++correct;
        }
        if (yBin) {
            ++pos;
            if (pBin) {
                ++tp;
            }
        } else {
            ++neg;
            if (pBin) {
                ++fp;
            }
        }
        pairs.emplace_back(p, yBin);
    }

    m.sampleCount = n;
    m.brierScore = brierSum / static_cast<double>(n);
    m.bceLoss = bceSum / static_cast<double>(n);
    m.accuracy = static_cast<double>(correct) / static_cast<double>(n);
    m.truePositiveRate = (pos > 0) ? (static_cast<double>(tp) / static_cast<double>(pos)) : 0.0;
    m.falsePositiveRate = (neg > 0) ? (static_cast<double>(fp) / static_cast<double>(neg)) : 0.0;

    // Exact ROC-AUC via Mann-Whitney U / tie-averaged ranks
    if (pos == 0 || neg == 0) {
        m.rocAuc = 0.5;
        return m;
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    double rankSumPos = 0.0;
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && pairs[j].first == pairs[i].first) {
            ++j;
        }
        // Average 1-based rank over [i, j)
        const double avgRank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
        for (size_t k = i; k < j; ++k) {
            if (pairs[k].second) {
                rankSumPos += avgRank;
            }
        }
        i = j;
    }
    const double uStat = rankSumPos - 0.5 * static_cast<double>(pos) * static_cast<double>(pos + 1);
    m.rocAuc = uStat / (static_cast<double>(pos) * static_cast<double>(neg));
    return m;
}

} // namespace cynvc
