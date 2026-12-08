// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/multi_room_scene.hpp"
#include "cynvc/core/wrs.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

using namespace cynvc;

TEST_CASE("Defensive visibility floor strictly prevents zero probability") {
    const float vMin = 0.05f;
    CHECK(effectiveVisibilityFromLogit(-100.0f, vMin) == doctest::Approx(vMin));
    CHECK(effectiveVisibilityFromLogit(-10.0f, vMin) == doctest::Approx(vMin));
    CHECK(effectiveVisibilityFromLogit(0.0f, vMin) == doctest::Approx(0.5f));
    CHECK(effectiveVisibilityFromLogit(10.0f, vMin) > 0.9999f);

    CHECK(guidedTargetPdf(2.5f, 0.0f, vMin) == doctest::Approx(2.5f * vMin));
    CHECK(guidedTargetPdf(2.5f, -5.0f, vMin) == doctest::Approx(2.5f * vMin));
    CHECK(guidedTargetPdf(2.5f, 0.8f, vMin) == doctest::Approx(2.5f * 0.8f));
    CHECK(guidedTargetPdf(0.0f, 1.0f, vMin) == 0.0f);
}

TEST_CASE("Strict mathematical unbiasedness: Power-Only WRS vs CyNVC-Guided WRS vs Exact GT") {
    MultiRoomSceneConfig scfg{};
    scfg.lightCount = 256;
    scfg.doorOpenness = 0.0f;
    scfg.seed = 777;
    MultiRoomScene scene(scfg);

    // Pick a representative floor point in Room 0 (0,0,0) under the 2nd-floor slab
    SurfaceHit hit{};
    hit.hit = true;
    hit.position = {2.9f, 0.001f, 3.5f};
    hit.normal = {0.0f, 1.0f, 0.0f};
    hit.albedo = {0.72f, 0.72f, 0.74f};

    const Vec3 gt = scene.evalGroundTruth(hit);
    const float gtLum = luminance(gt);
    REQUIRE(gtLum > 0.05f);

    // Precompute true visibility and unoccluded contribution per light for fast Monte-Carlo verification
    const uint32_t L = scene.lightCount();
    std::vector<Vec3> unocc(L);
    std::vector<float> unoccLum(L);
    std::vector<float> trueVis(L);
    std::vector<float> adversarialVis(L); // Intentionally wrong (inverted!) predictor to prove unbiasedness!
    std::vector<float> goodVis(L);        // Near-oracle noisy predictor

    Pcg32 noiseRng(4242u);
    for (uint32_t i = 0; i < L; ++i) {
        const auto& l = scene.lights()[i];
        unocc[i] = scene.evalUnoccludedContribution(hit, l);
        unoccLum[i] = luminance(unocc[i]);
        trueVis[i] = scene.isVisible(hit.position, hit.normal, {l.pos[0], l.pos[1], l.pos[2]}) ? 1.0f : 0.0f;
        // Adversarial: predicts 0.001 when visible and 0.99 when occluded!
        adversarialVis[i] = (trueVis[i] > 0.5f) ? 0.001f : 0.99f;
        // Good predictor: ~0.92 when visible, ~0.02 when occluded
        goodVis[i] = (trueVis[i] > 0.5f) ? (0.88f + 0.11f * noiseRng.nextFloat())
                                         : (0.005f + 0.025f * noiseRng.nextFloat());
    }

    auto runEstimator = [&](const std::vector<float>* visPred, float vMin, uint32_t numTrials,
                            uint32_t candidates, uint32_t seed) {
        Pcg32 rng(seed);
        double sumR = 0.0, sumG = 0.0, sumB = 0.0;
        double sumLum = 0.0, sumLumSq = 0.0;
        uint64_t usefulHits = 0;

        const float qPdf = 1.0f / static_cast<float>(L);
        for (uint32_t t = 0; t < numTrials; ++t) {
            WrsReservoir r{};
            for (uint32_t k = 0; k < candidates; ++k) {
                const uint32_t idx = rng.nextUint() % L;
                float targetPdf = unoccLum[idx];
                if (visPred != nullptr) {
                    targetPdf = guidedTargetPdf(targetPdf, (*visPred)[idx], vMin);
                }
                r.update(idx, targetPdf, qPdf, rng.nextFloat());
            }

            Vec3 est{};
            if (r.hasValidSample()) {
                const float vis = trueVis[r.lightIndex];
                if (vis > 0.5f) {
                    ++usefulHits;
                    est = unocc[r.lightIndex] * r.unbiasedWeight();
                }
            }
            sumR += est.x;
            sumG += est.y;
            sumB += est.z;
            const double l = static_cast<double>(luminance(est));
            sumLum += l;
            sumLumSq += l * l;
        }

        struct Stats {
            Vec3 mean;
            double variance;
            double stdErr;
            double hitRate;
        };
        const double invN = 1.0 / static_cast<double>(numTrials);
        const double meanL = sumLum * invN;
        const double varL = std::max(0.0, sumLumSq * invN - meanL * meanL);
        return Stats{
            Vec3{static_cast<float>(sumR * invN), static_cast<float>(sumG * invN), static_cast<float>(sumB * invN)},
            varL,
            std::sqrt(varL * invN),
            static_cast<double>(usefulHits) * invN
        };
    };

    constexpr uint32_t kTrials = 30000;
    constexpr uint32_t kCandidates = 32;
    constexpr float kVMin = 0.025f;

    const auto powerOnly = runEstimator(nullptr, kVMin, kTrials, kCandidates, 101u);
    const auto guidedGood = runEstimator(&goodVis, kVMin, kTrials, kCandidates, 202u);
    const auto guidedAdversarial = runEstimator(&adversarialVis, kVMin, kTrials, kCandidates, 303u);

    // Every single estimator MUST converge to the exact ground truth within 4 standard errors!
    const double tolPower = std::max(4.5 * powerOnly.stdErr, 0.015 * gtLum);
    const double tolGood  = std::max(4.5 * guidedGood.stdErr, 0.015 * gtLum);
    const double tolAdv   = std::max(4.5 * guidedAdversarial.stdErr, 0.025 * gtLum);

    CHECK(std::abs(static_cast<double>(luminance(powerOnly.mean)) - gtLum) < tolPower);
    CHECK(std::abs(static_cast<double>(luminance(guidedGood.mean)) - gtLum) < tolGood);
    CHECK(std::abs(static_cast<double>(luminance(guidedAdversarial.mean)) - gtLum) < tolAdv);

    // Per-channel RGB unbiasedness check
    CHECK(std::abs(guidedGood.mean.x - gt.x) < 0.03f * gt.x + 0.01f);
    CHECK(std::abs(guidedGood.mean.y - gt.y) < 0.03f * gt.y + 0.01f);
    CHECK(std::abs(guidedGood.mean.z - gt.z) < 0.03f * gt.z + 0.01f);

    // Guided WRS drastically reduces variance and boosts useful shadow ray hit rate!
    CHECK(guidedGood.variance < powerOnly.variance * 0.35);
    CHECK(guidedGood.hitRate > 0.70);
    CHECK(guidedGood.hitRate > powerOnly.hitRate * 2.0);
}
