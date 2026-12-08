// Copyright (c) 2026 CyNVC Contributors
// SPDX-License-Identifier: MIT

#include "cynvc/core/bce_loss.hpp"
#include "cynvc/core/cpu_session.hpp"
#include "cynvc/core/wrs.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <vector>

using namespace cynvc;

TEST_CASE("BCE logits numerical stability and non-saturating gradient") {
    const float extremeLogits[] = {-80.0f, -25.0f, -5.0f, 0.0f, 5.0f, 25.0f, 80.0f};
    for (float z : extremeLogits) {
        const float s = stableSigmoid(z);
        CHECK(std::isfinite(s));
        CHECK(s >= 0.0f);
        CHECK(s <= 1.0f);

        for (float y : {0.0f, 0.25f, 1.0f}) {
            const float loss = bceLogitsLossScalar(z, y);
            const float grad = bceLogitsGradScalar(z, y);
            CHECK(std::isfinite(loss));
            CHECK(loss >= 0.0f);
            CHECK(std::isfinite(grad));
            CHECK(grad >= -1.0001f);
            CHECK(grad <= 1.0001f);
        }
    }

    // Critical property for dynamic doors: wrong confident prediction z = -20 with y = 1
    // still produces a strong gradient of -1.0 (zero vanishing gradient!).
    CHECK(bceLogitsGradScalar(-20.0f, 1.0f) == doctest::Approx(-1.0f).epsilon(1e-5f));
    CHECK(bceLogitsGradScalar(20.0f, 0.0f) == doctest::Approx(1.0f).epsilon(1e-5f));
    CHECK(bceLogitsLossScalar(0.0f, 0.0f) == doctest::Approx(std::log(2.0f)).epsilon(1e-5f));
    CHECK(bceLogitsLossScalar(0.0f, 1.0f) == doctest::Approx(std::log(2.0f)).epsilon(1e-5f));
}

TEST_CASE("BCE logits finite-difference gradient check (LightPos & LightCluster)") {
    Pcg32 rng(12345u);
    cynnl::GradCheckOptions opt{};
    opt.eps = 1e-3f;
    opt.absTol = 1e-4;
    opt.relTol = 2e-3;

    SUBCASE("Scalar LightPos mode (outputDim = 1)") {
        constexpr uint32_t kN = 32;
        std::vector<float> logits(kN);
        std::vector<float> targets(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            logits[i] = -4.0f + 8.0f * rng.nextFloat();
            targets[i] = (rng.nextFloat() > 0.5f) ? 1.0f : 0.0f;
        }
        auto rep = checkBceLogitsGradient(logits, targets, {}, kN, 1u, opt);
        INFO(rep.detail);
        CHECK(rep.passed);
        CHECK(rep.checkedCount == kN);
    }

    SUBCASE("Sparse masked LightCluster mode (outputDim = 16)") {
        constexpr uint32_t kN = 16;
        constexpr uint32_t kM = 16;
        std::vector<float> logits(kN * kM);
        std::vector<float> targets(kN);
        std::vector<uint32_t> clusters(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            targets[i] = (rng.nextFloat() > 0.5f) ? 1.0f : 0.0f;
            clusters[i] = i % kM;
            for (uint32_t c = 0; c < kM; ++c) {
                logits[i * kM + c] = -3.0f + 6.0f * rng.nextFloat();
            }
        }
        auto rep = checkBceLogitsGradient(logits, targets, clusters, kN, kM, opt);
        INFO(rep.detail);
        CHECK(rep.passed);
        CHECK(rep.checkedCount == kN * kM);
    }

    SUBCASE("Dense multi-output BCE mode (outputDim = 8)") {
        constexpr uint32_t kN = 12;
        constexpr uint32_t kM = 8;
        std::vector<float> logits(kN * kM);
        std::vector<float> targets(kN * kM);
        for (size_t i = 0; i < kN * kM; ++i) {
            logits[i] = -3.0f + 6.0f * rng.nextFloat();
            targets[i] = (rng.nextFloat() > 0.5f) ? 1.0f : 0.0f;
        }
        auto rep = checkBceLogitsGradient(logits, targets, {}, kN, kM, opt);
        INFO(rep.detail);
        CHECK(rep.passed);
        CHECK(rep.checkedCount == kN * kM);
    }
}

TEST_CASE("End-to-end CpuNvcSession finite-difference gradient check") {
    Pcg32 rng(9876u);
    std::vector<NvcTrainSample> samples(16);
    for (uint32_t i = 0; i < samples.size(); ++i) {
        samples[i].shadingPos[0] = 1.0f + 14.0f * rng.nextFloat();
        samples[i].shadingPos[1] = 0.5f + 3.0f * rng.nextFloat();
        samples[i].shadingPos[2] = 0.5f + 7.0f * rng.nextFloat();
        samples[i].lightPos[0] = 1.0f + 14.0f * rng.nextFloat();
        samples[i].lightPos[1] = 0.5f + 3.0f * rng.nextFloat();
        samples[i].lightPos[2] = 0.5f + 7.0f * rng.nextFloat();
        samples[i].clusterId = i % 16u;
        samples[i].visibility = (i % 3u == 0u) ? 1.0f : 0.0f;
    }

    cynnl::GradCheckOptions opt{};
    opt.eps = 1e-4f;
    opt.absTol = 2e-3;
    opt.relTol = 3e-2;
    opt.maxIndicesToCheck = 96;

    // Run 1 tiny warmup step so biases and ReLU pre-activations move cleanly away from exact 0 kinks
    auto runCheck = [&](const NvcConfig& cfg) {
        auto sessRes = CpuNvcSession::create(cfg);
        REQUIRE(sessRes.ok());
        REQUIRE(sessRes.value().trainStep(samples).ok());

        auto repMlp = sessRes.value().checkEndToEndGradient(samples, false, opt);
        INFO(repMlp.detail);
        CHECK(repMlp.passed);

        auto repEnc = sessRes.value().checkEndToEndGradient(samples, true, opt);
        INFO(repEnc.detail);
        CHECK(repEnc.passed);
    };

    SUBCASE("LightPos DirDist (Balanced): MLP weights & HashGrid3D encoding params") {
        runCheck(NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightPos));
    }

    SUBCASE("LightPos DualHashGrid (Lite): MLP weights & Dual HashGrid3D encoding params") {
        auto cfg = NvcConfig::fromPreset(NvcPreset::Lite, EncodingMode::LightPos);
        cfg.lightPosFeature = LightPosFeature::DualHashGrid;
        runCheck(cfg);
    }

    SUBCASE("LightCluster (Balanced, 16 clusters): sparse masked BCE end-to-end") {
        runCheck(NvcConfig::fromPreset(NvcPreset::Balanced, EncodingMode::LightCluster, 16u));
    }
}
