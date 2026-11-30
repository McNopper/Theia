#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <slang-math/slang-math.hpp>
#include <string>
#include <vector>

#include "harmonia/utils/Rng.hpp"

namespace {

constexpr float kPi = 3.14159265359F;
constexpr float kInvPi = 0.31830988618F;

std::uint32_t sampleCdf1D(const std::vector<float>& cdf, std::uint32_t base, std::uint32_t n, float r) {
    std::uint32_t lo = 0U;
    std::uint32_t hi = n - 1U;
    while (lo < hi) {
        const std::uint32_t mid = (lo + hi) >> 1U;
        if (cdf[base + mid + 1U] <= r) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

sm::float3 sampleEnvImportanceDir(const std::vector<float>& marginalCdf,
                                  const std::vector<float>& conditionalCdf,
                                  std::uint32_t W,
                                  std::uint32_t H,
                                  sm::float2 xi,
                                  float& pdfOmega) {
    const std::uint32_t row = sampleCdf1D(marginalCdf, 0U, H, xi.x);
    const std::uint32_t col = sampleCdf1D(conditionalCdf, row * (W + 1U), W, xi.y);

    const float rowLo = marginalCdf[row];
    const float rowHi = marginalCdf[row + 1U];
    const float tRow = (rowHi > rowLo) ? sm::saturate((xi.x - rowLo) / (rowHi - rowLo)) : 0.5F;

    const std::uint32_t cBase = row * (W + 1U);
    const float colLo = conditionalCdf[cBase + col];
    const float colHi = conditionalCdf[cBase + col + 1U];
    const float tCol = (colHi > colLo) ? sm::saturate((xi.y - colLo) / (colHi - colLo)) : 0.5F;

    const float uFrac = (static_cast<float>(col) + tCol) / static_cast<float>(W);
    const float vFrac = (static_cast<float>(row) + tRow) / static_cast<float>(H);
    const float pRow = rowHi - rowLo;
    const float pCol = colHi - colLo;
    const float theta = kPi * vFrac;
    const float sinTheta = std::max(std::sin(theta), 1.0e-5F);
    pdfOmega = (pRow * pCol * static_cast<float>(W) * static_cast<float>(H)) / (2.0F * kPi * kPi * sinTheta);

    const float phi = 2.0F * kPi * (uFrac - 0.5F);
    sm::float3 dir;
    dir.y = std::cos(theta);
    dir.x = sinTheta * std::cos(phi);
    dir.z = sinTheta * std::sin(phi);
    return sm::normalize(dir);
}

float evalEnvImportancePdfDir(const std::vector<float>& marginalCdf,
                              const std::vector<float>& conditionalCdf,
                              std::uint32_t W,
                              std::uint32_t H,
                              sm::float3 dir) {
    const sm::float3 d = sm::normalize(dir);
    const float u = std::atan2(d.z, d.x) * (0.5F * kInvPi) + 0.5F;
    const float v = std::acos(std::clamp(d.y, -1.0F, 1.0F)) * kInvPi;

    const std::uint32_t col = std::min(static_cast<std::uint32_t>(u * static_cast<float>(W)), W - 1U);
    const std::uint32_t row = std::min(static_cast<std::uint32_t>(v * static_cast<float>(H)), H - 1U);

    const float pRow = marginalCdf[row + 1U] - marginalCdf[row];
    const float pCol = conditionalCdf[row * (W + 1U) + col + 1U] - conditionalCdf[row * (W + 1U) + col];
    const float theta = kPi * v; // exact theta from direction, not bin centre
    const float sinTheta = std::max(std::sin(theta), 1.0e-5F);
    return (pRow * pCol * static_cast<float>(W) * static_cast<float>(H)) / (2.0F * kPi * kPi * sinTheta);
}

float balanceHeuristic(float pA, float pB) {
    const float a = std::isfinite(pA) ? std::max(pA, 0.0F) : 0.0F;
    const float b = std::isfinite(pB) ? std::max(pB, 0.0F) : 0.0F;
    const float d = a + b;
    return d > 0.0F ? a / d : 0.0F;
}

} // namespace

TEST(TheiaEnvSamplingContract, DeterministicReplayProducesStableSequence) {
    constexpr std::uint32_t W = 4U;
    constexpr std::uint32_t H = 2U;
    const std::vector<float> marginal{0.0F, 0.5F, 1.0F};
    const std::vector<float> conditional{
        0.0F,
        0.25F,
        0.5F,
        0.75F,
        1.0F,
        0.0F,
        0.25F,
        0.5F,
        0.75F,
        1.0F,
    };

    std::uint32_t s0 = harmonia::utils::Rng::composeSeed({19U, 7U}, 3U, 2U, 123U);
    std::uint32_t s1 = harmonia::utils::Rng::composeSeed({19U, 7U}, 3U, 2U, 123U);

    for (std::size_t i = 0; i < 32; ++i) {
        float p0 = 0.0F;
        float p1 = 0.0F;
        const sm::float3 d0 =
            sampleEnvImportanceDir(marginal, conditional, W, H, harmonia::utils::Rng::nextFloat2(s0), p0);
        const sm::float3 d1 =
            sampleEnvImportanceDir(marginal, conditional, W, H, harmonia::utils::Rng::nextFloat2(s1), p1);
        EXPECT_NEAR(d0.x, d1.x, 1.0e-6F);
        EXPECT_NEAR(d0.y, d1.y, 1.0e-6F);
        EXPECT_NEAR(d0.z, d1.z, 1.0e-6F);
        EXPECT_NEAR(p0, p1, 1.0e-6F);
        EXPECT_TRUE(std::isfinite(p0));
        EXPECT_GT(p0, 0.0F);
    }
}

TEST(TheiaEnvSamplingContract, PdfEvaluationMatchesSampledDirections) {
    constexpr std::uint32_t W = 8U;
    constexpr std::uint32_t H = 4U;
    const std::vector<float> marginal{0.0F, 0.1F, 0.35F, 0.7F, 1.0F};
    std::vector<float> conditional;
    conditional.reserve(static_cast<std::size_t>(H) * (W + 1U));
    for (std::uint32_t row = 0U; row < H; ++row) {
        conditional.push_back(0.0F);
        for (std::uint32_t col = 0U; col < W; ++col) {
            conditional.push_back(static_cast<float>(col + 1U) / static_cast<float>(W));
        }
    }

    std::uint32_t state = harmonia::utils::Rng::composeSeed({3U, 5U}, 2U, 1U, 77U);
    for (std::size_t i = 0; i < 64; ++i) {
        float sampledPdf = 0.0F;
        const sm::float3 dir =
            sampleEnvImportanceDir(marginal, conditional, W, H, harmonia::utils::Rng::nextFloat2(state), sampledPdf);
        const float evalPdf = evalEnvImportancePdfDir(marginal, conditional, W, H, dir);
        EXPECT_TRUE(std::isfinite(sampledPdf));
        EXPECT_TRUE(std::isfinite(evalPdf));
        EXPECT_GT(sampledPdf, 0.0F);
        EXPECT_GT(evalPdf, 0.0F);
        const float ratio = evalPdf / sampledPdf;
        EXPECT_GT(ratio, 0.1F);
        EXPECT_LT(ratio, 10.0F);
    }
}

TEST(TheiaEnvSamplingContract, BalanceHeuristicIsBoundedAndSymmetric) {
    const float a = balanceHeuristic(0.8F, 0.2F);
    const float b = balanceHeuristic(0.2F, 0.8F);
    EXPECT_GE(a, 0.0F);
    EXPECT_LE(a, 1.0F);
    EXPECT_GE(b, 0.0F);
    EXPECT_LE(b, 1.0F);
    EXPECT_NEAR(a + b, 1.0F, 1.0e-6F);
    EXPECT_FLOAT_EQ(balanceHeuristic(0.0F, 0.0F), 0.0F);
}

TEST(TheiaEnvSamplingContract, PrimaryEnvironmentPathSharesDisabledReservoirOwnership) {
    const std::filesystem::path path = std::filesystem::path(THEIA_SOURCE_DIR) / "shaders" / "gi.comp.slang";
    std::ifstream input(path);
    ASSERT_TRUE(input.is_open()) << path;
    const std::string source{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};

    // Both the classic walk and the full-PT primary-only helper must make the same
    // ownership decision. Otherwise a valid path reservoir combined with an inactive
    // DI reservoir still drops IBL-only primary environment NEE.
    const std::size_t definition = source.find("bool primaryPathOwnsEnvironmentNee(");
    ASSERT_NE(definition, std::string::npos);
    const std::size_t open = source.find('{', definition);
    ASSERT_NE(open, std::string::npos);
    const std::size_t close = source.find('}', open);
    ASSERT_NE(close, std::string::npos);
    const std::string body = source.substr(open, close - open);
    EXPECT_NE(body.find("emissiveCount > 0u"), std::string::npos) << body;
    EXPECT_NE(body.find("directReservoirActive == 0u"), std::string::npos) << body;
    EXPECT_NE(body.find("||"), std::string::npos) << body;

    const std::string call = "primaryPathOwnsEnvironmentNee(emissiveTriangleCount, restirDiEnabled)";
    std::size_t count = 0;
    std::size_t position = 0;
    while ((position = source.find(call, position)) != std::string::npos) {
        ++count;
        position += call.size();
    }
    EXPECT_EQ(count, 2U) << "classic core and primaryEnvNeeOnly must share the predicate";

    const std::size_t classic = source.find("bool estimateGiSampleCore(");
    const std::size_t primaryOnly = source.find("float3 primaryEnvNeeOnly(");
    ASSERT_NE(classic, std::string::npos);
    ASSERT_NE(primaryOnly, std::string::npos);
    const std::size_t classicCall = source.find(call, classic);
    ASSERT_NE(classicCall, std::string::npos);
    EXPECT_LT(classicCall, primaryOnly);
    const std::size_t primaryOnlyCall = source.find(call, classicCall + call.size());
    ASSERT_NE(primaryOnlyCall, std::string::npos);
    EXPECT_GT(primaryOnlyCall, primaryOnly);
}
