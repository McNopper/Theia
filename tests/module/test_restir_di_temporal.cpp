// Focused diagnostic-switch contracts: CLI -> Application -> GiPass -> Slang.
// No Vulkan device is needed by these tests; the production shader build checks
// that the gated source compiles for all three GI entry points.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <memory>
#include <string>

#include "demo/Application.hpp"
#include "demo/RestirDiCli.hpp"
#include "theia/gi/GiPass.hpp"

namespace theia {

struct ApplicationRestirDiTemporalTestPeer {
    static GiPass::FrameParams buildFrameParams(Application& app) {
        if (!app.m_renderer) {
            app.m_renderer = std::make_unique<ForwardRenderer>();
        }
        return app.buildGiFrameParams(sm::float4x4{1.0F}, sm::float4x4{1.0F});
    }
};

struct GiPassRestirDiTemporalTestPeer {
    static std::uint32_t pushValue(bool enabled) {
        GiPass::FrameParams params{};
        params.useRestirDiTemporal = enabled;
        return GiPass::restirDiTemporalPushValue(params);
    }

    static constexpr std::size_t pushSize() noexcept { return sizeof(GiPass::GiPushConstants); }

    static constexpr std::size_t temporalOffset() noexcept {
        return offsetof(GiPass::GiPushConstants, restirDiTemporalEnabled);
    }
};

} // namespace theia

namespace {

std::size_t occurrenceCount(const std::string& text, const std::string& needle) {
    std::size_t count = 0;
    std::size_t position = 0;
    while ((position = text.find(needle, position)) != std::string::npos) {
        ++count;
        position += needle.size();
    }
    return count;
}

std::size_t matchingBrace(const std::string& text, std::size_t open) {
    if (open == std::string::npos || text[open] != '{') {
        return std::string::npos;
    }
    std::size_t depth = 0;
    for (std::size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') {
            ++depth;
        } else if (text[i] == '}' && --depth == 0) {
            return i;
        }
    }
    return std::string::npos;
}

} // namespace

TEST(TheiaRestirDiTemporalCli, TemporalMergeDefaultsOnAtEveryConfigurationLevel) {
    const theia::RestirDiCliOptions cli{};
    const theia::GiPass::FrameParams frame{};

    EXPECT_TRUE(cli.restirDiEnabled);
    EXPECT_TRUE(cli.restirDiTemporalEnabled);
    EXPECT_TRUE(frame.useRestirDiTemporal);
}

TEST(TheiaRestirDiTemporalCli, DisableFlagLeavesTheDirectLightReservoirEnabled) {
    theia::RestirDiCliOptions options{};

    EXPECT_TRUE(theia::applyRestirDiCliArg("--no-restir-di-temporal", options));
    EXPECT_TRUE(options.restirDiEnabled);
    EXPECT_FALSE(options.restirDiTemporalEnabled);
}

TEST(TheiaRestirDiTemporalCli, ExistingDisableFlagAndUnrelatedArgumentsKeepTheirMeaning) {
    theia::RestirDiCliOptions options{};
    EXPECT_TRUE(theia::applyRestirDiCliArg("--no-restir-di", options));
    EXPECT_FALSE(options.restirDiEnabled);
    EXPECT_TRUE(options.restirDiTemporalEnabled);

    const theia::RestirDiCliOptions before = options;
    EXPECT_FALSE(theia::applyRestirDiCliArg("--no-restir-pt", options));
    EXPECT_EQ(options.restirDiEnabled, before.restirDiEnabled);
    EXPECT_EQ(options.restirDiTemporalEnabled, before.restirDiTemporalEnabled);
}

TEST(TheiaRestirDiTemporalHost, ApplicationForwardsOnlyTheTemporalSetting) {
    theia::Application app;
    const auto before = theia::ApplicationRestirDiTemporalTestPeer::buildFrameParams(app);
    ASSERT_TRUE(before.useRestirDiTemporal);

    app.setRestirDiTemporalEnabled(false);
    const auto after = theia::ApplicationRestirDiTemporalTestPeer::buildFrameParams(app);

    EXPECT_FALSE(after.useRestirDiTemporal);
    EXPECT_EQ(after.useRestirDi, before.useRestirDi);
    EXPECT_EQ(after.useRestirPt, before.useRestirPt);
    EXPECT_EQ(after.useRestirPtPath, before.useRestirPtPath);
    EXPECT_EQ(after.reconnectShiftEnabled, before.reconnectShiftEnabled);
    EXPECT_EQ(after.biasCorrectionMode, before.biasCorrectionMode);
    EXPECT_EQ(after.motionVectorView, before.motionVectorView);
    EXPECT_EQ(after.hasEnvMap, before.hasEnvMap);
}

TEST(TheiaRestirDiTemporalHost, PushConstantReusesTheUnusedMotionWord) {
    EXPECT_EQ(theia::GiPassRestirDiTemporalTestPeer::pushSize(), 256U);
    EXPECT_EQ(theia::GiPassRestirDiTemporalTestPeer::temporalOffset(), 212U);
    EXPECT_EQ(theia::GiPassRestirDiTemporalTestPeer::pushValue(true), 1U);
    EXPECT_EQ(theia::GiPassRestirDiTemporalTestPeer::pushValue(false), 0U);
}

TEST(TheiaRestirDiTemporalShader, FlagGatesOnlyTheTemporalMergeBlock) {
    const std::filesystem::path path = std::filesystem::path(THEIA_SOURCE_DIR) / "shaders" / "gi.comp.slang";
    std::ifstream input(path);
    ASSERT_TRUE(input.is_open()) << path;
    const std::string source{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};

    ASSERT_EQ(source.find("restirHasMotion"), std::string::npos);
    ASSERT_EQ(occurrenceCount(source, "restirDiTemporalEnabled"), 2U)
        << "one push-constant declaration and one temporal gate; no other shader semantics may consume it";

    const std::size_t function = source.find("float4 restirDiDirect(");
    const std::size_t functionEnd = source.find("/// One independent GI estimate", function);
    const std::size_t initial = source.find("for (uint i = 0u; i < kRestirInitialCandidates; ++i)", function);
    const std::size_t temporal = source.find("Temporal reuse: reproject via prevViewProj", function);
    const std::size_t gate = source.find("if (restirDiTemporalEnabled != 0u) {", temporal);
    const std::size_t gateClose = matchingBrace(source, source.find('{', gate));
    const std::size_t spatial = source.find("Spatial reuse (Bitterli 2020 Alg. 5", function);
    const std::size_t normalization = source.find("r.W = r.w_sum / max(float(r.M) * fe.p_hat", function);
    const std::size_t primaryEnvNee = source.find("float3 primaryEnvNee", functionEnd);

    ASSERT_NE(function, std::string::npos);
    ASSERT_NE(functionEnd, std::string::npos);
    ASSERT_NE(initial, std::string::npos);
    ASSERT_NE(temporal, std::string::npos);
    ASSERT_NE(gate, std::string::npos);
    ASSERT_NE(gateClose, std::string::npos);
    ASSERT_NE(spatial, std::string::npos);
    ASSERT_NE(normalization, std::string::npos);
    ASSERT_NE(primaryEnvNee, std::string::npos);

    EXPECT_LT(initial, temporal) << "initial-candidate RIS stays outside the gate";
    EXPECT_LT(gateClose, spatial) << "the gate ends before spatial reuse";
    EXPECT_LT(spatial, normalization) << "final normalization remains after both merge stages";
    EXPECT_LT(functionEnd, primaryEnvNee) << "primary environment NEE is outside restirDiDirect";
}
