#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <optional>
#include <string>

#include "demo/FaultDiagnostics.hpp"
#include "fixtures/VulkanTestFixture.hpp"
#include "harmonia/core/Env.hpp"

namespace {

[[nodiscard]] bool parseIsolation(const char* raw) {
    return theia::faultStageIsolationEnabled(raw == nullptr ? std::nullopt : std::optional<std::string>(raw));
}

struct IsolationToggle {
    std::optional<std::string> previous = harmonia::core::getEnvString("THEIA_FAULT_STAGE_ISOLATION");
    IsolationToggle() {
#ifdef _WIN32
        result = _putenv_s("THEIA_FAULT_STAGE_ISOLATION", "1");
#else
        result = setenv("THEIA_FAULT_STAGE_ISOLATION", "1", 1);
#endif
    }
    ~IsolationToggle() {
#ifdef _WIN32
        static_cast<void>(_putenv_s("THEIA_FAULT_STAGE_ISOLATION", previous ? previous->c_str() : ""));
#else
        if (previous) {
            static_cast<void>(setenv("THEIA_FAULT_STAGE_ISOLATION", previous->c_str(), 1));
        } else {
            static_cast<void>(unsetenv("THEIA_FAULT_STAGE_ISOLATION"));
        }
#endif
    }
    int result = 0;
};

} // namespace

TEST(TheiaFaultStageContract, OnlyExactOneOptsIn) {
    EXPECT_FALSE(parseIsolation(nullptr));
    EXPECT_FALSE(parseIsolation("0"));
    EXPECT_FALSE(parseIsolation("true"));
    EXPECT_FALSE(parseIsolation(" 1"));
    EXPECT_FALSE(parseIsolation("1 "));
    EXPECT_TRUE(parseIsolation("1"));
}

TEST(TheiaFaultStageContract, StageNamesFollowTheSubmissionContract) {
    constexpr theia::FaultStage stages[] = {theia::FaultStage::InitialGraphics,
                                            theia::FaultStage::GiEmit,
                                            theia::FaultStage::GiReplay,
                                            theia::FaultStage::GiCombine,
                                            theia::FaultStage::Motion,
                                            theia::FaultStage::FinalGraphics};
    constexpr const char* names[] = {
        "initial_graphics", "gi_emit", "gi_replay", "gi_combine", "motion", "final_graphics"};
    for (std::size_t i = 0; i < std::size(stages); ++i) {
        EXPECT_STREQ(theia::faultStageName(stages[i]), names[i]);
    }
}

TEST(TheiaFaultStageContract, ObservationTimeoutIsFiniteAndNonzero) {
    static_assert(theia::FaultDiagnostics::kFiniteWaitNs > 0U);
    static_assert(theia::FaultDiagnostics::kFiniteWaitNs != UINT64_MAX);
    EXPECT_EQ(theia::FaultDiagnostics::kFiniteWaitNs, 1'000'000'000U);
}

TEST(TheiaFaultStageContract, NotReadyOrUnavailableTimestampsRemainPending) {
    EXPECT_TRUE(theia::timestampReadPending(VK_NOT_READY, 0U, 0U));
    EXPECT_TRUE(theia::timestampReadPending(VK_SUCCESS, 0U, 1U));
    EXPECT_TRUE(theia::timestampReadPending(VK_SUCCESS, 1U, 0U));
    EXPECT_FALSE(theia::timestampReadPending(VK_SUCCESS, 1U, 1U));
    EXPECT_FALSE(theia::timestampReadPending(VK_ERROR_DEVICE_LOST, 0U, 0U));
}

TEST_F(VulkanFixture, FaultDiagnosticsObservesEveryStageWithAvailable64BitTimestamps) {
    const IsolationToggle toggle;
    ASSERT_EQ(toggle.result, 0);
    theia::FaultDiagnostics diagnostics;
    ASSERT_TRUE(diagnostics.initialize(deviceCtx()));
    ASSERT_TRUE(diagnostics.enabled());
    diagnostics.beginFrame(7U, 1U);
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(theia::FaultStage::Count); ++i) {
        const auto stage = static_cast<theia::FaultStage>(i);
        auto cmd = commandPool().beginOneShot();
        ASSERT_TRUE(cmd.has_value());
        diagnostics.beginStage(stage, *cmd, "graphics");
        ASSERT_EQ(diagnostics.submitStage(deviceCtx().graphicsQueue, *cmd), VK_SUCCESS)
            << "stage " << theia::faultStageName(stage);
        EXPECT_STREQ(diagnostics.lastCompletedStage(), theia::faultStageName(stage));
        EXPECT_EQ(diagnostics.firstError(), VK_SUCCESS);
    }
    diagnostics.shutdown();
}
