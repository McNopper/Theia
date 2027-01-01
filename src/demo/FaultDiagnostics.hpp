#ifndef DEMO_FAULTDIAGNOSTICS_HPP
#define DEMO_FAULTDIAGNOSTICS_HPP

#include <volk/volk.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "harmonia/DeviceContext.hpp"
#include "harmonia/core/ErrorLatch.hpp"

namespace theia {

/// Ordered, source-level stages of one isolated Theia capture frame.
enum class FaultStage : std::uint32_t {
    InitialGraphics = 0,
    GiEmit,
    GiReplay,
    GiCombine,
    Motion,
    FinalGraphics,
    Count,
};

[[nodiscard]] constexpr const char* faultStageName(FaultStage stage) noexcept {
    constexpr const char* names[] = {
        "initial_graphics", "gi_emit", "gi_replay", "gi_combine", "motion", "final_graphics"};
    const auto index = static_cast<std::uint32_t>(stage);
    return index < static_cast<std::uint32_t>(FaultStage::Count) ? names[index] : "unknown";
}

/// Opt-in fault-localization instrumentation. Every submission is observed with
/// finite timeline waits; a timeout is pending work, never a TDR diagnosis.
/// Timestamp reads use 64-bit values plus availability only after completion.
class FaultDiagnostics {
  public:
    static constexpr std::uint64_t kFiniteWaitNs = 1'000'000'000ULL;

    FaultDiagnostics() = default;
    ~FaultDiagnostics();
    FaultDiagnostics(const FaultDiagnostics&) = delete;
    FaultDiagnostics& operator=(const FaultDiagnostics&) = delete;

    [[nodiscard]] bool initialize(const harmonia::DeviceContext& ctx) noexcept;
    void shutdown() noexcept;

    [[nodiscard]] bool enabled() const noexcept { return m_enabled; }
    /// The first failure latched by fail() (shared core::ErrorLatch with Hyperion's
    /// record latch); the host reads it through captureDiagnosticError().
    [[nodiscard]] VkResult firstError() const noexcept { return m_latch.firstError(); }
    [[nodiscard]] std::string_view firstOperation() const noexcept { return m_latch.firstOperation(); }
    [[nodiscard]] const char* firstStage() const noexcept {
        return m_firstHasStage ? faultStageName(m_firstStage) : "none";
    }
    [[nodiscard]] const char* lastCompletedStage() const noexcept { return m_lastCompleted; }

    void beginFrame(std::uint32_t frame, std::uint32_t slot) noexcept;
    void beginStage(FaultStage stage, VkCommandBuffer cmd, std::string_view queueName) noexcept;
    void endStage(VkCommandBuffer cmd) noexcept;

    /// End, submit and observe the active stage. The diagnostic timeline signal
    /// is unique across all isolated stages and both queues.
    [[nodiscard]] VkResult submitStage(VkQueue queue,
                                       VkCommandBuffer cmd,
                                       std::span<const VkSemaphoreSubmitInfo> waits = {},
                                       std::span<const VkSemaphoreSubmitInfo> signals = {}) noexcept;

    /// Observe the shared host's final FrameSync submission without adding a
    /// second submission or changing its signal contract.
    [[nodiscard]] VkResult observeFinal(VkSemaphore timeline, std::uint64_t signalValue) noexcept;

    /// Latch and report only the first failure. Later cleanup may observe the
    /// same device loss, but cannot overwrite the initiating operation/stage.
    [[nodiscard]] VkResult fail(std::string_view operation, VkResult result) noexcept;

  private:
    [[nodiscard]] VkResult
    observe(VkSemaphore semaphore, std::uint64_t signalValue, std::string_view signalKind) noexcept;
    [[nodiscard]] VkResult readGpuInterval() noexcept;
    void writeTimestamp(VkCommandBuffer cmd, std::uint32_t query) noexcept;

    const harmonia::DeviceContext* m_ctx = nullptr;
    bool m_enabled = false;
    VkQueryPool m_timestamps = VK_NULL_HANDLE;
    VkSemaphore m_timeline = VK_NULL_HANDLE;
    std::uint64_t m_signalValue = 0;
    float m_timestampPeriodNs = 1.0F;

    std::uint32_t m_frame = 0;
    std::uint32_t m_slot = 0;
    FaultStage m_activeStage = FaultStage::InitialGraphics;
    bool m_stageActive = false;
    std::string_view m_queueName = "none";
    const char* m_lastCompleted = "none";

    /// The first failure and its operation, latched whether or not the stage isolation
    /// is on (a deform or TLAS-update failure of a frame is latched in every mode).
    harmonia::core::ErrorLatch m_latch;
    FaultStage m_firstStage = FaultStage::InitialGraphics;
    bool m_firstHasStage = false;

    std::chrono::steady_clock::time_point m_frameStarted{};
    std::chrono::steady_clock::time_point m_stageStarted{};
};

/// Strict opt-in keeps all diagnostic GPU work out of ordinary captures.
[[nodiscard]] inline bool faultStageIsolationEnabled(const std::optional<std::string>& raw) noexcept {
    return raw == std::optional<std::string>{"1"};
}

[[nodiscard]] constexpr bool
timestampReadPending(VkResult result, std::uint64_t beginAvailable, std::uint64_t endAvailable) noexcept {
    return result == VK_NOT_READY || (result == VK_SUCCESS && (beginAvailable == 0U || endAvailable == 0U));
}

} // namespace theia

#endif // DEMO_FAULTDIAGNOSTICS_HPP
