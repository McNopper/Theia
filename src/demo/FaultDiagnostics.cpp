#include "demo/FaultDiagnostics.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "harmonia/core/Env.hpp"
#include "harmonia/core/Logger.hpp"
#include "harmonia/core/OneShot.hpp"
#include "harmonia/vulkan_init/DeviceFault.hpp"

namespace theia {

namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double milliseconds(Clock::duration duration) noexcept {
    return std::chrono::duration<double, std::milli>(duration).count();
}

} // namespace

FaultDiagnostics::~FaultDiagnostics() {
    shutdown();
}

bool FaultDiagnostics::initialize(const harmonia::DeviceContext& ctx) noexcept {
    shutdown();
    m_ctx = &ctx;
    m_latch.clear();
    m_firstHasStage = false;
    m_lastCompleted = "none";
    if (!faultStageIsolationEnabled(harmonia::core::getEnvString("THEIA_FAULT_STAGE_ISOLATION"))) {
        return true;
    }

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice, &properties);
    std::uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &queueFamilyCount, queueFamilies.data());
    if (properties.limits.timestampComputeAndGraphics == VK_FALSE || properties.limits.timestampPeriod <= 0.0F ||
        ctx.graphicsFamily >= queueFamilies.size() || ctx.asyncComputeQueueFamily >= queueFamilies.size() ||
        queueFamilies[ctx.graphicsFamily].timestampValidBits < 64U ||
        queueFamilies[ctx.asyncComputeQueueFamily].timestampValidBits < 64U) {
        harmonia::core::Logger::error(
            "FaultStage: timestamp requirements unavailable (computeAndGraphics={} timestampPeriod={} "
            "graphicsValidBits={} asyncValidBits={}); 64-bit timestamps are required",
            properties.limits.timestampComputeAndGraphics,
            properties.limits.timestampPeriod,
            ctx.graphicsFamily < queueFamilies.size() ? queueFamilies[ctx.graphicsFamily].timestampValidBits : 0U,
            ctx.asyncComputeQueueFamily < queueFamilies.size()
                ? queueFamilies[ctx.asyncComputeQueueFamily].timestampValidBits
                : 0U);
        return false;
    }
    m_timestampPeriodNs = properties.limits.timestampPeriod;

    const VkQueryPoolCreateInfo queryInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = static_cast<std::uint32_t>(FaultStage::Count) * 2U,
        .pipelineStatistics = 0,
    };
    if (const VkResult result = vkCreateQueryPool(ctx.device, &queryInfo, nullptr, &m_timestamps);
        result != VK_SUCCESS) {
        harmonia::core::Logger::error("FaultStage: timestamp query pool creation failed: VkResult {}",
                                      static_cast<int>(result));
        return false;
    }
    if (const VkResult result = harmonia::core::createTimelineSemaphore(ctx.device, &m_timeline);
        result != VK_SUCCESS) {
        harmonia::core::Logger::error("FaultStage: diagnostic timeline creation failed: VkResult {}",
                                      static_cast<int>(result));
        shutdown();
        return false;
    }

    m_enabled = true;
    harmonia::core::Logger::info(
        "FaultStage: THEIA_FAULT_STAGE_ISOLATION=1; timestampPeriod={:.6f} ns; graphicsValidBits={}; "
        "asyncValidBits={}; query=64-bit+availability; finiteWaitNs={}",
        m_timestampPeriodNs,
        queueFamilies[ctx.graphicsFamily].timestampValidBits,
        queueFamilies[ctx.asyncComputeQueueFamily].timestampValidBits,
        kFiniteWaitNs);
    return true;
}

void FaultDiagnostics::shutdown() noexcept {
    if (m_ctx != nullptr && m_ctx->device != VK_NULL_HANDLE) {
        if (m_timestamps != VK_NULL_HANDLE) {
            vkDestroyQueryPool(m_ctx->device, m_timestamps, nullptr);
        }
        if (m_timeline != VK_NULL_HANDLE) {
            vkDestroySemaphore(m_ctx->device, m_timeline, nullptr);
        }
    }
    m_timestamps = VK_NULL_HANDLE;
    m_timeline = VK_NULL_HANDLE;
    m_enabled = false;
    m_ctx = nullptr;
    m_signalValue = 0;
    m_stageActive = false;
}

void FaultDiagnostics::beginFrame(std::uint32_t frame, std::uint32_t slot) noexcept {
    if (!m_enabled) {
        return;
    }
    m_frame = frame;
    m_slot = slot;
    m_lastCompleted = "none";
    m_stageActive = false;
    m_frameStarted = Clock::now();
    harmonia::core::Logger::info("fault_stage_frame_begin frame={} slot={}", m_frame, m_slot);
}

void FaultDiagnostics::writeTimestamp(VkCommandBuffer cmd, std::uint32_t query) noexcept {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_timestamps, query);
}

void FaultDiagnostics::beginStage(FaultStage stage, VkCommandBuffer cmd, std::string_view queueName) noexcept {
    if (!m_enabled || m_latch.firstError() != VK_SUCCESS) {
        return;
    }
    m_activeStage = stage;
    m_stageActive = true;
    m_queueName = queueName;
    m_stageStarted = Clock::now();
    const auto firstQuery = static_cast<std::uint32_t>(stage) * 2U;
    vkCmdResetQueryPool(cmd, m_timestamps, firstQuery, 2U);
    writeTimestamp(cmd, firstQuery);
    harmonia::core::Logger::info("fault_stage_begin stage={} frame={} slot={} queue={} last_completed={}",
                                 faultStageName(stage),
                                 m_frame,
                                 m_slot,
                                 m_queueName,
                                 m_lastCompleted);
}

void FaultDiagnostics::endStage(VkCommandBuffer cmd) noexcept {
    if (!m_enabled || m_latch.firstError() != VK_SUCCESS || !m_stageActive) {
        return;
    }
    writeTimestamp(cmd, static_cast<std::uint32_t>(m_activeStage) * 2U + 1U);
}

VkResult FaultDiagnostics::submitStage(VkQueue queue,
                                       VkCommandBuffer cmd,
                                       std::span<const VkSemaphoreSubmitInfo> waits,
                                       std::span<const VkSemaphoreSubmitInfo> signals) noexcept {
    if (!m_enabled || m_latch.firstError() != VK_SUCCESS) {
        return m_latch.firstError();
    }
    endStage(cmd);
    if (const VkResult result = vkEndCommandBuffer(cmd); result != VK_SUCCESS) {
        return fail("end_command_buffer", result);
    }

    ++m_signalValue;
    harmonia::core::Logger::info("fault_stage_submit stage={} frame={} slot={} queue={} signal=diagnostic:{}",
                                 faultStageName(m_activeStage),
                                 m_frame,
                                 m_slot,
                                 m_queueName,
                                 m_signalValue);
    if (const VkResult result = harmonia::core::submitOneShot(queue, cmd, m_timeline, m_signalValue, waits, signals);
        result != VK_SUCCESS) {
        return fail("queue_submit", result);
    }
    return observe(m_timeline, m_signalValue, "diagnostic");
}

VkResult FaultDiagnostics::observeFinal(VkSemaphore timeline, std::uint64_t signalValue) noexcept {
    if (!m_enabled || m_latch.firstError() != VK_SUCCESS) {
        return m_latch.firstError();
    }
    return observe(timeline, signalValue, "frame");
}

VkResult
FaultDiagnostics::observe(VkSemaphore semaphore, std::uint64_t signalValue, std::string_view signalKind) noexcept {
    const auto waitStarted = Clock::now();
    std::uint32_t timeoutCount = 0;
    for (;;) {
        const VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .pNext = nullptr,
            .flags = 0,
            .semaphoreCount = 1,
            .pSemaphores = &semaphore,
            .pValues = &signalValue,
        };
        const VkResult result = vkWaitSemaphores(m_ctx->device, &waitInfo, kFiniteWaitNs);
        if (result == VK_SUCCESS) {
            break;
        }
        if (result != VK_TIMEOUT) {
            return fail("finite_timeline_wait", result);
        }
        ++timeoutCount;
        if (timeoutCount == 1U || timeoutCount % 5U == 0U) {
            harmonia::core::Logger::info(
                "fault_stage_pending stage={} frame={} slot={} queue={} signal={}:{} finite_wait_ms={:.3f} "
                "last_completed={}; timeout is pending work, not a TDR diagnosis",
                faultStageName(m_activeStage),
                m_frame,
                m_slot,
                m_queueName,
                signalKind,
                signalValue,
                milliseconds(Clock::now() - waitStarted),
                m_lastCompleted);
        }
    }

    const double hostWaitMs = milliseconds(Clock::now() - waitStarted);
    if (const VkResult result = readGpuInterval(); result != VK_SUCCESS) {
        return result;
    }
    const auto now = Clock::now();
    m_lastCompleted = faultStageName(m_activeStage);
    harmonia::core::Logger::info(
        "fault_stage_complete stage={} frame={} slot={} queue={} signal={}:{} host_wait_ms={:.6f} "
        "stage_wall_ms={:.6f} total_frame_wall_ms={:.6f} last_completed={}",
        faultStageName(m_activeStage),
        m_frame,
        m_slot,
        m_queueName,
        signalKind,
        signalValue,
        hostWaitMs,
        milliseconds(now - m_stageStarted),
        milliseconds(now - m_frameStarted),
        m_lastCompleted);
    return VK_SUCCESS;
}

VkResult FaultDiagnostics::readGpuInterval() noexcept {
    struct Timestamp {
        std::uint64_t value = 0;
        std::uint64_t available = 0;
    };
    const auto firstQuery = static_cast<std::uint32_t>(m_activeStage) * 2U;
    const auto pendingStarted = Clock::now();
    auto lastPendingLog = pendingStarted;
    std::array<Timestamp, 2> timestamps{};
    for (;;) {
        timestamps = {};
        const VkResult result = vkGetQueryPoolResults(m_ctx->device,
                                                      m_timestamps,
                                                      firstQuery,
                                                      2U,
                                                      sizeof(timestamps),
                                                      timestamps.data(),
                                                      sizeof(Timestamp),
                                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (result != VK_SUCCESS && result != VK_NOT_READY) {
            return fail("timestamp_read", result);
        }
        if (!timestampReadPending(result, timestamps[0].available, timestamps[1].available)) {
            break;
        }

        // Query availability may lag the semaphore observation. Poll without
        // VK_QUERY_RESULT_WAIT_BIT: pending/unavailable data is not a stage fault.
        const auto now = Clock::now();
        if (now - lastPendingLog >= std::chrono::seconds(1)) {
            harmonia::core::Logger::info(
                "fault_stage_timestamp_pending stage={} frame={} slot={} queue={} result={} begin_available={} "
                "end_available={} pending_ms={:.3f}; no GPU interval is published yet",
                faultStageName(m_activeStage),
                m_frame,
                m_slot,
                m_queueName,
                static_cast<int>(result),
                timestamps[0].available,
                timestamps[1].available,
                milliseconds(now - pendingStarted));
            lastPendingLog = now;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (timestamps[1].value < timestamps[0].value) {
        return fail("timestamp_order", VK_ERROR_INITIALIZATION_FAILED);
    }
    const double gpuMs = static_cast<double>(timestamps[1].value - timestamps[0].value) *
                         static_cast<double>(m_timestampPeriodNs) * 1.0e-6;
    harmonia::core::Logger::info("fault_stage_gpu_interval stage={} frame={} slot={} queue={} gpu_interval_ms={:.6f} "
                                 "timestampPeriodNs={:.6f} beginTick={} endTick={} availability=begin:1,end:1",
                                 faultStageName(m_activeStage),
                                 m_frame,
                                 m_slot,
                                 m_queueName,
                                 gpuMs,
                                 m_timestampPeriodNs,
                                 timestamps[0].value,
                                 timestamps[1].value);
    return VK_SUCCESS;
}

VkResult FaultDiagnostics::fail(std::string_view operation, VkResult result) noexcept {
    // The first failure wins: a later one (often the same device loss seen by the
    // cleanup) cannot overwrite the initiating operation and stage.
    if (result == VK_SUCCESS || m_latch.firstError() != VK_SUCCESS) {
        return m_latch.firstError() == VK_SUCCESS ? result : m_latch.firstError();
    }
    m_latch.latch(operation, result);
    m_firstStage = m_activeStage;
    m_firstHasStage = m_stageActive;
    harmonia::core::Logger::error("fault_stage_first_failure stage={} frame={} slot={} queue={} operation={} result={} "
                                  "last_completed={}; stopping new submissions",
                                  m_firstHasStage ? faultStageName(m_firstStage) : "none",
                                  m_frame,
                                  m_slot,
                                  m_queueName,
                                  m_latch.firstOperation(),
                                  static_cast<int>(m_latch.firstError()),
                                  m_lastCompleted);
    if (m_ctx != nullptr && m_latch.firstError() == VK_ERROR_DEVICE_LOST) {
        harmonia::vulkan_init::reportDeviceFault(*m_ctx);
    }
    return m_latch.firstError();
}

} // namespace theia
