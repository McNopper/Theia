#include <array>
#include <cstdint>

#include "demo/Application.hpp"

namespace theia {

std::expected<VkCommandBuffer, VkResult> Application::reopenCommandBuffer(VkCommandBuffer cmd) noexcept {
    if (const VkResult result = vkResetCommandBuffer(cmd, 0); result != VK_SUCCESS) {
        return std::unexpected(m_faultDiagnostics.fail("reset_next_stage_command_buffer", result));
    }
    constexpr VkCommandBufferBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    };
    if (const VkResult result = vkBeginCommandBuffer(cmd, &begin); result != VK_SUCCESS) {
        return std::unexpected(m_faultDiagnostics.fail("begin_next_stage_command_buffer", result));
    }
    return cmd;
}

std::expected<VkCommandBuffer, VkResult> Application::isolateGiStage(VkCommandBuffer cmd,
                                                                     GiPass::RecordStage stage) noexcept {
    const std::uint32_t slot = frameIndex() % 2U;
    const VkSemaphoreSubmitInfo rasterWait{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .pNext = nullptr,
        .semaphore = m_gfxDoneSemaphores[slot],
        .value = 0,
        .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .deviceIndex = 0,
    };
    const auto waits = stage == GiPass::RecordStage::Emit ? std::span<const VkSemaphoreSubmitInfo>{&rasterWait, 1}
                                                          : std::span<const VkSemaphoreSubmitInfo>{};
    if (const VkResult result = m_faultDiagnostics.submitStage(deviceContext().asyncComputeQueue, cmd, waits);
        result != VK_SUCCESS) {
        return std::unexpected(result);
    }
    return reopenCommandBuffer(cmd);
}

bool Application::reportCaptureFailure(std::string_view operation, VkResult result) noexcept {
    static_cast<void>(m_faultDiagnostics.fail(operation, result));
    return true;
}

std::expected<VkCommandBuffer, VkResult> Application::completeCaptureRendererStages(VkCommandBuffer cmd) noexcept {
    if (!m_faultDiagnostics.enabled()) {
        return cmd;
    }
    if (const VkResult result = m_faultDiagnostics.firstError(); result != VK_SUCCESS) {
        return std::unexpected(result);
    }

    // The motion submission contains the graphics-family acquire barriers from
    // onBeforeSceneStages. Consume asyncDone here; the final graphics submission
    // is host-ordered after this observed completion and needs no second binary wait.
    const std::uint32_t slot = frameIndex() % 2U;
    const VkSemaphoreSubmitInfo asyncWait{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .pNext = nullptr,
        .semaphore = m_asyncSemaphores[slot],
        .value = 0,
        .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .deviceIndex = 0,
    };
    if (const VkResult result = m_faultDiagnostics.submitStage(
            deviceContext().graphicsQueue, cmd, std::span<const VkSemaphoreSubmitInfo>{&asyncWait, 1});
        result != VK_SUCCESS) {
        return std::unexpected(result);
    }
    if (auto reopened = reopenCommandBuffer(cmd)) {
        cmd = *reopened;
    } else {
        return reopened;
    }
    m_faultDiagnostics.beginStage(FaultStage::FinalGraphics, cmd, "graphics");
    return cmd;
}

void Application::endCaptureFrameDiagnostics(VkCommandBuffer cmd) noexcept {
    m_faultDiagnostics.endStage(cmd);
}

VkResult Application::waitCaptureFrameDiagnostics(VkSemaphore timeline, std::uint64_t signalValue) noexcept {
    return m_faultDiagnostics.observeFinal(timeline, signalValue);
}

} // namespace theia
