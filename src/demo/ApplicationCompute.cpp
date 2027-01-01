// ApplicationCompute.cpp - the async-compute / GI orchestration of the
// Theia demo application: G-buffer transitions for recording, the async
// compute submission flow and the single-queue GI fallback. Methods of
// theia::Application split out of Application.cpp (TU split, no behavior
// change).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <slang-math/slang-math.hpp>
#include <string>

#include "demo/Application.hpp"
#include "harmonia/core/Barrier.hpp"
#include "harmonia/core/Env.hpp"
#include "harmonia/core/Logger.hpp"
#include "harmonia/renderer/Camera.hpp"
#include "harmonia/renderer/CameraAssembly.hpp"
#include "theia/camera/CameraJitter.hpp"

namespace theia {

class Application::GiRecordObserver final : public GiPass::RecordObserver {
  public:
    explicit GiRecordObserver(Application& app) noexcept : m_app(app) {}

    void begin(VkCommandBuffer cmd, GiPass::RecordStage stage) noexcept override {
        FaultStage mapped = FaultStage::GiEmit;
        if (stage == GiPass::RecordStage::Replay) {
            mapped = FaultStage::GiReplay;
        } else if (stage == GiPass::RecordStage::Combine) {
            mapped = FaultStage::GiCombine;
        }
        m_app.m_faultDiagnostics.beginStage(mapped, cmd, "async");
    }

    std::expected<VkCommandBuffer, VkResult> isolateAfter(VkCommandBuffer cmd,
                                                          GiPass::RecordStage stage) noexcept override {
        return m_app.isolateGiStage(cmd, stage);
    }

  private:
    Application& m_app;
};

// GI-ENH bias correction (THEIA_BIAS_CORRECTION): RTXDI's three-level
// biasCorrectionMode, corrected against the reference source
// (DIResamplingFunctions.hlsli, commit 0cfd439 - Theia/PLAN "LEVEL-2 EXERCISED"):
// RTXDI's OFF finalize IS FinalizeResampling(state, 1.0, state.M) = w_sum/(p_hat*M),
// exactly what level 1 computes. 0 = RTXDI OFF = BIT-IDENTICAL to the default here
// (owner decision 2026-11-20: the pre-fix level 0 dropped the merge's target-pdf
// weight, matched NO reference mode and measured 1.355e34 output - fixed by
// aliasing instead of inventing a mode); 1 = today's behaviour (the default,
// bit-identical; RTXDI-OFF-form, historically labeled "basic" - RTXDI's real BASIC
// piSum normalization is a recorded unimplemented gap); 2 = that same default formula
// plus a per-source conservative visibility test in the ReSTIR DI temporal/spatial
// merges (the RAY_TRACED visibility half). Lives here so Application.cpp stays under the
// 1000-line architecture gate (same Extract Method reason as applySceneCamera).
void Application::parseBiasCorrectionEnv() {
    if (const auto biasRaw = harmonia::core::getEnvString("THEIA_BIAS_CORRECTION")) {
        m_biasCorrectionMode = static_cast<std::uint32_t>(std::strtoul(biasRaw->c_str(), nullptr, 0));
        if (m_biasCorrectionMode > 2u) {
            m_biasCorrectionMode = 2u;
        }
        harmonia::core::Logger::info("THEIA_BIAS_CORRECTION = {}", m_biasCorrectionMode);
    }
}

GiPass::FrameParams Application::buildGiFrameParams(const sm::float4x4& view,
                                                    const sm::float4x4& curViewProj) const noexcept {
    GiPass::FrameParams gp{};
    gp.scene = m_scene.get();
    m_env.fill(gp);
    gp.view = view;
    gp.cameraPos = m_camera.position;
    gp.exposure = m_camera.physical.exposure();
    gp.prevViewProj = m_prevViewProjValid ? m_prevViewProj : curViewProj;
    gp.frameSampleIndex = frameIndex();
    gp.rngBaseSeed = config().rngSeed;
    gp.maxDepth = m_sceneMaxDepth;
    gp.useA3Regularization = !m_pureEstimatorCapture;
    gp.gradientVarianceView = denoiserGradientImageView();
    gp.adaptiveMaxSamples = 4;
    gp.useRestirDi = m_useRestirDi && !m_useRestirPt;
    gp.useRestirDiTemporal = m_useRestirDiTemporal;
    gp.useRestirPt = m_useRestirPt;
    gp.useRestirPtPath = m_useRestirPtPath && m_useRestirPt;
    gp.fireflyClampEnabled = !m_pureEstimatorCapture;
    gp.reconnectShiftEnabled = m_reconnectShiftEnabled;
    gp.biasCorrectionMode = m_biasCorrectionMode;
    gp.motionVectorView = VK_NULL_HANDLE;
    // PERF8 (material LOD): two-tier — interactive ON, estimator-pure capture OFF
    // (convergence litmus); THEIA_MATERIAL_LOD=0|1 forces the mode for A/B.
    gp.materialLodEnabled = m_forceMaterialLod >= 0 ? (m_forceMaterialLod != 0) : !m_pureEstimatorCapture;
    gp.tanHalfFovY = std::tan(sm::radians(m_camera.vfovDeg) * 0.5f);
    gp.haze = m_haze;
    gp.lensBuffer = &m_renderer->lensBuffer();
    // GI-NRC (world-space radiance cache): two-tier like the clamps/LOD — interactive
    // ON, estimator-pure capture OFF; THEIA_RADIANCE_CACHE=0|1 FORCES the mode for A/B
    // (capture bypass, mirroring THEIA_MATERIAL_LOD). The animated-scene gate is
    // unconditional: the table is world-static and would serve stale cells under motion.
    // ANI4+ANI5: a skinned/morphed scene deforms world geometry every tick -
    // the world-static radiance-cache table is exactly as unsafe there as on
    // animated scenes.
    const bool rcSceneOk =
        m_scene != nullptr && !m_scene->hasAnimation() && !m_scene->hasSkins() && !m_scene->hasMorphs();
    gp.radianceCacheEnabled =
        rcSceneOk && (m_forceRadianceCache >= 0 ? (m_forceRadianceCache != 0) : !m_pureEstimatorCapture);
    return gp;
}

MotionVectorPass::FrameParams Application::buildMotionVectorParams(const sm::float4x4& curViewProj) const noexcept {
    MotionVectorPass::FrameParams mvp{};
    mvp.curViewProj = curViewProj;
    mvp.prevViewProj = m_prevViewProjValid ? m_prevViewProj : curViewProj;
    mvp.invCurViewProj = sm::inverse(curViewProj);
    mvp.prevInstanceTransformBuffer = m_scene->prevInstanceTransformBuffer().handle();
    mvp.instanceTransformBuffer = m_scene->instanceTransformBuffer().handle(); // ANI3: undo curT before prevT
    return mvp;
}

void Application::submitAsyncCompute(VkCommandBuffer cmd,
                                     const harmonia::app::RenderTarget& target,
                                     const sm::float4x4& view,
                                     const sm::float4x4& curViewProj) noexcept {
    const std::uint32_t slot = frameIndex() % 2U;

    GiPass::FrameParams gp = buildGiFrameParams(view, curViewProj);
    m_pendingMvp = buildMotionVectorParams(curViewProj);

    const std::uint32_t gfxFamily = deviceContext().graphicsFamily;
    const std::uint32_t asyncFamily = deviceContext().asyncComputeQueueFamily;

    const std::array gfxRelease{
        harmonia::core::imageBarrier(m_renderer->giBufferImage(),
                                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     gfxFamily,
                                     asyncFamily),
        harmonia::core::imageBarrier(m_renderer->gbufferImage(),
                                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     gfxFamily,
                                     asyncFamily),
        harmonia::core::imageBarrier(target.image,
                                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     gfxFamily,
                                     asyncFamily),
    };
    harmonia::core::pipelineBarrier(cmd, gfxRelease);

    if (m_faultDiagnostics.enabled()) {
        const VkSemaphoreSubmitInfo gfxSignal{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_gfxDoneSemaphores[slot],
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            .deviceIndex = 0,
        };
        if (const VkResult result = m_faultDiagnostics.submitStage(
                deviceContext().graphicsQueue, cmd, {}, std::span<const VkSemaphoreSubmitInfo>{&gfxSignal, 1});
            result != VK_SUCCESS) {
            return;
        }
    }

    // MOD2: wait for the same slot's PREVIOUS async-compute completion (2 frames ago)
    // via the timeline semaphore. Signal value is monotonic — no reset needed.
    // In isolated mode the previous frame's final FrameSync observation already
    // proves its async completion. Avoid a redundant infinite host wait there.
    if (m_asyncSignalValue >= 2 && !m_faultDiagnostics.enabled()) {
        const std::uint64_t waitValue = m_asyncSignalValue - 2;
        const VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .pNext = nullptr,
            .flags = 0,
            .semaphoreCount = 1,
            .pSemaphores = &m_asyncTimelineSemaphore,
            .pValues = &waitValue,
        };
        if (const VkResult r = vkWaitSemaphores(deviceContext().device, &waitInfo, UINT64_MAX); r != VK_SUCCESS) {
            harmonia::core::Logger::error("async compute timeline wait failed: {}", static_cast<std::int32_t>(r));
            static_cast<void>(m_faultDiagnostics.fail("async_slot_reuse_wait", r));
            return;
        }
    }
    if (const VkResult r = vkResetCommandBuffer(m_asyncCmdBufs[slot], 0); r != VK_SUCCESS) {
        harmonia::core::Logger::error("async compute reset command buffer failed: {}", static_cast<std::int32_t>(r));
        static_cast<void>(m_faultDiagnostics.fail("async_reset_command_buffer", r));
        return;
    }
    constexpr VkCommandBufferBeginInfo asyncBegin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    };
    if (const VkResult r = vkBeginCommandBuffer(m_asyncCmdBufs[slot], &asyncBegin); r != VK_SUCCESS) {
        harmonia::core::Logger::error("async compute begin command buffer failed: {}", static_cast<std::int32_t>(r));
        static_cast<void>(m_faultDiagnostics.fail("async_begin_command_buffer", r));
        return;
    }
    const VkCommandBuffer asyncCmd = m_asyncCmdBufs[slot];

    const std::array asyncAcquire{
        harmonia::core::imageBarrier(m_renderer->giBufferImage(),
                                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_READ_BIT,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     gfxFamily,
                                     asyncFamily),
        harmonia::core::imageBarrier(m_renderer->gbufferImage(),
                                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_READ_BIT,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     gfxFamily,
                                     asyncFamily),
        harmonia::core::imageBarrier(target.image,
                                     VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     gfxFamily,
                                     asyncFamily),
    };
    harmonia::core::pipelineBarrier(asyncCmd, asyncAcquire);

    m_passTimer.giBegin(asyncCmd);
    GiRecordObserver observer(*this);
    m_giPass.record(asyncCmd,
                    gp,
                    /*skipPreBarriers=*/true,
                    m_faultDiagnostics.enabled() ? static_cast<GiPass::RecordObserver*>(&observer) : nullptr);
    if (m_faultDiagnostics.firstError() != VK_SUCCESS) {
        return;
    }
    m_passTimer.giEnd(asyncCmd);

    const std::array asyncRelease{
        harmonia::core::imageBarrier(m_renderer->giBufferImage(),
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_READ_BIT,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     asyncFamily,
                                     gfxFamily),
        harmonia::core::imageBarrier(m_renderer->gbufferImage(),
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_READ_BIT,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     asyncFamily,
                                     gfxFamily),
        harmonia::core::imageBarrier(target.image,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     VK_IMAGE_LAYOUT_GENERAL,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_NONE,
                                     VK_ACCESS_2_NONE,
                                     VK_IMAGE_ASPECT_COLOR_BIT,
                                     asyncFamily,
                                     gfxFamily),
    };
    harmonia::core::pipelineBarrier(asyncCmd, asyncRelease);

    if (m_faultDiagnostics.enabled()) {
        const VkSemaphoreSubmitInfo asyncSignal{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_asyncSemaphores[slot],
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .deviceIndex = 0,
        };
        ++m_asyncSignalValue; // one original async completion value per logical frame
        const VkSemaphoreSubmitInfo timelineSignal{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_asyncTimelineSemaphore,
            .value = m_asyncSignalValue,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .deviceIndex = 0,
        };
        const std::array signals{asyncSignal, timelineSignal};
        static_cast<void>(m_faultDiagnostics.submitStage(deviceContext().asyncComputeQueue, asyncCmd, {}, signals));
        m_prevViewProj = curViewProj;
        m_prevViewProjValid = true;
        return;
    }

    if (const VkResult r = vkEndCommandBuffer(asyncCmd); r != VK_SUCCESS) {
        harmonia::core::Logger::error("async compute end command buffer failed: {}", static_cast<std::int32_t>(r));
        static_cast<void>(m_faultDiagnostics.fail("async_end_command_buffer", r));
        return;
    }

    m_prevViewProj = curViewProj;
    m_prevViewProjValid = true;
}

// Camera placement for a freshly loaded scene. The vfov and ev100 defaults are
// Hyperion-parity (kCornellVfovDeg = 39.1f and the shared PhysicalCamera{} default) for a
// placement that omits them; a scene without a camera placement, or whose camera
// `reference` resolves in neither the scene directory nor the assets directory, is refused
// by SceneLoader before this runs (it used to fall back silently: COMPLEX_CASE emitter row
// 31 vs 43 diverged 50x in exposure). Split out of onSceneLoaded so Application.cpp stays
// under the 1000-line architecture gate.
bool Application::applySceneCamera(const harmonia::scene::SceneLoader::SceneConfig& sceneConfig) {
    const auto params = harmonia::renderer::CameraAssembly::fromSceneConfig(
        sceneConfig, static_cast<float>(swapchain().extent().width) / static_cast<float>(swapchain().extent().height));
    if (!params) {
        harmonia::core::Logger::error("Scene camera assembly failed: missing camera placement");
        return false;
    }
    m_camera = *params;
    // Reset camera controller orientation to match the new target.
    const sm::float3 dir = sm::normalize(m_camera.target - m_camera.position);
    CameraController::directionToYawPitch(dir, m_camCtrl.yaw, m_camCtrl.pitch);
    return true;
}
} // namespace theia
