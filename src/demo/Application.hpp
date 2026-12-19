#ifndef DEMO_APPLICATION_HPP
#define DEMO_APPLICATION_HPP

#include <volk/volk.h>

#include <aether/format/SceneAnimator.hpp>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <slang-math/slang-math.hpp>
#include <string>

#include "EnvImportanceResources.hpp"
#include "FaultDiagnostics.hpp"
#include "ViewAccumulation.hpp"
#include "harmonia/app/App.hpp"
#include "harmonia/app/IFrameCompletion.hpp"
#include "harmonia/app/IRenderer.hpp"
#include "harmonia/scene/DeformPass.hpp"
#include "theia/camera/CameraController.hpp"
#include "theia/cull/LightCuller.hpp"
#include "theia/gi/GiPass.hpp"
#include "theia/postfx/MotionVectorPass.hpp"
#include "theia/postfx/TaaPass.hpp"
#include "theia/renderer/ForwardRenderer.hpp"
#include "theia/renderer/PassTimer.hpp"
#include "theia/scene/Scene.hpp"

namespace theia {

/// Theia demo: the real-time forward renderer injected into the shared
/// harmonia::app::App host.
///
/// The host owns window/context/swapchain/HDR image/tonemap/present; this
/// class owns only what is rasterizer specific — ForwardRenderer, Forward+
/// light culling, IBL precompute, the Scene and the interactive camera
/// controller.  Per the host contract, record() produces a linear image in
/// the scene-referred working color space and leaves it in
/// VK_IMAGE_LAYOUT_GENERAL.
class Application final : public harmonia::app::App,
                          public harmonia::app::IRenderer,
                          public harmonia::app::IFrameCompletion {
  public:
    ~Application() override;
    void setCameraJitterEnabled(bool enabled) noexcept { m_cameraJitterEnabled = enabled; }
    /// A4: toggle ReSTIR DI spatiotemporal reservoir resampling (default on). When off the
    /// forward pass keeps ownership of emissive direct lighting (bit-identical pre-A4 path).
    void setRestirDiEnabled(bool enabled) noexcept { m_useRestirDi = enabled; }
    /// Diagnostic: toggle only the previous-frame merge in legacy ReSTIR DI.
    /// Initial candidates, final normalization and every PT path stay unchanged.
    void setRestirDiTemporalEnabled(bool enabled) noexcept { m_useRestirDiTemporal = enabled; }
    /// GI2: toggle ReSTIR PT Enhanced — the unified DI+GI path reservoir (default on).
    /// Mutually exclusive with ReSTIR DI: when PT is on, DI is forced off and the path
    /// integrator owns primary emissive NEE (Hyperion bit-identical in expectation).
    void setRestirPtEnabled(bool enabled) noexcept { m_useRestirPt = enabled; }
    /// GI2 full PT: toggle the multi-bounce path reservoir for the indirect term
    /// (default on, only effective with PT). Off → per-sample multi-bounce walk.
    void setRestirPtPathEnabled(bool enabled) noexcept { m_useRestirPtPath = enabled; }
    /// GI-SMS #2: explicit specular-manifold sampling mode (--sms-mode).
    /// Off disables SMS estimation AND its PT partition entirely — the ordinary
    /// path-traced reference. Local is the shipped behavior (one independent
    /// frozen receiver per pixel). Reuse additionally enables the experimental
    /// spatial estimator (default off until curved/equal-time qualification).
    enum class SmsMode : std::uint8_t { Off, Local, Reuse };
    void setSmsMode(SmsMode mode) noexcept { m_smsMode = mode; }
    void setTaaEnabled(bool enabled) noexcept { m_useTaa = enabled; }
    // harmonia::app::IRenderer
    void record(VkCommandBuffer cmd, const harmonia::app::RenderTarget& target) noexcept override;
    void onResize(VkExtent2D extent) noexcept override;
    [[nodiscard]] VkPipelineStageFlags2 outputStageMask() const noexcept override {
        // Must name the *actual* final producer of the HDR write this frame.
        // GI compute writes final pixels when active; otherwise the forward graphics pass.
        return giActive() ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
    [[nodiscard]] VkAccessFlags2 outputAccessMask() const noexcept override {
        return giActive() ? VK_ACCESS_2_SHADER_WRITE_BIT : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    }
    [[nodiscard]] VkImageView gNormalView() const noexcept override {
        return m_renderer ? m_renderer->gbufferView() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkImageView gDepthView() const noexcept override {
        return m_renderer ? m_renderer->depthView() : VK_NULL_HANDLE;
    }
    [[nodiscard]] VkImageView motionVectorView() const noexcept override {
        return m_motionVectorPass.isInitialized() ? m_motionVectorPass.motionVectorImageView() : VK_NULL_HANDLE;
    }
    [[nodiscard]] const char* name() const noexcept override { return "Theia ForwardRenderer"; }
    [[nodiscard]] harmonia::app::IFrameCompletion* frameCompletion() noexcept override {
        return m_giPass.completionRequired() ? this : nullptr;
    }
    [[nodiscard]] VkResult captureDiagnosticError() const noexcept override { return m_faultDiagnostics.firstError(); }
    bool reportCaptureFailure(std::string_view operation, VkResult result) noexcept override;
    [[nodiscard]] std::expected<VkCommandBuffer, VkResult>
    completeCaptureRendererStages(VkCommandBuffer cmd) noexcept override;
    void endCaptureFrameDiagnostics(VkCommandBuffer cmd) noexcept override;
    [[nodiscard]] VkResult waitCaptureFrameDiagnostics(VkSemaphore timeline,
                                                       std::uint64_t signalValue) noexcept override;
    [[nodiscard]] std::expected<bool, VkResult> ready() noexcept override { return m_giPass.frameReady(); }
    [[nodiscard]] VkResult recordContinuation(VkCommandBuffer cmd) noexcept override {
        return m_giPass.recordContinuation(cmd);
    }
    /// LIGHT_PATH_AOV_DESIGN.md: the walk's AOV buckets for the shared multilayer-EXR
    /// capture (AppOffscreen divides by the frame count and writes `<stem>_aov.exr`).
    void aovBuckets(std::vector<float>& out) const noexcept override { m_giPass.readAovBuckets(out); }

  protected:
    // harmonia::app::App hooks
    [[nodiscard]] harmonia::app::IRenderer& renderer() noexcept override { return *this; }
    [[nodiscard]] harmonia::scene::ISceneBuilder& sceneBuilder() noexcept override { return *m_scene; }
    [[nodiscard]] bool onInitialize() override;
    [[nodiscard]] bool onSceneLoaded(const harmonia::scene::SceneLoader::SceneConfig& sceneConfig) override;
    void onSceneUnload() override;
    bool onEvent(const SDL_Event& event) override;
    void onUpdate(float dtSeconds) override;
    // Theia is a real-time renderer: default offscreen warmup is 4 frames, but
    // allow overrides via the shared host flag `--offscreen-frames`.
    [[nodiscard]] std::uint32_t offscreenFrameCount() const noexcept override {
        return std::max(config().offscreenFrames, 1U);
    }
    [[nodiscard]] std::pair<VkCommandBuffer, VkSemaphore>
    onBeforeSceneStages(VkCommandBuffer renderCmd) noexcept override;
    void onSceneFrameReady(VkCommandBuffer cmd) noexcept override;

  private:
    friend struct ApplicationRestirDiTemporalTestPeer;
    class GiRecordObserver;

    struct CameraMatrices {
        sm::float4x4 proj;
        sm::float4x4 view;
        sm::float4x4 viewProj;
    };
    [[nodiscard]] CameraMatrices computeCameraMatrices(const harmonia::app::RenderTarget& target) const noexcept;
    /// ANI8: re-place m_camera from the bound node's evaluated world at
    /// @p tick (position/target/up + scene-scale clip planes) and push it to
    /// the renderer. No-op without a bound camera node.
    void placeBoundCamera();
    /// Camera placement from the loaded scene: static pos/at/up, the Hyperion-parity
    /// vfov/ev100 fallbacks (f5c71e7 / 3f27122) and the controller orientation reset.
    /// Extracted from onSceneLoaded (Extract Method, the Code-health TU-split seam) so
    /// Application.cpp stays under the 1000-line architecture gate.
    bool applySceneCamera(const harmonia::scene::SceneLoader::SceneConfig& sceneConfig);
    /// GI-ENH: parse THEIA_BIAS_CORRECTION (0 = RTXDI-OFF alias of the default,
    /// 1 = default RTXDI-OFF-form, 2 = visibility-only RAY_TRACED hardening).
    /// Extracted into ApplicationCompute.cpp for the same reason as applySceneCamera.
    void parseBiasCorrectionEnv();
    void dispatchLightCull(VkCommandBuffer cmd, const sm::float4x4& proj, const sm::float4x4& view) noexcept;
    void submitAsyncCompute(VkCommandBuffer cmd,
                            const harmonia::app::RenderTarget& target,
                            const sm::float4x4& view,
                            const sm::float4x4& curViewProj) noexcept;
    void submitSingleQueueGI(VkCommandBuffer cmd, const sm::float4x4& view, const sm::float4x4& curViewProj) noexcept;
    [[nodiscard]] std::expected<VkCommandBuffer, VkResult> isolateGiStage(VkCommandBuffer cmd,
                                                                          GiPass::RecordStage stage) noexcept;
    [[nodiscard]] std::expected<VkCommandBuffer, VkResult> reopenCommandBuffer(VkCommandBuffer cmd) noexcept;
    [[nodiscard]] GiPass::FrameParams buildGiFrameParams(const sm::float4x4& view,
                                                         const sm::float4x4& curViewProj) const noexcept;
    [[nodiscard]] MotionVectorPass::FrameParams buildMotionVectorParams(const sm::float4x4& curViewProj) const noexcept;

    /// True in offscreen capture mode (--output set). Offscreen rendering integrates many
    /// jittered/stochastic samples via progressive accumulation, which is incompatible with
    /// TAA's temporal-reprojection blend — so TAA is never initialized or run in this mode.
    [[nodiscard]] bool isOffscreenCapture() const noexcept { return !config().outputFile.empty(); }

    /// The ray-query GI compute stage is the renderer; it runs whenever initialized.
    [[nodiscard]] bool giActive() const noexcept { return m_giPass.isInitialized(); }

    std::unique_ptr<ForwardRenderer> m_renderer;
    LightCuller m_lightCuller;
    GiPass m_giPass;
    MotionVectorPass m_motionVectorPass;
    TaaPass m_taaPass;
    /// PERF5 10a: per-pass GPU timing scaffolding (THEIA_PASS_TIMING=1) — see PassTimer.hpp.
    PassTimer m_passTimer;
    /// Opt-in per-submission fault localization; disabled allocates no queries/timeline.
    FaultDiagnostics m_faultDiagnostics;
    std::unique_ptr<Scene> m_scene = std::make_unique<Scene>();

    /// Environment importance-sampling state captured at scene-load for the per-frame GI dispatch.
    EnvImportanceResources m_env;

    /// Live camera state (updated each frame by CameraController).
    ForwardRenderer::CameraParams m_camera{};
    CameraController m_camCtrl{};
    bool m_cameraJitterEnabled = true;
    /// ANI8 camera-from-node: the scripted camera node from `[camera] node`
    /// (std::nullopt = the classic static/interactive camera) plus the last
    /// tick it was placed at (never-placed sentinel forces frame 0).
    std::optional<std::string> m_cameraNodeId;
    std::uint64_t m_cameraTick = ~std::uint64_t{0};
    /// A4: ReSTIR DI spatiotemporal reservoir resampling for emissive-triangle direct
    /// lighting (default on). When active the forward pass skips its emissive-derived
    /// rect lights (setRestirDiActive) so GiPass owns that term without double-counting.
    bool m_useRestirDi = true;
    /// Diagnostic switch for restirDiDirect's temporal merge only (default on).
    bool m_useRestirDiTemporal = true;
    /// GI2: ReSTIR PT Enhanced — unified DI+GI path reservoir (default on). Mutually
    /// exclusive with m_useRestirDi: when PT is active the path integrator owns primary
    /// emissive NEE and ReSTIR DI is skipped. The forward pass's rect-light skip is
    /// shared (same semantic — GiPass owns emissive direct either way).
    bool m_useRestirPt = true;
    /// GI2 full PT: multi-bounce path reservoir for the indirect term (default on).
    /// Gated by m_useRestirPt at the GiPass wiring (legacy DI mode has no path reservoir).
    bool m_useRestirPtPath = true;
    bool m_useTaa = true;
    /// GI-SMS #2 application mode; Local preserves the shipped behavior.
    SmsMode m_smsMode = SmsMode::Local;
    /// Two-tier output contract (extended): true when running an offscreen capture
    /// (--output). Presentation-stability aids are then disabled so the capture is the
    /// scene-referred estimator result: firefly clamps off, A3(a) secondary-bounce
    /// roughness regularization off (both are Theia-only presentation biases), camera
    /// jitter forced on (same pixel-footprint integral as Hyperion's per-sample jitter).
    bool m_pureEstimatorCapture = false;
    /// GI-ENH (a): reconnection shift feature mask (THEIA_NO_RECONNECTION=0 / THEIA_SHIFT_MASK).
    /// bit0 = k=2 shift, bit1 = k>=3 shift. 0 = replay-only.
    std::uint32_t m_reconnectShiftEnabled = 3u;
    /// GI-ENH bias-correction level over the ReSTIR DI temporal/spatial merges
    /// (THEIA_BIAS_CORRECTION): 0 = RTXDI-OFF alias of the default formula,
    /// 1 = default RTXDI-OFF-form `w_sum/(p_hat*M)`, 2 = that formula plus
    /// per-source conservative visibility in the DI merges.
    std::uint32_t m_biasCorrectionMode = 1u;
    /// PERF8 (material LOD): -1 = auto (interactive on / estimator-pure capture off),
    /// 0/1 = forced by THEIA_MATERIAL_LOD (debug A/B harness).
    int m_forceMaterialLod = -1;
    /// GI-NRC (radiance cache): -1 = auto (interactive on / estimator-pure capture off,
    /// also off for animated scenes), 0/1 = forced by THEIA_RADIANCE_CACHE (A/B harness).
    int m_forceRadianceCache = -1;
    /// 2c.1 ablation: THEIA_SMS_PARTITION=<1..32> overrides the trust-region
    /// partition resolution (1 = full-domain/unpartitioned; default 16).
    std::uint32_t m_smsPartitionResolution = 16u;
    std::uint32_t m_sceneMaxDepth = 3u;
    /// Distance haze of the scene ([haze]): extinction per metre at height zero and
    /// the scale height in metres (theia::SceneHaze). 0 = none.
    SceneHaze m_haze{};

    /// ANI7: last animation tick applied - the guard that stamps + resets ONCE per
    /// OUTPUT frame during sequence renders (per rendered frame otherwise, where the
    /// raw index changes every frame anyway). ~0u = "never" so frame 0 always runs.
    std::uint64_t m_lastAnimationTick = ~std::uint64_t{0};
    /// PERF: HARMONIA_FRAME_TIMING=1 also logs what each animation tick costs the host.
    bool m_tickTimingLogged = false;
    /// ANI4+ANI5 renderer half: the shared GPU deformation pass (skin +
    /// morphs), created for deforming scenes in onSceneLoaded (its descriptors
    /// bind that scene's buffers, so it is reset on scene unload).
    std::optional<harmonia::scene::DeformPass> m_deformPass;
    bool m_animatedCaptureWarned = false; ///< one-time --output-without-sequence hint

    /// Previous frame's row-major view-projection matrix for motion vector computation.
    sm::float4x4 m_prevViewProj{1.0f};
    bool m_prevViewProjValid = false;

    /// True when the camera view changed this frame (fresh, non-accumulated sample). Gates the
    /// interactive-window TAA pass: TAA runs only during motion, never on a converged static view.
    bool m_cameraMoving = false;

    // Move-resets-accumulation gate: the previous view signature plus the decision
    // that drives resetAccumulation() (headless-testable seam, see
    // ViewAccumulation.hpp; epoch mirrors App's m_accumViewEpoch token).
    ViewAccumulationGate m_viewGate;

    // harmonia::renderer::Camera-cut detection for two-pass Hi-Z occlusion culling: on a large view change the
    // previous-frame visibility set is stale, so the Hi-Z test is disabled for that frame and
    // all remaining meshlets are drawn conservatively (prevents culling disoccluded geometry).
    sm::float3 m_hiZPrevPos{0.0f, 0.0f, 0.0f};
    sm::float3 m_hiZPrevDir{0.0f, 0.0f, -1.0f};
    bool m_hiZPrevValid = false;

    // ── Async compute resources ──────────────────────────────────────────────
    // When the device exposes a dedicated compute queue family (COMPUTE only),
    // GiPass is dispatched there while the next frame's raster work runs on
    // the graphics queue simultaneously. MotionVectorPass runs in the graphics
    // stages cmd to keep motionVectorImage on the graphics queue family.
    VkCommandPool m_asyncCmdPool = VK_NULL_HANDLE;
    /// MOD2: single timeline semaphore replaces the per-slot VkFences for async-compute
    /// completion. Monotonically increasing signal values; the host waits for value−2
    /// (the same slot's previous use) before re-recording.
    VkSemaphore m_asyncTimelineSemaphore = VK_NULL_HANDLE;
    std::uint64_t m_asyncSignalValue = 0;
    std::array<VkCommandBuffer, 2> m_asyncCmdBufs = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    /// Per-slot graphics-family cmd bufs for the scene stages (denoiser etc.) in async mode.
    std::array<VkCommandBuffer, 2> m_stagesCmdBufs = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkSemaphore, 2> m_gfxDoneSemaphores = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::array<VkSemaphore, 2> m_asyncSemaphores = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool m_asyncComputeEnabled = false;
    bool m_asyncFrameActive = false;
    /// Frozen before previous VP advances; consumed only after GI completion.
    MotionVectorPass::FrameParams m_pendingMvp{};
};

} // namespace theia
#endif // DEMO_APPLICATION_HPP
