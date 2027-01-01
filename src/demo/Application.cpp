#include "demo/Application.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <slang-math/slang-math.hpp>
#include <string>

#include "harmonia/core/Barrier.hpp"
#include "harmonia/core/Env.hpp"
#include "harmonia/core/Logger.hpp"
#include "harmonia/core/OneShot.hpp"
#include "harmonia/renderer/Camera.hpp"
#include "harmonia/renderer/CameraAssembly.hpp"
#include "theia/camera/CameraJitter.hpp"

namespace theia {

namespace {
constexpr float kCameraCutAngleThreshold = 0.1745f; ///< ~10 deg
constexpr float kCameraCutPositionFraction = 0.5f;  ///< focus-distance fraction that reads as a cut
constexpr float kTaaBlendAlpha = 0.1f;
} // namespace

Application::~Application() {
    const VkDevice dev = deviceContext().device;
    if (dev == VK_NULL_HANDLE) {
        return;
    }
    // Harmonia's ~App() also quiesces; derived async/diagnostic resources must
    // remain alive until every submitted stage has retired or the device is lost.
    static_cast<void>(harmonia::core::waitDeviceQuiescent(dev));
    m_faultDiagnostics.shutdown();
    m_passTimer.shutdown();

    if (m_stagesCmdBufs[0] != VK_NULL_HANDLE) {
        commandPool().free(m_stagesCmdBufs[0]);
        m_stagesCmdBufs[0] = VK_NULL_HANDLE;
    }
    if (m_stagesCmdBufs[1] != VK_NULL_HANDLE) {
        commandPool().free(m_stagesCmdBufs[1]);
        m_stagesCmdBufs[1] = VK_NULL_HANDLE;
    }
    // MOD2: timeline semaphore replaces the async-compute VkFences — a single semaphore
    // with monotonically increasing signal values (the host waits for the value from
    // 2 frames ago, the same slot's previous use).
    if (m_asyncTimelineSemaphore != VK_NULL_HANDLE) {
        vkDestroySemaphore(dev, m_asyncTimelineSemaphore, nullptr);
        m_asyncTimelineSemaphore = VK_NULL_HANDLE;
    }
    for (std::size_t i = 0; i < 2; ++i) {
        if (m_asyncSemaphores[i] != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, m_asyncSemaphores[i], nullptr);
            m_asyncSemaphores[i] = VK_NULL_HANDLE;
        }
        if (m_gfxDoneSemaphores[i] != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, m_gfxDoneSemaphores[i], nullptr);
            m_gfxDoneSemaphores[i] = VK_NULL_HANDLE;
        }
    }
    if (m_asyncCmdPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(dev, m_asyncCmdPool, nullptr);
        m_asyncCmdPool = VK_NULL_HANDLE;
    }
}

bool Application::onInitialize() {
    // ForwardRenderer draws into the host's linear HDR working-space image.
    m_renderer = std::make_unique<ForwardRenderer>();
    if (!m_renderer->initialize(deviceContext(),
                                ForwardRenderer::Config{
                                    .width = swapchain().extent().width,
                                    .height = swapchain().extent().height,
                                    .outputFormat = VK_FORMAT_R32G32B32A32_SFLOAT,
                                    .hdrImage = hdrImage().handle(),
                                    .hdrImageView = hdrImage().view(),
                                })) {
        harmonia::core::Logger::error("Failed to initialize ForwardRenderer");
        return false;
    }
    m_renderer->setIndirectAmbient(config().indirectAmbient);
    m_renderer->setRngDebug(config().rngDebug);
    m_tickTimingLogged = harmonia::core::getEnvString("HARMONIA_FRAME_TIMING") == std::optional<std::string>{"1"};
    m_renderer->setCameraJitterEnabled(m_cameraJitterEnabled);
    if (!m_cameraJitterEnabled) {
        harmonia::core::Logger::info("harmonia::renderer::Camera jitter disabled (--no-camera-jitter)");
    }

    // Two-tier output contract (extended): an offscreen capture (--output) is the
    // scene-referred estimator result. Presentation-stability aids go off for capture —
    // firefly clamps (the capture converges to the unclamped ground truth; Hyperion's
    // render path is unclamped by guardrail) and the A3(a) secondary-bounce roughness
    // regularization (a Theia-only presentation bias) — and camera jitter is forced ON so
    // the accumulation integrates the same pixel footprint as Hyperion's per-sample jitter.
    // Interactive rendering is unchanged.
    m_pureEstimatorCapture = !config().outputFile.empty();
    // Debug/A-B toggles for the GI-ENH (a) reconnection shift family:
    //   THEIA_NO_RECONNECTION=1  -> replay-only (mask 0), the historical clean baseline.
    //   THEIA_SHIFT_MASK=<n>     -> feature mask (step-through debug):
    //       bit0 (1) = k=2 reconnection shift
    //       bit1 (2) = k>=3 hybrid reconnection shift
    // Default (unset) = all features on (mask 3).
    {
        if (const auto noReconnectRaw = harmonia::core::getEnvString("THEIA_NO_RECONNECTION")) {
            m_reconnectShiftEnabled = !((!noReconnectRaw->empty() && (*noReconnectRaw)[0] != '0')) ? 3u : 0u;
            if (m_reconnectShiftEnabled == 0u) {
                harmonia::core::Logger::info("THEIA_NO_RECONNECTION set — reconnection shift disabled (replay-only)");
            }
        }
        if (const auto shiftMaskRaw = harmonia::core::getEnvString("THEIA_SHIFT_MASK")) {
            m_reconnectShiftEnabled = static_cast<std::uint32_t>(std::strtoul(shiftMaskRaw->c_str(), nullptr, 0)) & 7u;
            harmonia::core::Logger::info("THEIA_SHIFT_MASK = {} (k2={} k3={} k4={})",
                                         m_reconnectShiftEnabled,
                                         (m_reconnectShiftEnabled & 1u) != 0u,
                                         (m_reconnectShiftEnabled & 2u) != 0u,
                                         (m_reconnectShiftEnabled & 4u) != 0u);
        }
        // GI-ENH bias correction (THEIA_BIAS_CORRECTION) - parsed in
        // ApplicationCompute.cpp so this TU stays under the 1000-line gate.
        parseBiasCorrectionEnv();
        // PERF8 debug A/B: THEIA_MATERIAL_LOD=0|1 forces the material-LOD tier
        // (default = interactive on, estimator-pure capture off).
        if (const auto lodRaw = harmonia::core::getEnvString("THEIA_MATERIAL_LOD")) {
            m_forceMaterialLod = (!lodRaw->empty() && (*lodRaw)[0] != '0') ? 1 : 0;
            harmonia::core::Logger::info("THEIA_MATERIAL_LOD forced to {}", m_forceMaterialLod);
        }
        // GI-NRC debug A/B: THEIA_RADIANCE_CACHE=0|1 forces the world-space
        // radiance-cache tier (default = interactive on, estimator-pure capture off).
        if (const auto rcRaw = harmonia::core::getEnvString("THEIA_RADIANCE_CACHE")) {
            m_forceRadianceCache = (!rcRaw->empty() && (*rcRaw)[0] != '0') ? 1 : 0;
            harmonia::core::Logger::info("THEIA_RADIANCE_CACHE forced to {}", m_forceRadianceCache);
        }
        // 2c.1 ablation: THEIA_SMS_PARTITION=<1..32> overrides the trust-region
        // partition resolution (1 = full-domain/unpartitioned; default 16).
        if (const auto partRaw = harmonia::core::getEnvString("THEIA_SMS_PARTITION")) {
            const auto parsed = std::strtoul(partRaw->c_str(), nullptr, 0);
            if (parsed >= 1 && parsed <= 32) {
                m_smsPartitionResolution = static_cast<std::uint32_t>(parsed);
                harmonia::core::Logger::info("THEIA_SMS_PARTITION = {} ({})",
                                             m_smsPartitionResolution,
                                             m_smsPartitionResolution == 1u ? "unpartitioned full domain"
                                                                            : "trust-region partitioned");
            } else {
                harmonia::core::Logger::warn("THEIA_SMS_PARTITION out of range 1..32 - keeping {}",
                                             m_smsPartitionResolution);
            }
        }
    }
    if (m_pureEstimatorCapture) {
        if (!m_cameraJitterEnabled) {
            harmonia::core::Logger::info(
                "harmonia::renderer::Camera jitter forced ON for capture (--output): parity pixel sampling");
        }
        m_cameraJitterEnabled = true;
        m_renderer->setCameraJitterEnabled(true);
        m_renderer->setFireflyClampEnabled(false);
        harmonia::core::Logger::info(
            "harmonia::Estimator-pure capture (--output): firefly clamps off, A3(a) regularization "
            "off, camera jitter on");
    }

    // Progressive accumulation in the interactive window: a stationary camera
    // converges the per-frame stochastic samples (camera jitter, stochastic
    // transparency/env sampling, RT-GI) into a stable image instead of showing
    // each raw sample (which otherwise reads as a shimmering / shaking preview).
    // onUpdate() calls resetAccumulation() whenever the view changes. The
    // offscreen capture path accumulates regardless of this flag.
    setInteractiveAccumulation(true);

    // PERF5 10a: per-pass GPU timing (THEIA_PASS_TIMING=1). Diagnostics only —
    // degrades to a no-op when the toggle is unset or the device has no
    // timestamp queries; never fails initialization.
    m_passTimer.initialize(deviceContext());
    if (!m_faultDiagnostics.initialize(deviceContext())) {
        return false;
    }

    // LightCuller (Forward+ tile-based light culling)
    if (!m_lightCuller.initialize(deviceContext(), swapchain().extent().width, swapchain().extent().height)) {
        harmonia::core::Logger::warn("LightCuller failed to initialize — direct loop fallback active");
    } else {
        m_renderer->setTileBuffers(m_lightCuller.tileLightCountsBuffer(),
                                   m_lightCuller.tileLightIndicesBuffer(),
                                   m_lightCuller.tilesX(),
                                   m_lightCuller.tilesY());
    }

    // GiPass — ray-query global illumination (multi-bounce indirect via the shared
    // Harmonia path integrator). This is the single indirect provider; RT-GI is the
    // renderer (no GI-off fallback path).
    {
        const GiPass::Config giCfg{
            .width = swapchain().extent().width,
            .height = swapchain().extent().height,
            .hdrImage = hdrImage().handle(),
            .hdrView = hdrImage().view(),
            .giBufferImage = m_renderer->giBufferImage(),
            .giBufferView = m_renderer->giBufferView(),
            .gbufferImage = m_renderer->gbufferImage(),
            .gbufferView = m_renderer->gbufferView(),
            .smsEnabled = m_smsMode != SmsMode::Off,
            .smsPartitionResolution = m_smsPartitionResolution,
            .smsSpatialReuse = m_smsMode == SmsMode::Reuse,
            .smsFrameDeadlineSeconds = smsFrameDeadlineSeconds(),
            .aov = config().aov,
        };
        switch (m_smsMode) {
        case SmsMode::Off:
            harmonia::core::Logger::info("SMS mode off — ordinary path-traced reference (no SMS work or partition)");
            break;
        case SmsMode::Reuse:
            harmonia::core::Logger::info("SMS mode reuse — local SMS plus experimental spatial reuse");
            break;
        case SmsMode::Local:
            harmonia::core::Logger::info("SMS mode local — one independent frozen receiver per pixel");
            break;
        }
        if (!m_giPass.initialize(deviceContext(), giCfg, commandPool())) {
            harmonia::core::Logger::error("GiPass failed to initialize");
            return false;
        }
        // The forward pass emits direct + emission only; GiPass supplies the indirect term.
        // When ReSTIR DI OR ReSTIR PT is active, GiPass owns emissive-triangle direct
        // lighting too — tell the forward pass to skip its emissive-derived rect lights to
        // avoid double-counting. PT and DI are mutually exclusive (PT absorbs DI).
        m_renderer->setRestirDiActive(giActive() && (m_useRestirDi || m_useRestirPt));

        // MotionVectorPass: compute per-pixel motion vectors after GiPass
        // (giBuffer will be in SHADER_READ_ONLY_OPTIMAL at that point).
        if (m_giPass.isInitialized()) {
            const MotionVectorPass::Config mvCfg{
                .width = swapchain().extent().width,
                .height = swapchain().extent().height,
                .giBufferImage = m_renderer->giBufferImage(),
                .giBufferView = m_renderer->giBufferView(),
            };
            if (!m_motionVectorPass.initialize(deviceContext(), mvCfg)) {
                harmonia::core::Logger::warn("MotionVectorPass failed to initialize — static history fallback active");
            }
        }
    }

    // TaaPass — temporal anti-aliasing for the interactive window ONLY. Offscreen capture
    // integrates jittered/stochastic samples via progressive accumulation; TAA's temporal
    // reprojection would double-filter that (blur/ghosting), so it is not initialized here
    // in offscreen mode. See isOffscreenCapture() / onUpdate() motion gate.
    if (m_motionVectorPass.isInitialized() && m_useTaa && !isOffscreenCapture()) {
        const TaaPass::Config taaCfg{
            .width = swapchain().extent().width,
            .height = swapchain().extent().height,
            .hdrImage = hdrImage().handle(),
            .hdrView = hdrImage().view(),
            .motionVecView = m_motionVectorPass.motionVectorImageView(),
        };
        if (!m_taaPass.initialize(deviceContext(), taaCfg)) {
            harmonia::core::Logger::warn("TaaPass failed to initialize — TAA disabled");
        } else {
            harmonia::core::Logger::info("TaaPass initialized (cross-vendor TAA, alpha=0.1)");
        }
    }

    // Set up the async compute queue infrastructure when a dedicated compute family
    // is available. GiPass + MotionVectorPass will be dispatched there to overlap
    // with the next frame's raster work on the graphics queue.
    if (deviceContext().hasAsyncCompute()) {
        const VkDevice dev = deviceContext().device;
        bool ok = true;

        const VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = deviceContext().asyncComputeQueueFamily,
        };
        ok = ok && (vkCreateCommandPool(dev, &poolInfo, nullptr, &m_asyncCmdPool) == VK_SUCCESS);

        if (ok) {
            const VkCommandBufferAllocateInfo allocInfo{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .pNext = nullptr,
                .commandPool = m_asyncCmdPool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = static_cast<std::uint32_t>(m_asyncCmdBufs.size()),
            };
            ok = (vkAllocateCommandBuffers(dev, &allocInfo, m_asyncCmdBufs.data()) == VK_SUCCESS);
        }

        if (ok) {
            for (std::size_t i = 0; i < 2 && ok; ++i) {
                auto r = commandPool().allocate();
                if (r) {
                    m_stagesCmdBufs[i] = *r;
                } else {
                    ok = false;
                }
            }
        }

        constexpr VkSemaphoreCreateInfo semInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        };
        // MOD2: single timeline semaphore replaces the per-slot VkFences. Monotonically
        // increasing signal values track async-compute completion; the host waits for
        // the value from 2 frames ago (the same slot's previous use).
        const VkSemaphoreTypeCreateInfo timelineTypeInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .pNext = nullptr,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        const VkSemaphoreCreateInfo timelineInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &timelineTypeInfo,
            .flags = 0,
        };
        ok = ok && (vkCreateSemaphore(dev, &timelineInfo, nullptr, &m_asyncTimelineSemaphore) == VK_SUCCESS);
        for (int i = 0; i < 2 && ok; ++i) {
            ok = ok && (vkCreateSemaphore(dev, &semInfo, nullptr, &m_gfxDoneSemaphores[i]) == VK_SUCCESS);
            ok = ok && (vkCreateSemaphore(dev, &semInfo, nullptr, &m_asyncSemaphores[i]) == VK_SUCCESS);
        }

        if (ok) {
            m_asyncComputeEnabled = true;
            harmonia::core::Logger::info("Async compute queue available — GI + denoiser will overlap with raster");
        } else {
            harmonia::core::Logger::warn("Async compute setup failed — falling back to single-queue path");
        }
    }

    return true;
}

void Application::onSceneUnload() {
    if (m_renderer) {
        m_renderer->setScene(nullptr);
    }
    // ANI4+ANI5: the pass's descriptors bind the previous scene's buffers.
    m_deformPass.reset();
    m_scene = std::make_unique<Scene>();
}

bool Application::onSceneLoaded(const harmonia::scene::SceneLoader::SceneConfig& sceneConfig) {
    if (const VkResult result = m_scene->build(deviceContext(), commandPool()); result != VK_SUCCESS) {
        harmonia::core::Logger::error("Failed to build scene TLAS: VkResult {}", static_cast<std::int32_t>(result));
        return false;
    }
    // ANI4+ANI5 renderer half: the shared GPU deformation pass (skinned or
    // morphed scenes only; the rest/active vertex + deformation buffers must
    // exist by now).
    if (m_scene->hasSkins() || m_scene->hasMorphs()) {
        auto deformPass =
            harmonia::scene::DeformPass::create(deviceContext(),
                                                *m_scene,
                                                m_scene->vertexRestBuffer(),
                                                m_scene->vertexBuffer(),
                                                std::filesystem::path(HARMONIA_SHADER_DIR) / "deform.comp.spv");
        if (!deformPass) {
            harmonia::core::Logger::error("DeformPass creation failed: VkResult {}",
                                          static_cast<std::int32_t>(deformPass.error()));
            return false;
        }
        m_deformPass = std::move(*deformPass);
    } else {
        m_deformPass.reset();
    }
    m_renderer->setScene(m_scene.get());

    // ANI8 camera-from-node: remember the scripted node; placement itself runs
    // in record()'s per-tick block (its never-placed sentinel fires on frame 0,
    // before the first present). The static pos/at/up stay the load-time
    // fallback for scenes without a bound node.
    m_cameraNodeId = sceneConfig.cameraNodeId;
    m_cameraTick = ~std::uint64_t{0};

    if (!applySceneCamera(sceneConfig)) {
        return false;
    }

    // Scene-scale-aware near/far are assembled once in harmonia::renderer::CameraAssembly.
    const float camDist = sm::length(m_camera.target - m_camera.position);
    // harmonia::renderer::Camera move speed also scales with the scene (5× the camera distance, so navigating
    // a scene feels responsive rather than crawling); mouse-wheel still adjusts on top.
    m_camCtrl.speed = std::max(0.1f, camDist * 2.5f);

    m_renderer->setCamera(m_camera);
    m_sceneMaxDepth = sceneConfig.maxDepth.value_or(3u);
    m_renderer->setTransparentMaxDepth(sceneConfig.maxDepth.value_or(2u));
    // Distance haze ([haze]): the GI stage composites it into each pixel's radiance.
    m_haze = sceneHaze(sceneConfig);
    if (m_haze.density > 0.0f && m_haze.height > 0.0f) {
        harmonia::core::Logger::info(
            "Haze: density {:.5f} per metre at height zero, scale height {:.1f} m", m_haze.density, m_haze.height);
    }

    harmonia::core::Logger::info("Loaded scene: {} instances, {} bytes vb, {} bytes ib",
                                 m_scene->instanceCount(),
                                 m_scene->vertexBuffer().size(),
                                 m_scene->indexBuffer().size());

    // Environment: the host loaded the environment probe (if any). The raw panorama and
    // its importance-sampling CDFs feed the sky background and the RT-GI env-NEE path.
    // Indirect lighting comes from RT-GI, so there is no split-sum IBL precompute.
    const bool hasEnv = iblProbe().has_value() && iblProbe()->isValid();
    const VkImageView envView = hasEnv ? iblProbe()->imageView() : VK_NULL_HANDLE;
    const VkSampler envSampler = hasEnv ? iblProbe()->sampler() : VK_NULL_HANDLE;
    const float envNits = sceneConfig.envUnitNits.value_or(1.0f);
    const harmonia::core::Buffer* marginalCdf = hasEnv ? &iblProbe()->marginalCdfBuffer() : nullptr;
    const harmonia::core::Buffer* conditionalCdf = hasEnv ? &iblProbe()->conditionalCdfBuffer() : nullptr;
    const std::uint32_t cdfW = hasEnv ? iblProbe()->cdfWidth() : 0u;
    const std::uint32_t cdfH = hasEnv ? iblProbe()->cdfHeight() : 0u;

    m_renderer->setEnvironment(envView, envNits, sceneConfig.environmentRotation);
    m_renderer->setEnvImportanceSampling(marginalCdf, conditionalCdf, cdfW, cdfH);
    m_renderer->setHasEnvironment(hasEnv);

    // Capture environment state for the per-frame GI dispatch. When no env map is bound,
    // fall back to the renderer-owned placeholder view/sampler so the GI descriptor stays
    // valid — the shader gates all env reads on hasEnvMap.
    m_env.hasEnv = hasEnv;
    m_env.nits = envNits;
    m_env.view = hasEnv ? envView : VK_NULL_HANDLE; // VK14 nullDescriptor
    m_env.sampler = hasEnv ? envSampler : m_renderer->envSampler();
    m_env.marginalCdf = marginalCdf;
    m_env.conditionalCdf = conditionalCdf;
    m_env.cdfWidth = cdfW;
    m_env.cdfHeight = cdfH;
    if (hasEnv) {
        m_renderer->setSunShadow(sceneConfig.environmentRotation * iblProbe()->sunDirection(),
                                 iblProbe()->sunStrength());
    } else {
        m_renderer->setSunShadow(sm::float3(0.0f, 1.0f, 0.0f), 0.0f);
    }
    return true;
}

void Application::record(VkCommandBuffer cmd, const harmonia::app::RenderTarget& target) noexcept {
    m_asyncFrameActive = false;
    if (m_faultDiagnostics.firstError() != VK_SUCCESS) {
        return;
    }
    m_faultDiagnostics.beginFrame(frameIndex(), frameIndex() % 2U);
    // PERF5 10a: log the previous batch's per-pass GPU times for this slot, then
    // arm the slot this frame's timestamp hooks write into (PassTimer::beginFrame).
    m_passTimer.beginFrame(frameIndex() % 2U);

    // ANI2 (PERF3 follow-through): drive the shared TLAS update for animated
    // scenes on the shared animationClock() key. Outside a sequence capture the
    // clock is the raw per-render-frame tick (animationFrameIndex(), seconds =
    // tick / fps). In an ANI7 sequence render without a shutter it is pinned to
    // the output frame (all samples of output frame k render the same state, or
    // one capture-interval instant); with a shutter it advances once per
    // time-sample stratum across the exposure (sequenceSampleClock). The update
    // refits in place (periodic full rebuild) via the harmonia::scene_rt policy -
    // host one-shot submissions, ordered before this frame's work. A changed
    // clock key calls resetAccumulation() in the classic paths; in a sequence
    // capture the host owns the single reset per output frame instead.
    // TAA / motion-vector correctness for animated instances is ANI3 (shipped).
    // ANI4 renderer half: skin-carrying scenes enter the same tick block (a
    // skin-only scene has no tracks but its POSE changes with the tick): the
    // deformation runs after the stamp and before the TLAS update -
    //   stage matrices -> LBS dispatch -> copy -> BLAS refit -> TLAS.
    // ONE animation system (ANI7/ANI8): a single clock (seconds + change key)
    // drives EVERY animation consumer - scene stamping, deformation, TLAS
    // refit and the scripted camera - so they can never disagree (interval
    // captures sample time between integer ticks). Both guards below read the
    // SAME clock key; the camera keeps its own guard purely for reset
    // semantics: a camera bound to a STATIC node on a static scene must not
    // trip the animation block's accumulation reset (offline would never
    // converge) - that case re-places the camera idempotently instead.
    const harmonia::app::App::AnimationClock clock = animationClock(m_scene->animationFps());
    const bool cameraTick = m_cameraNodeId && clock.key != m_cameraTick;
    const auto placeCamera = [&] {
        if (!cameraTick) {
            return;
        }
        const auto cameraStart = std::chrono::steady_clock::now();
        m_cameraTick = clock.key;
        placeBoundCamera();
        if (m_tickTimingLogged) {
            using Millis = std::chrono::duration<double, std::milli>;
            harmonia::core::Logger::info("camera_timing_ms: {:.3f}",
                                         Millis(std::chrono::steady_clock::now() - cameraStart).count());
        }
    };
    if (!m_scene->hasAnimation()) {
        placeCamera(); // a static placement never evaluates the scene
    }
    if (m_scene->hasAnimation() || m_scene->hasSkins() || m_scene->hasMorphs()) {
        if (clock.key != m_lastAnimationTick) {
            m_lastAnimationTick = clock.key;
            const float seconds = static_cast<float>(clock.seconds);
            // PERF: the two host steps of a tick, timed when the frame timing is logged.
            const auto tickStart = std::chrono::steady_clock::now();
            if (m_scene->hasAnimation()) {
                m_scene->setAnimationTime(seconds);
                placeCamera(); // reads the same evaluated scene; no second evaluation
            }
            const auto stamped = std::chrono::steady_clock::now();
            if (m_deformPass.has_value()) {
                if (const VkResult deformResult = m_deformPass->execute(deviceContext(),
                                                                        commandPool(),
                                                                        *m_scene,
                                                                        seconds,
                                                                        m_scene->vertexRestBuffer(),
                                                                        m_scene->vertexBuffer(),
                                                                        m_scene->meshSceneVertexOffsets());
                    deformResult != VK_SUCCESS) {
                    // Latched: the host fails the frame through captureDiagnosticError().
                    static_cast<void>(m_faultDiagnostics.fail("vertex_deform", deformResult));
                }
            }
            if (const VkResult r = m_scene->updateTlas(deviceContext(), commandPool()); r != VK_SUCCESS) {
                // Latched for the same reason: a frame traced against a stale TLAS is wrong.
                static_cast<void>(m_faultDiagnostics.fail("tlas_update", r));
            }
            if (m_tickTimingLogged) {
                using Millis = std::chrono::duration<double, std::milli>;
                harmonia::core::Logger::info("tick_timing_ms: stamp {:.3f} | tlas {:.3f}",
                                             Millis(stamped - tickStart).count(),
                                             Millis(std::chrono::steady_clock::now() - stamped).count());
            }
            // A sequence capture restarts accumulation once per output frame
            // (in AppOffscreen) and owns that restart: with a shutter the time
            // changes once per time-sample stratum (consecutive samples share
            // one instant via timeSampleOfFrame), and all accumulate.
            if (!sequenceCaptureActive()) {
                resetAccumulation();
            }
            if (!config().outputFile.empty() && config().sequenceFrames == 0U && !m_animatedCaptureWarned) {
                m_animatedCaptureWarned = true;
                harmonia::core::Logger::warn(
                    "animated scene captured with --output but no --sequence-frames: accumulation restarts every "
                    "sample, so the capture is a single-sample last-tick image - use --sequence-frames <N> for "
                    "per-frame EXR/PNG output (ANI7)");
            }
        }
    }

    // A failed tick is latched: the host fails the frame after record(), so record nothing more of it.
    if (m_faultDiagnostics.firstError() != VK_SUCCESS) {
        return;
    }
    m_renderer->setRngState(frameIndex(), config().rngSeed, config().deterministicReplay);

    const CameraMatrices cam = computeCameraMatrices(target);
    const sm::float4x4& proj = cam.proj;
    const sm::float4x4& view = cam.view;
    const sm::float4x4& curViewProj = cam.viewProj;

    // harmonia::renderer::Camera-cut detection: disable the Hi-Z occlusion test for one frame after a large view
    // change so newly disoccluded meshlets (whose stale visibility is 0) are drawn instead of
    // wrongly culled. Uses view-direction angle + focus-relative translation (scale-independent).
    {
        const sm::float3 curDir = sm::normalize(m_camera.target - m_camera.position);
        const float focusDist = sm::length(m_camera.target - m_camera.position);
        bool cut = !m_hiZPrevValid;
        if (m_hiZPrevValid) {
            const float posDelta = sm::length(m_camera.position - m_hiZPrevPos);
            const float cosAng = sm::clamp(sm::dot(curDir, m_hiZPrevDir), -1.0f, 1.0f);
            const float angle = std::acos(cosAng);
            cut = (angle > kCameraCutAngleThreshold) ||
                  (posDelta > kCameraCutPositionFraction * std::max(focusDist, 1e-3f));
        }
        m_renderer->setHiZTestEnabled(!cut);
        m_hiZPrevPos = m_camera.position;
        m_hiZPrevDir = curDir;
        m_hiZPrevValid = true;
    }

    m_faultDiagnostics.beginStage(FaultStage::InitialGraphics, cmd, "graphics");
    dispatchLightCull(cmd, proj, view);

    m_renderer->recordFrame(cmd);

    const bool giEnabled = giActive();

    const bool smsFrame = giEnabled && m_giPass.usesSms(m_scene->emissiveTriangleCount(), m_sceneMaxDepth);
    if (m_asyncComputeEnabled && giEnabled && !smsFrame) {
        m_asyncFrameActive = true;
        submitAsyncCompute(cmd, target, view, curViewProj);
        return;
    }

    // The discriminating experiment isolates the existing async producer path;
    // silently changing to the single-queue fallback would change two variables.
    if (m_faultDiagnostics.enabled()) {
        static_cast<void>(
            m_faultDiagnostics.fail("stage_isolation_requires_async_non_sms_frame", VK_ERROR_INITIALIZATION_FAILED));
        return;
    }

    // ── Single-queue path (unchanged when async compute is unavailable or GI is off) ──
    submitSingleQueueGI(cmd, view, curViewProj);

    // Store current VP for use as prevViewProj next frame.
    m_prevViewProj = curViewProj;
    m_prevViewProjValid = true;

    // No compute pass wrote HDR this frame: leave HDR in GENERAL for host tonemap.
    m_renderer->transitionGbuffersForRecord(cmd, target.image, giEnabled);
}

Application::CameraMatrices
Application::computeCameraMatrices(const harmonia::app::RenderTarget& target) const noexcept {
    const float aspect = static_cast<float>(target.extent.width) / static_cast<float>(target.extent.height);
    sm::float4x4 proj = sm::perspective(sm::radians(m_camera.vfovDeg), aspect, m_camera.nearPlane, m_camera.farPlane);
    proj[1][1] *= -1.0f;
    if (m_cameraJitterEnabled) {
        proj = applyProjectionJitter(proj, cameraJitterNdc(frameIndex(), target.extent.width, target.extent.height));
    }
    const sm::float4x4 view = sm::lookAt(m_camera.position, m_camera.target, m_camera.up);
    return CameraMatrices{proj, view, proj * view};
}

void Application::dispatchLightCull(VkCommandBuffer cmd, const sm::float4x4& proj, const sm::float4x4& view) noexcept {
    if (m_scene && m_scene->lightCount() > 0 && m_lightCuller.tilesX() > 0) {
        m_lightCuller.dispatch(
            cmd, m_scene->lightBuffer(), m_scene->lightCount(), proj, view, m_camera.nearPlane, m_camera.farPlane);
    }
}

void Application::submitSingleQueueGI(VkCommandBuffer cmd,
                                      const sm::float4x4& view,
                                      const sm::float4x4& curViewProj) noexcept {
    if (!giActive()) {
        return;
    }

    GiPass::FrameParams gp = buildGiFrameParams(view, curViewProj);
    m_pendingMvp = buildMotionVectorParams(curViewProj);
    m_passTimer.giBegin(cmd);
    m_giPass.record(cmd, gp);
    m_passTimer.giEnd(cmd);
}

void Application::onSceneFrameReady(VkCommandBuffer cmd) noexcept {
    if (!giActive())
        return;
    m_faultDiagnostics.beginStage(FaultStage::Motion, cmd, "graphics");
    // The host invokes this only after a resumable scene frame is complete.
    // Keep dependent presentation work out of both initial GI queue paths.
    if (m_motionVectorPass.isInitialized()) {
        m_passTimer.motionBegin(cmd);
        m_motionVectorPass.record(cmd, m_pendingMvp);
        m_passTimer.motionEnd(cmd);
    }
    if (m_taaPass.isInitialized() && m_useTaa && m_cameraMoving) {
        m_passTimer.taaBegin(cmd);
        m_taaPass.record(cmd,
                         TaaPass::FrameParams{
                             .alpha = kTaaBlendAlpha,
                             .firstFrame = false,
                         });
        m_passTimer.taaEnd(cmd);
    }
}

bool Application::onResize(VkExtent2D extent) noexcept {
    // False stops the run (exit code 1): a renderer without its G-buffers or GI pass must not record on.
    if (!m_renderer) {
        return true; // nothing extent-dependent exists before onInitialize
    }

    // Shut down GiPass and MotionVectorPass first — their descriptor sets reference the old
    // GBuffer image views that ForwardRenderer::resize() is about to destroy.
    m_giPass.shutdown();
    m_motionVectorPass.shutdown();
    m_taaPass.shutdown();

    // Resize ForwardRenderer: recreates depth/GBuffer at new extent, updates
    // the HDR image handles (App::handleResize has already recreated the HDR image).
    if (!m_renderer->resize(extent.width, extent.height, hdrImage().handle(), hdrImage().view())) {
        harmonia::core::Logger::error("ForwardRenderer resize failed");
        return false;
    }

    // Reinitialize LightCuller for the new tile grid.
    m_lightCuller.shutdown();
    if (!m_lightCuller.initialize(deviceContext(), extent.width, extent.height)) {
        harmonia::core::Logger::warn("LightCuller resize failed — direct loop fallback active");
    } else {
        m_renderer->setTileBuffers(m_lightCuller.tileLightCountsBuffer(),
                                   m_lightCuller.tileLightIndicesBuffer(),
                                   m_lightCuller.tilesX(),
                                   m_lightCuller.tilesY());
    }

    // Reinitialize GiPass with new HDR/GBuffer views from the resized ForwardRenderer.
    {
        const GiPass::Config giCfg{
            .width = extent.width,
            .height = extent.height,
            .hdrImage = hdrImage().handle(),
            .hdrView = hdrImage().view(),
            .giBufferImage = m_renderer->giBufferImage(),
            .giBufferView = m_renderer->giBufferView(),
            .gbufferImage = m_renderer->gbufferImage(),
            .gbufferView = m_renderer->gbufferView(),
            .smsEnabled = m_smsMode != SmsMode::Off,
            .smsPartitionResolution = m_smsPartitionResolution,
            .smsSpatialReuse = m_smsMode == SmsMode::Reuse,
            .smsFrameDeadlineSeconds = smsFrameDeadlineSeconds(),
            .aov = config().aov,
        };
        if (!m_giPass.initialize(deviceContext(), giCfg, commandPool())) {
            harmonia::core::Logger::error("GiPass resize failed");
            return false;
        }
        m_renderer->setRestirDiActive(giActive() && (m_useRestirDi || m_useRestirPt));

        // Reinitialize MotionVectorPass with the new GBuffer view and extent.
        if (m_giPass.isInitialized()) {
            const MotionVectorPass::Config mvCfg{
                .width = extent.width,
                .height = extent.height,
                .giBufferImage = m_renderer->giBufferImage(),
                .giBufferView = m_renderer->giBufferView(),
            };
            if (!m_motionVectorPass.initialize(deviceContext(), mvCfg)) {
                harmonia::core::Logger::warn("MotionVectorPass resize failed — static history fallback active");
            }
        }
    }

    // Reinitialize TaaPass with new extent and views (interactive window only).
    if (m_motionVectorPass.isInitialized() && m_useTaa && !isOffscreenCapture()) {
        const TaaPass::Config taaCfg{
            .width = extent.width,
            .height = extent.height,
            .hdrImage = hdrImage().handle(),
            .hdrView = hdrImage().view(),
            .motionVecView = m_motionVectorPass.motionVectorImageView(),
        };
        if (!m_taaPass.initialize(deviceContext(), taaCfg)) {
            harmonia::core::Logger::warn("TaaPass resize failed — TAA disabled");
        }
    }

    // Invalidate the previous VP on resize so the first post-resize frame uses
    // curVP == prevVP (zero motion vectors), preventing a one-frame disocclusion spike.
    m_prevViewProjValid = false;
    return true;
}

std::pair<VkCommandBuffer, VkSemaphore> Application::onBeforeSceneStages(VkCommandBuffer renderCmd) noexcept {
    if (!m_asyncFrameActive || !giActive()) {
        return {renderCmd, VK_NULL_HANDLE};
    }

    const std::uint32_t slot = frameIndex() % 2U;
    const std::uint32_t gfxFamily = deviceContext().graphicsFamily;
    const std::uint32_t asyncFamily = deviceContext().asyncComputeQueueFamily;

    if (!m_faultDiagnostics.enabled()) {
        // ── Submit 1: graphics (raster + release barriers) ──
        if (const VkResult result = vkEndCommandBuffer(renderCmd); result != VK_SUCCESS) {
            static_cast<void>(m_faultDiagnostics.fail("end_initial_graphics", result));
            return {VK_NULL_HANDLE, VK_NULL_HANDLE};
        }
        const VkCommandBufferSubmitInfo gfxCmdInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .pNext = nullptr,
            .commandBuffer = renderCmd,
            .deviceMask = 0,
        };
        const VkSemaphoreSubmitInfo gfxSignal{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_gfxDoneSemaphores[slot],
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            .deviceIndex = 0,
        };
        const VkSubmitInfo2 gfxSubmit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .pNext = nullptr,
            .flags = 0,
            .waitSemaphoreInfoCount = 0,
            .pWaitSemaphoreInfos = nullptr,
            .commandBufferInfoCount = 1,
            .pCommandBufferInfos = &gfxCmdInfo,
            .signalSemaphoreInfoCount = 1,
            .pSignalSemaphoreInfos = &gfxSignal,
        };
        if (const VkResult r = vkQueueSubmit2(deviceContext().graphicsQueue, 1, &gfxSubmit, VK_NULL_HANDLE);
            r != VK_SUCCESS) {
            harmonia::core::Logger::error("async compute graphics submit failed: {}", static_cast<std::int32_t>(r));
            static_cast<void>(m_faultDiagnostics.fail("initial_graphics_submit", r));
            return {VK_NULL_HANDLE, VK_NULL_HANDLE};
        }

        // ── Submit 2: async compute (GI only) ──
        const VkCommandBufferSubmitInfo asyncCmdInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .pNext = nullptr,
            .commandBuffer = m_asyncCmdBufs[slot],
            .deviceMask = 0,
        };
        const VkSemaphoreSubmitInfo asyncWaitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_gfxDoneSemaphores[slot],
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .deviceIndex = 0,
        };
        const VkSemaphoreSubmitInfo asyncSignal{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_asyncSemaphores[slot],
            .value = 0,
            .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .deviceIndex = 0,
        };
        // MOD2: timeline semaphore signal replaces the VkFence — monotonically increasing
        // value tracks completion for this slot (the host waits for value-2 in 2 frames).
        ++m_asyncSignalValue;
        const VkSemaphoreSubmitInfo timelineSignalInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .semaphore = m_asyncTimelineSemaphore,
            .value = m_asyncSignalValue,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .deviceIndex = 0,
        };
        const VkSemaphoreSubmitInfo asyncSignals[2] = {asyncSignal, timelineSignalInfo};
        const VkSubmitInfo2 asyncSubmit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .pNext = nullptr,
            .flags = 0,
            .waitSemaphoreInfoCount = 1,
            .pWaitSemaphoreInfos = &asyncWaitInfo,
            .commandBufferInfoCount = 1,
            .pCommandBufferInfos = &asyncCmdInfo,
            .signalSemaphoreInfoCount = 2,
            .pSignalSemaphoreInfos = asyncSignals,
        };
        if (const VkResult r = vkQueueSubmit2(deviceContext().asyncComputeQueue, 1, &asyncSubmit, VK_NULL_HANDLE);
            r != VK_SUCCESS) {
            harmonia::core::Logger::error("async compute submit failed: {}", static_cast<std::int32_t>(r));
            static_cast<void>(m_faultDiagnostics.fail("async_submit", r));
            return {VK_NULL_HANDLE, VK_NULL_HANDLE};
        }
    }

    // ── Open m_stagesCmdBufs[slot] (graphics family) for scene stages ──
    VkCommandBuffer stagesCmd = m_stagesCmdBufs[slot];
    if (const VkResult result = vkResetCommandBuffer(stagesCmd, 0); result != VK_SUCCESS) {
        static_cast<void>(m_faultDiagnostics.fail("reset_scene_stages", result));
        return {VK_NULL_HANDLE, VK_NULL_HANDLE};
    }
    constexpr VkCommandBufferBeginInfo stagesBegin{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    };
    if (const VkResult result = vkBeginCommandBuffer(stagesCmd, &stagesBegin); result != VK_SUCCESS) {
        static_cast<void>(m_faultDiagnostics.fail("begin_scene_stages", result));
        return {VK_NULL_HANDLE, VK_NULL_HANDLE};
    }

    // GRAPHICS ACQUIRE: reclaim ownership of the shared images from the async queue.
    // Layout transitions happen here (in the acquire barriers), not in the release.
    const VkImageMemoryBarrier2 hdrAcquire{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = asyncFamily,
        .dstQueueFamilyIndex = gfxFamily,
        .image = hdrImage().handle(),
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    // gbuffer: was SHADER_READ_ONLY after GiPass; acquire and transition to GENERAL for denoiser.
    const VkImageMemoryBarrier2 gbufferAcquire{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = asyncFamily,
        .dstQueueFamilyIndex = gfxFamily,
        .image = m_renderer->gbufferImage(),
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    const VkImageMemoryBarrier2 giBufferAcquire{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = asyncFamily,
        .dstQueueFamilyIndex = gfxFamily,
        .image = m_renderer->giBufferImage(),
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    // depth stays on graphics queue — just the layout transition for the denoiser.
    const VkImageMemoryBarrier2 depthToGeneral{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = m_renderer->depthImage(),
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };

    const std::array<VkImageMemoryBarrier2, 4> gfxAcquire{hdrAcquire, gbufferAcquire, giBufferAcquire, depthToGeneral};
    harmonia::core::pipelineBarrier(stagesCmd, gfxAcquire);

    // Motion vectors and TAA are deferred to onSceneFrameReady on this graphics
    // command buffer, after any GI continuation has completed.

    return {stagesCmd, m_faultDiagnostics.enabled() ? VK_NULL_HANDLE : m_asyncSemaphores[slot]};
}

void Application::placeBoundCamera() {
    if (!m_cameraNodeId || m_scene == nullptr || m_scene->attachedScene() == nullptr || m_renderer == nullptr) {
        return;
    }
    const auto pose = aether::SceneAnimator::cameraPoseFromEvaluated(*m_scene->evaluatedScene());
    if (!pose) {
        return; // hand-built scene without a placement - keep the current view
    }
    m_camera = harmonia::renderer::CameraAssembly::fromPose(m_camera, *pose);
    m_renderer->setCamera(m_camera);
}

void Application::onUpdate(float dtSeconds) {
    if (!m_cameraNodeId) {
        // ANI8: a node-bound camera is SCRIPTED - the interactive controller
        // must not clobber the placed pose (navigation is ignored while bound).
        m_camera.position = m_camCtrl.integrate(m_camera.position, dtSeconds);
        m_camera.target = m_camera.position + m_camCtrl.forward();
        m_camera.up = sm::float3{0.0f, 1.0f, 0.0f};
    }
    m_renderer->setCamera(m_camera);

    // Restart progressive accumulation whenever the view changes so a moving
    // camera doesn't smear across viewpoints and a stationary one converges.
    // Cadence-independent by construction: the --frames-per-flip gate only
    // throttles the PRESENT half (Harmonia's AppPresent); rendering and this
    // reset decision run on every iteration. A sequence capture owns the
    // restart per output frame: with a shutter the camera moves from sample to
    // sample inside a frame, and those samples are the one exposure.
    const float ev100 = m_camera.physical.ev100();
    const bool viewChanged = m_viewGate.update(m_camera.position, m_camera.target, m_camera.up, ev100);
    if (viewChanged && !sequenceCaptureActive()) {
        resetAccumulation();
    }
    // TAA gate: a changed view means this frame is a fresh, non-accumulated sample where TAA
    // provides temporal stability; a static view is converged by progressive accumulation, so
    // TAA is skipped to avoid blurring the converged result.
    m_cameraMoving = viewChanged;

    // Update window title with FPS every second
    static std::uint64_t fpsLastTick = SDL_GetTicksNS();
    static std::uint32_t fpsFrames = 0;
    ++fpsFrames;
    const std::uint64_t fpsDelta = SDL_GetTicksNS() - fpsLastTick;
    if (fpsDelta >= 1'000'000'000ULL) {
        const float fps = static_cast<float>(fpsFrames) * 1e9f / static_cast<float>(fpsDelta);
        const float ms = 1000.0f / fps;
        SDL_SetWindowTitle(window(),
                           (std::string("Theia  |  ") + std::to_string(static_cast<int>(fps)) + " FPS  " +
                            std::to_string(std::trunc(ms * 10.0f) / 10.0f).substr(0, 4) + " ms" + "  |  EV100 " +
                            std::to_string(std::trunc(m_camera.physical.ev100() * 10.0f) / 10.0f).substr(0, 4) +
                            "  |  RMB = look  WASD = move  [/] = EV100")
                               .c_str());
        fpsFrames = 0;
        fpsLastTick = SDL_GetTicksNS();
    }
}

} // namespace theia
