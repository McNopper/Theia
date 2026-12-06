#ifndef THEIA_RENDERER_FORWARDRENDERER_HPP
#define THEIA_RENDERER_FORWARDRENDERER_HPP

#include <volk/volk.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <slang-math/slang-math.hpp>
#include <span>

#include "harmonia/DeviceContext.hpp"
#include "harmonia/core/Buffer.hpp"
#include "harmonia/core/CommandPool.hpp"
#include "harmonia/core/DescriptorBufferWriter.hpp"
#include "harmonia/core/Image.hpp"
#include "harmonia/core/VulkanHandle.hpp"
#include "harmonia/renderer/Camera.hpp"
#include "theia/cull/GpuCullPass.hpp"
#include "theia/cull/GpuDrivenState.hpp"
#include "theia/depth/HiZPass.hpp"
#include "theia/renderer/RendererConstants.hpp"

namespace theia {

class Scene;

/// GPU-driven forward renderer using Vulkan 1.4 features.
/// - Dynamic rendering (no render passes)
/// - harmonia::scene::Mesh shaders (VK_EXT_mesh_shader) for GPU-driven geometry
/// - Depth pre-pass ready (depth target owned here)
///
/// The HDR color target is owned by Application (same as Hyperion''s hdrImage)
/// and passed in via Config so harmonia::presentation::ToneMapper can read it as a storage image.
class ForwardRenderer {
  public:
    struct Config {
        std::uint32_t width = 1024;
        std::uint32_t height = 768;
        VkFormat outputFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
        VkImage hdrImage = VK_NULL_HANDLE; ///< externally owned HDR color target
        VkImageView hdrImageView = VK_NULL_HANDLE;
    };

    /// harmonia::renderer::Camera parameters. Uses the shared harmonia::renderer::Camera::Params so both
    /// Hyperion and Theia describe their cameras with the same type.
    /// ForwardRenderer reads: position, target, up, vfovDeg, nearPlane,
    /// farPlane, and physical.ev100() for exposure.
    using CameraParams = harmonia::renderer::Camera::Params;

    ForwardRenderer() = default;
    ~ForwardRenderer();

    bool initialize(const harmonia::DeviceContext& ctx, const Config& config);
    void shutdown();

    /// Resize to a new extent after the host (App) has recreated the HDR image.
    /// Recreates depth/GBuffer targets; the pipeline and descriptors are unchanged.
    bool resize(std::uint32_t width, std::uint32_t height, VkImage hdrImage, VkImageView hdrImageView) noexcept;

    /// Set the scene to draw. The cull pass makes room for every instance of it.
    void setScene(const Scene* scene) {
        m_scene = scene;
        m_desc.texturesBoundFor = nullptr;
        if (scene != nullptr) {
            // reserve() reports its own failure and leaves the capacity as is;
            // the cull pass then draws only what the list holds.
            (void)m_gpu.gpuCullPass.reserve(scene->instanceCount());
        }
    }
    void setCamera(const CameraParams& cam) { m_camera = cam; }

    /// The thin-lens parameters shared with the GI descriptor binding.
    [[nodiscard]] const harmonia::core::Buffer& lensBuffer() const noexcept { return m_lensBuffer; }
    /// Bind the raw environment panorama (set 2: linear sampler at binding 3, raw env at
    /// binding 4). The RT-GI compute stage supplies all indirect lighting, so the forward
    /// pass samples only the raw env for the sky background / transparent env path. When no
    /// env map is present pass VK_NULL_HANDLE — a 1×1 placeholder is bound so the descriptor
    /// stays valid (sky/GI gate reads on hasEnv).
    void setEnvironment(VkImageView rawEnvView,
                        float envUnitNits,
                        sm::quaternion environmentRotation = {0.0F, 0.0F, 0.0F, 1.0F});
    /// Env sampler / placeholder view owned by the renderer, used to keep the env descriptor
    /// set valid when a scene has no environment map (sky/GI gate reads on hasEnv).
    [[nodiscard]] VkSampler envSampler() const noexcept { return m_envSampler; }
    // VK14: no dummyEnvView — nullDescriptor handles absent env.
    /// Bind env-importance CDF buffers used by transparent-path stochastic env sampling.
    void setEnvImportanceSampling(const harmonia::core::Buffer* marginalCdf,
                                  const harmonia::core::Buffer* conditionalCdf,
                                  std::uint32_t width,
                                  std::uint32_t height) noexcept {
        m_envMarginalCdf = marginalCdf;
        m_envConditionalCdf = conditionalCdf;
        m_envImportanceWidth = width;
        m_envImportanceHeight = height;
    }

    /// Whether the current scene has an environment map (draws env sky vs black).
    void setHasEnvironment(bool hasEnv) noexcept { m_hasEnv = hasEnv; }

    /// Configure ray-traced directional ("sun") shadows from the dominant IBL light.
    /// dirToSun is the world-space direction pointing toward the sun; strength in [0,1]
    /// scales how dark the cast shadow is (0 disables sun shadows entirely).
    void setSunShadow(const sm::float3& dirToSun, float strength) noexcept {
        m_sunDir = dirToSun;
        m_sunStrength = strength;
    }
    /// Presentation-only constant indirect ambient term (default off for parity).
    void setIndirectAmbient(float strength) noexcept { m_indirectAmbientStrength = std::max(0.0f, strength); }
    /// A4: when ReSTIR DI owns emissive-triangle direct lighting (in GiPass), the forward
    /// pass must skip its emissive-derived rect/area lights to avoid double-counting.
    /// Encoded as bit 1 of the `giEnabled` push constant. Punctual lights are unaffected.
    void setRestirDiActive(bool active) noexcept {
        m_render.giEnabled = (m_render.giEnabled & ~2U) | (active ? 2U : 0U);
    }
    /// Max transparent gather depth for coverage/transmission rays (scene max_depth).
    void setTransparentMaxDepth(std::uint32_t depth) noexcept { m_render.transparentMaxDepth = std::max(1u, depth); }
    /// Per-frame RNG state plumbed into shader push constants.
    void setRngState(std::uint32_t frameSampleIndex, std::uint32_t baseSeed, bool deterministicReplay) noexcept {
        m_render.frameSampleIndex = frameSampleIndex;
        m_render.rngBaseSeed = baseSeed;
        m_render.deterministicReplay = deterministicReplay;
    }
    void setCameraJitterEnabled(bool enabled) noexcept { m_render.cameraJitterEnabled = enabled; }
    /// Two-tier output contract: OFF in estimator-pure capture (--output); ON interactively.
    void setFireflyClampEnabled(bool enabled) noexcept { m_render.fireflyClampEnabled = enabled; }
    void setRngDebug(bool enabled) noexcept { m_render.rngDebug = enabled ? 1U : 0U; }

    /// Enable/disable the Hi-Z occlusion test for the NEXT frame. Disabled on a camera cut
    /// (large motion) so newly disoccluded geometry is drawn conservatively.
    void setHiZTestEnabled(bool enabled) noexcept { m_gpu.hiZTestEnabled = enabled; }

    /// Update tile light list buffers (called by LightCuller each frame before recordFrame).
    void setTileBuffers(const harmonia::core::Buffer& tileLightCounts,
                        const harmonia::core::Buffer& tileLightIndices,
                        std::uint32_t tilesX,
                        std::uint32_t tilesY);

    /// Record scene geometry rendering into cmd.
    /// Transitions hdrImage UNDEFINED/GENERAL -> ATTACHMENT_OPTIMAL, renders, leaves it there.
    /// Application::mainLoop() will barrier it to GENERAL before the harmonia::presentation::ToneMapper.
    void recordFrame(VkCommandBuffer cmd);

    // Thin GBuffer (RGBA16F: xyz=view-space normal [0,1], w=roughness) for SSR.
    [[nodiscard]] VkImageView gbufferView() const noexcept { return m_gbufferTarget.view(); }
    [[nodiscard]] VkImage gbufferImage() const noexcept { return m_gbufferTarget.handle(); }
    // GI GBuffer (RGBA32F: xyz=world-space primary hit position, w=asfloat(materialIdx+1)) for GiPass.
    [[nodiscard]] VkImageView giBufferView() const noexcept { return m_giBufferTarget.view(); }
    [[nodiscard]] VkImage giBufferImage() const noexcept { return m_giBufferTarget.handle(); }
    [[nodiscard]] VkImageView depthView() const noexcept { return m_depthTarget.view(); }
    [[nodiscard]] VkImage depthImage() const noexcept { return m_depthTarget.handle(); }

    /// Transitions the renderer-owned gbuffer/depth attachments to GENERAL for
    /// the async-compute GI consumption, plus the caller-owned HDR image. The
    /// narrow face the demo record flow uses (no direct pass/device access).
    void transitionGbuffersForRecord(VkCommandBuffer cmd, VkImage hdrImage, bool giEnabled) noexcept;

  private:
    struct alignas(16) MeshPushConstants {
        sm::float4x4 viewProj; ///< row-major — mul(pos, viewProj) = VP * pos directly
        sm::float4x4 view;
        sm::float4 cameraPos;  ///< xyz = world-space camera position
        float exposure = 0.0f; ///< 1 / 2^EV100 (Cycles film_exposure convention) — same as Hyperion
        std::uint32_t lightCount = 0;
        std::uint32_t emissiveTriangleCount = 0;
        std::uint32_t tilesX = 0; ///< screen width / 16
        std::uint32_t tilesY = 0; ///< screen height / 16
        std::uint32_t screenWidth = 0;
        std::uint32_t screenHeight = 0;
        std::uint32_t transparentMaxDepth = 2; ///< transparent gather depth
        std::uint32_t frameSampleIndex = 0;    ///< per-frame sample counter for stochastic stages
        std::uint32_t rngBaseSeed = 0;         ///< base seed for composeRngSeed(pixel, frame, bounce, seed)
        std::uint32_t rngFlags = 0;            ///< bit0 = deterministic replay, bit1 = RNG debug view,
                                               ///< bit2 = firefly clamp enabled (0 = estimator-pure capture)
        std::uint32_t cullPhase = 0;           ///< Hi-Z pass: 0 = draw all, 1 = prev-visible, 2 = remaining + Hi-Z
        std::uint32_t envImportanceWidth = 0;  ///< CDF width; 0 disables env importance sampling
        std::uint32_t envImportanceHeight = 0; ///< CDF height
        std::uint32_t hiZMipCount = 0;         ///< Hi-Z mip levels; 0 disables the occlusion test
        std::uint32_t giEnabled = 0;           ///< bit1 set = ReSTIR DI/PT owns emissive direct (skip rect lights)
        sm::float4 sunDirection;               ///< xyz = world dir toward sun, w = shadow strength (0 disables)
        sm::float4 shadowParams;       ///< x = ray tMin, y = sky ambient floor, z = env_unit_nits, w = |proj[0][0]|
        sm::float4 presentationParams; ///< x = indirect ambient, y = pass flag, z = debug ray-hit, w = |proj[1][1]|
    };
    static_assert(sizeof(MeshPushConstants) == 256);
    bool createDepthTarget();
    bool createPipeline();
    bool createDescriptorSetLayouts();
    bool createOneSetLayout(std::span<const VkDescriptorSetLayoutBinding> bindings,
                            std::span<const VkDescriptorBindingFlags> bindingFlags,
                            const char* errorMessage,
                            harmonia::core::UniqueDescriptorSetLayout& out);
    bool createPipelineLayouts();
    bool createOpaquePipeline();
    bool createTransparentPipeline();
    bool createSkyPipeline();
    VkShaderModule loadShaderModule(const char* filename);
    /// Record one opaque meshlet draw for the given cull phase / Hi-Z mip count.
    void drawOpaque(VkCommandBuffer cmd,
                    const MeshPushConstants& pcBase,
                    std::uint32_t cullPhase,
                    std::uint32_t hiZMipCount);
    void prepareAttachments(VkCommandBuffer cmd);
    void updateSceneDescriptors(VkCommandBuffer cmd);
    void beginSceneRendering(VkCommandBuffer cmd, VkAttachmentLoadOp loadOp);
    void bindMeshSets(VkCommandBuffer cmd);
    void recordSky(VkCommandBuffer cmd);
    void recordTransparent(VkCommandBuffer cmd, const MeshPushConstants& pcBase);
    void recordOpaquePass(VkCommandBuffer cmd, const MeshPushConstants& pcBase);

    struct PipelineBuildState {
        VkShaderModule taskModule = VK_NULL_HANDLE;
        VkShaderModule meshModule = VK_NULL_HANDLE;
        VkShaderModule fragModule = VK_NULL_HANDLE;
        VkPipelineViewportStateCreateInfo viewport{};
        VkPipelineRasterizationStateCreateInfo rasterization{};
        VkPipelineMultisampleStateCreateInfo multisample{};
        VkPipelineVertexInputStateCreateInfo vertexInput{};
        std::array<VkDynamicState, 2> dynamicStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamicState{};
        std::array<VkFormat, 3> colorFormats{};
        VkPipelineRenderingCreateInfo rendering{};
    } m_pipelineBuild{};

    Config m_config{};
    CameraParams m_camera{};
    harmonia::core::Buffer m_lensBuffer; // radius/focus distance, read by raster and GI
    const harmonia::DeviceContext* m_ctx = nullptr;
    const Scene* m_scene = nullptr;

    // Depth-only target (color target is externally owned)
    harmonia::core::Image m_depthTarget;
    // Thin GBuffer target (RGBA16F: view-space normal + roughness)
    harmonia::core::Image m_gbufferTarget;
    // GI GBuffer target (RGBA32F: world-space primary hit position + material index)
    harmonia::core::Image m_giBufferTarget;

    // harmonia::scene::Mesh + fragment graphics pipeline
    harmonia::core::UniquePipelineLayout m_pipelineLayout;
    harmonia::core::UniquePipeline m_graphicsPipeline;
    harmonia::core::UniquePipeline m_graphicsPipelineTransparent;

    // Sky/background fullscreen pipeline (samples env panorama, or black).
    struct SkyPushConstants {
        sm::float4x4 invViewProj;
        sm::float4 cameraPos;
        float exposure = 0.0f;
        std::uint32_t hasEnv = 0;
        float envScale = 0.0f; ///< env_unit_nits — physical cd/m² per raw EXR unit
        std::uint32_t _pad1 = 0;
        sm::quaternion environmentRotation{0.0F, 0.0F, 0.0F, 1.0F}; ///< map-local direction to world
    };
    static_assert(sizeof(SkyPushConstants) == 112);
    static_assert(offsetof(SkyPushConstants, environmentRotation) == 96);
    harmonia::core::UniquePipelineLayout m_skyPipelineLayout;
    harmonia::core::UniquePipeline m_skyPipeline;
    bool m_hasEnv = false;
    sm::float3 m_sunDir{0.0f, 1.0f, 0.0f}; ///< world dir toward dominant IBL light
    float m_sunStrength = 0.0f;            ///< [0,1] ray-traced sun shadow strength
    float m_indirectAmbientStrength = 0.0f;
    /// Render-state / RNG cohort (extracted, R8/CH9): flags + per-frame state plumbed into
    /// the mesh-shader push constants.
    struct RenderState {
        std::uint32_t giEnabled = 0;  ///< bit1 = ReSTIR DI/PT owns emissive direct (forward skips rect lights)
        float debugRayHitMode = 0.0f; ///< 0=off, 1=ray-hit albedo, 2=ray-hit radiance
        std::uint32_t transparentMaxDepth = 2;
        std::uint32_t frameSampleIndex = 0;
        std::uint32_t rngBaseSeed = 0x12345678U;
        bool deterministicReplay = false;
        bool cameraJitterEnabled = true;
        bool fireflyClampEnabled = true; ///< 0 in estimator-pure capture (two-tier contract)
        std::uint32_t rngDebug = 0;
    } m_render;

    /// Descriptor-binding cohort (extracted, R8/CH9): the four mesh-shader descriptor sets
    /// (geometry / material+light / IBL / bindless-texture) + their layouts + the pool.
    /// MOD1: descriptor buffer writers replace pool + allocated sets.
    struct DescriptorState {
        harmonia::core::UniqueDescriptorSetLayout meshSetLayout;    ///< set 0: geometry buffers
        harmonia::core::UniqueDescriptorSetLayout matSetLayout;     ///< set 1: material/lighting buffers
        harmonia::core::UniqueDescriptorSetLayout iblSetLayout;     ///< set 2: IBL textures + samplers
        harmonia::core::UniqueDescriptorSetLayout textureSetLayout; ///< set 3: bindless material textures
        harmonia::core::DescriptorBufferWriter mesh;
        harmonia::core::DescriptorBufferWriter mat;
        harmonia::core::DescriptorBufferWriter ibl;
        harmonia::core::DescriptorBufferWriter texture;
        const Scene* texturesBoundFor = nullptr; ///< scene the bindless set was last written for
    } m_desc;

    VkDescriptorImageInfo m_envSamplerInfo{};
    VkDescriptorImageInfo m_envRawInfo{};
    const harmonia::core::Buffer* m_envMarginalCdf = nullptr;
    const harmonia::core::Buffer* m_envConditionalCdf = nullptr;
    std::uint32_t m_envImportanceWidth = 0;
    std::uint32_t m_envImportanceHeight = 0;
    float m_envUnitNits = 1.0f;                                   ///< env_unit_nits for the raw-env sky background
    sm::quaternion m_environmentRotation{0.0F, 0.0F, 0.0F, 1.0F}; ///< map-local direction to world

    // VK14: no dummy env/tile resources — nullDescriptor handles absent bindings.
    harmonia::core::UniqueSampler m_envSampler;
    // VK14: no dummy resources.

    // Tile-based light culling buffers (set by LightCuller before each recordFrame).
    const harmonia::core::Buffer* m_tileLightCountsBuf = nullptr;
    const harmonia::core::Buffer* m_tileLightIndicesBuf = nullptr;
    std::uint32_t m_tilesX = 0;
    std::uint32_t m_tilesY = 0;
    // Dummy 1-element buffers bound when no tile data is available (fallback to full light loop).
    // VK14: no tile dummies.

    bool m_initialized = false;
    bool m_hdrFirstUse = true; ///< tracks whether HDR image is still in UNDEFINED layout

    /// GPU-driven rendering state (frustum cull + DGC + two-pass Hi-Z + meshlet visibility).
    /// Extracted to its own class (R8/CH9).
    GpuDrivenState m_gpu;
};

} // namespace theia
#endif // THEIA_RENDERER_FORWARDRENDERER_HPP
