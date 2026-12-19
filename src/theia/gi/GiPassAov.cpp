// GiPassAov.cpp - the light-path AOV second dispatch (LIGHT_PATH_AOV_DESIGN.md, Theia).
// TU split from GiPass.cpp (no behavior change): the diagnostic AOV resources, its
// per-frame dispatch and the bucket read-backs. The production kernel and the shared
// descriptor layout are untouched by everything in this file.

#include <cstring>
#include <harmonia/core/Logger.hpp>
#include <harmonia/core/PipelineBinaryCache.hpp>
#include <harmonia/core/ShaderModule.hpp>
#include <theia/renderer/ShaderPath.hpp>

#include "theia/gi/GiPass.hpp"

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-designated-field-initializers"
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

namespace theia {

bool GiPass::createAovResources(const harmonia::DeviceContext& ctx) {
    if (!m_cfg.aov) {
        return true;
    }
    // The AOV's own descriptor set (set 1) and a two-set pipeline layout: the
    // production set-0 layout stays at its proven 36 bindings - growing it flips the
    // driver's pipeline JIT into a ~90 s-per-pipeline regime (measured 2026-12-18).
    const VkDescriptorSetLayoutBinding aovBinding{
        0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    const VkDescriptorSetLayoutCreateInfo aovSetInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
        .bindingCount = 1,
        .pBindings = &aovBinding,
    };
    VkDescriptorSetLayout aovSetLayout{};
    if (vkCreateDescriptorSetLayout(m_ctx->device, &aovSetInfo, nullptr, &aovSetLayout) != VK_SUCCESS) {
        harmonia::core::Logger::error("GiPass: failed to create the AOV descriptor set layout");
        return false;
    }
    m_aovSetLayout = harmonia::core::UniqueDescriptorSetLayout{m_ctx->device, aovSetLayout};
    if (!m_aovDescWriter.init(*m_ctx, aovSetLayout, 1, "theia.gi.aovDescBuf")) {
        harmonia::core::Logger::error("GiPass: failed to create the AOV descriptor buffer");
        return false;
    }
    const VkPushConstantRange aovPcRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GiPushConstants)};
    const std::array<VkDescriptorSetLayout, 2> aovSets{*m_setLayout.ptr(), aovSetLayout};
    const VkPipelineLayoutCreateInfo aovLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .setLayoutCount = static_cast<std::uint32_t>(aovSets.size()),
        .pSetLayouts = aovSets.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &aovPcRange,
    };
    VkPipelineLayout aovPipelineLayout{};
    if (vkCreatePipelineLayout(m_ctx->device, &aovLayoutInfo, nullptr, &aovPipelineLayout) != VK_SUCCESS) {
        harmonia::core::Logger::error("GiPass: failed to create the AOV pipeline layout");
        return false;
    }
    m_aovPipelineLayout = harmonia::core::UniquePipelineLayout{m_ctx->device, aovPipelineLayout};

    auto module = harmonia::core::createShaderModule(m_ctx->device, shaderPath("gi.comp.aovMain.spv"));
    if (!module) {
        harmonia::core::Logger::error("GiPass: cannot load shader: gi.comp.aovMain.spv");
        return false;
    }
    harmonia::core::Logger::info("GiPass: creating compute pipeline theia.gi.aov (spv gi.comp.aovMain.spv)");
    const VkComputePipelineCreateInfo aovPipeInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = *module,
                  .pName = "main"},
        .layout = aovPipelineLayout,
    };
    auto aovPipelineResult = harmonia::core::PipelineBinaryCache::computePipeline(*m_ctx, aovPipeInfo, "theia.gi.aov");
    vkDestroyShaderModule(m_ctx->device, *module, nullptr);
    if (!aovPipelineResult) {
        harmonia::core::Logger::error("GiPass: failed to create the AOV second-dispatch pipeline");
        return false;
    }
    m_aovPipeline = harmonia::core::UniquePipeline{m_ctx->device, *aovPipelineResult};

    const std::uint64_t pixels = static_cast<std::uint64_t>(m_cfg.width) * m_cfg.height;
    auto created =
        harmonia::core::Buffer::create(ctx,
                                       pixels * 8u * 4u * sizeof(float),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                       VMA_MEMORY_USAGE_GPU_TO_CPU,
                                       "theia.gi.aovBuckets");
    if (!created || created->mappedData() == nullptr) {
        harmonia::core::Logger::error("GiPass: failed to create the AOV bucket buffer");
        return false;
    }
    m_aovBuf = std::move(*created);
    std::memset(m_aovBuf.mappedData(), 0, static_cast<std::size_t>(pixels * 8u * 4u * sizeof(float)));
    m_aovDescWriter.writeStorageBufferHandle(*m_ctx, 0, m_aovBuf);
    return true;
}

void GiPass::recordAov(VkCommandBuffer cmd, const GiPushConstants& pc, std::uint32_t gx, std::uint32_t gy) {
    if (!m_cfg.aov || m_aovPipeline == VK_NULL_HANDLE || m_frameError != VK_SUCCESS) {
        return;
    }
    const std::array<const harmonia::core::DescriptorBufferWriter* const, 2> aovWriters{&m_descWriters[m_activeSlot],
                                                                                        &m_aovDescWriter};
    harmonia::core::DescriptorBufferWriter::bindSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_aovPipelineLayout, 0, aovWriters);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_aovPipeline);
    vkCmdPushConstants(cmd, m_aovPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);
}

void GiPass::readAovBuckets(std::vector<float>& out) const {
    out.clear();
    const std::uint64_t pixels = static_cast<std::uint64_t>(m_cfg.width) * m_cfg.height;
    if (!m_aovBuf.isValid() || m_aovBuf.mappedData() == nullptr || pixels == 0) {
        return;
    }
    std::vector<float> raw(static_cast<std::size_t>(pixels * 8u * 4u));
    if (m_aovBuf.readData(raw.data(), raw.size() * sizeof(float)) != VK_SUCCESS) {
        harmonia::core::Logger::error("GiPass: AOV bucket read-back failed");
        return;
    }
    // Repack .xyz of each float4 to the tightly-packed 12-byte form the EXR writer wants
    // (the .w channel carries the conservation flag and the unused pad, not bucket data).
    out.resize(static_cast<std::size_t>(pixels * 8u * 3u));
    for (std::uint64_t i = 0; i < pixels * 8u; ++i) {
        out[static_cast<std::size_t>(i * 3u + 0u)] = raw[static_cast<std::size_t>(i * 4u + 0u)];
        out[static_cast<std::size_t>(i * 3u + 1u)] = raw[static_cast<std::size_t>(i * 4u + 1u)];
        out[static_cast<std::size_t>(i * 3u + 2u)] = raw[static_cast<std::size_t>(i * 4u + 2u)];
    }
}

void GiPass::readAovConservationFlags(std::vector<float>& out) const {
    out.clear();
    const std::uint64_t pixels = static_cast<std::uint64_t>(m_cfg.width) * m_cfg.height;
    if (!m_aovBuf.isValid() || m_aovBuf.mappedData() == nullptr || pixels == 0) {
        return;
    }
    std::vector<float> raw(static_cast<std::size_t>(pixels * 8u * 4u));
    if (m_aovBuf.readData(raw.data(), raw.size() * sizeof(float)) != VK_SUCCESS) {
        harmonia::core::Logger::error("GiPass: AOV conservation read-back failed");
        return;
    }
    out.resize(static_cast<std::size_t>(pixels));
    for (std::uint64_t p = 0; p < pixels; ++p) {
        out[static_cast<std::size_t>(p)] = raw[static_cast<std::size_t>(p * 8u * 4u + 3u)];
    }
}

} // namespace theia

#ifdef __clang__
#pragma clang diagnostic pop
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
