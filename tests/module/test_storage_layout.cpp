#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>

#include "fixtures/VulkanTestFixture.hpp"
#include "harmonia/core/Buffer.hpp"
#include "harmonia/core/DescriptorBufferWriter.hpp"
#include "harmonia/core/ShaderModule.hpp"
#include "harmonia/core/VulkanHandle.hpp"
#include "theia/gi/GiPass.hpp"

namespace theia {
struct GiPassStorageTestPeer {
    static constexpr VkDeviceSize diStride() noexcept { return GiPass::kReservoirStride; }
    static constexpr VkDeviceSize pathStride() noexcept { return GiPass::kPathReservoirStride; }
    static constexpr VkDeviceSize ptParamsStride() noexcept { return GiPass::kPtParamsStride; }
};
} // namespace theia

namespace {

/// Independent CPU oracle for the required field order; no production C++ type
/// or shader-generated expected bytes are shared with this structure.
struct alignas(16) ReservoirBits {
    std::array<std::uint32_t, 3> samplePoint;
    std::uint32_t W;
    std::uint32_t w_sum;
    std::uint32_t M;
    std::uint32_t candidateHash;
    std::uint32_t lightIdx;
    std::array<std::uint32_t, 3> sampleNormal;
};
static_assert(sizeof(ReservoirBits) == 48);

[[nodiscard]] std::array<ReservoirBits, 8> storageCases() {
    std::array<ReservoirBits, 8> cases{};
    for (std::size_t i = 0; i < cases.size(); ++i) {
        std::array<std::uint32_t, 12> words{};
        for (std::size_t j = 0; j < words.size(); ++j) {
            words[j] = 0x10203040U + static_cast<std::uint32_t>(i * 0x10101U + j * 0x1001U);
        }
        std::memcpy(&cases[i], words.data(), sizeof(ReservoirBits));
    }

    // Empty + signed zero, including a zero W and zero accumulated weight.
    cases[0].lightIdx = 0xFFFFFFFFU;
    cases[0].W = 0x00000000U;
    cases[0].w_sum = 0x00000000U;
    cases[0].M = 0U;
    cases[0].candidateHash = 0U;
    cases[0].samplePoint = {0x00000000U, 0x80000000U, 0x00000000U};
    cases[0].sampleNormal = {0x80000000U, 0x00000000U, 0x80000000U};

    // A selected-but-dark reservoir is nonempty and retains its candidate count/hash.
    cases[1].lightIdx = 7U;
    cases[1].W = 0U;
    cases[1].w_sum = 0U;
    cases[1].M = 8U;
    cases[1].candidateHash = 0xCAFEBABEU;

    // Unselected positive-weight state: no selected light, but tiny positive w_sum/M survive.
    cases[2].lightIdx = 0xFFFFFFFFU;
    cases[2].W = 0U;
    cases[2].w_sum = 1U; // smallest positive subnormal, bit-preserved
    cases[2].M = 8U;
    cases[2].candidateHash = 0U;

    // Inf and distinct NaN payloads in every floating-point field class. These are
    // codec controls, not a claim that production accepts non-finite estimates.
    cases[3].samplePoint = {0x7F800000U, 0xFF800000U, 0x7FC12345U};
    cases[3].W = 0x7F800000U;
    cases[3].w_sum = 0xFFCABCDEU;
    cases[3].sampleNormal = {0x7FC00001U, 0xFF800000U, 0x7F800000U};

    // Tiny positive W/w_sum and the largest ordinary M used by the DI cap.
    cases[4].W = 1U;
    cases[4].w_sum = 0x00800000U;
    cases[4].M = 20U;

    // Environment sentinel and arbitrary nonzero payload.
    cases[5].lightIdx = 0xFFFFFFFEU;
    cases[5].M = 20U;
    return cases;
}

void expectRecord(const std::byte* bytes, const ReservoirBits& expected, std::size_t index) {
    ReservoirBits actual{};
    std::memcpy(&actual, bytes, sizeof(ReservoirBits));
    // Padding is not payload; compare every declared field exactly.
    EXPECT_EQ(actual.samplePoint, expected.samplePoint) << "case " << index;
    EXPECT_EQ(actual.W, expected.W) << "case " << index;
    EXPECT_EQ(actual.w_sum, expected.w_sum) << "case " << index;
    EXPECT_EQ(actual.M, expected.M) << "case " << index;
    EXPECT_EQ(actual.candidateHash, expected.candidateHash) << "case " << index;
    EXPECT_EQ(actual.lightIdx, expected.lightIdx) << "case " << index;
    EXPECT_EQ(actual.sampleNormal, expected.sampleNormal) << "case " << index;
}

} // namespace

TEST(TheiaCompactStorageContract, DiUsesExactReflected48ByteLayout) {
    EXPECT_EQ(theia::GiPassStorageTestPeer::diStride(), 48U);
}

TEST(TheiaCompactStorageContract, UnfinishedPathAndReplayCandidatesRemainUnchanged) {
    EXPECT_EQ(theia::GiPassStorageTestPeer::pathStride(), 416U);
    EXPECT_EQ(theia::GiPassStorageTestPeer::ptParamsStride(), 128U);
}

TEST_F(VulkanFixture, DiStorageRoundTripPreservesEveryBitAndState) {
    constexpr std::size_t kCount = 8;
    constexpr VkDeviceSize kUsedBytes = 2 * kCount * sizeof(ReservoirBits);
    // The 64-byte mutation bound keeps a wrong-layout control in bounds.
    constexpr VkDeviceSize kAllocationBytes = 2 * kCount * 64;
    const auto inputs = storageCases();
    const auto& ctx = deviceCtx();

    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    setInfo.bindingCount = 1;
    setInfo.pBindings = &binding;
    VkDescriptorSetLayout rawSet{};
    ASSERT_EQ(vkCreateDescriptorSetLayout(ctx.device, &setInfo, nullptr, &rawSet), VK_SUCCESS);
    const harmonia::core::UniqueDescriptorSetLayout set{ctx.device, rawSet};
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = set.ptr();
    VkPipelineLayout rawLayout{};
    ASSERT_EQ(vkCreatePipelineLayout(ctx.device, &layoutInfo, nullptr, &rawLayout), VK_SUCCESS);
    const harmonia::core::UniquePipelineLayout layout{ctx.device, rawLayout};

    harmonia::core::DescriptorBufferWriter writer;
    ASSERT_TRUE(writer.init(ctx, set, 1, "test.theia.di.storage.descriptors"));
    constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    auto buffer = harmonia::core::Buffer::create(
        ctx, kAllocationBytes, usage, VMA_MEMORY_USAGE_GPU_TO_CPU, "test.theia.di.storage.roundtrip");
    ASSERT_TRUE(buffer.has_value());
    writer.writeStorageBuffer(ctx, 0, buffer->deviceAddress(), kUsedBytes);
    buffer->uploadData(inputs.data(), sizeof(inputs));

    auto shader = harmonia::core::createShaderModule(
        ctx.device, std::filesystem::path(THEIA_TEST_SHADER_DIR) / "storage_roundtrip_test.spv");
    ASSERT_TRUE(shader.has_value());
    const harmonia::core::UniqueShaderModule module{ctx.device, *shader};
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = layout;
    VkPipeline rawPipeline{};
    ASSERT_EQ(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &rawPipeline), VK_SUCCESS);
    const harmonia::core::UniquePipeline pipeline{ctx.device, rawPipeline};

    auto cmd = commandPool().beginOneShot();
    ASSERT_TRUE(cmd.has_value());
    vkCmdBindPipeline(*cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    writer.bind(*cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout);
    vkCmdDispatch(*cmd, 1, 1, 1);
    VkMemoryBarrier2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    memory.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memory.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    memory.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(*cmd, &dependency);
    ASSERT_EQ(commandPool().endOneShot(*cmd), VK_SUCCESS);

    std::array<std::byte, kAllocationBytes> actual{};
    ASSERT_EQ(buffer->readData(actual.data(), actual.size()), VK_SUCCESS);
    for (std::size_t i = 0; i < kCount; ++i) {
        expectRecord(actual.data() + i * sizeof(ReservoirBits), inputs[i], i);
        expectRecord(actual.data() + (kCount + i) * sizeof(ReservoirBits), inputs[i], kCount + i);
    }
}
