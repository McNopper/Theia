// Light-path AOV contracts (LIGHT_PATH_AOV_DESIGN.md, v1): the AOV is an opt-in SECOND
// dispatch of the combined gi.comp.slang + gi_aov.comp.slang module (Theia-local custom
// command - the production kernel's compile inputs stay untouched, Theia/PLAN.md codegen-cliff entry).
// The buckets are the shared `AovBuckets` decomposition (Harmonia/shaders/aov_types.slang):
// 8 float4 per pixel, RGB in .xyz, indexed pixel*8 + bucket, on their own descriptor set.
// These are source-contract tests in the established style (compare the shader sources);
// no Vulkan device is needed - the GPU conservation behaviour is covered by
// SmsAovFrameFixture.BucketsConserveTheWalkAndCarryItsEnergy.

#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::string readText(const std::filesystem::path& path) {
    std::ifstream input(path);
    EXPECT_TRUE(input.is_open()) << path;
    return std::string{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::string readSource(const std::filesystem::path& rel) {
    return readText(std::filesystem::path(THEIA_SOURCE_DIR) / rel);
}

std::string giAovSource() {
    return readSource("shaders/gi_aov.comp.slang");
}
std::string aovTypesSource() {
    return readText(std::filesystem::path(THEIA_HARMONIA_SHADER_DIR) / "aov_types.slang");
}

} // namespace

TEST(TheiaAovBucketContract, SharedStructIsTheDocumentedEightInOrder) {
    // The EXR layer order and the readback repack follow this field order exactly; the
    // names are the Cycles light-pass names of the design doc.
    const std::string source = aovTypesSource();
    ASSERT_FALSE(source.empty());
    const std::size_t blockStart = source.find("struct AovBuckets {");
    ASSERT_NE(blockStart, std::string::npos) << "AovBuckets not found";
    const std::size_t blockEnd = source.find("};", blockStart);
    ASSERT_NE(blockEnd, std::string::npos);
    std::vector<std::string> fields;
    for (std::size_t p = blockStart; p < blockEnd;) {
        const std::size_t f = source.find("float3 ", p);
        if (f == std::string::npos || f >= blockEnd) {
            break;
        }
        std::size_t nameStart = f + 7;
        std::size_t nameEnd = nameStart;
        while (nameEnd < blockEnd &&
               (std::isalnum(static_cast<unsigned char>(source[nameEnd])) || source[nameEnd] == '_')) {
            ++nameEnd;
        }
        fields.push_back(source.substr(nameStart, nameEnd - nameStart));
        p = nameEnd;
    }
    const std::vector<std::string> expected{"diffuseDirect",
                                            "diffuseIndirect",
                                            "glossyDirect",
                                            "glossyIndirect",
                                            "transmissionDirect",
                                            "transmissionIndirect",
                                            "environment",
                                            "emit"};
    EXPECT_EQ(fields, expected);
}

TEST(TheiaAovBucketContract, ShaderWritesAllEightBucketsInThatOrder) {
    // The per-pixel block is t_aovBuckets[aovBase + N] for N = 0..7 carrying a.<field>;
    // an index >= 8 or a reordered field would silently corrupt the EXR layers.
    const std::string source = giAovSource();
    ASSERT_FALSE(source.empty());
    const std::vector<std::string> expected{"a.diffuseDirect",
                                            "a.diffuseIndirect",
                                            "a.glossyDirect",
                                            "a.glossyIndirect",
                                            "a.transmissionDirect",
                                            "a.transmissionIndirect",
                                            "a.environment",
                                            "a.emit"};
    for (std::uint32_t bucket = 0; bucket < 8u; ++bucket) {
        const std::string needle = "t_aovBuckets[aovBase + " + std::to_string(bucket) + "u]";
        const std::size_t at = source.find(needle);
        ASSERT_NE(at, std::string::npos) << "bucket " << bucket << " is not written";
        const std::string line = source.substr(at, 160);
        EXPECT_NE(line.find(expected[bucket]), std::string::npos)
            << "bucket " << bucket << " does not carry " << expected[bucket];
    }
    EXPECT_EQ(source.find("t_aovBuckets[aovBase + 8u]"), std::string::npos)
        << "a ninth bucket would run past the 8-float4 pixel block";
}

TEST(TheiaAovBucketContract, ConservationFlagRidesBucketZeroW) {
    // Self-check contract: bucket 0's spare .w carries the flag (0 = the eight buckets sum
    // to the walk's radiance within the relative tolerance; 1 = violated), all other .w
    // channels are zero. readAovConservationFlags reads exactly this channel.
    const std::string source = giAovSource();
    ASSERT_FALSE(source.empty());
    EXPECT_NE(source.find("t_aovBuckets[aovBase + 0u] += float4(a.diffuseDirect * exposure, flag);"),
              std::string::npos);
    EXPECT_NE(source.find("state.radiance"), std::string::npos)
        << "the flag must compare the bucket sum against the shared walk's radiance";
    for (std::uint32_t bucket = 1u; bucket < 8u; ++bucket) {
        const std::string needle = "t_aovBuckets[aovBase + " + std::to_string(bucket) + "u]";
        const std::string line = source.substr(source.find(needle), 160);
        EXPECT_NE(line.find(", 0.0);"), std::string::npos)
            << "bucket " << bucket << " must write a zero .w (the flag belongs to bucket 0 only)";
    }
}

TEST(TheiaAovModuleContract, OwnEntryDeclaresNoPushConstants) {
    // The AOV entry is compiled TOGETHER WITH gi.comp.slang as one module and reuses its
    // push-constant block. A second [[vk::push_constant]] here would break the combined
    // module and perturb the production kernel's compile inputs (Theia/PLAN.md codegen-cliff entry).
    const std::string source = giAovSource();
    ASSERT_FALSE(source.empty());
    EXPECT_EQ(source.find("[[vk::push_constant]]"), std::string::npos);
}

TEST(TheiaAovModuleContract, WalkRunsTheSharedGateAndEmptyStart) {
    // Parallel decomposition invariant: the walk sets PathState.aovEnabled so the SHARED
    // estimator tags state.aov, and starts each walk from aovEmpty() and radiance zero -
    // integrateSurface accumulates the walk's radiance itself. The only radiance assignment
    // allowed here is the zero initialization; any other write would replace the shared
    // accumulation instead of decomposing it.
    const std::string source = giAovSource();
    ASSERT_FALSE(source.empty());
    EXPECT_NE(source.find("state.aovEnabled"), std::string::npos);
    EXPECT_NE(source.find("state.aov = aovEmpty()"), std::string::npos);
    EXPECT_NE(source.find("state.radiance = 0.0.xxx;"), std::string::npos);
    const std::string withoutInit =
        source.substr(0, source.find("state.radiance = 0.0.xxx;")) +
        source.substr(source.find("state.radiance = 0.0.xxx;") + std::string("state.radiance = 0.0.xxx;").size());
    EXPECT_EQ(withoutInit.find("state.radiance ="), std::string::npos)
        << "the AOV walk must not replace the shared radiance accumulation";
}
