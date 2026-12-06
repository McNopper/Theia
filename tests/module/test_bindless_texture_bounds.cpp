// Module tests: bindless-texture capacity bound.
//
// Regression guard for the Bistro device fault. The scene's bindless texture count must fit the
// `kMaxBindlessTextures` array: a material texture-index at or beyond the capacity dereferences a
// wild bindless device address and faults the GPU (VK_ERROR_DEVICE_LOST). The ORCA BistroExterior
// scene has 536+ textures, which overflowed the old 256 cap. These tests pin the bound so it is
// enforced (and any future capacity change is deliberate).

#include <cstdint>
#include <gtest/gtest.h>

#include "theia/renderer/RendererConstants.hpp"

using theia::fitsBindlessTextureCapacity;
using theia::kMaxBindlessTextures;

TEST(BindlessTextureCapacity, ZeroAndWithinCapacityFit) {
    EXPECT_TRUE(fitsBindlessTextureCapacity(0u));
    EXPECT_TRUE(fitsBindlessTextureCapacity(1u));
    EXPECT_TRUE(fitsBindlessTextureCapacity(kMaxBindlessTextures / 2));
}

TEST(BindlessTextureCapacity, ExactlyAtCapacityFits) {
    EXPECT_TRUE(fitsBindlessTextureCapacity(kMaxBindlessTextures));
}

TEST(BindlessTextureCapacity, BeyondCapacityIsRejected) {
    // This is the case that must fail loudly at load instead of faulting the GPU later.
    EXPECT_FALSE(fitsBindlessTextureCapacity(kMaxBindlessTextures + 1u));
    EXPECT_FALSE(fitsBindlessTextureCapacity(kMaxBindlessTextures + 100u));
}

TEST(BindlessTextureCapacity, CoversLargestKnownScene) {
    // The ORCA BistroExterior scene has 536+ textures; the capacity must cover it, else the scene
    // faults. Guard the regression: if this fails, kMaxBindlessTextures was lowered below Bistro.
    constexpr std::uint32_t kBistroExteriorTextureCount = 537;
    EXPECT_GE(kMaxBindlessTextures, kBistroExteriorTextureCount);
    EXPECT_TRUE(fitsBindlessTextureCapacity(kBistroExteriorTextureCount));
}
