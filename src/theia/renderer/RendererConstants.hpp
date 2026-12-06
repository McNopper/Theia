#ifndef THEIA_RENDERER_RENDERERCONSTANTS_HPP
#define THEIA_RENDERER_RENDERERCONSTANTS_HPP

#include <volk/volk.h>

#include <cstdint>

namespace theia {

// Bindless material-texture array capacity. Must cover the largest scene's texture count: the
// ORCA BistroExterior scene has 536+ textures, and a material texture-index beyond this array
// dereferences a garbage bindless device address (GPU device fault). 2048 leaves headroom.
inline constexpr std::uint32_t kMaxBindlessTextures = 2048;

/// True when a scene's bindless texture count fits the array capacity. Exceeding it must fail
/// clearly at load (a material texture-index >= capacity reads a wild device address and faults),
/// never be silently clamped. Pure and unit-tested so the bound is enforced in the future.
[[nodiscard]] inline bool fitsBindlessTextureCapacity(std::uint32_t textureCount) noexcept {
    return textureCount <= kMaxBindlessTextures;
}

inline constexpr std::uint32_t kMeshTaskIndirectCmdSize =
    static_cast<std::uint32_t>(sizeof(VkDrawMeshTasksIndirectCommandEXT));

} // namespace theia

#endif // THEIA_RENDERER_RENDERERCONSTANTS_HPP
