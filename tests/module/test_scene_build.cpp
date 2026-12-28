// Module tests: Scene build path (meshlets + BLAS/TLAS + light/emissive buffers)
// under the mesh/instance model (unique meshes registered once; instances placed
// with a transform).

#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <slang-math/slang-math.hpp>

#include "fixtures/VulkanTestFixture.hpp"
#include "harmonia/scene/Material.hpp"
#include "harmonia/scene/ProceduralGeometry.hpp"
#include "harmonia/scene_rt/TriangleMesh.hpp"
#include "theia/scene/Scene.hpp"

using theia::Scene;

TEST_F(RtFixture, Scene_BuildWithMeshAndSphere) {
    Scene scene;
    const std::uint32_t matDiffuse = scene.addMaterial(harmonia::scene::Material::diffuse(sm::float3(0.8F), 1.0F));
    const std::uint32_t matMetal =
        scene.addMaterial(harmonia::scene::Material::metal(sm::float3(0.9F, 0.3F, 0.2F), 0.15F));

    harmonia::scene::MeshData floor =
        harmonia::scene::ProceduralGeometry::makeBox(sm::float3(2.0F, 0.1F, 2.0F)); // object space
    const std::uint32_t floorMesh =
        scene.addMesh(deviceCtx(), commandPool(), std::move(floor), harmonia::scene::MeshOpacity{}, "test.floor");
    ASSERT_NE(floorMesh, std::numeric_limits<std::uint32_t>::max());

    const std::uint32_t sphereMesh = scene.addSphereMesh(deviceCtx(), commandPool(), 0.5F, "test.sphere");
    ASSERT_NE(sphereMesh, std::numeric_limits<std::uint32_t>::max());

    ASSERT_NE(scene.addInstance(floorMesh, harmonia::scene::Transform{}, matDiffuse),
              std::numeric_limits<std::uint32_t>::max());
    ASSERT_NE(scene.addInstance(sphereMesh, harmonia::scene::Transform{.translation = {0.0F, 0.5F, 0.0F}}, matMetal),
              std::numeric_limits<std::uint32_t>::max());

    const VkResult result = scene.build(deviceCtx(), commandPool());
    ASSERT_EQ(result, VK_SUCCESS) << "scene.build() failed: VkResult=" << static_cast<int>(result);

    EXPECT_NE(scene.tlas(), VK_NULL_HANDLE);
    EXPECT_NE(scene.tlasAddress(), VkDeviceAddress{0});
    EXPECT_EQ(scene.instanceCount(), 2U);
    EXPECT_TRUE(scene.meshletBuffer().isValid());
    EXPECT_TRUE(scene.meshletVertexBuffer().isValid());
    EXPECT_TRUE(scene.meshletTriangleBuffer().isValid());
}

TEST_F(RtFixture, Scene_StaticBuildReleasesMeshLocalInputs) {
    Scene scene;
    const std::uint32_t material = scene.addMaterial(harmonia::scene::Material::diffuse(sm::float3(0.8F), 1.0F));
    const std::uint32_t meshIndex = scene.addMesh(deviceCtx(),
                                                  commandPool(),
                                                  harmonia::scene::ProceduralGeometry::makeBox(sm::float3(1.0F)),
                                                  harmonia::scene::MeshOpacity{},
                                                  "test.static.release");
    ASSERT_NE(meshIndex, std::numeric_limits<std::uint32_t>::max());
    ASSERT_NE(scene.addInstance(meshIndex, harmonia::scene::Transform{}, material),
              std::numeric_limits<std::uint32_t>::max());
    const harmonia::scene::Aabb expectedBounds = scene.meshes()[meshIndex]->objectAabb();
    ASSERT_EQ(scene.build(deviceCtx(), commandPool()), VK_SUCCESS);

    const auto* mesh = dynamic_cast<const harmonia::scene_rt::TriangleMesh*>(scene.meshes()[meshIndex].get());
    ASSERT_NE(mesh, nullptr);
    EXPECT_FALSE(mesh->vertexBuffer().isValid()) << "static BLAS input must be released after the scene build";
    EXPECT_FALSE(mesh->indexBuffer().isValid()) << "static BLAS input must be released after the scene build";
    EXPECT_TRUE(mesh->data().vertices.empty()) << "static CPU vertex array released by default";
    EXPECT_TRUE(mesh->data().indices.empty()) << "static CPU index array released by default";
    ASSERT_TRUE(mesh->data().bounds.has_value());
    EXPECT_FLOAT_EQ(mesh->objectAabb().min.x, expectedBounds.min.x);
    EXPECT_FLOAT_EQ(mesh->objectAabb().max.x, expectedBounds.max.x);
}

TEST_F(RtFixture, Scene_DynamicBuildRetainsMeshLocalInputsForRefit) {
    Scene scene;
    const std::uint32_t material = scene.addMaterial(harmonia::scene::Material::diffuse(sm::float3(0.8F), 1.0F));
    const std::uint32_t meshIndex = scene.addMesh(deviceCtx(),
                                                  commandPool(),
                                                  harmonia::scene::ProceduralGeometry::makeBox(sm::float3(1.0F)),
                                                  harmonia::scene::MeshOpacity{},
                                                  "test.dynamic.retain");
    ASSERT_NE(meshIndex, std::numeric_limits<std::uint32_t>::max());
    scene.meshes()[meshIndex]->setDynamic(true);
    ASSERT_NE(scene.addInstance(meshIndex, harmonia::scene::Transform{}, material),
              std::numeric_limits<std::uint32_t>::max());
    ASSERT_EQ(scene.build(deviceCtx(), commandPool()), VK_SUCCESS);

    auto* mesh = dynamic_cast<harmonia::scene_rt::TriangleMesh*>(scene.meshes()[meshIndex].get());
    ASSERT_NE(mesh, nullptr);
    ASSERT_TRUE(mesh->vertexBuffer().isValid());
    ASSERT_TRUE(mesh->indexBuffer().isValid());
    EXPECT_EQ(mesh->refitBlas(deviceCtx(), commandPool()), VK_SUCCESS)
        << "dynamic mesh must retain valid BLAS update inputs";
    EXPECT_FALSE(mesh->data().vertices.empty()) << "dynamic mesh must retain host CPU vertices";
    EXPECT_FALSE(mesh->data().indices.empty()) << "dynamic mesh must retain host CPU indices";
}

TEST_F(RtFixture, Scene_SynthesizesLightFromEmissiveMesh) {
    Scene scene;
    const std::uint32_t matEmitter = scene.addMaterial(harmonia::scene::Material::emissive(sm::float3(1.0F), 1000.0F));

    harmonia::scene::MeshData quad = harmonia::scene::ProceduralGeometry::makeBox(sm::float3(1.0F, 0.01F, 1.0F));
    const std::uint32_t emitterMesh =
        scene.addMesh(deviceCtx(), commandPool(), std::move(quad), harmonia::scene::MeshOpacity{}, "test.emitter");
    ASSERT_NE(emitterMesh, std::numeric_limits<std::uint32_t>::max());
    ASSERT_NE(scene.addInstance(emitterMesh, harmonia::scene::Transform{}, matEmitter),
              std::numeric_limits<std::uint32_t>::max());

    ASSERT_EQ(scene.build(deviceCtx(), commandPool()), VK_SUCCESS);
    EXPECT_GT(scene.lightCount(), 0U);
    EXPECT_GT(scene.emissiveTriangleCount(), 0U);
    EXPECT_TRUE(scene.lightBuffer().isValid());
    EXPECT_TRUE(scene.emissiveTriangleBuffer().isValid());
}

TEST_F(RtFixture, Scene_BuildsInstanceFreeScene) {
    // An instance-free scene is legal (a pure environment render): Harmonia's SceneBase accepts it
    // and the renderer builds an empty TLAS, so nothing fails and nothing is lit.
    Scene scene;
    const VkResult result = scene.build(deviceCtx(), commandPool());
    EXPECT_EQ(result, VK_SUCCESS) << "scene.build() failed: VkResult=" << static_cast<int>(result);
    EXPECT_EQ(scene.instanceCount(), 0U);
    EXPECT_NE(scene.tlas(), VK_NULL_HANDLE);
    EXPECT_EQ(scene.lightCount(), 0U);
    EXPECT_EQ(scene.emissiveTriangleCount(), 0U);
}

TEST_F(RtFixture, Scene_DoesNotSynthesizeLightsForNonEmissiveGeometry) {
    Scene scene;
    const std::uint32_t matDiffuse = scene.addMaterial(harmonia::scene::Material::diffuse(sm::float3(0.7F), 1.0F));

    harmonia::scene::MeshData floor = harmonia::scene::ProceduralGeometry::makeBox(sm::float3(1.0F, 0.1F, 1.0F));
    const std::uint32_t floorMesh =
        scene.addMesh(deviceCtx(), commandPool(), std::move(floor), harmonia::scene::MeshOpacity{}, "test.floor");
    ASSERT_NE(floorMesh, std::numeric_limits<std::uint32_t>::max());
    ASSERT_NE(scene.addInstance(floorMesh, harmonia::scene::Transform{}, matDiffuse),
              std::numeric_limits<std::uint32_t>::max());

    ASSERT_EQ(scene.build(deviceCtx(), commandPool()), VK_SUCCESS);
    EXPECT_EQ(scene.lightCount(), 0U);
    EXPECT_EQ(scene.emissiveTriangleCount(), 0U);
    EXPECT_TRUE(scene.lightBuffer().isValid());
    EXPECT_TRUE(scene.emissiveTriangleBuffer().isValid());
}

// One mesh instanced N times — the core instancing case (one BLAS, N TLAS instances).
TEST_F(RtFixture, Scene_BuildWithMultipleInstancesOfOneMesh) {
    Scene scene;
    const std::uint32_t mat = scene.addMaterial(harmonia::scene::Material::diffuse(sm::float3(0.7F), 1.0F));

    harmonia::scene::MeshData box = harmonia::scene::ProceduralGeometry::makeBox(sm::float3(0.8F)); // one unique mesh
    const std::uint32_t mesh =
        scene.addMesh(deviceCtx(), commandPool(), std::move(box), harmonia::scene::MeshOpacity{}, "test.shared");
    ASSERT_NE(mesh, std::numeric_limits<std::uint32_t>::max());

    for (std::size_t i = 0; i < 4; ++i) {
        const harmonia::scene::Transform transform{.translation = sm::float3(static_cast<float>(i) * 2.0F, 0.0F, 0.0F)};
        ASSERT_NE(scene.addInstance(mesh, transform, mat), std::numeric_limits<std::uint32_t>::max())
            << "instance " << i;
    }

    ASSERT_EQ(scene.build(deviceCtx(), commandPool()), VK_SUCCESS);
    EXPECT_NE(scene.tlas(), VK_NULL_HANDLE);
    EXPECT_EQ(scene.instanceCount(), 4U);
}
