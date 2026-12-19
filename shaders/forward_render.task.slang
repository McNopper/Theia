// Task (amplification) shader — one workgroup per scene instance.
// Emits one mesh workgroup per meshlet in the instance (no culling).
import common; // GpuInstance (Theia/common.slang) + GpuMaterial (gpu_types.slang): the single
               // authoritative layouts. A duplicated copy here once lagged the shared GpuMaterial
               // (20 vs 25 fields), so materials[i] mis-strided and the transparent routing read
               // garbage — nearly every instance was routed into the no-depth-write pass.

[[vk::push_constant]]
cbuffer ForwardPC {
    float4x4 viewProj;
    float4x4 view;
    float4   cameraPos;   // xyz = world-space camera position
    float    exposure;
    uint     lightCount;
    uint     emissiveTriangleCount;
    uint     tilesX;
    uint     tilesY;
    uint     screenWidth;
    uint     screenHeight;
    uint     transparentMaxDepth;
    uint     frameSampleIndex;
    uint     rngBaseSeed;
    uint     rngFlags;
    uint     _padRng;
    uint     envImportanceWidth;
    uint     envImportanceHeight;
    uint     _padEnv;
    float4   sunDirection;
    float4   shadowParams;
    float4   presentationParams;
};

/// Payload: instance index + base offset into the global meshlet buffer.
/// The mesh shader derives its per-meshlet index as: meshletBaseOffset + gid.x
struct TaskPayload {
    uint instanceIdx;
    uint meshletBaseOffset;
};

[[vk::binding(1, 0)]] StructuredBuffer<GpuInstance> instances;
[[vk::binding(6, 0)]] StructuredBuffer<GpuMaterial> materials;
/// Compact visible instance list written by GpuCullPass each frame.
/// gid.x indexes into this list to get the actual scene instance index.
[[vk::binding(10, 0)]] StructuredBuffer<uint> compactInstanceList;

[numthreads(1, 1, 1)]
[shader("amplification")]
void main(uint3 gid : SV_GroupID) {
    // Single GPU-generated draw dispatches `visibleCount` task workgroups (GD3/GD6 share this):
    //   gid.x = 0..visibleCount-1 → compactInstanceList[gid.x] = actual scene instance index.
    // The visible count comes from GpuCullPass (indirectDrawBuf {visibleCount,1,1}), so both
    // vkCmdDrawMeshTasksIndirectEXT (GD3) and vkCmdExecuteGeneratedCommandsEXT (GD6) work here.
    const uint instIdx = compactInstanceList[gid.x];
    const GpuInstance inst = instances[instIdx];
    const GpuMaterial mat = materials[inst.materialIndex];

    TaskPayload payload;
    payload.instanceIdx       = instIdx;
    payload.meshletBaseOffset = inst.meshletOffset;

    // Mirror of Scene::instanceMask: only the full-dielectric glass flag (opacityFlagsPad.y,
    // shared MaterialLibrary semantics: transmission_weight >= 1 && metalness <= 0) and a
    // scalar opacity cutout belong to the transparent compositor. Fractional transmission is
    // a layered substrate mixture and renders on the ordinary path (2026-12-19 regression).
    const bool isTransparent = (saturate(mat.opacityFlagsPad.x) < 0.9999) || (mat.opacityFlagsPad.y == 2.0);
    const bool passAccepts = (presentationParams.y < 0.5) ? !isTransparent : isTransparent;
    // Emit 0 workgroups for non-triangle geometry or empty instances.
    const uint count = (inst.geometryKind == 0 && passAccepts) ? inst.meshletCount : 0u;
    DispatchMesh(count, 1, 1, payload);
}
