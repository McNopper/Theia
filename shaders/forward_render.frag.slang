// Fragment shader: OpenPBR BSDF direct lighting via evalBSDF() from Hyperion.
// Direct lights (point/spot/directional/rect) evaluated analytically.
// Rect lights are integrated numerically over their surface (shadeRectLight).
// Exposure (1/2^EV100) applied here; ToneMapper curve runs in post.
//
// The material at the fragment is populated by the shared OpenPBR surface module
// (Harmonia/shaders/surface.slang, applyOpenPbrTextureMaps), the one call the GI pass and
// Hyperion make for the same surface, so direct lighting under the analytic lights reads the
// maps, their texture metadata and the coat frame exactly as the traced paths do.

import common; // GpuMaterial, GpuLight, GpuEmissiveTriangle, GpuTextureMeta, TextureCoordinates, kLight* constants
import bsdf;   // evalBSDF() -- imports common + math transitively
import bsdf_shared; // shared bump/terminator helpers (via bsdf)
import math;   // fresnelDielectric()
import rng;
import env_sample;
import surface;         // the shared OpenPBR surface-frame populator (applyOpenPbrTextureMaps), as the GI pass and Hyperion call it
import forward_tangent; // the triangle of a fragment from its screen-space derivatives: the tangent of the texture coordinates and the object-space normal (shaders/forward_tangent.slang)
import thin_lens;       // the per-pixel thin-lens primary ray shared with GI

[[vk::binding(8, 2)]] cbuffer LensBuffer {
    LensParams lensParams;
};

[[vk::push_constant]]
cbuffer ForwardPC {
    float4x4 viewProj;
    float4x4 view;
    float4   cameraPos;             // xyz = world-space camera position
    float    exposure;              // 1 / 2^EV100 (Cycles film_exposure convention)
    uint     lightCount;
    uint     emissiveTriangleCount;
    uint     tilesX;                // tiles per screen row (screenWidth / 16)
    uint     tilesY;                // tiles per screen column (screenHeight / 16)
    uint     screenWidth;
    uint     screenHeight;
    uint     transparentMaxDepth;   // transparent gather depth (from scene max_depth)
    uint     frameSampleIndex;      // per-frame sample counter for stochastic stages
    uint     rngBaseSeed;           // base seed used by composeRngSeed()
    uint     rngFlags;              // bit0 = deterministic replay, bit1 = RNG debug visualization,
                                    // bit2 = firefly clamp enabled (0 = estimator-pure capture)
    uint     _padRng;
    uint     envImportanceWidth;    // CDF width; 0 = env importance sampling disabled
    uint     envImportanceHeight;   // CDF height
    uint     _padEnv;
    uint     giEnabled;             // bit1 set = ReSTIR DI/PT owns emissive-triangle direct (skip rect lights)
    float4   sunDirection;          // xyz = world dir toward sun, w = shadow strength (0 disables)
    float4   shadowParams;          // x = ray tMin, y = sky ambient floor, z = env_unit_nits
    float4   presentationParams;    // x = indirect ambient strength (presentation-only), yzw reserved
};

// Set 1: material / lighting buffers
[[vk::binding(0, 1)]] StructuredBuffer<GpuMaterial>         materials;
[[vk::binding(1, 1)]] StructuredBuffer<GpuLight>            lights;
[[vk::binding(2, 1)]] StructuredBuffer<GpuEmissiveTriangle> emissiveTriangles;
// Tile-based light lists (Forward+):
// binding 3: tileLightCounts[tilesX*tilesY] — number of lights per tile
// binding 4: tileLightIndices[tilesX*tilesY * kMaxLightsPerTile] — packed light indices
[[vk::binding(3, 1)]] StructuredBuffer<uint> tileLightCounts;
[[vk::binding(4, 1)]] StructuredBuffer<uint> tileLightIndices;
// Scene top-level acceleration structure for ray-traced shadows (inline ray query).
[[vk::binding(5, 1)]] RaytracingAccelerationStructure t_tlas;
/// The scene's texture-metadata table: rows of kMaterialTextureSlots GpuTextureMeta, one per
/// material with a map whose UV transform or projection is not the identity (GpuMaterial::fuzzRoughPad.y
/// is the material's row plus one). A null descriptor when no material has texture metadata; a
/// material without a row never reads it (materialTextureMeta returns the identity).
[[vk::binding(6, 1)]] StructuredBuffer<GpuTextureMeta> textureMeta;

// Set 0 (shared geometry buffers): used by mesh shading and ray-hit reconstruction debug.
[[vk::binding(0, 0)]] StructuredBuffer<GpuVertex>   vertices;
[[vk::binding(1, 0)]] StructuredBuffer<GpuInstance> instances;
[[vk::binding(2, 0)]] StructuredBuffer<uint>        indices;
// Per-instance object→world transforms (one float4x4 per instance, row-major).
[[vk::binding(11, 0)]] StructuredBuffer<float4x4>   instanceTransforms;

// Set 2: environment resources. Indirect lighting is supplied entirely by the RT-GI
// compute stage (gi.comp); the forward pass keeps only the raw equirectangular env
// panorama (sky background / transparent env sampling) and the env-importance CDFs.
// Bindings: 3=linear sampler, 4=raw env panorama, 6/7=env importance-sampling CDFs.
[[vk::binding(3, 2)]] SamplerState      s_iblLinear;
[[vk::binding(4, 2)]] Texture2D<float4> t_envRaw;
[[vk::binding(6, 2)]] StructuredBuffer<float> envMarginalCdf;
[[vk::binding(7, 2)]] StructuredBuffer<float> envConditionalCdf;

// Set 3: bindless material textures, one combined image sampler per texture of the scene: every
// `map_*` slot of every GpuMaterial indexes it, and each entry carries its texture's wrap modes
// and filter (the host writes Texture::sampler() of that texture). Indexed with the slot's
// bindless index; kNoTexture (~0u) means "no map, use constant".
[[vk::binding(0, 3)]] Sampler2D t_bindless[];

/// The geometry of the rasterized fragment, as the mesh stage emits it (forward_render.mesh.slang).
struct FS_IN {
    float4 pos           : SV_Position;
    float3 normal        : NORMAL;
    float3 worldPos      : TEXCOORD0;
    float2 uv            : TEXCOORD1;
    nointerpolation uint materialIdx : TEXCOORD2;
    // The position in the object space of the instance, before the instance transform: the
    // object-space half of the shared texture coordinates (the box, sphere and tube projections).
    float3 objectPos     : TEXCOORD3;
    nointerpolation uint instanceIdx : TEXCOORD4;
};

/// Bindless-texture fetcher for the shared surface module (ISurfaceTextureSampler): the forward
/// pass's counterpart of the GI pass's TheiaTextureSampler and Hyperion's HyperionTextureSampler.
/// Map slot `slot` of `mat`: its bindless index (materialTextureSlot), its per-map metadata (the
/// UV transform and the projection, from the texture-metadata table; the identity for a material
/// without a row), the lookup coordinates (textureCoordinates), the fetch through the texture's
/// own combined image sampler (wrap modes and filter).
///
/// PERF8 (material LOD): explicit mip 0. The raster primary is the full-material class (whitepaper
/// §7 Table 3) and must stay TEXEL-IDENTICAL with Hyperion's shared texsampler, which also fetches
/// explicit mip 0, so implicit-LOD footprint filtering must not engage now that samplers expose the
/// full mip range (Sampler maxLod) for the GI tier's conservative MIPs. The offscreen direct term
/// is estimator-visible: an implicit trilinear fetch here drifted parity (measured SSIM 0.935 on
/// cornell_textured_cube).
struct ForwardTextureSampler : ISurfaceTextureSampler {
    float4 sampleTex(GpuMaterial mat, uint slot, TextureCoordinates c) {
        const uint idx = materialTextureSlot(mat, slot);
        return t_bindless[NonUniformResourceIndex(idx)]
            .SampleLevel(textureCoordinates(materialTextureMeta(mat, slot, textureMeta), c), 0.0);
    }
};

/// Output: HDR color (target 0) + thin GBuffer (target 1).
/// GBuffer: xyz = view-space normal * 0.5 + 0.5 (range [0,1]), w = base roughness.
/// Stored in VIEW space so the SSR compute shader can ray-march without a view matrix.
struct FS_OUT {
    float4 hdrColor : SV_Target0;
    float4 gbuffer  : SV_Target1; // xyz = viewN [0,1], w = roughness
    float4 giBuffer : SV_Target2; // xyz = world-space primary hit position, w = asfloat(instanceIdx + 1) (0 = background)
};

// Presentation-stability firefly clamp (display-referred units after exposure), interactive
// window only. In estimator-pure capture (--output, rngFlags bit2 = 0) no clamp applies: the
// capture converges to the unclamped ground truth (two-tier output contract; Hyperion's
// render path is unclamped by guardrail — its only clamp lives in the tonemap display path).
static const float kFireflyClampDisplay = 100.0;

RngState composePixelSeed(float4 pixelPos, uint bounceIndex) {
    const uint2 pixel = uint2(uint(pixelPos.x), uint(pixelPos.y));
    return composeRngSeed(pixel, frameSampleIndex, bounceIndex, rngBaseSeed);
}

float3 sampleEnvRaw(float3 dir, float envScale) {
    const float2 uv = dirToLatlong(environmentDirectionFromWorld(dir, lensParams.environmentRotation));
    return envScale * max(t_envRaw.SampleLevel(s_iblLinear, uv, 0.0).xyz, 0.0.xxx);
}

bool envImportanceEnabled() {
    return envImportanceWidth > 0u && envImportanceHeight > 0u;
}

float evalEnvPdf(float3 dir) {
    if (!envImportanceEnabled()) {
        return 0.0;
    }
    return evalEnvImportancePdfDir(envMarginalCdf, envConditionalCdf, envImportanceWidth, envImportanceHeight,
                                   environmentDirectionFromWorld(dir, lensParams.environmentRotation));
}

float3 safe3(float3 v) {
    return all(isfinite(v)) ? v : 0.0.xxx;
}

float3 clampFirefliesDisplay(float3 exposureWeightedLo) {
    float3 v = max(safe3(exposureWeightedLo), 0.0.xxx);
    if ((rngFlags & 0x4u) == 0u) {
        return v; // estimator-pure capture (--output): NaN/Inf-guarded, never clamped
    }
    const float avg = (v.x + v.y + v.z) * (1.0 / 3.0);
    if (avg > kFireflyClampDisplay) {
        v *= kFireflyClampDisplay / avg;
    }
    return v;
}

bool isFiniteDir(float3 v) {
    return all(isfinite(v)) && dot(v, v) > 1.0e-12;
}

/// Texture coordinates of a triangle hit (a shadow-ray candidate, or the primary of a thin lens),
/// from its BLAS primitive index within an instance: the interpolated UV and the object-space half
/// (the vertices are object-space), through the shared reconstructors. So an opacity map with a
/// UV transform or a projection resolves on a shadow ray exactly as on the camera path. NaN
/// without a triangle (textureCoordinatesWithoutObjectSpace).
TextureCoordinates triangleHitTextureCoordinates(uint instIdx, uint tri, float2 bary) {
    const GpuInstance inst = instances[instIdx];
    const uint base = inst.indexOffset + tri * 3u;
    if (base + 2u >= inst.indexOffset + inst.indexCount) {
        return textureCoordinatesWithoutObjectSpace(0.0.xx);
    }
    const float3 weights = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
    const GpuVertex v0 = vertices[indices[base + 0u]];
    const GpuVertex v1 = vertices[indices[base + 1u]];
    const GpuVertex v2 = vertices[indices[base + 2u]];
    const TriangleObjectGeometry object = reconstructTriangleObjectGeometry(v0.position, v1.position, v2.position, weights);
    return triangleTextureCoordinates(object, v0.uv * weights.x + v1.uv * weights.y + v2.uv * weights.z);
}

/// OpenPBR presence weight α at a triangle hit — the fragment stage's counterpart of the GI pass's
/// triangleOpacity and Hyperion's shadow any-hit: the ONE shared `evalGeometryOpacity`
/// (`geometry_opacity × map_geometry_opacity.a`, at the map's own coordinates, mip 0), so the
/// cutout cannot drift between the camera path, the shadow rays and the two renderers.
float triangleOpacity(uint instIdx, uint tri, float2 bary) {
    ForwardTextureSampler tex;
    return evalGeometryOpacity(materials[instances[instIdx].materialIndex], tex,
                               triangleHitTextureCoordinates(instIdx, tri, bary));
}

/// Trace a shadow ray against the scene TLAS using inline ray query.
/// Returns the transmittance along the segment: 1.0 unobstructed, 0.0 fully
/// occluded, and in between the OpenPBR ∏(1-α) of the cut-out surfaces crossed
/// (spec §Opacity/Transparency) — the same product the GI pass and Hyperion's
/// shadow any-hit accumulate, so a cutout casts one consistent shadow.
/// Cut-out geometry is built non-opaque, so it arrives here as a candidate;
/// fully-present geometry commits on the first hit exactly as before.
float traceShadow(float3 origin, float3 dir, float tMin, float tMax) {
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = tMin;
    ray.TMax      = tMax;

    float transmittance = 1.0;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(t_tlas, RAY_FLAG_NONE, kInstanceMaskNonEmissive, ray);
    while (q.Proceed()) {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
            continue;
        }
        const float alpha = triangleOpacity(q.CandidateInstanceID(),
                                            q.CandidatePrimitiveIndex(),
                                            q.CandidateTriangleBarycentrics());
        if (alpha >= 1.0) {
            q.CommitNonOpaqueTriangleHit();
        } else {
            transmittance *= (1.0 - alpha);
        }
    }
    return (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0 : saturate(transmittance);
}

/// Direct-light shadow visibility with ray bias. Terminator/bump handling lives per lobe inside
/// shared `evalBSDF` (Cycles bump_shadowing + maybe_ensure_valid_specular_reflection with meshN/Ng,
/// matching the path-traced NEE sites), never as an outer multiplier on shadow visibility.
float traceDirectShadow(float3 origin, float3 dir, float tMin, float tMax) {
    return traceShadow(origin, dir, tMin, tMax);
}

/// Evaluate incoming radiance from a single light source.
/// Returns Li; sets wi to the incoming direction (surface to light).
/// Returns zero radiance when light is out of range or behind.
float3 evalLightWi(GpuLight light, float3 worldPos, out float3 wi) {
    const uint lt = asuint(light.typeF);

    if (lt == kLightPoint) {
        const float3 toLight = light.position - worldPos;
        const float  distSq  = dot(toLight, toLight);
        const float  dist    = sqrt(distSq);
        if (light.range > 0.0 && dist > light.range) { wi = 0..xxx; return 0..xxx; }
        wi = toLight / dist;
        return light.color * (light.intensity / distSq);
    }

    if (lt == kLightSpot) {
        const float3 toLight = light.position - worldPos;
        const float  dist    = length(toLight);
        if (light.range > 0.0 && dist > light.range) { wi = 0..xxx; return 0..xxx; }
        wi = toLight / dist;
        const float cosA = dot(-wi, normalize(light.direction));
        const float spot = saturate((cosA - light.cosOuter) / max(light.cosInner - light.cosOuter, 1e-4));
        if (spot <= 0.0) { wi = 0..xxx; return 0..xxx; }
        return light.color * (light.intensity * spot / (dist * dist));
    }

    if (lt == kLightDirectional) {
        wi = -normalize(light.direction);
        return light.color * light.intensity;
    }

    if (lt == kLightRect) {
        // Approximate as point at center (LTC integration planned for Phase 6).
        const float3 toLight = light.position - worldPos;
        const float  distSq  = dot(toLight, toLight);
        const float  dist    = sqrt(distSq);
        wi = toLight / dist;
        // One-sided emission: the area light only emits toward the scene along
        // light.direction (matches Hyperion's emissive-triangle front face). The
        // contribution scales by how much the emitter faces the receiver (cos_l);
        // without this the surfaces directly facing the light blow out to white.
        const float cosL = max(dot(-wi, normalize(light.direction)), 0.0);
        if (cosL <= 0.0) { return 0..xxx; }
        const float area = 4.0 * light.halfWidth * light.halfHeight;
        return light.color * (light.intensity * area * cosL / distSq);
    }

    wi = 0..xxx;
    return 0..xxx; // sky -> IBL
}

/// Shade a rect/area light by numerically integrating the rendering equation over
/// the emitter surface (NxN samples). A single point approximation produces a hard
/// 1/dist² hotspot; integrating over the extended source gives the smooth, even
/// illumination of a real area light (matches Hyperion's emissive-mesh result).
/// Visibility is evaluated per sample to preserve soft-shadow penumbra quality.
/// Lo = ∫ f(wo,wi) · L · cos_i · cos_l / r² dA   (L = light.color·intensity [cd/m²], the scene's photometric scale)
float3 shadeRectLight(GpuLight light, GpuMaterial mat, float3 worldPos, float3 wo,
                      float3 N, float3 Ng, float3 T, float3 B,
                      float3 coatN, float3 coatT, float3 coatB,
                      float3 shadowOrigin, float shadowBias, bool exiting, float3 meshN) {
    const float3 Ln = normalize(light.direction); // emitter normal (toward scene)

    // Orthonormal tangent frame on the emitter plane: the canonical frame built
    // from the normal, rolled about it by the descriptor's roll (radians; the
    // light's in-plane orientation, 0 for a light that carries none). halfWidth
    // spans Lt - the light's local X axis - and halfHeight the perpendicular Lb.
    // Mirrors canonicalRectFrame / rectRoll in Harmonia's Light.cpp.
    const float3 up = abs(Ln.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    const float3 Lt0 = normalize(cross(up, Ln));
    const float3 Lb0 = cross(Ln, Lt0);
    const float roll = light.cosInner;
    const float3 Lt = cos(roll) * Lt0 + sin(roll) * Lb0;
    const float3 Lb = cross(Ln, Lt);

    const int   NS = 11;
    const float dA = (4.0 * light.halfWidth * light.halfHeight) / float(NS * NS);

    float3 acc = 0..xxx;
    [unroll]
    for (int sy = 0; sy < NS; ++sy) {
        [unroll]
        for (int sx = 0; sx < NS; ++sx) {
            const float u = ((float(sx) + 0.5) / float(NS)) * 2.0 - 1.0; // [-1,1]
            const float v = ((float(sy) + 0.5) / float(NS)) * 2.0 - 1.0;
            const float3 sp = light.position + Lt * (u * light.halfWidth)
                                             + Lb * (v * light.halfHeight);
            const float3 d      = sp - worldPos;
            const float  distSq = dot(d, d);
            const float  dist   = sqrt(distSq);
            const float3 wi     = d / dist;
            const float  NdotL  = dot(N, wi);
            if (NdotL == 0.0) continue;
            const float cosL = max(dot(-wi, Ln), 0.0); // one-sided emission
            if (cosL <= 0.0) continue;
            const float3 directionOrigin = dot(N, wi) >= 0.0 ? shadowOrigin : worldPos - N * shadowBias;
            const float tMax = max(dist - shadowBias, shadowBias * 2.0);
            const float vis = traceDirectShadow(directionOrigin, wi, shadowBias, tMax);
            if (vis <= 0.0) continue;
            acc += evalBSDF(mat, wo, wi, N, T, B, coatN, coatT, coatB, exiting, false, -1, meshN, Ng)
                 * (light.intensity * abs(NdotL) * cosL * dA * vis / distSq);
        }
    }
    return acc * light.color;
}

/// Full direct-lighting contribution of one light, including shadow + BSDF.
/// Rect lights use area integration; point/spot/directional use the point form.
/// The frames are the resolved OpenPBR surface frame (SurfaceFrame): N/T/B the base frame,
/// coatN/coatT/coatB the coat frame, meshN the unperturbed smooth normal and Ng the geometric
/// normal for the per-lobe bump/terminator handling inside evalBSDF.
float3 shadeOneLight(GpuLight light, GpuMaterial mat, float3 worldPos, float3 wo,
                     float3 N, float3 Ng, float3 T, float3 B,
                     float3 coatN, float3 coatT, float3 coatB,
                     float3 shadowOrigin, float shadowBias, bool exiting, float3 meshN) {
    const uint lt = asuint(light.typeF);
    if (lt == kLightRect) {
        return shadeRectLight(light, mat, worldPos, wo, N, Ng, T, B, coatN, coatT, coatB, shadowOrigin, shadowBias, exiting, meshN);
    }

    float3 wi;
    const float3 Li = evalLightWi(light, worldPos, wi);
    if (dot(Li, Li) < 1e-12) return 0..xxx;
    const float NdotL = dot(N, wi);
    if (NdotL == 0.0) return 0..xxx;
    const float3 directionOrigin = NdotL >= 0.0 ? shadowOrigin : worldPos - N * shadowBias;
    const float tMax = (lt == kLightDirectional)
        ? 1e16
        : max(length(light.position - worldPos) - light.halfWidth - shadowBias, shadowBias * 2.0);
    const float vis = traceDirectShadow(directionOrigin, wi, shadowBias, tMax);
    if (vis <= 0.0) return 0..xxx;
    return evalBSDF(mat, wo, wi, N, T, B, coatN, coatT, coatB, exiting, false, -1, meshN, Ng) * Li * abs(NdotL) * vis;
}

struct RayHitData {
    bool  hit;
    bool  frontFace;
    uint  materialIdx;
    uint  instanceIdx;
    float3 worldPos;
    float3 normal;
    float3 tangent;   ///< tangent of the texture coordinates, from the edges of the hit triangle
    float2 uv;
    // The hit in the object space of the instance: its position and outward geometric normal, for
    // the box, sphere and tube texture projections (TextureCoordinates).
    float3 objectPosition;
    float3 objectNormal;
};

RayHitData traceClosestHit(float3 originWs, float3 dirWs, float tMin, uint instanceMask,
                           float4 pixelPos, bool resolvePrimaryOpacity) {
    RayHitData hit;
    hit.hit = false;
    hit.frontFace = true;
    hit.materialIdx = 0u;
    hit.instanceIdx = 0u;
    hit.worldPos = 0.0.xxx;
    hit.normal = float3(0.0, 1.0, 0.0);
    hit.tangent = float3(1.0, 0.0, 0.0);
    hit.uv = float2(0.0, 0.0);
    hit.objectPosition = 0.0.xxx;
    hit.objectNormal = 0.0.xxx;

    const float3 rayDir = normalize(dirWs);
    RayDesc ray;
    ray.Origin = originWs;
    ray.Direction = rayDir;
    ray.TMin = tMin;
    ray.TMax = kInf;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(t_tlas, RAY_FLAG_NONE, instanceMask, ray);
    // Cut-out geometry is non-opaque. A debug/ordinary closest hit commits the first
    // candidate as before. A thin-lens primary ray must instead resolve each candidate's
    // OpenPBR presence gate and continue behind a pass-through; otherwise an invisible
    // outer shell replaces and discards the visible inner surface the rasterizer drew.
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            bool present = true;
            if (resolvePrimaryOpacity) {
                const uint candidateInstance = q.CandidateInstanceID();
                const uint candidateTriangle = q.CandidatePrimitiveIndex();
                const float alpha = triangleOpacity(candidateInstance, candidateTriangle,
                                                    q.CandidateTriangleBarycentrics());
                present = alpha >= 1.0;
                if (!present && alpha > 0.0) {
                    const uint layerKey = hashCombine(0xD0F1u, hashCombine(rngHash(candidateInstance), candidateTriangle));
                    RngState opacitySeed = composePixelSeed(pixelPos, layerKey);
                    present = randFloat(opacitySeed) < alpha;
                }
            }
            if (present) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return hit;
    }

    const uint instIdx = q.CommittedInstanceID();
    const bool frontFace = q.CommittedTriangleFrontFace();
    const GpuInstance inst = instances[instIdx];
    const uint tri = q.CommittedPrimitiveIndex();
    const uint base = inst.indexOffset + tri * 3u;
    if (base + 2u >= inst.indexOffset + inst.indexCount) {
        return hit;
    }

    const uint i0 = indices[base + 0u];
    const uint i1 = indices[base + 1u];
    const uint i2 = indices[base + 2u];
    // Vertices are object-space; transform into world by the instance matrix.
    const float4x4 o2w = instanceTransforms[instIdx];
    const float3 p0 = mul(o2w, float4(vertices[i0].position, 1.0)).xyz;
    const float3 p1 = mul(o2w, float4(vertices[i1].position, 1.0)).xyz;
    const float3 p2 = mul(o2w, float4(vertices[i2].position, 1.0)).xyz;

    const float2 b = q.CommittedTriangleBarycentrics();
    const float b0 = 1.0 - b.x - b.y;
    const float b1 = b.x;
    const float b2 = b.y;
    hit.worldPos = p0 * b0 + p1 * b1 + p2 * b2;
    float3 Ng = normalize(cross(p1 - p0, p2 - p0));
    if (!frontFace) {
        Ng = -Ng;
    }
    hit.frontFace = frontFace;
    hit.normal = Ng;
    // The tangent of the texture coordinates, from the edges of the hit triangle: the
    // formula the GI pass and Hyperion apply to the same triangle
    // (reconstructTriangleGeometry; the tangent depends on the positions and the UVs only).
    hit.tangent = uvTangent(p1 - p0, p2 - p0, vertices[i1].uv - vertices[i0].uv, vertices[i2].uv - vertices[i0].uv);
    hit.materialIdx = inst.materialIndex;
    hit.instanceIdx = instIdx;
    hit.uv = vertices[i0].uv * b0 + vertices[i1].uv * b1 + vertices[i2].uv * b2;
    // The object-space half of the texture coordinates, through the shared reconstructor the GI
    // pass and Hyperion use for their hits (the vertices are object-space).
    const TriangleObjectGeometry object = reconstructTriangleObjectGeometry(
        vertices[i0].position, vertices[i1].position, vertices[i2].position, float3(b0, b1, b2));
    hit.objectPosition = object.position;
    hit.objectNormal = object.normal;
    hit.hit = true;
    return hit;
}

RayHitData tracePrimaryOpaqueHit(float3 originWs, float3 directionWs, float tMin) {
    return traceClosestHit(originWs, directionWs, tMin, kInstanceMaskAll, 0.0.xxxx, false);
}

/// The debug view of a re-traced primary hit (presentationParams.z = 2): its radiance under the
/// analytic lights and its emission, from the material WITHOUT its maps and in its base frame
/// (the base frame stands in for the coat frame) — a view of the hit reconstruction, not of the
/// estimator path. The estimator path below populates the material through the shared module.
float3 shadeHitRadianceWithWo(RayHitData hit, float3 wo, float shadowBias) {
    const GpuMaterial mat = materials[hit.materialIdx];
    const float3 N = normalize(hit.normal);
    // True geometric (facet) normal from screen-space derivatives of world position
    // (passed to shared BSDF alongside smooth mesh normal N as meshN = N here).
    const float3 Ng = normalize(cross(ddx(hit.worldPos), ddy(hit.worldPos)));
    wo = normalize(wo);
    // The frame of the anisotropy: the texture tangent in the plane of the normal, as
    // the shared surface module builds it for every traced path.
    float3 T;
    float3 B;
    buildAnisotropyFrame(N, hit.tangent, T, B);
    const float3 shadowOrigin = hit.worldPos + N * shadowBias;

    float3 directLo = 0.0.xxx;
    // A4: when ReSTIR DI (bit 1 of giEnabled) owns emissive-triangle direct lighting in the
    // GI compute pass, skip every forward light synthesized from those emissive meshes.
    // Authored analytic lights, including authored point lights, stay analytic.
    const bool skipSynthesizedEmissiveLights = (giEnabled & 2u) != 0u;
    for (uint i = 0; i < lightCount; ++i) {
        if (skipSynthesizedEmissiveLights && i >= lensParams.analyticLightCount) {
            continue;
        }
        directLo += shadeOneLight(lights[i], mat, hit.worldPos, wo, N, Ng, T, B, N, T, B, shadowOrigin, shadowBias, !hit.frontFace, N);
    }

    // Indirect lighting is supplied by the RT-GI compute stage; the forward pass emits
    // direct + emission only.
    const float3 indirectLo = 0.0.xxx;
    const float3 emission = mat.emissionColorLum.xyz * mat.emissionColorLum.w;
    return directLo + indirectLo + emission;
}

float3 shadeHitRadiance(RayHitData hit, float3 viewPos, float shadowBias) {
    return shadeHitRadianceWithWo(hit, viewPos - hit.worldPos, shadowBias);
}

/// A thin-lens primary hit stands in for the rasterized fragment: its surface data replaces the
/// varyings (the object-space normal is per triangle and is returned by the caller's local).
void applyPrimaryHit(RayHitData hit, inout FS_IN input, inout GpuMaterial mat) {
    if (hit.hit) {
        input.worldPos = hit.worldPos;
        input.normal = hit.normal;
        input.uv = hit.uv;
        input.objectPos = hit.objectPosition;
        input.instanceIdx = hit.instanceIdx;
        input.materialIdx = hit.materialIdx;
        mat = materials[hit.materialIdx];
    }
}

[shader("fragment")]
FS_OUT main(FS_IN input, bool isFrontFace : SV_IsFrontFace) {
    GpuMaterial mat = materials[input.materialIdx];

    // Pinhole raster visibility already resolves all opacity layers and needs no ray-hit
    // replacement. A thin lens moves the camera ray, so reconstruct its visible surface,
    // resolving each non-opaque candidate along the way. If every candidate passes through,
    // discard only after the screen-space derivatives below have been taken.
    const float3 pinDirection = normalize(input.worldPos - cameraPos.xyz);
    RngState lensSeed = composePixelSeed(input.pos, 0xD0F0u);
    const ThinLensPrimaryRay lensRay = makeThinLensPrimaryRay(
        cameraPos.xyz, pinDirection, normalize(view[0].xyz), normalize(view[1].xyz),
        lensParams.lensRadius, lensParams.focusDistance, sampleDisk(randFloat2(lensSeed)));
    bool lensRayMiss = false;
    bool primaryOpacityResolved = false;
    // The object-space geometric normal of the traced triangle when the thin lens replaced the
    // fragment by a hit: the derivatives of the replaced position are no longer those of a
    // triangle's plane, so that hit carries its own.
    float3 tracedObjectNormal = 0.0.xxx;
    if (lensParams.lensRadius > 0.0) {
        const RayHitData lensHit = traceClosestHit(
            lensRay.origin, lensRay.direction, kRayEpsilon, kInstanceMaskAll, input.pos, true);
        if (lensHit.hit) {
            tracedObjectNormal = lensHit.objectNormal;
            applyPrimaryHit(lensHit, input, mat);
            primaryOpacityResolved = true;
        } else {
            lensRayMiss = true;
        }
    }

    // 26b debug modes (primary-ray hit reconstruction), gated and off by default:
    // presentationParams.z >= 1: show ray-hit base color
    // presentationParams.z >= 2: show ray-hit shaded radiance (no texture normal maps)
    // presentationParams.z >= 3: show instance index as color (debug indexing)
    // presentationParams.z >= 5: show transparent pass surfaceLo
    // presentationParams.z >= 6: show transparent pass behindLo
    if (presentationParams.z >= 3.0 && presentationParams.z < 4.0 && presentationParams.y >= 0.5) {
        const RayHitData hit = tracePrimaryOpaqueHit(lensRay.origin, lensRay.direction, kRayEpsilon);
        FS_OUT outDbg;
        outDbg.gbuffer = float4(0.5, 0.5, 0.5, 1.0);
        outDbg.giBuffer = 0.0.xxxx;
        if (!hit.hit) {
            outDbg.hdrColor = float4(0.0, 0.0, 0.0, 1.0);
            return outDbg;
        }
        // Visualize instance index: 0=red, 1=green, 2=blue
        float3 debugColor = float3(0.0, 0.0, 0.0);
        if (hit.materialIdx == 0u) debugColor = float3(1.0, 0.0, 0.0);
        else if (hit.materialIdx == 1u) debugColor = float3(0.0, 1.0, 0.0);
        else if (hit.materialIdx == 2u) debugColor = float3(0.0, 0.0, 1.0);
        else debugColor = float3(1.0, 1.0, 0.0); // yellow for unexpected
        outDbg.hdrColor = float4(debugColor, 1.0);
        return outDbg;
    }
    if (presentationParams.z >= 1.0 && presentationParams.z < 4.0 && presentationParams.y < 0.5) {
        const float shadowBias = shadowParams.x;
        const RayHitData hit = tracePrimaryOpaqueHit(lensRay.origin, lensRay.direction, kRayEpsilon);
        FS_OUT outDbg;
        outDbg.gbuffer = float4(0.5, 0.5, 0.5, 1.0);
        outDbg.giBuffer = 0.0.xxxx;
        if (!hit.hit) {
            outDbg.hdrColor = float4(0.0, 0.0, 0.0, 1.0);
            return outDbg;
        }

        const GpuMaterial hitMat = materials[hit.materialIdx];
        if (presentationParams.z < 2.0) {
            outDbg.hdrColor = float4(saturate3(hitMat.baseColorWeight.xyz), 1.0);
            return outDbg;
        }

        outDbg.hdrColor = float4(exposure * shadeHitRadiance(hit, lensRay.origin, shadowBias), 1.0);
        return outDbg;
    }

    // What the fragment knows about its triangle: the screen-space derivatives of its
    // interpolated attributes. Taken here, before the coverage test below: once a neighbour of
    // the quad is discarded, the derivatives are undefined.
    // The tangent of the texture coordinates (shaders/forward_tangent.slang): the direction of
    // increasing u in the plane of the triangle, as the traced paths take it from its edges.
    const float3 textureTangent = fragmentUvTangent(input.worldPos, input.uv);
    const float3 dpxWorld = ddx(input.worldPos);
    const float3 dpyWorld = ddy(input.worldPos);
    const float3 dpxObject = ddx(input.objectPos);
    const float3 dpyObject = ddy(input.objectPos);
    if (lensRayMiss) {
        discard;
    }

    // Outgoing direction: surface to camera.
    const float3 wo = normalize(lensRay.origin - input.worldPos);

    // ── The hit as the traced paths reconstruct it (surface.slang: reconstructTriangleGeometry,
    //    reconstructTriangleObjectGeometry) ──
    // The geometric normal from the outward winding, never turned to face the ray: the plane of
    // the triangle is in the derivatives of the world position, and the side it is seen from is
    // SV_IsFrontFace. With frontFace CCW and the projection y-flip, SV_IsFrontFace is true exactly
    // when the fragment is viewed from the triangle's winding-normal side — the same side
    // CommittedTriangleFrontFace() reports in the ray-query path (the B1 emission gate below
    // relies on the same fact).
    const float3 facetN = normalize(cross(dpxWorld, dpyWorld));
    const float3 facetTowardViewer = dot(facetN, wo) >= 0.0 ? facetN : -facetN;
    const float3 rawGeoNormal = isFrontFace ? facetTowardViewer : -facetTowardViewer;
    // The smooth shading normal: the interpolated vertex normal, normalized, the geometric normal
    // where it degenerates, turned to the side of the geometric normal.
    float3 rawShadingNormal = input.normal;
    rawShadingNormal = dot(rawShadingNormal, rawShadingNormal) > 1.0e-8 ? normalize(rawShadingNormal) : rawGeoNormal;
    if (dot(rawShadingNormal, rawGeoNormal) < 0.0) {
        rawShadingNormal = -rawShadingNormal;
    }
    // The hit in the object space of the instance, which the box, sphere and tube projections
    // read (TextureCoordinates). Its position is the object-space vertex position as the
    // rasterizer interpolated it: the perspective-correct weights are those of the hit, so it is
    // the position the traced paths interpolate (reconstructTriangleObjectGeometry). Its normal
    // is the triangle's geometric normal, which the traced paths take from the object-space edges
    // of the hit; the fragment takes it from the derivatives of that position and the winding
    // side (fragmentObjectNormal, shaders/forward_tangent.slang). The thin lens replaced the
    // fragment by a traced hit: that one carries its triangle's own.
    const float3 objectNormal = primaryOpacityResolved
        ? tracedObjectNormal
        : fragmentObjectNormal(dpxObject, dpyObject, dpxWorld, dpyWorld, rawGeoNormal);
    TextureCoordinates textureCoords;
    textureCoords.uv = input.uv;
    textureCoords.objectPosition = input.objectPos;
    textureCoords.objectNormal = objectNormal;

    // ── Texture maps + shading frame: the shared OpenPBR populator ──
    // The call the GI pass (gi.comp.slang, makeSurfaceHit) and Hyperion (closesthit.slang,
    // shadeSurface) make for this surface, so the direct lighting of the analytic lights reads the
    // material exactly as the traced paths do: every value map (base, specular, transmission,
    // subsurface, coat, fuzz, thin film), the emission maps, the opacity mask, the normal map in
    // the frame of the texture tangent, the tangent maps, the coat frame ([4] coat_normal, [6]
    // coat_tangent, the authored coat vectors) and the authored geometry vectors, each map at its
    // own texture coordinates (its UV transform and projection) through its own combined image
    // sampler (its wrap modes and filter). `mat` receives the maps. The frame faces wo and carries
    // the unperturbed mesh normal and the geometric normal that the per-lobe bump/terminator
    // handling inside evalBSDF reads. Textures are pre-converted to linear in the working space
    // at load time, so no decode here. Explicit mip 0 (ForwardTextureSampler, PERF8).
    ForwardTextureSampler tex;
    const SurfaceFrame f = applyOpenPbrTextureMaps(mat, tex, wo, rawShadingNormal, rawGeoNormal,
                                                   textureTangent, textureCoords);
    const float3 N = f.normal;    // the shading normal: faces wo, normal-mapped when a map is bound
    const float3 T = f.T;         // the frame of the anisotropy
    const float3 B = f.B;
    // Unperturbed smooth mesh normal before normal mapping (Cycles sd->N for bump handling).
    const float3 meshN = f.meshNormal;
    // The geometric normal, for Chiang terminator handling (N above is the shaded normal).
    const float3 Ng = f.geoNormal;

    // OpenPBR opacity: the shared populator folded the textured mask (map_geometry_opacity, slot
    // [7], at its own coordinates) into the material's presence weight, as it does for the RT
    // paths. The rasterizer's share of `mix(S_ambient-medium, M_surface, α)`: with probability
    // (1-α) this fragment's surface is simply not there, so it is discarded and the
    // background shows through. Drawing a *stochastic* sample of the coverage rather
    // than thresholding at a fixed cut-off keeps it the same estimator the path
    // integrator runs (Hyperion's gate, and this pass's own GI counterpart in
    // gi.comp.slang) — accumulation converges to the identical α-weighted image, and
    // no second, renderer-private definition of "present" can drift from OpenPBR's.
    // Only a textured mask reaches this test; a fully-present surface (α = 1) never
    // discards, so opaque geometry is untouched.
    // Each depth layer draws its own sample (the seed mixes the fragment's instance
    // and depth), so a stack of cut-out surfaces composites like the path tracer's
    // successive independent gates rather than vanishing together.
    const float presence = saturate(mat.opacityFlagsPad.x);
    if (presence < 1.0 && !primaryOpacityResolved) {
        // THE shared presence roll (rng.slang): one decision per (surface point, sample).
        // The rasterized fragment and the GI stage's traced primary of the same pixel make
        // the IDENTICAL decision for the same surface, matching the shared path
        // integrator's gate exactly - no pixel mixes this fragment's direct light with the
        // behind surface's indirect (the ghost-layer artifact of independent rolls).
        RngState pathSeed = composeRngSeed(uint2(input.pos.xy), frameSampleIndex, 0xB7u, rngBaseSeed);
        if (presenceRoll(pathSeed, input.worldPos) >= presence) {
            discard;
        }
    }

    // Unified transparency: transparent fragments (presentationParams.y >= 0.5) are shaded by
    // the SAME path below as opaque fragments — direct analytic lighting + emission, with the
    // refraction/reflection/environment indirect supplied by the shared Harmonia path integrator
    // in the GI compute stage (gi.comp.slang). The transparent pipeline writes the GI buffer
    // (world position + material index) but not depth, so the GI stage path-traces every visible
    // transparent surface (smooth-dielectric delta refraction, TIR, Beer–Lambert, stacked glass)
    // exactly like Hyperion's ground truth, instead of the previous bespoke raster Fresnel-walk.
    // geometry_opacity coverage is handled by the path integrator's stochastic
    // pass-through gate at the primary vertex (gi.comp.slang).

    // Emissive triangles are one-sided, but their EDF coexists with the OpenPBR BSDF:
    // direct analytic lighting is evaluated below and GI supplies environment/indirect transport.
    // B1 fix: gate on the WINDING (geometric) side, matching Hyperion's
    // `dot(surf.wo, surf.geoNormal) > 0` test (path_integrator.slang:309), instead of
    // the interpolated vertex normal. With frontFace=CCW + projection y-flip
    // (proj[1][1] *= -1, Application.cpp:320) the rasterizer's SV_IsFrontFace is true
    // exactly when the fragment is viewed from the triangle's winding-normal side — the
    // same side CommittedTriangleFrontFace() reports in the ray-query path (line 508).
    // The old vertex-normal gate darkened emitters whose normals disagree with winding.
    // The emission maps are already folded into mat (applyOpenPbrTextureMaps).
    const float3 rawEmission = mat.emissionColorLum.xyz * mat.emissionColorLum.w;
    const float3 emission = isFrontFace ? rawEmission : 0..xxx;

    float3 directLo = 0.0.xxx;
    float3 indirectLo = 0.0.xxx;

    // Ray-traced shadows: offset the ray origin slightly along the shading normal to
    // avoid self-intersection. `bias` is a scene-scale epsilon (camera near plane).
    const float  shadowBias   = shadowParams.x;
    const float3 shadowOrigin = input.worldPos + N * shadowBias;

    { // Direct lighting applies to the BSDF of emissive and non-emissive surfaces alike.
        // Tile-based direct lighting (Forward+).
        // When tilesX == 0 (fallback), evaluate all lights directly.
        static const uint kMaxLightsPerTile = 128;
        // A4: skip emissive-derived lights when ReSTIR DI owns emissive direct (bit 1).
        const bool skipSynthesizedEmissiveLights = (giEnabled & 2u) != 0u;
        if (tilesX > 0 && tilesY > 0) {
            const uint tileX = uint(input.pos.x) / 16u;
            const uint tileY = uint(input.pos.y) / 16u;
            const uint tileId = clamp(tileY, 0u, tilesY - 1u) * tilesX
                              + clamp(tileX, 0u, tilesX - 1u);
            const uint tileCount = min(tileLightCounts[tileId], kMaxLightsPerTile);
            for (uint j = 0; j < tileCount; ++j) {
                const uint i = tileLightIndices[tileId * kMaxLightsPerTile + j];
                if (i >= lightCount) continue;
                if (skipSynthesizedEmissiveLights && i >= lensParams.analyticLightCount) continue;
                // evalBSDF evaluates the coat lobe in the coat frame (the coat normal and tangent
                // maps), the base lobe in the base frame, as every traced path does.
                directLo += shadeOneLight(lights[i], mat, input.worldPos, wo, N, Ng, T, B,
                                          f.coatN, f.coatT, f.coatB, shadowOrigin, shadowBias, f.backface, meshN);
            }
        } else {
            // Fallback: evaluate all lights (used when light culler hasn't run).
            for (uint i = 0; i < lightCount; ++i) {
                if (skipSynthesizedEmissiveLights && i >= lensParams.analyticLightCount) continue;
                directLo += shadeOneLight(lights[i], mat, input.worldPos, wo, N, Ng, T, B,
                                          f.coatN, f.coatT, f.coatB, shadowOrigin, shadowBias, f.backface, meshN);
            }
        }
        // Indirect lighting (diffuse/specular/env bounce) is supplied entirely by the
        // RT-GI compute stage; the forward pass emits direct + emission only.
    }
    // Emission (self-luminous surfaces, e.g. Cornell box ceiling lamp geometry).
    float3 Lo = directLo + indirectLo + emission;
    if ((instances[input.instanceIdx].flags & kInstanceFlagMatte) != 0u) {
        Lo = 0.0.xxx; // opaque primary holdout; the GI pass also clears its own contributions
    }

    // Carry an indirect-light weight in alpha so post-fx can damp ambient/IBL
    // without dimming direct lighting. The tone mapper ignores alpha.
    // NOTE (GI2.7): when the GI compute stage runs it OVERWRITES alpha with the
    // ReSTIR reservoir M for the M-aware denoiser; no current consumer reads
    // indirectWeight downstream, so the overwrite is safe today.
    const float directLum = dot(max(directLo, 0.0.xxx), kRec2020Luma);
    const float indirectLum = dot(max(indirectLo, 0.0.xxx), kRec2020Luma);
    const float indirectWeight = indirectLum / max(directLum + indirectLum, 1e-6);

    // Apply physical camera exposure: maps scene-linear radiance into [0,1] range
    // for the ToneMapper.  Same formula as Hyperion's PhysicalCamera.
    Lo = clampFirefliesDisplay(Lo * exposure);

    // --- GBuffer (target 1): view-space normal + base roughness for SSR ---
    // Transform world-space N into view space.
    // Row-major push-constant: view[i].xyz is row i of V_cpu (right, up, -fwd).
    // viewRot = R_cpu directly; mul(viewRot, N) = R_cpu·N = view-space normal. ✓
    const float3x3 viewRot = float3x3(view[0].xyz, view[1].xyz, view[2].xyz);
    const float3   viewN   = normalize(mul(viewRot, N)); // R_cpu·N = view-space normal
    const float    roughness = saturate(mat.specularRoughAnisoIor.x);

    FS_OUT output;
    output.hdrColor = float4(Lo, indirectWeight);
    output.gbuffer  = float4(viewN * 0.5 + 0.5, roughness); // encode to [0,1]
    // GI buffer (target 2): world-space primary hit position + instance index (+1; 0 = background/sky).
    // Consumed by the ray-query GI compute stage and the motion vector pass.
    // instanceIdx+1 is bit-cast to float via asfloat so the w channel doubles
    // as a hit sentinel (0 = no geometry).
    output.giBuffer = float4(input.worldPos, asfloat(input.instanceIdx + 1u));
    return output;
}
