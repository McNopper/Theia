// gi_aov.comp.slang — the light-path AOV second dispatch (LIGHT_PATH_AOV_DESIGN.md, §Theia).
//
// Compiled TOGETHER WITH gi.comp.slang as one module (a Theia-local custom command); the
// production kernel's compile inputs stay untouched (Theia/PLAN.md codegen-cliff entry: any
// codegen perturbation of gi.comp.slang can stall the driver's pipeline JIT). This entry runs
// a clean shared-estimator walk in Hyperion's per-vertex flow - `integrateSurface` at the
// camera hit and at every continuation hit, with `PathState.aovEnabled` set so the shared
// tagging fills `state.aov` - and accumulates the Cycles-compatible buckets into
// `t_aovBuckets` across frames exactly like the beauty (the capture divides by the frame
// count and writes the multilayer EXR). The walk is its own deterministic realization
// (stream 0xA0): the buckets decompose the SHARED WALK - the v1 scope of the design doc -
// not the production ReSTIR-PT path.
//
// Self-checking: bucket 0's spare .w carries a conservation flag. The eight buckets must sum
// to the walk's `state.radiance` (the shared, unit-tested parallel-decomposition invariant;
// a small relative tolerance absorbs summation-order rounding). Any frame that violates it
// LIGHT_PATH_AOV_DESIGN.md: light-path AOV buckets - 8 float4 per pixel (RGB in .xyz),
// indexed pixel*8 + bucket, on their OWN descriptor set (set 1): the production set-0
// layout stays at its proven 36 bindings (growing it flips the driver's pipeline JIT into
// a pathological ~90 s-per-pipeline regime - measured 2026-12-18). Written by aovMain;
// the sum of the eight equals the walk's radiance (conservation). Accumulates across
// frames exactly like the beauty; the capture divides by the frame count (AppOffscreen)
// and writes the multilayer EXR.
[[vk::binding(0, 1)]] RWStructuredBuffer<float4> t_aovBuckets;

[numthreads(8, 8, 1)]
void aovMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= screenWidth || tid.y >= screenHeight) {
        return;
    }
    const uint2 px = tid.xy;

    GiHit primaryHit;
    SurfaceHit primary;
    bool primaryHitValid = false;
    if (!buildPrimarySurface(px, primaryHit, primary, primaryHitValid) || !primaryHitValid) {
        return; // background / non-geometry pixel: no walk, no buckets
    }
    if (primary.matte) {
        return; // opaque holdout: black pixel, no buckets
    }

    RngState seed = composeRngSeed(px, frameSampleIndex, 0xA0u, rngBaseSeed);

    PathState state;
    state.radiance = 0.0.xxx;
    state.throughput = 1.0.xxx;
    state.depth = 0u;
    state.seed = seed;
    state.terminated = false;
    state.specularBounce = false;
    state.lastBsdfPdf = 0.0;
    state.passedThrough = false;
    state.matteHoldout = false;
    state.insideMedium = false;
    state.mediumSigmaT = 0.0.xxx;
    state.mediumAlbedo = 0.0.xxx;
    state.mediumG = 0.0;
    state.mediumEta = 1.0;
    state.mediumBulkSss = false;
    state.captureRe = 0u;
    state.reCaptured = 0u;
    state.surfaceCount = 0u;
    state.captureTarget = kCaptureNone;
    state.disableRR = 0u;
    state.captureHybridMode = 0u;
    state.sampledAlphaPrev = 1.0;
    state.lastLobeType = 0u;
    state.arrivalDist = 0.0;
    state.prevPosition = primary.position;
    state.prevNormal = primary.normal;
    state.rec = makeEmptyReconnectionCapture();
    // The parallel decomposition: shared tagging writes state.aov; the walk is unchanged.
    state.aov = aovEmpty();
    state.aovPassDiffuse = float3(1.0, 0.0, 0.0);
    state.aovPassGlossy = 0.0.xxx;
    state.aovEnabled = 1u;

    const bool envEnabled = (hasEnvMap != 0u);
    const bool envImportance = envEnabled && envImportanceWidth > 0u && envImportanceHeight > 0u;
    TheiaTracer tracer;

    // Per-vertex flow (Hyperion's closesthit/miss shape). `depth` counts REAL surface
    // interactions, the camera vertex included (the Hyperion path-length parity rule);
    // an opacity pass-through consumes no depth.
    SurfaceHit surf = primary;
    uint depth = 0u;
    for (uint iter = 0u; iter < maxDepth + kMaxNullInteractions; ++iter) {
        state.depth = depth;
        integrateSurface(tracer, surf,
            emissiveTriangleCount, emissiveTriangles, emissiveCdf,
            envMarginalCdf, envConditionalCdf,
            envImportanceWidth, envImportanceHeight, envEnabled, envLuminanceScale, lensParams.environmentRotation,
            t_envMap, s_env, lights, lensParams.analyticLightCount, state.depth != 0u, state);
        if (state.passedThrough) {
            // Null interaction: the shared gate resumed the SAME ray at depth unchanged.
            if (state.matteHoldout) {
                break;
            }
        } else {
            if (state.terminated || depth + 1u >= maxDepth) {
                break;
            }
            ++depth;
        }
        const float3 origin = state.nextOrigin;
        const float3 dir = normalize(state.nextDirection);
        GiHit h = traceClosestHit(origin, dir, kInf, 0.0);
        if (!h.hit) {
            // Environment miss, routed exactly like Hyperion's miss shader: a camera-ray miss
            // (depth 0, opacity pass-through resume) is the `environment` bucket; a continuation's
            // tail is a light-source hit under Cycles' light-pass rule (aovAccumLightHit) - the
            // camera-visible surface's own continuation reaching the HDRI is its DIRECT light,
            // only a continuation that left an intermediate surface is indirect.
            if (envEnabled) {
                const float3 Le = sampleEnvMapLatLong(t_envMap, s_env, dir, lensParams.environmentRotation) *
                                  envLuminanceScale;
                float misW = 1.0;
                if (envImportance) {
                    const float envPdf = evalEnvImportancePdfDir(
                        envMarginalCdf, envConditionalCdf, envImportanceWidth, envImportanceHeight,
                        environmentDirectionFromWorld(dir, lensParams.environmentRotation));
                    misW = state.lastBsdfPdf / max(state.lastBsdfPdf + envPdf, 1.0e-6);
                }
                const float3 contrib = state.throughput * Le * misW;
                // `depth`, not `state.depth`: the loop counter already counts the surface that
                // spawned this ray (state.depth still holds that vertex's index). 0 = the camera
                // ray itself (after opacity pass-throughs) reaching the sky -> `environment`.
                if (depth == 0u) {
                    state.aov.environment += contrib;
                } else {
                    aovAccumLightHitW(state.aov, state.aovPassDiffuse, state.aovPassGlossy, depth, contrib);
                }
            }
            break;
        }
        surf = makeSurfaceHit(h, -dir, 0.0);
        if (!all(isfinite(surf.mat.baseColorWeight.xyz)) || !all(isfinite(surf.mat.emissionColorLum.xyz))) {
            break;
        }
        state.prevPosition = surf.position;
        state.prevNormal = surf.normal;
    }

    // Conservation self-check: the eight buckets must sum to the walk's radiance. The flag
    // rides bucket 0's spare .w (accumulated: any violating frame marks the pixel).
    const AovBuckets a = state.aov;
    const float3 bucketSum = a.diffuseDirect + a.diffuseIndirect + a.glossyDirect + a.glossyIndirect +
                             a.transmissionDirect + a.transmissionIndirect + a.environment + a.emit;
    const float3 magnitude = max(abs(state.radiance), 1.0.xxx);
    const float flag = all(abs(bucketSum - state.radiance) <= 1.0e-3 * magnitude) ? 0.0 : 1.0;

    const uint aovBase = (px.y * screenWidth + px.x) * 8u;
    t_aovBuckets[aovBase + 0u] += float4(a.diffuseDirect * exposure, flag);
    t_aovBuckets[aovBase + 1u] += float4(a.diffuseIndirect * exposure, 0.0);
    t_aovBuckets[aovBase + 2u] += float4(a.glossyDirect * exposure, 0.0);
    t_aovBuckets[aovBase + 3u] += float4(a.glossyIndirect * exposure, 0.0);
    t_aovBuckets[aovBase + 4u] += float4(a.transmissionDirect * exposure, 0.0);
    t_aovBuckets[aovBase + 5u] += float4(a.transmissionIndirect * exposure, 0.0);
    t_aovBuckets[aovBase + 6u] += float4(a.environment * exposure, 0.0);
    t_aovBuckets[aovBase + 7u] += float4(a.emit * exposure, 0.0);
}
