// gi.comp.slang — ray-query global-illumination compute stage.
//
// Replaces Theia's flat-IBL indirect approximation with a correct unidirectional
// Monte-Carlo estimator that converges to the Hyperion ground truth under frame
// accumulation. Runs over the forward pass G-buffer: for every primary hit it spawns
// a BSDF continuation ray and walks 1..maxDepth path segments, evaluating the shared
// Harmonia `integrateSurface` estimator at each secondary vertex (NEE for emissive
// triangles + environment, emission with MIS guard, BSDF continuation, Russian
// roulette). Shadow / continuation rays use inline VK_KHR_ray_query (no shader tables).
//
// Division of labour with the forward raster pass (giEnabled != 0):
//   • forward pass  → direct analytic lighting + emission (no IBL/ambient)
//   • this GI pass  → indirect (bounce) light + primary-vertex ENV NEE only
// Primary analytic/emissive direct remains owned by forward; the GI pass contributes
// primary environment direct via shared env-NEE MIS plus bounce transport.

import common;          // GpuMaterial, GpuVertex, GpuInstance, GpuEmissiveTriangle, kRayEpsilon, kInstanceMaskAll, kInvPi
import math;            // buildTBN, randFloat
import rng;             // composeRngSeed
import bsdf;            // evalBSDF / pdfBSDF / sampleBSDF + BSDFSample (resolves to Theia's bsdf.slang)
import bsdf_shared;     // shared OpenPBR / bump-terminator helpers
import env_sample;      // evalEnvImportancePdfDir
import path_integrator; // ITracer, SurfaceHit, PathState, EnvNeeSample, evalEnvNEESample, integrateSurface, sampleEnvMapLatLong
import haze;            // distance haze of the scene: optical depth and composite (shaders/haze.slang)
import medium_walk;     // shared volumetric random-walk math (runMediumWalk)
import surface;         // shared OpenPBR surface-frame (texture-map) populator
import sms_path;
import sms_work;
import thin_lens;       // the per-pixel thin-lens primary ray shared with the forward pass

[[vk::binding(34, 0)]] cbuffer LensBuffer {
    LensParams lensParams;
};

[[vk::binding(35, 0)]] StructuredBuffer<GpuLight> lights;
/// The scene's texture-metadata table: rows of kMaterialTextureSlots GpuTextureMeta, one per
/// material with a map whose UV transform or projection is not the identity (GpuMaterial::fuzzRoughPad.y
/// is the material's row plus one). A null descriptor when no material has texture metadata. Binding 22 is the
/// layout's reserved slot: the descriptor-set layout keeps its 36 bindings, whose shape the driver's
/// pipeline JIT is sensitive to (Theia/PLAN.md, the layout part of the codegen cliff).
[[vk::binding(22, 0)]] StructuredBuffer<GpuTextureMeta> textureMeta;

[[vk::push_constant]]
cbuffer GiPC {
    float4x4 view;                  // view matrix (row-major; mul(M, v) convention — matches -matrix-layout-row-major)
    float4x4 prevViewProj;          // GI2 Phase 3: previous-frame view-projection for inline temporal reprojection
    float4   cameraPos;             // xyz = world-space camera position
    float    exposure;              // 1 / 2^EV100 (Cycles film_exposure convention) — matches forward pass
    uint     frameSampleIndex;      // per-frame sample counter (drives RNG decorrelation across accumulated frames)
    uint     rngBaseSeed;           // base seed for composeRngSeed()
    uint     emissiveTriangleCount; // number of emissive triangles for NEE
    uint     envImportanceWidth;    // env CDF width; 0 disables env importance sampling
    uint     envImportanceHeight;   // env CDF height
    uint     hasEnvMap;             // 1 when an environment map is bound
    float    envLuminanceScale;     // env_unit_nits — physical scale applied to raw env samples
    uint     maxDepth;              // maximum number of traced bounce segments
    uint     screenWidth;
    uint     screenHeight;
    float    tanHalfFovY;               // PERF8: tan(fovY/2) — primary pixel-footprint seed (was _pad0)
    uint     a3RegularizationEnabled;      // A3(a): secondary-bounce roughness regularization (Theia-only bias)
    uint     hasGradientVariance;          // A3(b): 1 when t_gradientVariance holds a real A-SVGF guide
    uint     giAdaptiveMaxSamples;         // c1: max GI samples/pixel for variance-guided adaptive sampling (1 = off)
    uint     restirDiEnabled;              // A4: 1 = spatiotemporal reservoir DI; 0 = no ReSTIR direct (bit-identical fallback)
    uint     restirDiSpatial;              // A4: 1 = enable spatial reuse pass (default 0 = initial+temporal only)
    uint     restirDiTemporalEnabled;      // Diagnostic: 1 = merge the previous DI reservoir; 0 = skip temporal reuse
    uint     restirPtEnabled;              // GI2: 1 = ReSTIR PT — path integrator owns primary emissive NEE; 0 = legacy DI path
    uint     restirPtPathEnabled;          // GI2 full PT: 1 = multi-bounce path reservoir owns the indirect walk
    uint     fireflyClampEnabled;          // 1 = presentation firefly clamp (interactive default);
                                           // 0 = estimator-pure capture (--output): no clamp, NaN/Inf guard only
    uint     reconnectShiftEnabled;        // GI-ENH (a) feature mask (0 = replay-only):
                                           //   bit0 (1) = k=2 reconnection shift
                                           //   bit1 (2) = k>=3 hybrid reconnection shift
                                           //   bit2 (4) = k>=4 hybrid shift (Gap A; only reachable with
                                           //             kMaxHybridK >= 4) - step-through debug: THEIA_SHIFT_MASK.
                                            // (0 = replay-only; A/B via THEIA_NO_RECONNECTION)
    uint     biasCorrectionMode;        // GI-ENH: ReSTIR DI merge bias correction
                                        // 0 = RTXDI OFF = BIT-IDENTICAL to 1 (the
                                        // default computes RTXDI's OFF formula -
                                        // see ApplicationCompute.cpp), 1 = today,
                                        // 2 = + per-source conservative visibility
                                        // (RAY_TRACED's visibility half).
                                        // THEIA_BIAS_CORRECTION.
    uint     smsEnabled;
    uint     materialLodEnabled;          // PERF8 (RTXPT §7): 1 = material-LOD tier active (interactive);
                                          // 0 = estimator-pure capture — full material everywhere
    uint     radianceCacheEnabled;        // GI-NRC: 1 = world-space radiance-cache tier active
                                          // (interactive); 0 = estimator-pure capture
    float    hazeDensity;                // [haze] extinction per metre at height zero; 0 = no haze
    float    hazeHeight;                 // [haze] metres at which the extinction has fallen to 1/e
};

// ── A4: ReSTIR DI reservoir type ──────────────────────────────────────────────
// Spatiotemporal Reservoir Resampling for direct illumination (Bitterli et al.
// 2020). One reservoir per pixel holds the single light sample surviving weighted
// reservoir sampling (WRS) over this frame's initial candidates + reused history.
//
// GPU layout: gi_reservoir.slang orders the exact same fields into 48 bytes.
// The C++ allocation uses the reflected stride; no field is narrowed or removed.
#include "gi_reservoir.slang"

// GI2.5: Candidate hash for the duplication map. Two reservoirs that sampled the
// same point on the same light produce the same hash — detected during spatial
// reuse to prevent the same initial candidate from being merged twice (which
// inflates nominal M without proportional independent information → small bias).
// Quantized to ~0.5mm so floating-point jitter doesn't create false negatives.
uint restirCandidateHash(uint lightIdx, float3 samplePoint) {
    int3 q = int3(floor(samplePoint * 2048.0));
    uint h = lightIdx;
    h ^= uint(q.x) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= uint(q.y) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= uint(q.z) + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

Reservoir makeEmptyReservoir() {
    Reservoir r;
    r.lightIdx       = kReservoirEmpty;
    r.samplePoint    = float3(0.0);
    r.sampleNormal   = float3(0.0, 1.0, 0.0);
    r.W              = 0.0;
    r.w_sum          = 0.0;
    r.M              = 0u;
    r.candidateHash  = 0u;
    return r;
}

// Weighted reservoir sampling update. Returns true when the new candidate is kept.
bool reservoirUpdate(inout Reservoir r, uint lightIdx, float3 samplePt, float3 sampleN,
                     float weight, inout RngState rng) {
    r.w_sum += weight;
    r.M += 1u;
    if (weight > 0.0 && randFloat(rng) < (weight / max(r.w_sum, 1.0e-10))) {
        r.lightIdx      = lightIdx;
        r.samplePoint   = samplePt;
        r.sampleNormal  = sampleN;
        r.candidateHash = restirCandidateHash(lightIdx, samplePt); // GI2.5: track chosen candidate
        return true;
    }
    return false;
}

// ── GI2 full PT: multi-bounce path reservoir (GRIS random-replay shift) ──────
// One indirect PATH candidate per pixel, stored as its RNG replay token. A
// candidate's value g is the full multi-bounce indirect estimate of the walk
// (estimateGiSampleCore with primary env NEE excluded): the walk's throughput
// already carries the 1/pdf factors, so g IS the per-seed path-integral
// estimator value and the RIS target is simply p̂ = luminance(g) — no path-pdf
// instrumentation, no shift Jacobian. This is the seed-space formulation of
// Talbot RIS: every candidate (local, temporal, spatial) is uniform in the
// shared Owen-scrambled Sobol seed space, so replaying a stored seed at the
// CURRENT primary surface draws a sample from the same canonical distribution
// as a local candidate (Lin 2022 GRIS §5 random-replay). Unbiased by
// construction; medium walks, Russian roulette and opacity gates ride along
// inside g for free.
struct PathReservoir {
    float3 g;              // selected candidate's indirect estimate, evaluated at THIS pixel
    uint   rngKey;         // replay token: RngState.key of the selected candidate
    uint   rngIndex;       // replay token: RngState.index (dim always restarts at 0)
    float  W;              // unbiased contribution weight = w_sum / (M * p̂(y))
    float  w_sum;          // running sum of resampling weights
    uint   M;              // number of candidates this reservoir has seen
    uint   candidateHash;  // hash of the replay token (duplication map)
    ReconnectionCapture rec; // GI-ENH (a): the SELECTED candidate's reconnection record
};

PathReservoir makeEmptyPathReservoir() {
    PathReservoir r;
    r.g             = 0.0.xxx;
    r.rngKey        = 0u;
    r.rngIndex      = 0u;
    r.W             = 0.0;
    r.w_sum         = 0.0;
    r.M             = 0u;
    r.candidateHash = 0u;
    r.rec           = makeEmptyReconnectionCapture();
    return r;
}

uint pathCandidateHash(uint key, uint index) {
    uint h = hashCombine(key, index);
    return (h == 0u) ? 1u : h; // 0 is the empty marker
}

// RngState for a local path candidate. Independent walks are decorrelated via the
// Sobol sample INDEX (not the dimension offset): the main sample loop reserves
// indices [0, 8) per frame (maxSamples ≤ 4 for env NEE + margin), so path
// candidates take index base 8 with a stride of 16 (≥ base + max candidates).
RngState pathCandidateSeed(uint2 px, uint candidateIdx) {
    return composeRngSeed(px, frameSampleIndex * 16u + 8u + candidateIdx, 0u, rngBaseSeed);
}

RngState pathReplaySeed(uint key, uint index) {
    RngState s;
    s.key   = key;
    s.index = index;
    s.dim   = 0u;
    return s;
}

// WRS update with a replayable candidate (weight = p̂ = luminance(g); the
// seed-space proposal density q ≡ 1 cancels). Attempts count toward M even when
// the walk degenerated, keeping M consistent with the candidate budget.
// GI-ENH §6.3: shadeSum accumulates the vector-valued weight g·(w/p̂) = g.
void pathReservoirUpdate(inout PathReservoir r, RngState candSeed, float3 g, bool valid,
                         inout float3 shadeSum, ReconnectionCapture rec, inout RngState rng) {
    const float w = valid ? restirTargetLuma(g) : 0.0;
    r.w_sum += w;
    r.M += 1u;
    if (w > 0.0) {
        shadeSum += g;
        if (randFloat(rng) < (w / max(r.w_sum, 1.0e-10))) {
            r.rngKey        = candSeed.key;
            r.rngIndex      = candSeed.index;
            r.g             = g;
            r.candidateHash = pathCandidateHash(candSeed.key, candSeed.index);
            r.rec = rec;
        }
    }
}

// Merge a source reservoir (temporal/spatial reuse), Bitterli 2020 Alg. 4 in seed
// space. gReplayed is the source's selected candidate REPLAYED at the current
// primary surface; its luminance is p̂(y_src) evaluated at the current pixel.
// On selection the reservoir stores the LOCAL replay (never the source's g,
// which was evaluated at a different surface).
//
// GI-ENH §6.3: additionally accumulate the VECTOR-valued resampling weight
// shadeSum += g · (w / p̂) = g · W_src·M_src (the candidate's contribution
// marginalised over the selection — see restirPtIndirect's final shade).
void pathReservoirCombine(inout PathReservoir r_dst, PathReservoir r_src,
                          float3 gReplayed, bool replayValid, inout float3 shadeSum,
                          inout RngState rng) {
    const float pHat = replayValid ? restirTargetLuma(gReplayed) : 0.0;
    const float w = pHat * r_src.W * float(r_src.M);
    r_dst.M += r_src.M;
    r_dst.w_sum += w;
    if (w > 0.0) {
        shadeSum += gReplayed * (r_src.W * float(r_src.M));
        if (randFloat(rng) < (w / max(r_dst.w_sum, 1.0e-10))) {
            r_dst.rngKey        = r_src.rngKey;
            r_dst.rngIndex      = r_src.rngIndex;
            r_dst.g             = gReplayed;
            r_dst.candidateHash = r_src.candidateHash;
            r_dst.rec = r_src.rec;
        }
    }
}

// Rec.709 luminance for the ReSTIR target function (Bitterli 2020 §5.2). Any
// positive scalar target keeps the estimator unbiased; the choice only affects
// variance, so a fixed luminance is used regardless of working colour space.
float restirTargetLuma(float3 c) {
    return max(dot(c, float3(0.2126, 0.7152, 0.0722)), 0.0);
}

// Unshadowed target PDF p_hat(y) = |L_e * bsdf * cos| / dist^2 (scalar, unnormalised).
float targetPdf(float3 Le, float3 bsdfTimesCos, float dist2) {
    return restirTargetLuma(Le * bsdfTimesCos) / max(dist2, 1.0e-6);
}

// GI2.6: Target PDF for env samples — no dist^2 (env is at infinity).
float targetPdfEnv(float3 Le, float3 bsdfTimesCos) {
    return restirTargetLuma(Le * bsdfTimesCos);
}

[[vk::binding(0, 0)]]  RaytracingAccelerationStructure       t_tlas;
[[vk::binding(1, 0)]]  RWTexture2D<float4>                   hdrImage;
[[vk::binding(2, 0)]]  Texture2D<float4>                     t_giBuffer;   // xyz = worldPos, w = asfloat(instanceIdx+1)
[[vk::binding(3, 0)]]  Texture2D<float4>                     t_gbuffer;    // xyz = viewN*0.5+0.5, w = roughness
[[vk::binding(4, 0)]]  Texture2D<float4>                     t_envMap;
[[vk::binding(5, 0)]]  SamplerState                          s_env;
[[vk::binding(6, 0)]]  StructuredBuffer<GpuMaterial>         materials;
[[vk::binding(7, 0)]]  StructuredBuffer<GpuVertex>           vertices;
[[vk::binding(8, 0)]]  StructuredBuffer<GpuInstance>         instances;
[[vk::binding(9, 0)]]  StructuredBuffer<uint>                indices;
[[vk::binding(10, 0)]] StructuredBuffer<GpuEmissiveTriangle> emissiveTriangles;
[[vk::binding(11, 0)]] StructuredBuffer<float>               envMarginalCdf;
[[vk::binding(12, 0)]] StructuredBuffer<float>               envConditionalCdf;
[[vk::binding(13, 0)]] Sampler2D                             t_bindless[];
[[vk::binding(14, 0)]] StructuredBuffer<float>              emissiveCdf;        // power-proportional NEE selection CDF
[[vk::binding(15, 0)]] Texture2D<float2>                    t_gradientVariance; // R=gradient, G=variance (from A-SVGF); 1×1 dummy when unavailable

// A4: ReSTIR DI reservoir ping-pong buffers + motion vectors.
// Layout: one Reservoir per pixel, indexed [y * screenWidth + x].
[[vk::binding(16, 0)]] RWStructuredBuffer<Reservoir>       t_reservoirsCur;    // current-frame write (and spatial read)
[[vk::binding(17, 0)]] StructuredBuffer<Reservoir>         t_reservoirsPrev;   // previous-frame read (temporal reuse)
[[vk::binding(18, 0)]] Texture2D<float2>                   t_motionVectors;    // screen-space (dx,dy) in pixels; 1×1 dummy → zero motion
// Per-instance object→world transforms (one float4x4 per instance, row-major).
[[vk::binding(19, 0)]] StructuredBuffer<float4x4>          instanceTransforms;

// GI2 full PT: path reservoir ping-pong buffers (multi-bounce indirect reuse).
// Layout: one PathReservoir per pixel, indexed [y * screenWidth + x].
[[vk::binding(20, 0)]] RWStructuredBuffer<PathReservoir>   t_pathReservoirsCur;   // current-frame write
[[vk::binding(21, 0)]] StructuredBuffer<PathReservoir>     t_pathReservoirsPrev;  // previous-frame read

// ── GI-CG (CGNS, HPG 2026 "Compatibility-Guided Neighbor Selection") ───────────
// Replaces the former GI-ENH (c) Gaussian pairing texture (removed 2026-11-15:
// its stated purpose — a QUALITY upgrade via higher G-buffer compatibility per
// neighbour — is exactly what the CGNS score measures directly, so one selector
// serves; the pairing's own §3 sharing rationale was already retired — see
// Harmonia/PLAN.md GI-ENH). Paper §4.3 heuristic, h = exp(-‖x-y‖/s) ·
// max(n·n', 0)^β, with the scene-scale-agnostic radius s = sqrt(Ω/π)·queryDist
// (Ω = 0.05 sr, β = 8 defaults); Algorithm 1/§5: K candidates from a disk,
// M = 1 per slot picked by A-Chao weighted reservoir sampling (Chao 1982 /
// Efraimidis 2015: weightSum += score, accept with u < score/weightSum).
static const float kCgnsSolidAngle = 0.05;  // Ω (sr) — paper default
static const float kCgnsBeta = 8.0;         // normal-exponent — paper default
static const uint  kCgnsCandidates = 8u;    // K candidates scored per slot

// ── GI-ENH §6.2.2 replay stream compaction (three-kernel split) ───────────────
// The spatial-reuse neighbor loop used to run the multi-bounce replay walks
// (traceGiPathCandidateNoRR) inline behind divergent per-candidate branches.
// The split: (1) `main` (emit) gates neighbours, attempts shifts (results
// stored), and appends REPLAY jobs to a compacted GPU stream; (2) `replayMain`
// traces the replay walks uniformly over the dense stream (no divergence);
// (3) `combineMain` re-merges every candidate per pixel in the original order,
// restoring the estimator sequence exactly. Determinism: replay jobs are
// independent and keyed by (pixel, slot) — the atomic stream ORDER does not
// enter any result, so run-to-run pixel reproducibility is preserved. The
// merge acceptance coin moves to a dedicated per-pixel RNG stream (see
// restirPtComplete) — statistically equivalent, unbiased.
struct PtEmitParams {
    float4 localG;     // xyz = local candidate estimate, w = valid flag
    float4 gShift0;    // per-neighbour shift results (xyz = estimate, w = 1 on success)
    float4 gShift1;
    float4 gShift2;
    int4   off0;       // neighbour offsets as drawn this frame (xy used)
    int4   off1;
    int4   off2;
    uint4  misc;       // x = slot decisions (2 bits each: 0 skip, 1 shift, 2 replay, 3 emptyW),
                       // y = adaptiveClamp bits, z = ptActive flag, w = reserved
};

// Slot decision encodings (misc.x, 2 bits per neighbour slot).
static const uint kPtSlotSkip   = 0u;
static const uint kPtSlotShift  = 1u;
static const uint kPtSlotReplay = 2u;
static const uint kPtSlotEmptyW = 3u;
static const uint kPathSpatialNeighbors = 3u;

[[vk::binding(27, 0)]] RWStructuredBuffer<uint>         t_replayRecords; // compacted (pixelIdx * 3 + slot) jobs
[[vk::binding(28, 0)]] RWStructuredBuffer<uint>         t_replayCount;   // [0..2] = indirect dispatch command, [4] = record counter
[[vk::binding(29, 0)]] RWStructuredBuffer<PtEmitParams> t_ptParams;      // per-pixel emit state
[[vk::binding(30, 0)]] RWStructuredBuffer<float4>       t_replayResults; // per (pixel, slot) replay walk result
// GI-NRC (world-space radiance cache, RTXPT whitepaper §9): one record per hashed
// world cell — outgoing-radiance EMA filled by completed walks, queried by diffuse
// secondary hits to terminate deep tails. Real-time tier only (flag-gated off in
// estimator-pure capture). Record = {rgb, frameStamp(+1); 0 = empty}.
struct RadCacheRecord {
    float3 rgb;
    uint   stamp;
};
[[vk::binding(31, 0)]] RWStructuredBuffer<RadCacheRecord> t_radCache;


float cgnsNeighborScale(float queryDist) {
    return max(1.0e-8, sqrt(kCgnsSolidAngle / kPi) * queryDist);
}

/// Shirley & Chiu 1997 concentric map: unit square (u, v in [0,1)) -> unit disk.
float2 shirleyChiuDisk(float u, float v) {
    const float2 a = float2(2.0 * u - 1.0, 2.0 * v - 1.0);
    if (a.x == 0.0 && a.y == 0.0) {
        return float2(0.0, 0.0);
    }
    float theta;
    float r;
    if (abs(a.x) > abs(a.y)) {
        r = a.x;
        theta = (kPi * 0.25) * (a.y / a.x);
    } else {
        r = a.y;
        theta = (kPi * 0.5) - (kPi * 0.25) * (a.x / a.y);
    }
    return r * float2(cos(theta), sin(theta));
}

/// CGNS compatibility score (paper §4.3 / reference CGNSUtils.computeNeighborWeight):
/// h = exp(-‖x-y‖/s) · max(n·n', 0)^β, clamped to [ε, 1]; one-surface-one-env
/// pairs are discouraged (ε), both-env encouraged (1.0 — unreachable here: the
/// emit stage runs only for valid primaries).
float cgnsScore(float3 queryPos, float3 queryNormal, bool candidateValid,
                float3 candidatePos, float3 candidateNormal, float scale) {
    if (!candidateValid) {
        return 1.0e-8;
    }
    const float positionScore = exp(-length(queryPos - candidatePos) / scale);
    const float normalScore = max(dot(queryNormal, candidateNormal), 0.0);
    return clamp(positionScore * pow(normalScore, kCgnsBeta), 1.0e-8, 1.0);
}

/// CGNS neighbour selection for one path-reservoir slot (Algorithm 1, M = 1):
/// score K disk candidates against the query primary and A-Chao-pick one.
/// Returns a pixel offset; the downstream gates (bounds/pos/normal/duplication)
/// still filter it — the score chooses WHICH candidate to try, the gates keep
/// the shift-eligibility contract. The per-slot RNG stream is composed locally
/// (index space proven disjoint from the main sample/candidate streams), so the
/// main stream's draw count is unchanged by the selection.
int2 cgnsSelectNeighbor(uint2 px, float3 queryPos, float3 queryNormal, float queryDist,
                        float radius, uint slot) {
    RngState cgRng = composeRngSeed(px, frameSampleIndex * 4u + 0x1000u + slot, 0u, rngBaseSeed);
    const float scale = cgnsNeighborScale(queryDist);
    int2 selected = int2(int(px.x), int(px.y)); // reference init (self → duplication map filters it)
    float weightSum = 0.0;
    for (uint k = 0u; k < kCgnsCandidates; ++k) {
        const float2 duv = shirleyChiuDisk(randFloat(cgRng), randFloat(cgRng));
        const float2 off = duv * radius;
        const int2 cand = int2(int(px.x) + int(round(off.x)), int(px.y) + int(round(off.y)));
        if (cand.x < 0 || cand.y < 0 || cand.x >= int(screenWidth) || cand.y >= int(screenHeight)) {
            continue;
        }
        const float4 gbuf4 = t_giBuffer.Load(int3(cand.x, cand.y, 0));
        const bool candidateValid = asuint(gbuf4.w) != 0u;
        const float3 candidatePos = gbuf4.xyz;
        const float3 candidateNormal = t_gbuffer.Load(int3(cand.x, cand.y, 0)).xyz * 2.0 - 1.0;
        const float score = cgnsScore(queryPos, queryNormal, candidateValid,
                                      candidatePos, candidateNormal, scale);
        weightSum += score;
        const float u = randFloat(cgRng);
        if (weightSum > 0.0 && u < score / weightSum) {
            selected = cand;
        }
    }
    return selected - int2(int(px.x), int(px.y));
}

/// Inverse of a row-major 3×3 lives in common.slang (shared with forward_render.mesh).

// Per-sample firefly clamp on the indirect contribution (display-referred, post-exposure),
// matching the forward pass kFireflyClampDisplay threshold.
static const float kFireflyClampDisplay = 100.0;

// c1: variance→extra-samples mapping. Local A-SVGF variance is scaled by this factor and
// saturated to [0,1]; the result linearly interpolates the per-pixel GI sample count between
// 1 and giAdaptiveMaxSamples. Matches the magnitude the A3(b) clamp uses (variance * 20).
static const float kAdaptiveVarianceScale = 20.0;

struct GiHit {
    bool   hit;
    uint   materialIdx;
    uint   instanceIndex;
    uint   primitiveIndex;
    float3 worldPos;
    float3 shadingNormal;
    float3 geoNormal; // RAW outward-winding geometric normal (NOT ray-facing): consumers flip by
                      // wo (makeSurfaceHit, mirroring Hyperion's shadeSurface) or use it as the
                      // true interface outward normal (runMediumWalk, backface/side detection).
    float2 uv;
    float3 tangent;
    float  dist;      // committed ray T (used for volumetric medium boundary transmittance)
    // The hit in the object space of the instance: its position and outward geometric normal, for
    // the box, sphere and tube texture projections (TextureCoordinates). NaN on a hit rebuilt from
    // a record that carries none (the reconnection shifts): such a material is refused there.
    float3 objectPosition;
    float3 objectNormal;
};

/// The texture coordinates of a GiHit for the shared surface module.
TextureCoordinates hitTextureCoordinates(GiHit hit) {
    TextureCoordinates c;
    c.uv = hit.uv;
    c.objectPosition = hit.objectPosition;
    c.objectNormal = hit.objectNormal;
    return c;
}

// maxComp lives in math.slang (imported).

/// Closest-hit query against the scene TLAS, reconstructing position/material/normal.
/// `maxDist` bounds the ray (kInf for ordinary bounces; a sampled free-flight distance for
/// volumetric medium segments — a miss within maxDist is an in-medium scattering event).
/// `tMin` is reserved for a primary-ray near guard. Surface/medium/null continuations pass zero
/// because their origins already carry the single shared numerical offset (Hyperion parity).
/// Surface reconstruction from a committed triangle hit: the vertex fetch and GiHit
/// assembly extracted from traceClosestHit (PERF5 salvage) so the reconstruction is
/// callable by name. `committedBary`/`committedRayT` must be taken from the caller's
/// RayQuery while it is in the committed state.
GiHit reconstructGiHitFromQuery(float2 committedBary, float committedRayT, uint instIdx, uint tri) {
    GiHit hit;
    hit.hit = false;
    hit.materialIdx = 0u;
    hit.worldPos = 0.0.xxx;
    hit.shadingNormal = float3(0.0, 1.0, 0.0);
    hit.geoNormal = float3(0.0, 1.0, 0.0);

    const GpuInstance inst = instances[instIdx];
    const uint base = inst.indexOffset + tri * 3u;
    if (base + 2u >= inst.indexOffset + inst.indexCount) {
        return hit;
    }

    const uint i0 = indices[base + 0u];
    const uint i1 = indices[base + 1u];
    const uint i2 = indices[base + 2u];
    // Vertices live in object space; the instance transform places them.
    const float4x4 o2w = instanceTransforms[instIdx];
    const float3x3 normalMat = transpose(inverse3x3((float3x3)o2w));
    const float3 p0 = mul(o2w, float4(vertices[i0].position, 1.0)).xyz;
    const float3 p1 = mul(o2w, float4(vertices[i1].position, 1.0)).xyz;
    const float3 p2 = mul(o2w, float4(vertices[i2].position, 1.0)).xyz;
    const float3 n0 = normalize(mul(normalMat, vertices[i0].normal));
    const float3 n1 = normalize(mul(normalMat, vertices[i1].normal));
    const float3 n2 = normalize(mul(normalMat, vertices[i2].normal));
    const float2 uv0 = vertices[i0].uv;
    const float2 uv1 = vertices[i1].uv;
    const float2 uv2 = vertices[i2].uv;

    const float2 b = committedBary;
    const float3 bary = float3(1.0 - b.x - b.y, b.x, b.y);
    // RAW outward-winding geometric normal (Hyperion's HitInfo contract): the side
    // information is carried by the sign of dot(geoNormal, wo) at the consumers —
    // makeSurfaceHit flips a local copy to face wo and derives SurfaceHit.backface
    // (C7 dielectric exit branch), runMediumWalk needs the TRUE outward normal for the
    // exit refraction/TIR and the inside/outside ray offsets. Pre-flipping it here
    // (ray-facing) would erase the side bit: backface would always read false and the
    // medium walk would refract against a wrong-signed normal (broken exits, spurious
    // re-entry, repeated absorption).
    hit.worldPos = p0 * bary.x + p1 * bary.y + p2 * bary.z;
    TriangleGeometry g = reconstructTriangleGeometry(p0, p1, p2, n0, n1, n2, uv0, uv1, uv2, bary);
    TriangleObjectGeometry object = reconstructTriangleObjectGeometry(vertices[i0].position, vertices[i1].position,
                                                                      vertices[i2].position, bary);
    hit.uv = g.uv;
    hit.objectPosition = object.position;
    hit.objectNormal = object.normal;
    hit.tangent = g.tangent;
    hit.shadingNormal = g.shadingNormal;
    hit.geoNormal = g.geoNormal;
    hit.materialIdx = inst.materialIndex;
    hit.instanceIndex = instIdx;
    hit.primitiveIndex = tri;
    hit.dist = committedRayT;
    hit.hit = true;
    return hit;
}

GiHit traceClosestHit(float3 origin, float3 dir, float maxDist, float tMin) {
    GiHit hit;
    hit.hit = false;
    hit.materialIdx = 0u;
    hit.worldPos = 0.0.xxx;
    hit.shadingNormal = float3(0.0, 1.0, 0.0);
    hit.geoNormal = float3(0.0, 1.0, 0.0);

    const float3 rayDir = normalize(dir);
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = rayDir;
    ray.TMin = tMin;
    ray.TMax = maxDist;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(t_tlas, RAY_FLAG_NONE, kInstanceMaskAll, ray);
    // Cut-out geometry is non-opaque, so its hits arrive as candidates. Commit them
    // all: for camera/indirect rays the OpenPBR opacity mix is resolved by the shared
    // estimator's stochastic pass-through gate at the surface, exactly as it is for
    // opaque geometry. (An opacity micromap still culls provably-transparent
    // microtriangles before they ever become candidates — the same answer, less work.)
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return hit;
    }

    return reconstructGiHitFromQuery(q.CommittedTriangleBarycentrics(), q.CommittedRayT(),
                                     q.CommittedInstanceID(), q.CommittedPrimitiveIndex());
}

/// Bulk-subsurface walk exit (Cycles subsurface_scatter -> subsurface_shader_data_setup).
/// OpenPBR defines the subsurface slab as a dielectric interface over a volume and leaves the
/// medium transport to the implementation; the reference renderer uses the BSSRDF
/// approximation in which the walk ends at its first contact with the object's EXTERIOR - no
/// exit Fresnel, no total internal reflection; an interior cavity wall reflects the walk
/// (mediumAtExterior) - and the exit point becomes a WHITE-DIFFUSE
/// vertex for ALL light: emissive-triangle, environment and analytic NEE with the usual MIS
/// pairing, then a cosine-weighted continuation, exactly a Lambertian surface of unit albedo
/// (the medium's color rides the walk's throughput). Cycles re-enters the exit point from the
/// outside ("Pretend ray is coming from the outside"), so the exit normal is front-facing and
/// `wo` is the walk's outgoing direction. On return `origin`/`dir` hold the continuation; the
/// path may have been terminated (invalid sample or Russian roulette). Identical 1:1 with
/// Hyperion's shadeBulkSssExit: both call the shared integrateSurface with the same material.
void shadeBulkSssExit<T : ITracer>(inout PathState state, inout float3 origin, inout float3 dir,
                                   GiHit h, T tracer, uint analyticLightCount)
{
    const float3 wo        = dir;         // the walk's outgoing direction, leaving the walk region
    // Exit normals point ALONG the walk direction (Hyperion's shadeBulkSssExit explains why):
    // into the exterior, or into an interior cavity at a contact with a surface that faces the
    // walk. GiHit.geoNormal is the RAW outward-winding normal, never pre-flipped.
    const float3 N    = dot(h.shadingNormal, wo) >= 0.0 ? h.shadingNormal : -h.shadingNormal;
    const float3 geoN = dot(h.geoNormal,     wo) >= 0.0 ? h.geoNormal     : -h.geoNormal;

    // Leaving the medium restores the radiance scale the entry transport divided out - the
    // same factor mediumResolveExit applies to a refractive exit into air.
    state.throughput *= transmissionTransportScale(1.0 / max(state.mediumEta, 1.0e-4), false);
    state.insideMedium  = false;
    // The walk is over; no later segment may inherit its classification.
    state.mediumBulkSss = false;

    float3 tangent, bitangent;
    buildAnisotropyFrame(N, h.tangent, tangent, bitangent);
    SurfaceHit surf;
    surf.position  = h.worldPos;
    surf.shadowPos = h.worldPos;
    surf.normal    = N;
    surf.meshNormal = N;
    surf.geoNormal = geoN;
    surf.backface  = false;
    surf.T = tangent; surf.B = bitangent;
    surf.coatN = N; surf.coatT = tangent; surf.coatB = bitangent;
    surf.mat  = whiteDiffuseExitMaterial();
    surf.wo   = wo;
    surf.matte = false;

    // Depth parity with Hyperion: its raygen charges the entry vertex's continuation segment
    // before the walk and no walk segment, so the exit vertex is shaded at entry depth + 1 -
    // the depth the next real vertex would get. Only the RR start and the depth-0 rules read it.
    ++state.depth;
    // Reconnection-shift bookkeeping: the exit vertex must stay invisible to the capture. A
    // captured target's surface identity is harvested by the main loop from ITS OWN hit, which
    // this vertex does not have, and a replayed hop always starts at a real surface - so the
    // vertex neither takes part in the capture decision nor counts as a surface.
    const uint savedSurfaceCount = state.surfaceCount;
    const uint savedCaptureRe    = state.captureRe;
    state.captureRe = 0u;
    integrateSurface(tracer, surf,
        emissiveTriangleCount, emissiveTriangles, emissiveCdf,
        envMarginalCdf, envConditionalCdf,
        envImportanceWidth, envImportanceHeight, hasEnvMap != 0u, envLuminanceScale, lensParams.environmentRotation,
        t_envMap, s_env, lights, analyticLightCount, true, state);
    state.captureRe     = savedCaptureRe;
    state.surfaceCount = savedSurfaceCount;
    if (state.terminated) {
        return;
    }
    origin = state.nextOrigin;
    dir    = state.nextDirection;
}

/// G9/G10: run the volumetric random walk inside the compute GI loop. All walk math
/// (free-flight, scatter, boundary transmittance, Fresnel exit/TIR) lives in Harmonia's shared
/// `medium_walk` module — identical 1:1 with Hyperion's raygen/miss/closesthit, so it can never
/// drift. Consumes its own bounded budget (does NOT count against the surface bounce budget). A
/// bulk-subsurface walk leaves through its white-diffuse exit vertex (shadeBulkSssExit), a
/// transmission volume through the refracted ray; both clear insideMedium and leave origin/dir
/// on the continuation. On absorption or budget exhaustion the path is terminated.
void runMediumWalk<T : ITracer>(inout PathState state, inout float3 origin, inout float3 dir, inout SmsPathState smsPath, T tracer, uint analyticLightCount) {
    // Safety net only — kills paths without compensation, so it must stay far above any
    // physical walk (a diffusive white-medium walk needs ~(R/MFP)^2 events). See Hyperion
    // raygen.slang: cap 256 biased the dense white furnace to 0.827, 131072 renders it exact.
    const uint kMaxMediumWalk = 131072u;
    const bool pureAbsorption = mediumIsPureAbsorber(state.mediumAlbedo);
    if (!pureAbsorption) { smsPath.kind=0u; smsPath.prefixSpecular=false; }
    for (uint i = 0u; i < kMaxMediumWalk && state.insideMedium && !state.terminated; ++i) {
        float freeDist = mediumSampleFreeFlight(state.mediumSigmaT, state.mediumAlbedo, state.throughput, state.seed);

        GiHit h = traceClosestHit(origin, dir, freeDist, 0.0);
        if (!h.hit) {
            if (pureAbsorption) {
                // No boundary within kInf: the absorber is unbounded along the ray (escaped via
                // non-watertight geometry) — exact transmittance exp(-σ_t·∞) = 0.
                state.terminated = true;
                return;
            }
            float3 newOrigin, newDir;
            mediumScatterEvent(state.throughput, state.seed, state.terminated,
                               state.mediumSigmaT, state.mediumAlbedo, state.mediumG,
                               origin, dir, freeDist, newOrigin, newDir);
            origin = newOrigin;
            dir = newDir;
            continue;
        }

        // Boundary crossing at h.dist: transmittance, then the exit. A bulk-subsurface walk
        // ends here at its exterior contact as a white-diffuse vertex (shadeBulkSssExit) and
        // reflects at an interior cavity wall (mediumAtExterior); a transmission-volume walk
        // resolves a Fresnel-weighted refractive exit or (total) internal reflection.
        mediumBoundaryTransmittance(state.throughput, state.mediumSigmaT, state.mediumAlbedo, pureAbsorption, h.dist);
        const bool bulkSssExit = state.mediumBulkSss && mediumAtExterior(dir, h.geoNormal);
        // Initialized to the incoming ray: only the refractive branch writes them, and the
        // bulk-subsurface branch returns before they are read.
        float3 outOrigin = origin, outDir = dir;
        bool exited = bulkSssExit;
        if (!bulkSssExit) {
            exited = mediumResolveExit(state.throughput, state.seed, state.mediumEta, dir, h.geoNormal, h.worldPos,
                                       outOrigin, outDir);
        }
        smsAdvancePathMediumBoundary(smsPath,exited,uint2(h.instanceIndex,h.materialIdx),pureAbsorption,dir,h.geoNormal);
        if (bulkSssExit) {
            shadeBulkSssExit(state, origin, dir, h, tracer, analyticLightCount);
            return;
        }
        dir = outDir;
        origin = outOrigin;
        if (exited) {
            state.insideMedium  = false;
            state.mediumBulkSss = false;
            // Tail-only MIS repair, mirroring Hyperion's shadeMediumBoundary: the refracted
            // continuation of a transmission-volume walk is unpaired - nothing at the exit
            // sampled its direction - so an emitter or the environment it hits directly takes
            // full weight. Left in place, the entry vertex's BSDF pdf/type would discount the
            // environment against an NEE that never sampled this direction (the loop's env
            // MIS) and make the emission guard drop a directly hit emitter.
            state.specularBounce = true;
            state.lastBsdfPdf    = 1.0e30;
            return;
        }
    }
    if (state.insideMedium) { state.terminated = true; }
}

void runMediumWalk<T : ITracer>(inout PathState state, inout float3 origin, inout float3 dir, T tracer, uint analyticLightCount) {
    SmsPathState unowned=makeSmsPathState(0u,uint2(0,0),false);
    runMediumWalk(state,origin,dir,unowned,tracer,analyticLightCount);
}

/// Hard cap on OpenPBR opacity pass-throughs (null interactions) a single path may
/// take. They consume no bounce budget by design, so this is what guarantees
/// termination — the same role kMaxMediumWalk plays for volumetric segments.
static const uint kMaxNullInteractions = 256u;

// ── PERF8 (RTXPT whitepaper §7: material LOD by ray class) ────────────────────
/// Near-specular roughness threshold: a continuation spawned below it (or a delta
/// lobe) is FULL-material class ("near glossy/specular hit" — high-quality BRDF +
/// normal data). Second signal below: the SAMPLED lobe's pdf — a diffuse-lobe sample
/// has pdf ≈ albedo·cos/π ≤ ~0.32, a concentrated glossy/specular sample ≫ 1, so
/// `pdf > kSpecularPdfPdf` marks a narrow-lobe (detail-carrying) continuation.
/// This matters because OpenPBR diffuse walls often carry a SMOOTH specular lobe
/// (roughness < 0.2): material roughness alone would misclassify their diffuse
/// bounces as near-specular and the whole LOD tier would no-op.
static const float kNearSpecularRough = 0.2;
static const float kSpecularLobePdf = 1.0;
/// Conservative-MIP cap: bounded blur (2^6 = 64 texels/footprint) — keeps the
/// reduction from degenerating on distant/texel-dense surfaces.
static const float kMaxMaterialLod = 6.0;

// ── GI-NRC (world-space radiance cache; RTXPT whitepaper §9, SHaRC-style) ──────
/// Cell size in world meters — family scenes are meter-scale (revisit with a
/// scene-bounds-derived scale if content changes). Hashed directly to one record
/// (latest-wins races are benign: real-time tier only, never in capture).
static const float kRadCacheCellSize = 0.5;
static const uint  kRadCacheSlots = 1u << 17; ///< 131072 records x 16 B = 2 MiB
static const uint  kRadCacheMinBounce = 1u;   ///< first secondary always walked live (anchor)
static const uint  kRadCacheMaxSnap = 8u;     ///< per-walk snapshot stack cap (register budget)
static const float kRadCacheEmaAlpha = 0.25;  ///< temporal blend: stable, low-frequency (bias policy)

uint radCacheCellIndex(float3 p) {
    const int3 c = int3(floor(p * (1.0 / kRadCacheCellSize)));
    const uint hx = uint(c.x) * 73856093u;
    const uint hy = uint(c.y) * 19349663u;
    const uint hz = uint(c.z) * 83492791u;
    return (hx ^ hy ^ hz) & (kRadCacheSlots - 1u);
}

/// Bindless-texture fetcher for the shared surface-frame populator. Compute shaders have no
/// screen-space quad, so implicit-LOD .Sample() (which needs SPV_KHR_compute_shader_derivatives)
/// is unsupported here — explicit SampleLevel only.
///
/// PERF8: `coneUvFootprint` = ray-cone footprint in UV units (cone radius in world
/// meters × the hit triangle's UV gradient) — the conservative MIP for
/// diffuse-secondary visits (whitepaper §7 "conservative MIP selection"). 0 = full
/// detail (mip 0): primary, near-specular/delta-spawned rays, shift re-evaluations,
/// opacity tests (shared cutout parity with Hyperion's any-hit must stay exact) and
/// estimator-pure capture. `kMaxMaterialLod` bounds the blur.
struct TheiaTextureSampler : ISurfaceTextureSampler {
    float coneUvFootprint; // 0 = mip 0 (full); callers MUST initialize (set below)
    /// Map slot `slot` of `mat`: its bindless index, its per-map metadata (the UV transform and the
    /// projection, from the texture-metadata table; a material without a row, fuzzRoughPad.y = 0,
    /// samples the mesh UV untouched), the lookup coordinates, the fetch.
    float4 sampleTex(GpuMaterial mat, uint slot, TextureCoordinates c) {
        const uint idx = materialTextureSlot(mat, slot);
        const Sampler2D t = t_bindless[NonUniformResourceIndex(idx)];
        const float2 uv = textureCoordinates(materialTextureMeta(mat, slot, textureMeta), c);
        if (coneUvFootprint <= 0.0) {
            return t.SampleLevel(uv, 0.0);
        }
        uint w = 0;
        uint h = 0;
        t.GetDimensions(w, h);
        const float lod = min(log2(max(1.0, coneUvFootprint * float(max(w, h)))), kMaxMaterialLod);
        return t.SampleLevel(uv, lod);
    }
};

/// Texture coordinates of a triangle hit, from its BLAS primitive index within an instance: the
/// interpolated UV and the object-space half (the vertices are object-space), so an opacity map
/// with a projection resolves exactly as on the camera path. NaN without a triangle.
TextureCoordinates triangleHitTextureCoordinates(uint instIdx, uint tri, float2 bary) {
    const GpuInstance inst = instances[instIdx];
    const uint base = inst.indexOffset + tri * 3u;
    if (base + 2u >= inst.indexOffset + inst.indexCount) {
        return textureCoordinatesWithoutObjectSpace(0.0.xx);
    }
    const float b1 = bary.x;
    const float b2 = bary.y;
    const float3 weights = float3(1.0 - b1 - b2, b1, b2);
    GpuVertex v0 = vertices[indices[base + 0u]];
    GpuVertex v1 = vertices[indices[base + 1u]];
    GpuVertex v2 = vertices[indices[base + 2u]];
    TriangleObjectGeometry object = reconstructTriangleObjectGeometry(v0.position, v1.position, v2.position, weights);
    return triangleTextureCoordinates(object, v0.uv * weights.x + v1.uv * weights.y + v2.uv * weights.z);
}

/// OpenPBR presence weight α at a triangle hit — the RayQuery counterpart of
/// Hyperion's shadow any-hit (anyhit.slang). Same shared `evalGeometryOpacity`,
/// so the cutout cannot drift between the two renderers.
float triangleOpacity(uint instIdx, uint tri, float2 bary) {
    TheiaTextureSampler tex;
    tex.coneUvFootprint = 0.0; // PERF8: opacity ALWAYS mip 0 (exact cutout parity)
    return evalGeometryOpacity(materials[instances[instIdx].materialIndex], tex,
                               triangleHitTextureCoordinates(instIdx, tri, bary));
}

/// PERF8: world-space UV gradient magnitude of the hit triangle (UV units per world
/// meter) — the texel-density term converting a world-space ray cone into a UV
/// footprint for conservative MIP selection (whitepaper §7: "a per-mesh or
/// per-instance scale factor can convert cone radius at the hit point into an
/// approximate texel footprint"). Upper bound sqrt(trace(inv(J^T J))), J = d(world)/d(uv):
/// the estimate can only OVER-estimate the footprint → coarser mip = blur, never new
/// aliasing ("conservative"). 0 = degenerate UV/geometry (caller keeps mip 0).
float triangleUvGradPerMeter(uint instIdx, uint tri) {
    const GpuInstance inst = instances[instIdx];
    const uint base = inst.indexOffset + tri * 3u;
    if (base + 2u >= inst.indexOffset + inst.indexCount) {
        return 0.0;
    }
    const float4x4 o2w = instanceTransforms[instIdx];
    const uint i0 = indices[base + 0u];
    const uint i1 = indices[base + 1u];
    const uint i2 = indices[base + 2u];
    // Object-space edge vectors → world (translation cancels: w = 0).
    const float3 e1 = mul(o2w, float4(vertices[i1].position - vertices[i0].position, 0.0)).xyz;
    const float3 e2 = mul(o2w, float4(vertices[i2].position - vertices[i0].position, 0.0)).xyz;
    const float du1 = vertices[i1].uv.x - vertices[i0].uv.x;
    const float dv1 = vertices[i1].uv.y - vertices[i0].uv.y;
    const float du2 = vertices[i2].uv.x - vertices[i0].uv.x;
    const float dv2 = vertices[i2].uv.y - vertices[i0].uv.y;
    // trace(inv(U^T U) ...): with E = [e1 e2] (world edges), U = uv edges (columns),
    // inv(J^T J) = U (E^T E)^-1 U^T and trace reduces to the closed form below.
    const float a = dot(e1, e1);
    const float b = dot(e1, e2);
    const float c = dot(e2, e2);
    const float detE = a * c - b * b;
    if (abs(detE) < 1e-20) {
        return 0.0;
    }
    const float m00 = du1 * du1 + du2 * du2;
    const float m01 = du1 * dv1 + du2 * dv2;
    const float m11 = dv1 * dv1 + dv2 * dv2;
    const float tr = (c * m00 - 2.0 * b * m01 + a * m11) / detE;
    return sqrt(max(tr, 0.0));
}

/// Inline-ray-query shadow tracer satisfying the shared estimator's ITracer interface.
///
/// Cut-out geometry is built non-opaque (Harmonia `MeshOpacity::alphaTested`), so its
/// hits arrive as candidates instead of being committed by traversal. That is exactly
/// where the OpenPBR transmittance ∏(1-α) is accumulated — mirroring Hyperion's shadow
/// any-hit — and where an opacity micromap saves the work by resolving uniform
/// microtriangles before a candidate is ever produced. Fully-present surfaces commit,
/// which under ACCEPT_FIRST_HIT ends the traversal exactly as opaque geometry does.
struct TheiaTracer : ITracer {
    float traceTransmittance(float3 origin, float3 direction, float tMax) {
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = 0.0;
        ray.TMax = tMax;
        float transmittance = 1.0;
        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        q.TraceRayInline(t_tlas, RAY_FLAG_NONE, kInstanceMaskAll, ray);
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
};

/// Populate a SurfaceHit from a traced hit via the shared OpenPBR texture-map populator
/// (identical 1:1 with Hyperion's shadeSurface, so the frame/C7 logic cannot drift).
/// `coneUvFootprint` (PERF8): 0 = mip 0 full detail (primary, shift re-evaluations,
/// capture); nonzero = conservative ray-cone MIP for diffuse-secondary visits.
SurfaceHit makeSurfaceHit(GiHit h, float3 wo, float coneUvFootprint = 0.0) {
    GpuMaterial mat = materials[h.materialIdx];
    TheiaTextureSampler tex;
    tex.coneUvFootprint = coneUvFootprint;
    SurfaceFrame f = applyOpenPbrTextureMaps(mat, tex, wo, h.shadingNormal, h.geoNormal, h.tangent,
                                             hitTextureCoordinates(h));

    SurfaceHit surf;
    surf.position  = h.worldPos;
    surf.shadowPos = h.worldPos; // == position (per-lobe bump/terminator handling inside bsdf.slang)
    surf.normal    = f.normal;
    surf.meshNormal = f.meshNormal;
    surf.geoNormal = f.geoNormal;
    surf.backface  = f.backface;
    surf.T = f.T; surf.B = f.B;
    surf.coatN = f.coatN; surf.coatT = f.coatT; surf.coatB = f.coatB;
    surf.mat = mat;
    surf.wo  = wo;
    surf.matte = (instances[h.instanceIndex].flags & kInstanceFlagMatte) != 0u;
    return surf;
}

// ── A4: ReSTIR DI evaluation helpers ──────────────────────────────────────────

/// Evaluation of a reservoir's chosen emissive-triangle sample AT a given surface:
/// re-derives L_e, bsdf·cos, squared distance and the incident direction from the
/// stored world-space sample point/normal. Used both for the target PDF (p_hat) and
/// for the final shaded contribution. `valid=false` when the sample is behind the
/// surface or the emitter's back face (contributes nothing).
struct RestirSampleEval {
    float3 Le;        // emitter radiance
    float3 bsdfCos;   // bsdf(wo,wi) * cos(theta_surface)
    float  dist2;     // |samplePoint - surf.position|^2 (kInf for env)
    float  dist;      // sqrt(dist2)
    float3 wi;        // normalized surface->light direction
    float  p_hat;     // target PDF at this surface (kind-aware: targetPdf or targetPdfEnv)
    bool   valid;
};

RestirSampleEval evalReservoirSample(SurfaceHit surf, uint lightIdx,
                                     float3 samplePoint, float3 sampleNormal) {
    RestirSampleEval e;
    e.Le = 0.0.xxx; e.bsdfCos = 0.0.xxx; e.dist2 = 0.0; e.dist = 0.0;
    e.wi = 0.0.xxx; e.p_hat = 0.0; e.valid = false;

    // GI2.6: env-NEE sample — samplePoint.xyz holds the env direction (unit vector).
    // MIS-aware: the BSDF continuation in estimateGiSample also reaches env when its
    // bounce ray escapes to infinity. Balance heuristic (Veach 1997 §9.2) prevents
    // double-counting — same MIS the shared evalEnvNEESample applies.
    if (lightIdx == kReservoirEnv) {
        float3 wi = normalize(samplePoint);
        float  cosI = abs(dot(wi, surf.normal));
        if (cosI <= 0.0) return e;
        float3 Le = sampleEnvMapLatLong(t_envMap, s_env, wi, lensParams.environmentRotation) * envLuminanceScale;
        float3 bsdf = evalBSDF(surf.mat, surf.wo, wi,
            surf.normal, surf.T, surf.B, surf.coatN, surf.coatT, surf.coatB, surf.backface,
            false, -1, surf.meshNormal, surf.geoNormal);
        // MIS: envPdf from the importance CDF; bsdfPdf from the BSDF model.
        float envPdf = evalEnvImportancePdfDir(envMarginalCdf, envConditionalCdf,
                                                envImportanceWidth, envImportanceHeight,
                                                environmentDirectionFromWorld(wi, lensParams.environmentRotation));
        float bsdfPdf = pdfBSDF(surf.mat, surf.wo, wi,
            surf.normal, surf.T, surf.B, surf.coatN, surf.coatT, surf.coatB, surf.backface,
            surf.meshNormal, surf.geoNormal);
        float misW = envPdf / max(envPdf + bsdfPdf, 1.0e-6);
        e.Le = Le;
        e.bsdfCos = bsdf * cosI;
        e.dist2 = kInf;
        e.dist = kInf;
        e.wi = wi;
        e.p_hat = targetPdfEnv(Le, e.bsdfCos) * misW;  // MIS-weighted target
        e.valid = (envPdf > 0.0);
        return e;
    }

    if (lightIdx >= emissiveTriangleCount) {
        return e;
    }
    GpuEmissiveTriangle tri = emissiveTriangles[lightIdx];
    float3 Le = float3(tri.edge1_emitR.w, tri.edge2_emitG.w, tri.normal_emitB.w);

    float3 toLight = samplePoint - surf.position;
    float  dist2   = dot(toLight, toLight);
    float  dist    = sqrt(max(dist2, 1.0e-12));
    float3 wi      = toLight / max(dist, 1.0e-6);
    float  cosI    = abs(dot(wi, surf.normal));
    float  cosL    = dot(-wi, sampleNormal);
    if (cosI <= 0.0 || cosL <= 0.0) {
        return e;
    }
    float3 bsdf = evalBSDF(surf.mat, surf.wo, wi,
        surf.normal, surf.T, surf.B, surf.coatN, surf.coatT, surf.coatB, surf.backface,
        false, -1, surf.meshNormal, surf.geoNormal);
    e.Le      = Le;
    e.bsdfCos = bsdf * cosI;
    e.dist2   = dist2;
    e.dist    = dist;
    e.wi      = wi;
    e.p_hat   = targetPdf(Le, e.bsdfCos, dist2);
    e.valid   = true;
    return e;
}

/// Draw one initial light candidate via the power-proportional emissive CDF
/// (the A0b selection), sample a point on the triangle (Shirley sqrt-folding), and
/// return its solid-angle source PDF. Mirrors evalEmissiveTriangleNEE's sampling so
/// the RIS source distribution matches the legacy single-sample estimator.
struct RestirCandidate {
    uint   lightIdx;
    float3 samplePoint;
    float3 sampleNormal;
    float  solidPdf;    // solid-angle PDF of drawing this sample (p_source)
    bool   valid;
};

RestirCandidate sampleEmissiveCandidate(SurfaceHit surf, inout RngState seed) {
    RestirCandidate c;
    c.lightIdx = kReservoirEmpty; c.samplePoint = 0.0.xxx;
    c.sampleNormal = float3(0.0, 1.0, 0.0); c.solidPdf = 0.0; c.valid = false;
    if (emissiveTriangleCount == 0u) {
        return c;
    }

    // Power-proportional triangle selection (binary search on the prefix-sum CDF).
    float u  = randFloat(seed);
    uint  lo = 0u;
    uint  hi = emissiveTriangleCount - 1u;
    for (uint step = 0u; step < 20u; ++step) {
        if (lo >= hi) { break; }
        uint mid = (lo + hi) / 2u;
        if (emissiveCdf[mid] < u) { lo = mid + 1u; } else { hi = mid; }
    }
    uint triIdx = min(lo, emissiveTriangleCount - 1u);
    float triPdf = (triIdx == 0u) ? emissiveCdf[0] : (emissiveCdf[triIdx] - emissiveCdf[triIdx - 1u]);
    if (triPdf <= 0.0) { triPdf = 1.0 / float(emissiveTriangleCount); }

    GpuEmissiveTriangle tri = emissiveTriangles[triIdx];

    // Tagged-union dispatch: analytic sphere emitters are sampled by uniform solid-angle
    // (cone) sampling; the stored samplePoint/sampleNormal let evalReservoirSample (which
    // only reads the emission w-channels + the stored point/normal) re-evaluate them at any
    // surface unchanged. Mirrors evalEmissiveSphereNEE in the shared path_integrator.
    if (tri.kind_pad.x == kEmissiveSphere) {
        float3 center = tri.v0_area.xyz;
        float  radius = tri.v0_area.w;
        float3 toC = center - surf.position;
        float  d   = length(toC);
        if (d <= radius) { return c; }
        float3 wc     = toC / d;
        float  sinMax = min(radius / d, 1.0);
        float  cosMax = safeSqrt(1.0 - sinMax * sinMax);
        // (1 - cosθMax) via the exact identity sin²/(1+cos) — the direct subtraction
        // underflows to 0 for radius/d ≲ 2.4e-4 in fp32 (pdf → +inf, sphere drops out).
        float  oneMinusCosMax = (sinMax * sinMax) / (1.0 + cosMax);
        if (oneMinusCosMax <= 0.0) { return c; }
        float u1               = randFloat(seed);
        float u2               = randFloat(seed);
        float oneMinusCosTheta = u1 * oneMinusCosMax;
        float cosTheta         = 1.0 - oneMinusCosTheta;
        float sinTheta         = safeSqrt(oneMinusCosTheta * (2.0 - oneMinusCosTheta));
        float phi              = 2.0 * kPi * u2;
        float3x3 frame = buildFrameFromZ(wc); // rows: T, B, wc
        float3 wi      = normalize(frame[0] * (sinTheta * cos(phi))
                                + frame[1] * (sinTheta * sin(phi))
                                + wc * cosTheta);
        // Stable discriminant r² - |oc⊥|²: (oc·wi)² - (oc·oc - r²) cancels to noise for a
        // small distant sphere. Matches evalEmissiveSphereNEE bit for bit.
        float3 oc   = surf.position - center;
        float  hb   = dot(oc, wi);
        float3 ocT  = oc - hb * wi;
        float  disc = radius * radius - dot(ocT, ocT);
        if (disc <= 0.0) { return c; }
        float t = -hb - sqrt(disc);
        if (t <= 0.0) { return c; }
        float3 hp     = surf.position + wi * t;
        float3 nLight = normalize(hp - center);
        if (dot(-wi, nLight) <= 0.0) { return c; }
        // Source pdf = P(select this sphere) × uniform-cone solid-angle pdf.
        float conePdf = 1.0 / (2.0 * kPi * oneMinusCosMax);
        c.lightIdx    = triIdx;
        c.samplePoint  = hp;
        c.sampleNormal = nLight;
        c.solidPdf     = triPdf * conePdf;
        c.valid        = c.solidPdf > 0.0;
        return c;
    }

    float3 v0    = tri.v0_area.xyz;
    float  area  = tri.v0_area.w;
    float3 edge1 = tri.edge1_emitR.xyz;
    float3 edge2 = tri.edge2_emitG.xyz;
    float3 lNorm = tri.normal_emitB.xyz;

    float  sqrtU = sqrt(randFloat(seed));
    float  xi    = randFloat(seed);
    float3 bary  = float3(1.0 - sqrtU, sqrtU * (1.0 - xi), sqrtU * xi);
    float3 lPos  = v0 + edge1 * bary.y + edge2 * bary.z;

    float3 toLight = lPos - surf.position;
    float  dist    = length(toLight);
    float3 wi      = toLight / max(dist, 1.0e-6);
    float  cosLight = dot(-wi, lNorm);
    if (cosLight <= 0.0 || area <= 0.0) {
        return c;
    }
    // Area PDF (power-weighted) → solid-angle PDF.
    float areaPdf  = triPdf / area;
    float solidPdf = areaPdf * dist * dist / cosLight;

    c.lightIdx     = triIdx;
    c.samplePoint  = lPos;
    c.sampleNormal = lNorm;
    c.solidPdf     = solidPdf;
    c.valid        = solidPdf > 0.0;
    return c;
}

/// GI2.6: Draw one initial env-NEE candidate via the 2D-separable importance CDF.
/// Stores the sampled direction in samplePoint (overloaded — env has no world-space
/// position). The source PDF is the env importance PDF.
RestirCandidate sampleEnvCandidate(SurfaceHit surf, inout RngState seed) {
    RestirCandidate c;
    c.lightIdx = kReservoirEmpty; c.samplePoint = 0.0.xxx;
    c.sampleNormal = float3(0.0, 1.0, 0.0); c.solidPdf = 0.0; c.valid = false;

    const bool envImportance = (hasEnvMap != 0u) && envImportanceWidth > 0u && envImportanceHeight > 0u;
    if (!envImportance) return c;

    float envPdf;
    float2 xi = float2(randFloat(seed), randFloat(seed));
    float3 mapDir = sampleEnvImportanceDir(envMarginalCdf, envConditionalCdf,
                                            envImportanceWidth, envImportanceHeight, xi, envPdf);
    float3 dir = environmentDirectionToWorld(mapDir, lensParams.environmentRotation);
    float cosI = abs(dot(dir, surf.normal));
    if (cosI <= 0.0 || envPdf <= 0.0) return c;

    c.lightIdx     = kReservoirEnv;
    c.samplePoint  = dir;        // env direction (not a world-space point)
    c.sampleNormal = float3(0.0, 1.0, 0.0); // unused for env
    c.solidPdf     = envPdf;
    c.valid        = true;
    return c;
}

/// Combine a source reservoir into the destination (Bitterli 2020, Alg. 4). The
/// source's chosen sample is re-weighted by its target PDF evaluated AT the current
/// surface (passed in as p_hat_at_cur — kind-aware) times its stored W and M.
void combineTwoReservoirs(inout Reservoir r_dst, Reservoir r_src,
                          float p_hat_at_cur,
                          inout RngState rng) {
    float w = p_hat_at_cur * r_src.W * float(r_src.M);
    r_dst.M += r_src.M;
    r_dst.w_sum += w;
    if (w > 0.0 && randFloat(rng) < w / max(r_dst.w_sum, 1.0e-10)) {
        r_dst.lightIdx      = r_src.lightIdx;
        r_dst.samplePoint   = r_src.samplePoint;
        r_dst.sampleNormal  = r_src.sampleNormal;
        r_dst.candidateHash = r_src.candidateHash; // GI2.5: propagate chosen candidate's hash
    }
}

/// GI-ENH bias level 2 (RTXDI RAY_TRACED, its documented "complete correction"):
/// a donated sample the SOURCE surface cannot see was not generatable there, so its
/// target PDF must be zeroed instead of merged - one visibility ray per merged source.
/// Env samples carry a unit direction in samplePoint (see evalReservoirSample), emissive
/// ones a world-space point. The offset is taken ALONG the ray so no source-side shading
/// frame is needed. The source-side BSDF/facing term is deliberately NOT evaluated: the
/// source surface's material is not stored anywhere (RTXDI has RAB surfaces, we do not)
/// and a proxy would violate the no-hacks law - this is the VISIBILITY half of
/// RAY_TRACED, i.e. exactly the "one documented gap vs RTXDI" the research receipt names.
bool sourceConservativeVisible(float3 srcPos, uint lightIdx, float3 samplePoint) {
    float3 toTarget;
    float tMax;
    if (lightIdx == kReservoirEnv) {
        toTarget = normalize(samplePoint);   // env: samplePoint holds the direction
        tMax = kInf;
    } else {
        toTarget = samplePoint - srcPos;
        const float d = length(toTarget);
        if (d <= 1.0e-6) {
            return true;                     // degenerate: nothing to occlude
        }
        toTarget /= d;
        tMax = d - 2.0 * kRayEpsilon;
    }
    const float3 origin = srcPos + toTarget * kRayEpsilon;
    TheiaTracer tracer;
    return tracer.traceTransmittance(origin, toTarget, max(tMax, 0.0)) > 0.0;
}

/// A4/GI2 ReSTIR DI direct-lighting estimate for the primary surface.
/// Runs initial-candidate RIS via the power CDF + env importance CDF, temporal reuse,
/// spatial reuse, computes the unbiased weight W, traces ONE shadow ray, and returns
/// the throughput-free direct radiance (pre-exposure) as .xyz plus the reservoir M
/// (effective sample count) as .w — used by the GI2.7 M-aware denoiser via the HDR
/// alpha channel. The final reservoir is written to t_reservoirsCur[pixelIdx].
float4 restirDiDirect(SurfaceHit primary, uint2 px, inout RngState rng) {
    const uint kRestirInitialCandidates = 8u;
    const uint kRestirMCap = 20u;
    const uint pixelIdx = px.y * screenWidth + px.x;

    Reservoir r = makeEmptyReservoir();

    // ── Initial candidates (RIS): scene-type-dependent. Emissive-lit scenes
    //    (cornell etc.): all emissive candidates — env NEE stays in estimateGiSample
    //    (4 independent samples with own shadow rays, better for occluded env).
    //    IBL-only scenes (dragon_teapot etc.): all env candidates — the reservoir
    //    gives env spatiotemporal reuse for the first time. The gate is
    //    emissiveTriangleCount (scene property, not a knob).
    const bool sceneHasEmissive = (emissiveTriangleCount > 0u);
    for (uint i = 0u; i < kRestirInitialCandidates; ++i) {
        RestirCandidate cand;
        if (sceneHasEmissive) {
            cand = sampleEmissiveCandidate(primary, rng);
        } else {
            cand = sampleEnvCandidate(primary, rng);
        }
        if (!cand.valid) {
            r.M += 1u; // count the attempt to keep M consistent with candidate budget
            continue;
        }
        RestirSampleEval e = evalReservoirSample(primary, cand.lightIdx, cand.samplePoint, cand.sampleNormal);
        float weight = 0.0;
        if (e.valid) {
            weight = e.p_hat / max(cand.solidPdf, 1.0e-10);
        }
        reservoirUpdate(r, cand.lightIdx, cand.samplePoint, cand.sampleNormal, weight, rng);
    }

    // ── Temporal reuse: reproject via prevViewProj, merge the previous reservoir. ──
    if (restirDiTemporalEnabled != 0u) {
        // GI2 Phase 3: inline temporal reprojection — compute where THIS pixel's world
        // position was on the previous frame's screen, directly from prevViewProj.
        // Replaces the binding-18 motion-vector load (which was always nulled because
        // MotionVectorPass runs AFTER GiPass in the pipeline). The math is identical
        // to MotionVectorPass's, but evaluated only where temporal reuse needs it.
        float4 prevClip = mul(prevViewProj, float4(primary.position, 1.0));
        // Points behind the previous camera (w <= 0) have no valid reprojection — the
        // perspective divide would mirror them to a meaningless screen position. Skip
        // temporal reuse for those (standard practice; was previously abs(w), which
        // mirrored them into plausible-but-wrong pixels).
        if (prevClip.w > 1.0e-6) {
        float2 prevNdc  = prevClip.xy / prevClip.w;
        float2 prevPixel = (prevNdc * 0.5 + 0.5) * float2(screenWidth, screenHeight);
        // B2 fix: use floor (not round) for pixel index. The NDC→pixel mapping produces
        // pixel-center coordinates (px + 0.5); round()'s halfway direction is
        // implementation-defined in SPIR-V (HLSL semantics: away from zero), so it picked
        // a wrong pixel for at least half of all integer positions on any vendor.
        // floor() recovers the integer pixel index unambiguously. v0.7.0 used exact
        // integer subtraction (px - 0 = px) via the nulled motion vectors; this floor()
        // path reproduces that exactly.
        int2 prevCoord = int2(int(floor(prevPixel.x)), int(floor(prevPixel.y)));
        if (prevCoord.x >= 0 && prevCoord.y >= 0 &&
            prevCoord.x < int(screenWidth) && prevCoord.y < int(screenHeight)) {
            uint prevIdx = uint(prevCoord.y) * screenWidth + uint(prevCoord.x);
            Reservoir prev = t_reservoirsPrev[prevIdx];
            if (prev.lightIdx != kReservoirEmpty && prev.M > 0u) {
                prev.M = min(prev.M, kRestirMCap); // cap history length to bound temporal bias
                RestirSampleEval pe = evalReservoirSample(primary, prev.lightIdx, prev.samplePoint, prev.sampleNormal);
                // GI-ENH bias correction (RTXDI source, DIResamplingFunctions.hlsli
                // commit 0cfd439): OFF keeps this target-pdf re-evaluation in EVERY
                // mode - only the finalize differs - so level 0 == level 1 == today's
                // formula here (owner 2026-11-20: the old pMerge = 1.0 invented a mode
                // no reference implementation has and measured 1.355e34 output; fixed
                // by aliasing, not by keeping a landmine). Level 2 = + the visibility
                // test below; level 1 draws no extra RNG or ray (bit-identical).
                const float pMerge = pe.p_hat;
                bool generatable = true;
                if (biasCorrectionMode == 2u && pe.valid) {
                    const float3 srcPos = t_giBuffer.Load(int3(prevCoord.x, prevCoord.y, 0)).xyz;
                    generatable = sourceConservativeVisible(srcPos, prev.lightIdx, prev.samplePoint);
                }
                if (pe.valid && generatable) {
                    combineTwoReservoirs(r, prev, pMerge, rng);
                } else {
                    r.M += prev.M; // account for history even if invalid / not generatable
                }
            }
        }
        }
    }

    // NOTE: M is deliberately NOT re-capped here. The temporal history is bounded by
    // capping the PREVIOUS reservoir's M (above) before it contributes to w_sum; re-capping
    // the combined M while w_sum reflects the full candidate count would make W diverge over
    // accumulated frames. The stored M (kRestirInitialCandidates + capped history) stays
    // bounded on its own and is re-capped when reused next frame.

    // ── Spatial reuse (Bitterli 2020 Alg. 5; GI2 Phase 2). Merge neighbour reservoirs
    //    from the PREV frame's buffer (same binding as temporal — avoids the read-write
    //    hazard a same-frame spatial pass would create in this single dispatch).
    //    Disocclusion check via G-buffer: world-position distance (view-scaled) and
    //    view-space normal similarity. Compatible neighbours contribute their full
    //    history M (capped); incompatible ones are skipped. The shift is the same
    //    "re-evaluate target PDF at current surface" used for temporal — valid because
    //    the reservoir carries an explicit world-space sample point.
    if (restirDiSpatial != 0u) {
        const uint  kSpatialNeighbors = 5u;
        const float kSpatialRadius    = 32.0;
        const float kPosThresholdRel  = 0.01;   // 1% of view distance
        const float kNormalThreshold  = 0.98;   // ~11.5° half-angle

        // Current pixel's G-buffer edge-stop signals.
        const float3 curWorldPos = t_giBuffer.Load(int3(int(px.x), int(px.y), 0)).xyz;
        const float3 curViewN    = t_gbuffer.Load(int3(int(px.x), int(px.y), 0)).xyz * 2.0 - 1.0;
        const float  viewDist    = length(curWorldPos - cameraPos.xyz);
        const float  posThresh   = max(viewDist * kPosThresholdRel, 1.0e-3);

        // GI2.5: duplication map — track hashes of candidates already merged this
        // spatial pass. Prevents the same initial candidate from being counted twice
        // (e.g. neighbour A and neighbour B both merged neighbour C's sample last
        // frame → merging both A and B into this pixel double-counts C's candidate).
        uint seenHashes[6]; // 1 (own) + up to 5 neighbours
        seenHashes[0] = r.candidateHash;
        uint seenCount = 1u;

        for (uint n = 0u; n < kSpatialNeighbors; ++n) {
            // Random offset in [-radius, +radius]^2 (Bitterli 2020 §5.2 random neighbour).
            const float2 off = (float2(randFloat(rng), randFloat(rng)) * 2.0 - 1.0) * kSpatialRadius;
            const int2 nCoord = int2(int(px.x) + int(round(off.x)), int(px.y) + int(round(off.y)));
            if (nCoord.x < 0 || nCoord.y < 0 ||
                nCoord.x >= int(screenWidth) || nCoord.y >= int(screenHeight)) {
                continue;
            }
            // Disocclusion: skip neighbours on a different surface.
            const float3 nWorldPos = t_giBuffer.Load(int3(nCoord.x, nCoord.y, 0)).xyz;
            const float3 nViewN    = t_gbuffer.Load(int3(nCoord.x, nCoord.y, 0)).xyz * 2.0 - 1.0;
            if (length(curWorldPos - nWorldPos) > posThresh) continue;
            if (dot(curViewN, nViewN) < kNormalThreshold) continue;

            const uint nIdx = uint(nCoord.y) * screenWidth + uint(nCoord.x);
            Reservoir neighbor = t_reservoirsPrev[nIdx];
            if (neighbor.lightIdx != kReservoirEmpty && neighbor.M > 0u) {
                // GI2.5: duplication check — skip if this neighbour's candidate was
                // already merged from a different neighbour (same hash).
                bool duplicate = false;
                for (uint h = 0u; h < seenCount; ++h) {
                    if (seenHashes[h] == neighbor.candidateHash) { duplicate = true; break; }
                }
                if (duplicate) continue;
                if (seenCount < 6u) seenHashes[seenCount++] = neighbor.candidateHash;

                neighbor.M = min(neighbor.M, kRestirMCap);
                RestirSampleEval ne = evalReservoirSample(primary, neighbor.lightIdx,
                                                          neighbor.samplePoint, neighbor.sampleNormal);
                // GI-ENH bias correction - same levels as the temporal merge (0 == 1
                // by the RTXDI OFF correspondence above; 2 adds the visibility test).
                const float pMergeN = ne.p_hat;
                bool generatableN = true;
                if (biasCorrectionMode == 2u && ne.valid) {
                    generatableN = sourceConservativeVisible(nWorldPos, neighbor.lightIdx,
                                                             neighbor.samplePoint);
                }
                if (ne.valid && generatableN) {
                    combineTwoReservoirs(r, neighbor, pMergeN, rng);
                } else {
                    r.M += neighbor.M; // account for history even if invalid / not generatable
                }
            }
        }
    }

    // ── Final unbiased weight W = w_sum / (M * p_hat(y_chosen)). ──
    float3 contribution = 0.0.xxx;
    RestirSampleEval fe = evalReservoirSample(primary, r.lightIdx, r.samplePoint, r.sampleNormal);
    if (r.lightIdx != kReservoirEmpty && fe.valid && r.M > 0u) {
        r.W = r.w_sum / max(float(r.M) * fe.p_hat, 1.0e-10);

        // Single shadow ray (unbiased single-shadow-ray scheme). For env samples
        // (lightIdx == kReservoirEnv) the ray goes to infinity (kInf); for emissive
        // triangles it goes to the stored sample point.
        TheiaTracer tracer;
        // fe.bsdfCos was evaluated via evalReservoirSample with surf.meshNormal (effective BSDF
        // already carries per-lobe Cycles M_c; never apply a second terminator scalar here).
        {
            float3 shadowOrigin = surfaceShadowOrigin(primary, fe.wi);
            float shadowTMax;
            float misW = 1.0; // MIS weight (1.0 for emissive - no competing BSDF technique at primary)
            if (r.lightIdx == kReservoirEnv) {
                shadowTMax = kInf;  // env is at infinity
                // GI2.6: balance heuristic MIS with the BSDF continuation path (which also
                // reaches env when its bounce ray escapes). The misW was already folded into
                // p_hat during evalReservoirSample; apply it again here as a contribution
                // multiplier (the luminance in p_hat cancels in W, leaving the RGB misW
                // factor to be applied explicitly - standard ReSTIR DI §5.2 formulation).
                float envPdf = evalEnvImportancePdfDir(envMarginalCdf, envConditionalCdf,
                                                        envImportanceWidth, envImportanceHeight,
                                                        environmentDirectionFromWorld(fe.wi, lensParams.environmentRotation));
                float bsdfPdf = pdfBSDF(primary.mat, primary.wo, fe.wi,
                    primary.normal, primary.T, primary.B,
                    primary.coatN, primary.coatT, primary.coatB, primary.backface,
                    primary.meshNormal, primary.geoNormal);
                misW = envPdf / max(envPdf + bsdfPdf, 1.0e-6);
            } else {
                shadowTMax = surfaceShadowTMax(primary, fe.wi, fe.dist);
            }
            const float visibility = tracer.traceTransmittance(shadowOrigin, fe.wi, shadowTMax);
            if (visibility > 0.0) {
                contribution = fe.Le * fe.bsdfCos * r.W * misW * visibility;
            }
        }
    } else {
        r.W = 0.0;
    }

    if (!all(isfinite(contribution)) || any(isnan(contribution))) {
        contribution = 0.0.xxx;
    }
    contribution = max(contribution, 0.0.xxx);

    t_reservoirsCur[pixelIdx] = r;
    return float4(contribution, float(r.M));  // GI2.7: .w = M for the M-aware denoiser
}

/// One independent GI estimate for a reconstructed primary surface: primary-vertex env NEE +
/// BSDF continuation + the bounce/medium transport loop, followed by the per-sample firefly
/// clamp. `seed` decorrelates this estimate from the others (c1 adaptive sampling averages
/// several of these). Returns false when the sample produced no usable contribution (degenerate
/// BSDF direction or a non-finite result); callers treat that as a zero contribution. `outEnvNee`
/// is kept separate from `outIndirect` so the firefly clamp never biases the sun term.
#include "gi_sms.slang"

/// The path owns primary environment NEE on emissive-lit scenes (whose DI reservoir
/// samples only triangles) and whenever the DI reservoir is inactive. Only an IBL-only
/// scene with an active DI reservoir moves the environment term into that reservoir.
bool primaryPathOwnsEnvironmentNee(uint emissiveCount, uint directReservoirActive) {
    return emissiveCount > 0u || directReservoirActive == 0u;
}

bool estimateGiSampleCore(SurfaceHit primary, RngState seed, float adaptiveClamp, bool includePrimaryEnvNee,
                          out float3 outIndirect, out float3 outEnvNee,
                          bool captureRe, bool disableRR, out ReconnectionCapture outRec,
                          out bool outMatteHoldout) {
    outIndirect = 0.0.xxx;
    outEnvNee = 0.0.xxx;
    outRec = makeEmptyReconnectionCapture();
    outMatteHoldout = false;
    bool recHarvested = false;
    float3 recRadianceAfterXk = 0.0.xxx;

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
    state.captureRe = captureRe ? 1u : 0u;
    state.reCaptured = 0u;
    state.surfaceCount = 0u;
    // Gap B: the hybrid criteria and their inputs (site map: Theia/PLAN.md b4fd92a).
    state.captureHybridMode = (reconnectShiftEnabled & 2u) != 0u ? 1u : 0u;
    state.sampledAlphaPrev = saturate(primary.mat.specularRoughAnisoIor.x); // material default;
    state.lastLobeType = 0u;
    //   overwritten by the primary's actual sampled lobe below (a pass-through primary keeps it)
    state.arrivalDist = 0.0;
    state.prevPosition = primary.position; // Gap A: origin of the first hop /
    state.prevNormal = primary.normal;     // predecessor of the first edge
    // GI-ENH: the reconnection vertex x_k is chosen by the paper's TWO criteria, at the
    // FIRST pair (x_{k-1}, x_k) that satisfies both (ReSTIR PT Enhanced p.3):
    //   (i)  roughness   min(alpha_{x_{k-1}}, alpha_{x_k}) >= alpha_min   (both vertices)
    //   (ii) distance    ||x_k - x_{k-1}|| >= d_min                       (avoids singularities)
    // Reference constants (DQLin/ReSTIR_PT Params.slang): alpha_min = specularRoughnessThreshold
    // = 0.2, d_min = nearFieldDistance = 0.1. This makes k ADAPTIVE per path - "this
    // predetermines the replayed path length" - rather than a fixed capture depth. The loop
    // below assigns captureTarget at the first qualifying pair.
    //
    // kCaptureNone = "no qualifying pair yet": captureTarget + 1 then wraps to 0xFFFFFFFF,
    // which can never equal surfaceCount (>= 1 inside integrateSurface), so nothing is
    // captured and the path falls back to replay.
    // Gap B: the pairwise criteria themselves now use the SAMPLED lobe alphas and live
    // in integrateSurface (Theia/PLAN.md b4fd92a); the sentinel moved to file scope in
    // path_integrator.slang so both gates read the same value.
    state.captureTarget = kCaptureNone;
    state.disableRR = disableRR ? 1u : 0u; // GI-ENH §6.2.4: skip RR during replay
    state.rec = makeEmptyReconnectionCapture();

    const bool envEnabled = (hasEnvMap != 0u);
    const bool envImportance = envEnabled && envImportanceWidth > 0u && envImportanceHeight > 0u;
    TheiaTracer tracer;
    float3 origin = 0.0.xxx;
    float3 dir = 0.0.xxx;
    SmsPathState smsPath=beginSmsPath();
    bool primarySmsReceiver=false;

    // Primary-vertex opacity gate — this pass's half of mix(ambient-medium, surface, α).
    // The two passes gate DIFFERENT terms, so they compose rather than double-count: the
    // forward pass discards its fragment with probability (1-α), which weights the DIRECT
    // term by α; here the same draw decides whether this pixel's INDIRECT term comes from
    // the surface (α) or from continuing the camera ray into the background (1-α).
    const float primaryOpacity = saturate(primary.mat.opacityFlagsPad.x);
    const bool primaryPassThrough = randFloat(state.seed) < (1.0 - primaryOpacity);

    // GI2.6: primary-vertex env NEE ownership is scene-type-dependent:
    //   • Emissive-lit scenes (emissiveTriangleCount > 0): env NEE stays here —
    //     4 independent samples with own shadow rays + MIS (better for occluded env,
    //     matches v0.7.0 behaviour). The reservoir only handles emissive triangles.
    //   • IBL-only scenes (emissiveTriangleCount == 0): env NEE moves to the reservoir
    //     (restirDiDirect) when that reservoir is active. If the reservoir is disabled or
    //     unavailable, the ordinary path retains primary env NEE instead of dropping it.
    // Ownership is selected by the scene type and reservoir-active state, never a content knob.
    // GI2 full PT: path-reservoir candidates pass includePrimaryEnvNee = false — the
    // env NEE term is owned outside the walk, so the reservoir never double-counts it.
    NeeEventCapture capEnvUnused;
    float3 primaryEnvNee = 0.0.xxx;
    if (!primaryPassThrough) {
        if (smsEnabled!=0u) primarySmsReceiver=smsCapturePathReceiver(smsPath,primary.mat,maxDepth);
        if (includePrimaryEnvNee && envImportance && primaryPathOwnsEnvironmentNee(emissiveTriangleCount, restirDiEnabled)) {
            float3 sum = 0.0.xxx;
            const uint count = 4u;
            for (uint i = 0u; i < count; ++i) {
                EnvNeeSample envNee = evalEnvNEESample(
                    tracer, primary,
                    envMarginalCdf, envConditionalCdf,
                    envImportanceWidth, envImportanceHeight, envEnabled, envLuminanceScale, lensParams.environmentRotation,
                    t_envMap, s_env, state.seed, capEnvUnused);
                sum += envNee.contribution;
            }
            primaryEnvNee = sum / float(count);
            if (!all(isfinite(primaryEnvNee)) || any(isnan(primaryEnvNee))) {
                primaryEnvNee = 0.0.xxx;
            }
        }

        // --- Primary BSDF continuation (env/emissive direct handled per scene type above) ---
        BSDFSample bs = sampleBSDF(primary.mat, primary.wo,
            primary.normal, primary.T, primary.B, primary.coatN, primary.coatT, primary.coatB, primary.backface,
            state.seed, false, primary.meshNormal, primary.geoNormal);
        if (bs.pdf <= 0.0 || maxComp(bs.weight) <= 0.0 || !all(isfinite(bs.weight))) {
            return false;
        }
        if (captureRe) {
            // GI-ENH (a): primary-edge Jacobian inputs + eligibility bits.
            state.rec.pdfEdgeIn = bs.isDelta ? 1.0e30 : bs.pdf;
            state.rec.flags |= bs.isDelta ? 0u : 16u;
            state.rec.flags |= bs.entersMedium ? 0u : 32u;
            // Gap B: the primary's sampled-lobe alpha feeds the first pair test.
            state.sampledAlphaPrev = bs.lobeAlpha;
        }
        // Per-lobe Cycles bump/terminator M_c is already inside bs.weight via evalBSDF
        // (mirrors integrateSurface); no outer Chiang multiplier.
        state.throughput = bs.weight;
        state.specularBounce = bs.isDelta;
        state.lastBsdfPdf = bs.isDelta ? 1.0e30 : bs.pdf;
        state.lastLobeType = bs.lobeType;
        // G9/G10: capture a primary-vertex medium entry (bulk SSS / transmission scatter) so the
        // shared walk runs on the first segment too, matching Hyperion's primary SSS handling.
        state.insideMedium = bs.entersMedium;
        state.mediumSigmaT = bs.mediumSigmaT;
        state.mediumAlbedo = bs.mediumAlbedo;
        state.mediumG      = bs.mediumG;
        state.mediumEta    = bs.mediumEta;
        state.mediumBulkSss = bs.mediumBulkSss;
        origin = surfaceContinuationOrigin(primary.position, primary.geoNormal, bs.direction, bs.entersMedium);
        dir = normalize(bs.direction);
    } else {
        // Null interaction: resume the SAME camera ray with the continuation epsilon (a
        // scattering-sized offset would step over coincident geometry — kNullInteractionEpsilon).
        const float3 fwd = -primary.wo;
        state.specularBounce = true;
        state.lastBsdfPdf = 1.0e30; // delta pass-through for downstream MIS weighting
        origin = numericalRayOrigin(primary.position, primary.geoNormal, fwd, kNullInteractionEpsilon);
        dir = normalize(fwd);
        state.passedThrough = true;
        state.lastLobeType = 0u;
    }

    if (smsEnabled!=0u) {
        state.nextDirection=dir;
        float3 rawGeoNormal=primary.backface ? -primary.geoNormal : primary.geoNormal;
        smsAdvancePathSurface(smsPath,primary,state,rawGeoNormal,uint2(0,0),maxDepth,primarySmsReceiver);
    }

    // G9/G10: if the primary continuation entered a medium, walk it before the surface loop.
    if (state.insideMedium) {
        runMediumWalk(state, origin, dir, smsPath, tracer, lensParams.analyticLightCount);
    }

    // An OpenPBR opacity pass-through selects the ambient-medium side of
    // mix(ambient, surface, geometry_opacity): no surface interaction happened, so it must
    // NOT consume a bounce (charging it blacks out cut-out geometry wherever a ray grazes
    // several crossings). `iter` is the separate termination guard, mirroring Hyperion's
    // raygen loop and the medium walk's own budget.
    //
    // PATH-LENGTH PARITY with Hyperion (raygen.slang): Hyperion's loop condition is
    // `surfaceBounces < maxDepth` and its FIRST iteration traces the camera ray, so the
    // primary vertex is counted INSIDE the budget (maxDepth = total surfaces on the path).
    // This walk shades the primary above, outside the loop, so that one surface must be
    // pre-charged here — otherwise the path runs one surface LONGER than Hyperion's and
    // indirect comes out systematically brighter (measured on cornell_classic: +3.0% mean,
    // +28% in indirect-only regions, +0.3% where direct dominates — exactly the signature
    // of one surplus bounce, since a real primary consumes budget and a pass-through does
    // not, matching Hyperion's `if (!wasInMedium && !payload.passedThrough) surfaceBounces++`).
    const uint primaryCharge = primaryPassThrough ? 0u : 1u;
    const uint bounces = max(maxDepth, 1u) - primaryCharge;
    const uint maxIters = bounces + kMaxNullInteractions;
    uint bounce = 0u;
    // Gap A: the previous vertex is tracked in state.prevPosition/prevNormal (origin of
    // the next hop / predecessor of the reconnection edge), replacing these locals.
    // PERF8 (RTXPT §7): ray-class material LOD state. The RAY CLASS is chosen at
    // spawn ("the ray-generation shader chooses the ray class"): the primary's
    // continuation is full-material when spawned from a delta/near-specular vertex;
    // from a rough diffuse-ish vertex it is diffuse-secondary class and its hits
    // fetch textures at the ray cone's conservative MIP. Seed = the primary pixel's
    // world footprint: viewDist · 2·tan(fovY/2) / screenHeight.
    float coneRadius = 0.0; // world meters - cone footprint at the current surface
    float coneSpread = 0.0; // accumulated cone half-angle tan (capped at 1)
    bool rayFullClass = true;
    // GI-NRC: snapshot stack for the cache fill — (cell, radiance-before, throughput)
    // per real surface visit, popped on opacity pass-throughs. Capped at
    // kRadCacheMaxSnap (register budget); deeper visits simply don't fill.
    uint snapCell[kRadCacheMaxSnap];
    float3 snapRad0[kRadCacheMaxSnap];
    float3 snapThr[kRadCacheMaxSnap];
    uint snapCount = 0u;
    // GI-NRC active = the push flag alone. An earlier `smsEnabled == 0` gate here was
    // removed: usesSms() is true for EVERY emitter scene at depth>=3, so the blanket
    // gate made the cache inert everywhere. The precise protection is the per-surface
    // `!smsPhysicalEvent` exclusion in the query/fill classification (prefix specular /
    // receiver / reflection caster), mirroring the A3(a) and PERF8 exemptions; SMS
    // contributions that do land in the cache are ordinary lighting (EMA-stable).
    const bool radCacheActive = radianceCacheEnabled != 0u;
    if (materialLodEnabled != 0u) {
        const float primDist = max(length(primary.position - cameraPos.xyz), 1e-4);
        coneRadius = primDist * (2.0 * tanHalfFovY) / float(max(screenHeight, 1u));
        coneSpread = coneRadius / primDist;
        // Class of the primary's continuation ray: delta / near-specular-lobe /
        // narrow sampled pdf → full; a diffuse-lobe sample → diffuse-secondary class.
        rayFullClass = state.specularBounce ||
                       state.lastBsdfPdf > kSpecularLobePdf ||
                       primary.mat.specularRoughAnisoIor.x < kNearSpecularRough;
    }
    for (uint iter = 0u; bounce < bounces && !state.terminated && iter < maxIters; ++iter) {
        // Every secondary/null/medium origin is already offset exactly once; TMin stays zero so
        // nearby interfaces are not skipped a second time. The primary retrace keeps kRayEpsilon.
        GiHit h = traceClosestHit(origin, dir, kInf, 0.0);
        if (!h.hit) {
            if (envEnabled) {
                const float3 Le = sampleEnvMapLatLong(t_envMap, s_env, dir, lensParams.environmentRotation) *
                                  envLuminanceScale;
                float misW = 1.0;
                // Weight BSDF-to-env against the matching environment-NEE strategy.
                if (envImportance) {
                    const float envPdf = evalEnvImportancePdfDir(
                        envMarginalCdf, envConditionalCdf, envImportanceWidth, envImportanceHeight,
                        environmentDirectionFromWorld(dir, lensParams.environmentRotation));
                    misW = state.lastBsdfPdf / max(state.lastBsdfPdf + envPdf, 1.0e-6);
                }
                state.radiance += state.throughput * Le * misW;
            }
            break;
        }

        // PERF8: advance the ray cone to this hit (travel × accumulated spread), then
        // fetch this visit's textures at the cone footprint MIP when the arriving ray
        // is diffuse-secondary class. `bounce > 0` keeps the FIRST secondary at full
        // material — it is the GI-ENH shift vertex x_2, rebuilt full at shift time,
        // so the walk-time record and every shift re-evaluation agree exactly.
        float hitConeUv = 0.0;
        if (materialLodEnabled != 0u) {
            coneRadius += length(h.worldPos - origin) * coneSpread;
            if (!rayFullClass && bounce > 0u) {
                hitConeUv = coneRadius * triangleUvGradPerMeter(h.instanceIndex, h.primitiveIndex);
            }
        }
        SurfaceHit surf = makeSurfaceHit(h, -dir, hitConeUv);
        // Reject a non-finite secondary material rather than propagating NaN through
        // integrateSurface — terminate the path and keep the radiance accumulated so far.
        if (!all(isfinite(surf.mat.baseColorWeight.xyz)) || !all(isfinite(surf.mat.emissionColorLum.xyz))) {
            break;
        }
        uint currentDepth=bounce+primaryCharge;
        uint remainingDepth=maxDepth>currentDepth ? maxDepth-currentDepth : 0u;
        bool currentSmsReceiver=false;
        if (smsEnabled!=0u) {
            if (smsPathEmissionTail(smsPath) && smsGiCollectableEmitter(h,surf)) break;
            currentSmsReceiver=smsCapturePathReceiver(smsPath,surf.mat,remainingDepth);
        }
        // Secondary emission and the coexisting OpenPBR BSDF are both handled by the shared
        // integrateSurface below. Its emission guard already separates forward/ReSTIR NEE
        // ownership from camera/specular hits; terminating here would discard the emitter's BSDF.
        // A3(a): path regularization — widen near-specular GGX lobes on secondary+ bounces
        // to reduce firefly variance (Kaplanyan & Dachsbacher 2013; PBRT 4e §16). Trades a
        // small known bias for much lower variance. Theia-only, flag-gated; Hyperion stays
        // the unbiased ground truth.
        //
        // Exempt smooth dielectric transmission (glass): those surfaces refract via the exact
        // Snell delta lobe (see bsdf.slang, baseRough < 0.05). Regularizing their roughness up
        // to 0.3 would frost the glass and push it onto the microfacet-transmission path,
        // broadening/strengthening refracted colour (e.g. the green cast of a gem on the floor)
        // and diverging from Hyperion. Keep them sharp to preserve OpenPBR parity.
        const bool smoothDielectricTransmission =
            saturate(surf.mat.transmissionColorWeight.w) > 0.1 &&
            surf.mat.specularRoughAnisoIor.x < 0.05;
        // The independent SMS prefix/receiver and supported caster laws use the
        // physical material, so do not regularize those same ordinary-PT events.
        bool smsPhysicalEvent=smsEnabled!=0u &&
            (smsPath.prefixSpecular || currentSmsReceiver || smsReflectionCaster(surf.mat));
        if (a3RegularizationEnabled != 0u && bounce > 0u && !smoothDielectricTransmission && !smsPhysicalEvent) {
            const float regStrength = 0.3; // roughness floor the lobe is widened toward
            const float curRough = surf.mat.specularRoughAnisoIor.x;
            // Smooth ramp: full effect at roughness 0, fades to nothing by regStrength.
            const float regT = saturate((regStrength - curRough) / max(regStrength, 1.0e-4));
            const float regRough = lerp(curRough, max(curRough, regStrength), regT);
            surf.mat.specularRoughAnisoIor.x = regRough;
            surf.mat.coatRoughAnisoIorDark.x = max(surf.mat.coatRoughAnisoIorDark.x, regRough * 0.5);
        }
        // PERF8 §7 reduced BRDF for diffuse-secondary visits (Theia-only, flag-gated
        // exactly like A3(a); OFF in estimator-pure capture). The whitepaper's
        // approximation policy: preserve albedo, Fresnel, metallic and roughness
        // behavior — so only the DETAIL layers (coat, fuzz) are dropped; the base
        // diffuse + base specular GGX (albedo/Fresnel/metallic/roughness), emission
        // and transmission stay untouched. MIS inside this vertex stays consistent
        // (eval, sample and pdf all see the same reduced material); shift
        // re-evaluations rebuild recorded vertices FULL material — the same
        // bounded-walk-bias family A3(a) ships under. "Simplified normals" (same
        // table) arrive through the conservative MIP on the normal-map fetch above.
        // Exemptions mirror A3(a): smooth glass keeps its exact dielectric stack,
        // SMS physical events keep the physical material for its caster laws.
        // The arrival ray class (rayFullClass) gates it: specular/near-specular
        // arrivals keep the full stack so reflections see the real material.
        if (materialLodEnabled != 0u && bounce > 0u && !rayFullClass && !smoothDielectricTransmission &&
            !smsPhysicalEvent) {
            const float lodMetal = surf.mat.baseMetalnessDiffRough.x;
            const float lodTrans = saturate(surf.mat.transmissionColorWeight.w);
            if (lodMetal < 0.5 && lodTrans < 0.1) {
                surf.mat.coatColorWeight = float4(0.0, 0.0, 0.0, 0.0);
                surf.mat.fuzzColorWeight = float4(0.0, 0.0, 0.0, 0.0);
            }
        }
        // Depth counts real surface interactions: the primary consumed one (primaryCharge),
        // so the loop's first real surface is depth 1 for a real primary and depth 0 when the
        // primary was an opacity pass-through. Matches Hyperion's `payload.depth` numbering,
        // which drives evalEmissionGuarded's `depth == 0` MIS guard and kRRMinDepth.
        // ── Reconnection-vertex selection: the reference's TWO DISTINCT SHIFT MODES ─────
        //   DQLin/ReSTIR_PT PathTracer.slang:
        //     if (!path.useHybridShift && path.length == 1 || path.useHybridShift && canConnect)
        //   * Reconnection mode (bit0 clear... see below): x_k at the FIRST secondary hit,
        //     UNCONDITIONALLY - no criteria. Paper: "the Jacobian is 1 if no reconnection
        //     happens"; there is no prefix to replay, so nothing to make invertible.
        //   * Hybrid mode (bit1 set): x_k at the FIRST pair satisfying the paper's criteria,
        //     making k adaptive ("this predetermines the replayed path length"):
        //       (i)  roughness  min(alpha_{k-1}, alpha_k) >= alpha_min   (PAIRWISE)
        //       (ii) distance   ||x_k - x_{k-1}|| >= d_min
        //   Reference constants (Params.slang): alpha_min = specularRoughnessThreshold = 0.2,
        //   d_min = nearFieldDistance = 0.1. bit1 selects Hybrid, else Reconnection - matching
        //   the reference, where kShiftStrategy is ONE mode per render pass.
        //   Gap B: the pairwise test itself now runs in the shared integrateSurface over the
        //   SAMPLED lobe alphas (Theia/PLAN.md b4fd92a); only this unconditional
        //   reconnection branch still decides at arrival time.
        {
            // Gap B: only RECONNECTION mode still decides here - unconditional first
            // secondary hit (k = 2). The HYBRID half moved into the shared
            // integrateSurface: its pairwise test needs THIS vertex's sampled-lobe alpha,
            // which sampleBSDF has not produced yet at arrival (Theia/PLAN.md b4fd92a).
            if (state.captureHybridMode == 0u) {
                if (state.captureTarget == kCaptureNone && state.surfaceCount < 1u) {
                    state.captureTarget = state.surfaceCount;
                }
            }
        }
        // ── GI-NRC radiance-cache QUERY ────────────────────────────────────────
        // A diffuse secondary hit beyond the first may terminate with its cell's
        // cached outgoing radiance (own emission/NEE + deeper, EMA-filled by
        // completed walks): the cache replaces this vertex's terms + subtree.
        // Biased BY DESIGN (whitepaper §9) — real-time tier only, bypassed in
        // estimator-pure capture (§5.6/§8 litmus). Gates: fully-opaque surface
        // (would-be opacity pass-throughs are excluded WITHOUT consuming RNG —
        // integrateSurface draws its own gate coin), diffuse-classified (the
        // order-0 record is direction-correct for lambertians), non-glass and
        // non-SMS (v1 scope), valid finite non-negative record. No RNG consumed.
        if (radCacheActive && bounce >= kRadCacheMinBounce &&
            saturate(surf.mat.opacityFlagsPad.x) >= 0.999) {
            const float rcRough = surf.mat.specularRoughAnisoIor.x;
            const float rcMetal = surf.mat.baseMetalnessDiffRough.x;
            const float rcTrans = saturate(surf.mat.transmissionColorWeight.w);
            if (rcRough >= 0.2 && rcMetal < 0.5 && rcTrans < 0.1 &&
                !smoothDielectricTransmission && !smsPhysicalEvent) {
                const RadCacheRecord rcRec = t_radCache[radCacheCellIndex(surf.position)];
                if (rcRec.stamp != 0u && all(isfinite(rcRec.rgb)) &&
                    min(rcRec.rgb.x, min(rcRec.rgb.y, rcRec.rgb.z)) >= 0.0) {
                    state.radiance += state.throughput * rcRec.rgb;
                    state.terminated = true;
                    break;
                }
            }
        }
        // GI-NRC fill snapshot: pushed before integrate, popped on pass-through.
        if (radCacheActive && snapCount < kRadCacheMaxSnap) {
            snapCell[snapCount] = radCacheCellIndex(surf.position);
            snapRad0[snapCount] = state.radiance;
            snapThr[snapCount] = state.throughput;
            ++snapCount;
        }
        // Gap B: distance for the hybrid pair test the shared integrator runs below.
        state.arrivalDist = h.dist;
        // Gap A stage 2: capture hop[bounce] at ARRIVAL, not after integrateSurface.
        // The hop's SOURCE pdf is state.lastBsdfPdf (the pdf at the origin vertex) and
        // is only valid before this vertex's integrateSurface overwrites it - the old
        // post-integrate capture could therefore only ever store hop 0's edge pdf.
        // At kHopCapacity == 1 this is byte-for-byte the old bounce-0 hop.
        if (captureRe && bounce < kHopCapacity) {
            const float3 hopOrigin = state.prevPosition;
            const float3 dHop = h.worldPos - hopOrigin;
            const float3 hopAxis = normalize(dHop);
            state.rec.hopDir[bounce] = normalize(dir);
            state.rec.hopPdf[bounce] = state.lastBsdfPdf;
            state.rec.flags |= (state.lastLobeType == 2u ? (0x100u << bounce) : 0u);
            state.rec.hopDist2[bounce] = max(dot(dHop, dHop), 1.0e-12);
            state.rec.hopGSource[bounce] = max(dot(h.shadingNormal, -hopAxis), 0.0) /
                                          state.rec.hopDist2[bounce];
            state.rec.hopGReverse[bounce] = max(dot(state.prevNormal, hopAxis), 0.0) /
                                            state.rec.hopDist2[bounce];
        }
        state.depth = bounce + primaryCharge;
        integrateSurface(tracer, surf,
            emissiveTriangleCount, emissiveTriangles, emissiveCdf,
            envMarginalCdf, envConditionalCdf,
            envImportanceWidth, envImportanceHeight, envEnabled, envLuminanceScale, lensParams.environmentRotation,
            t_envMap, s_env, lights, lensParams.analyticLightCount, state.depth != 0u, state);
        outMatteHoldout = outMatteHoldout || state.matteHoldout;
        if (smsEnabled!=0u)
            smsAdvancePathSurface(smsPath,surf,state,h.geoNormal,uint2(h.instanceIndex,h.materialIdx),
                remainingDepth,currentSmsReceiver);
        if (captureRe && !recHarvested && state.reCaptured != 0u) {
            // GI-ENH (a): harvest x_k's raw surface identity (rebuilt exactly at shift
            // time) + the walk's radiance level after x_k's own emission/NEE terms.
            recHarvested = true;
            state.rec.xkPos = h.worldPos;
            state.rec.xkNormal = h.shadingNormal;
            state.rec.xkGeoNormal = h.geoNormal;
            state.rec.xkTangent = h.tangent;
            state.rec.xkUv = h.uv;
            state.rec.xkMaterialIdx = h.materialIdx;
            if (state.captureTarget == 0u) {
                // k=2: reconnection edge = x_1 → x_k (hop is the reconnection).
                const float3 dX1Xk = primary.position - h.worldPos;
                state.rec.dist2X1Xk = max(dot(dX1Xk, dX1Xk), 1.0e-12);
                const float3 x1ToXk = normalize(h.worldPos - primary.position);
                state.rec.geomGSource = max(dot(h.shadingNormal, -x1ToXk), 0.0) / state.rec.dist2X1Xk;
                state.rec.geomGReverse = max(dot(primary.normal, x1ToXk), 0.0) / state.rec.dist2X1Xk;
            } else {
                // GI-ENH k≥3: reconnection edge = x_2 → x_k (hop is replayed).
                const float3 dX2Xk = h.worldPos - state.prevPosition;
                const float3 x2ToXk = normalize(dX2Xk);
                state.rec.dist2InK = max(dot(dX2Xk, dX2Xk), 1.0e-12);
                state.rec.geomGInKSource = max(dot(h.shadingNormal, -x2ToXk), 0.0) / state.rec.dist2InK;
                state.rec.geomGInKReverse = max(dot(state.prevNormal, x2ToXk), 0.0) / state.rec.dist2InK;
            }
            state.rec.kLevel = state.captureTarget + 1u;
            // The suffix divisor: the FULL prefix throughput at x_k (w_1·w_2, post-RR —
            // everything the walk adds beyond x_2's own emission/NEE terms is weighted by
            // exactly this), so the cached suffix is pure incident radiance with no
            // source-primary-edge weight leaking into the shifted value.
            state.rec.throughputAtXk = state.throughput;
            state.rec.flags |= (min(state.throughput.x, min(state.throughput.y, state.throughput.z)) > 0.0) ? 4u : 0u;
            recRadianceAfterXk = state.radiance;
        }
        // Gap A stage 2: THIS vertex becomes the origin of the next hop and the
        // predecessor of the next reconnection edge - read at the next arrival.
        state.prevPosition = h.worldPos;
        state.prevNormal = h.shadingNormal;

        if (state.terminated) {
            break;
        }
        origin = state.nextOrigin;
        dir = state.nextDirection;
        // PERF8: scatter updates the cone (lobe spread accumulates into the angle)
        // and re-derives the NEXT hit's ray class from the spawn vertex (§7: the
        // class is chosen at spawn). A null interaction resumes the same ray —
        // neither the angle nor the class changes (the radius advances at the next
        // hit, so pass-through travel still grows the footprint). Medium-scatter
        // spread is not accumulated (under-estimate → finer mip → toward mip 0, the
        // safe direction).
        if (materialLodEnabled != 0u && !state.passedThrough) {
            coneSpread = min(1.0, coneSpread + saturate(surf.mat.specularRoughAnisoIor.x));
            rayFullClass = state.specularBounce ||
                           state.lastBsdfPdf > kSpecularLobePdf ||
                           surf.mat.specularRoughAnisoIor.x < kNearSpecularRough ||
                           smoothDielectricTransmission || smsPhysicalEvent;
        }
        if (state.passedThrough) {
            if (radCacheActive && snapCount > 0u) {
                --snapCount; // no surface interaction happened - nothing to fill
            }
            continue; // null interaction: same ray, same bounce index
        }
        // GI-PG S1: write the continuation (incident) direction of the vertex just
        // integrated — the quantity S2's vMF density estimation clusters.
        ++bounce;

        // G9/G10: if the BSDF sample entered a bulk subsurface / transmission-scatter medium,
        // run the shared volumetric random walk here (its own bounded budget) before resuming
        // the surface bounce loop from the refracted exit ray.
        if (state.insideMedium) {
            runMediumWalk(state, origin, dir, smsPath, tracer, lensParams.analyticLightCount);
            if (state.terminated) {
                break;
            }
        }
    }

    // ── GI-NRC fill: each snapshotted visit's outgoing radiance = (radiance after
    // the walk - radiance before this vertex) / throughput at the vertex. Every
    // term after V carries throughput(V) x E[...], so the division recovers V's own
    // emission/NEE plus the deeper chain as per-vertex outgoing radiance (constant
    // per direction for the lambertians the query selects). EMA-blended into the
    // hashed cell (stability: whitepaper bias policy); degenerate throughput or
    // non-finite/non-positive results are skipped (previous record kept). Raw
    // pre-exposure units — the query adds to state.radiance before exposure runs
    // once (below). Scene reload re-allocates/clears the table (GiPass).
    if (radCacheActive) {
        for (uint s = 0u; s < snapCount; ++s) {
            const float minThr = min(snapThr[s].x, min(snapThr[s].y, snapThr[s].z));
            if (!(minThr > 1.0e-4)) {
                continue;
            }
            const float3 outgoing = (state.radiance - snapRad0[s]) / snapThr[s];
            if (!all(isfinite(outgoing)) || any(outgoing < 0.0)) {
                continue;
            }
            const RadCacheRecord prev = t_radCache[snapCell[s]];
            RadCacheRecord upd;
            upd.rgb = (prev.stamp == 0u) ? outgoing : lerp(prev.rgb, outgoing, kRadCacheEmaAlpha);
            upd.stamp = frameSampleIndex + 1u;
            t_radCache[snapCell[s]] = upd;
        }
    }


    float3 indirectPrimaryEnvNee = primaryEnvNee * exposure;
    if (!all(isfinite(indirectPrimaryEnvNee)) || any(isnan(indirectPrimaryEnvNee))) {
        indirectPrimaryEnvNee = 0.0.xxx;
    }
    float3 indirect = state.radiance * exposure;
    if (captureRe && recHarvested) {
        // GI-ENH (a): cache the suffix radiance L_inc(x_k, omegaK) in RAW radiance units
        // (pre-exposure, pre-clamp): the walk value beyond x_k divided by the full prefix
        // throughput at x_k (per-channel > 0 guaranteed by flags bit2).
        const float3 wK = max(state.rec.throughputAtXk, 1.0e-10.xxx);
        outRec = state.rec;
        outRec.suffixRadiance = (state.radiance - recRadianceAfterXk) / wK;
    } else if (captureRe) {
        outRec = state.rec; // partial record (flags bit0 unset) — shift falls back to replay
    }
    // Per-sample NaN/Inf guard: discard this sample's indirect term (report invalid) so the
    // caller keeps the pixel's accumulated value instead of poisoning it with a bad bounce.
    if (!all(isfinite(indirect)) || any(isnan(indirect))) {
        return false;
    }
    indirect = max(indirect, 0.0.xxx);
    if (fireflyClampEnabled != 0u) {
        // Hard ceiling on top of the per-sample firefly suppression below.
        indirect = clamp(indirect, 0.0.xxx, (adaptiveClamp * 3.0).xxx);
        // Per-sample firefly suppression (averaged across accumulated frames + adaptive samples).
        const float avg = (indirect.x + indirect.y + indirect.z) * (1.0 / 3.0);
        if (avg > adaptiveClamp) {
            indirect *= adaptiveClamp / avg;
        }
    }
    // else: estimator-pure capture (--output) — unclamped, converges to the unclamped ground truth.

    outIndirect = indirect;
    outEnvNee = indirectPrimaryEnvNee;
    return true;
}

bool estimateGiSample(SurfaceHit primary, RngState seed, float adaptiveClamp,
                      out float3 outIndirect, out float3 outEnvNee, out bool outMatteHoldout) {
    ReconnectionCapture recUnused = makeEmptyReconnectionCapture();
    return estimateGiSampleCore(primary, seed, adaptiveClamp, true, outIndirect, outEnvNee, false, false,
                                recUnused, outMatteHoldout);
}

/// GI2 full PT: one replayable multi-bounce indirect path candidate. Returns the
/// walk's full indirect estimate g (throughput carries 1/pdf → g is the per-seed
/// path-integral estimator value). Primary env NEE is excluded — it is owned by
/// estimateGiSample's envNee channel (emissive scenes) or the DI reservoir
/// (IBL-only scenes), so the path reservoir never double-counts it.
bool traceGiPathCandidate(SurfaceHit primary, RngState seed, float adaptiveClamp, out float3 outG,
                          out ReconnectionCapture outRec, out bool outMatteHoldout) {
    float3 envNeeUnused;
    return estimateGiSampleCore(primary, seed, adaptiveClamp, false, outG, envNeeUnused, true, false, outRec,
                                outMatteHoldout);
}

/// GI-ENH §6.2.4: replay variant — disables Russian roulette to avoid killing valid
/// paths during spatial reuse. Roulette stays at initial sampling only.
bool traceGiPathCandidateNoRR(SurfaceHit primary, RngState seed, float adaptiveClamp, out float3 outG,
                              out ReconnectionCapture outRec, out bool outMatteHoldout) {
    float3 envNeeUnused;
    return estimateGiSampleCore(primary, seed, adaptiveClamp, false, outG, envNeeUnused, true, true, outRec,
                                outMatteHoldout);
}

/// GI2 full PT: primary-vertex env NEE WITHOUT the multi-bounce walk, for the
/// path-reservoir mode. Mirrors the opacity gate + 4-sample env NEE block of
/// estimateGiSampleCore exactly. Emissive scenes retain path-owned environment NEE;
/// IBL-only scenes use it here only when the DI reservoir is inactive. The opacity
/// pass-through draw is independent from the path candidates' — marginally unbiased per term.
float3 primaryEnvNeeOnly(SurfaceHit primary, RngState seed) {
    const bool envEnabled = (hasEnvMap != 0u);
    const bool envImportance = envEnabled && envImportanceWidth > 0u && envImportanceHeight > 0u;
    if (!envImportance || !primaryPathOwnsEnvironmentNee(emissiveTriangleCount, restirDiEnabled)) {
        return 0.0.xxx;
    }
    TheiaTracer tracer;
    NeeEventCapture capEnvUnused2;
    const float primaryOpacity = saturate(primary.mat.opacityFlagsPad.x);
    if (randFloat(seed) < (1.0 - primaryOpacity)) {
        return 0.0.xxx; // stochastic geometry_opacity pass-through: no primary shading
    }
    float3 sum = 0.0.xxx;
    const uint count = 4u;
    for (uint i = 0u; i < count; ++i) {
        EnvNeeSample envNee = evalEnvNEESample(
            tracer, primary,
            envMarginalCdf, envConditionalCdf,
            envImportanceWidth, envImportanceHeight, envEnabled, envLuminanceScale, lensParams.environmentRotation,
            t_envMap, s_env, seed, capEnvUnused2);
        sum += envNee.contribution;
    }
    float3 result = (sum / float(count)) * exposure;
    if (!all(isfinite(result)) || any(isnan(result))) {
        return 0.0.xxx;
    }
    return result;
}

/// GI2 full PT: multi-bounce path reservoir for the indirect term (ReSTIR PT,
/// GRIS random-replay shift). RIS over replayable path candidates: local walks +
/// spatial reuse (G-buffer gated neighbours), all replayed at the CURRENT primary
/// surface. Returns float4(indirectContribution, reservoirM).
///
/// NO TEMPORAL MERGE — by design. A streamed temporal merge feeds yesterday's
/// MERGED reservoir back as today's input (feedback recursion); with heavy-tailed
/// path candidates the re-selected history double-counts and the per-frame
/// estimator drifts a few % (measured: −2.8% darker on cornell indirect at
/// 1024 frames, confirmed by Monte-Carlo simulation of the merge; M-cap sweeps
/// do not fix it). Theia's progressive accumulation already integrates the
/// temporal axis unbiasedly, so temporal reservoir reuse is redundant here.
/// Instead, spatial reuse reads neighbours' UNMERGED local reservoirs (written
/// last frame, never the merged output): a neighbour's local candidate replayed
/// at this surface is statistically identical to a fresh local candidate
/// (seed-space uniformity), so the merged estimator is plain unbiased RIS over
/// ≤ 1+3 independent candidates and the frame average converges to ground truth.
// ── GI-ENH (a): primary-vertex reconnection shift (GRIS §5 hybrid shift, k = 2). ──
//
// Shift validity guard. A degenerate Jacobian input (zero source geometry term, zero
// density, coincident vertices) must REJECT the shift, never be epsilon-clamped: the
// reference implementation (DQLin/ReSTIR_PT, Shift.slang) returns 0 for these cases —
// `isJacobianInvalid(Jacobian)` (≤0/NaN/Inf), `if (ili < 1e-3f) return 0.f` (coincident
// endpoints), `if (abs(det) < 1e-6f) return 0.f` — and its optional
// `rejectShiftBasedOnJacobian` (threshold 10) discards on |J| extremes with the comment
// "discard based on Jacobian (unbiased)". Rejecting is unbiased because the caller falls
// back to a complete replay walk for the same candidate.
//
// Clamping a genuine zero to 1e-20 is the opposite: it converts "no valid shift" into a
// ~1e20 multiplier, which is exactly the single-pixel 2e15 blowup measured on
// shaderball_metal (one pixel at (134,269); median and p90 matched Hyperion).
//
// `jac` is the composed Jacobian ratio (target/source path density). Returns false when
// the shift must be abandoned.
bool reconnectionJacobianValid(float jac, float denomProduct, float minDist2) {
    if (!(jac > 0.0) || !isfinite(jac)) {
        return false; // isJacobianInvalid
    }
    if (!(denomProduct > 0.0) || !isfinite(denomProduct)) {
        return false; // zero/NaN source density or geometry term
    }
    if (!(minDist2 > 1.0e-6)) {
        return false; // coincident vertices (reference: ili < 1e-3 → reject)
    }
    // Reference's Jacobian-extreme rejection (jacobianRejectionThreshold = 10), which is
    // unbiased by construction — it only ever DISCARDS a shifted sample, and the caller
    // substitutes an unbiased replay. |J| ∈ [1/11, 11] is the reference's acceptance band.
    if (max(jac, 1.0 / jac) > 11.0) {
        return false;
    }
    return true;
}

// The shifted path re-routes ONLY the first edge: my primary x'_1 connects to the
// neighbour's stored first-bounce vertex x_k and the cached suffix radiance supplies
// everything beyond — one shadow ray + a few BSDF re-evals replace a full multi-bounce
// replay per neighbour. The GRIS Jacobian (Eq. 2, k = 2 form) is folded into the returned
// value (F(Y)·|J|), and the footprint criteria (ReSTIR PT Enhanced Eq. 5) decide validity;
// on any failure the caller falls back to the replay shift, so every branch is a valid
// unbiased shift. Emissive x_k vertices are rejected below: their target-side EDF and MIS
// ownership are not stored in the suffix record, so the caller uses a complete replay instead.
bool tryReconnectionShift(SurfaceHit primary, PathReservoir neighbor, float adaptiveClamp,
                          inout RngState rng, out float3 gShift) {
    gShift = 0.0.xxx;
    const ReconnectionCapture rec = neighbor.rec;
    // Eligibility: full vertex captured, no medium entry on x_k's continuation,
    // per-channel continuation weight > 0, non-delta continuation at x_k and non-delta
    // primary edge at the source, no medium entered at the source primary — plus an
    // opaque x_k (its record's measure assumes a kept surface interaction).
    if ((rec.flags & 0x3Fu) != 0x3Fu || rec.opacityXk < 1.0 || rec.kLevel != 1u) {
        return false; // kLevel != 1: k=3 record (try tryReconnectionShiftK3) or no record
    }
    // Opacity-gate mixture at MY primary: surface branch (probability alpha) uses the
    // reconnection; the ambient branch falls back to a full replay — every candidate is a
    // valid mixture member (the walk's selection-probability-carries-alpha convention).
    const float primaryOpacity = saturate(primary.mat.opacityFlagsPad.x);
    if (randFloat(rng) < (1.0 - primaryOpacity)) {
        return false;
    }

    // Rebuild x_k's surface exactly from its raw identity; the new incoming direction
    // yields the correct side/backface and shading frame (makeSurfaceHit semantics).
    // A material that projects its maps needs the object-space data the record does not carry: x_k
    // would be rebuilt without it, so the shift falls back to the full replay.
    if (materials[rec.xkMaterialIdx].fuzzRoughPad.z != 0.0) return false;
    GiHit hK;
    hK.hit = true;
    hK.materialIdx = rec.xkMaterialIdx;
    hK.worldPos = rec.xkPos;
    hK.shadingNormal = rec.xkNormal;
    hK.geoNormal = rec.xkGeoNormal;
    hK.uv = rec.xkUv;
    hK.tangent = rec.xkTangent;
    hK.dist = 0.0;
    // The record carries no object-space data: a material whose maps project would resolve NaN
    // below, so it takes the full replay shift instead (the guard above).
    hK.objectPosition = asfloat(0x7FC00000u).xxx;
    hK.objectNormal = asfloat(0x7FC00000u).xxx;
    const float3 toXk = rec.xkPos - primary.position;
    const float distXk = max(length(toXk), 1.0e-6);
    const float3 wp = toXk / distXk;  // connection direction (my primary -> x_k)
    const float3 woK = -wp;           // x_k's outgoing direction toward my primary
    const SurfaceHit surfK = makeSurfaceHit(hK, woK);
    if (hasPositiveFrontFaceEmission(surfK.mat, woK, surfK.geoNormal)) {
        return false; // EDF is not represented in the cached suffix: use the full replay shift
    }

    // Footprint reconnection criteria (ReSTIR PT Enhanced Eq. 5, k = 2 form): both
    // source-side ray footprints must reach the primary-ray footprint scaled by c/100
    // (scene-scale independent), plus the roughness guard at the reconnection entry.
    // Per the paper the inverse-footprint test is skipped for diffuse/emissive x_k.
    const float3 toCamN = normalize(primary.position - cameraPos.xyz);
    const float distCam2 = max(dot(primary.position - cameraPos.xyz, primary.position - cameraPos.xyz), 1.0e-6);
    const float rPri2 = distCam2 * max(dot(primary.normal, -toCamN), 0.0) * (1.0 / (4.0 * kPi));
    const float footprint1 = 1.0 / max(rec.pdfEdgeIn * rec.geomGSource, 1.0e-20);
    const float footprint2 = 1.0 / max(rec.pdfOmegaK * rec.geomGReverse, 1.0e-20);
    const float roughK = saturate(surfK.mat.specularRoughAnisoIor.x);
    const float emisK = maxComp(max(surfK.mat.emissionColorLum.xyz, 0.0.xxx) *
                                max(surfK.mat.emissionColorLum.w, 0.0));
    const bool skipInverse = (roughK >= 0.5) || (emisK > 0.0); // diffuse/emissive x_k (paper fn. 6)
    const float footprint = skipInverse ? footprint1 : min(footprint1, footprint2);
    if (footprint < 2.0e-4 * rPri2) { // c/100 = 0.02/100 (paper §7, near-optimal constant)
        return false;
    }
    if (saturate(primary.mat.specularRoughAnisoIor.x) < 0.2) {
        return false; // roughness guard alpha_min = 0.2 at the reconnection entry
    }

    // Connection visibility (C14 transmittance-aware — cut-out geometry attenuates).
    TheiaTracer tracer;
    const float3 shadowOrigin = surfaceShadowOrigin(primary, wp);
    const float vis = tracer.traceTransmittance(shadowOrigin, wp, max(distXk - 2.0 * kRayEpsilon, 0.0));
    if (vis <= 0.0) {
        return false;
    }

    // Target-side primary-edge weight (the walk's own convention: f·cos/pdf × terminator).
    const float pdfY1 = max(pdfBSDF(primary.mat, primary.wo, wp,
        primary.normal, primary.T, primary.B, primary.coatN, primary.coatT, primary.coatB, primary.backface,
        primary.meshNormal, primary.geoNormal), 1.0e-10);
    const float3 f1 = evalBSDF(primary.mat, primary.wo, wp,
        primary.normal, primary.T, primary.B, primary.coatN, primary.coatT, primary.coatB, primary.backface,
        false, -1, primary.meshNormal, primary.geoNormal);
    const float3 w1 = f1 * max(dot(wp, primary.normal), 0.0) / pdfY1;

    // x_k's vertex terms under the NEW incoming direction (the stored NEE raw factors
    // are direction-independent by construction; env MIS is recomputed).
    //
    // GI-ENH: the integrand is SPLIT by technique, per ReSTIR PT Enhanced §2.3 ("a
    // technique index ... indicates if the final path vertex is sampled by NEE or a
    // BSDF-sampled continuation ray; this requires splitting the integrand") and Eq. 2,
    // which states p^x_k(ω_k) "is replaced with 1 for k = d". A path that ENDS at x_k
    // (k = d: the NEE events) therefore carries no continuation-density ratio, while a
    // path that continues past x_k carries p^y_k(ω_k)/p^x_k(ω_k). The reference
    // implementation (DQLin/ReSTIR_PT, Shift.slang) matches: it multiplies the Jacobian
    // by dstRcVertexScatterPdf/srcRcVertexScatterPdf only for the continuing case and
    // divides the NEE integrand by the LIGHT pdf, not the scatter pdf.
    float3 vertexNee = 0.0.xxx;   // k = d terms (path ends at x_k)
    float3 vertexCont = 0.0.xxx;  // k < d term (path continues past x_k)
    if (rec.tri.valid != 0u) {
        const float3 fTri = evalBSDF(surfK.mat, woK, rec.tri.wi,
            surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
            false, -1, surfK.meshNormal, surfK.geoNormal);
        vertexNee += fTri * rec.tri.raw;
    }
    if (rec.env.valid != 0u) {
        const float3 fEnv = evalBSDF(surfK.mat, woK, rec.env.wi,
            surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
            false, -1, surfK.meshNormal, surfK.geoNormal);
        float misW = 1.0;
        if (envImportanceWidth > 0u && envImportanceHeight > 0u) {
            const float bsdfPdfK = pdfBSDF(surfK.mat, woK, rec.env.wi,
                surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
                surfK.meshNormal, surfK.geoNormal);
            misW = rec.env.srcPdf / max(rec.env.srcPdf + bsdfPdfK, 1.0e-6);
        }
        vertexNee += fEnv * rec.env.raw * misW;
    }
    // Continuation: x_k's own weight toward the cached suffix direction × L_inc.
    // GI-PG: mixed density for x_k's continuation edge (the walk sampled it from
    // the one-sample-MIS mixture — re-evaluating with the raw BSDF pdf would skew
    // the reconnection Jacobian and the suffix-weight MIS).
    const float pdfYk = max(pdfBSDF(surfK.mat, woK, rec.omegaK,
        surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
        surfK.meshNormal, surfK.geoNormal), 1.0e-10);
    const float3 fK = evalBSDF(surfK.mat, woK, rec.omegaK,
        surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
        false, -1, surfK.meshNormal, surfK.geoNormal);
    const float3 w2 = fK * max(dot(rec.omegaK, surfK.normal), 0.0) / pdfYk;
    vertexCont += w2 * rec.suffixRadiance;

    // GRIS reconnection Jacobian (Eq. 2, k = 2): target/source path-density ratio in the
    // walk's shading-cosine measure (both G sides use the same convention as the record;
    // the single-sided G = shading-cos/dist² AT THE RECONNECTION VERTEX, matching the
    // reference's shifted_cosine/shifted_dist2).
    //   jacEnd  : k = d  — p^x_k(ω_k) ≡ 1, so no continuation-density ratio.
    //   jacCont : k < d  — carries p^y_k(ω_k)/p^x_k(ω_k).
    const float geomGTarget = max(dot(surfK.normal, woK), 0.0) / max(distXk * distXk, 1.0e-12);
    const float jacEndDenom = rec.pdfEdgeIn * rec.geomGSource;
    const float jacEnd = (pdfY1 * geomGTarget) / max(jacEndDenom, 1.0e-20);
    const float jacCont = jacEnd * pdfYk / max(rec.pdfOmegaK, 1.0e-20);
    // Reject (not clamp) on degenerate Jacobian inputs — see reconnectionJacobianValid.
    if (!reconnectionJacobianValid(jacEnd, jacEndDenom, rec.dist2X1Xk)) {
        return false;
    }
    if (!reconnectionJacobianValid(jacCont, rec.pdfOmegaK, rec.dist2X1Xk)) {
        return false;
    }

    float3 value = (w1 * vis) * (vertexNee * jacEnd + vertexCont * jacCont) * exposure; // F(Y)·|J|, walk-scale
    if (!all(isfinite(value)) || any(isnan(value))) {
        return false;
    }
    gShift = max(value, 0.0.xxx);
    if (fireflyClampEnabled != 0u) {
        const float avg = (gShift.x + gShift.y + gShift.z) * (1.0 / 3.0);
        if (avg > adaptiveClamp) {
            gShift *= adaptiveClamp / avg;
        }
    }
    return maxComp(gShift) > 0.0;
}

// ── GI-ENH k≥3: hybrid reconnection shift (GRIS §5, k = 3). ──
// Replays one prefix vertex: x'_1 → x'_2 (trace in ω_1), then reconnects x'_2 → x_k
// using the cached suffix beyond x_k. One extra ray trace + BSDF eval vs k=2, but the
// reconnection entry is at x'_2 (rougher, further from camera) so the eligibility
// criteria pass far more often — the paper's hit-rate unlock.
// The GRIS Jacobian telescopes over the hop + reconnection edge + continuation.
bool tryReconnectionShiftK3(SurfaceHit primary, PathReservoir neighbor, float adaptiveClamp,
                            inout RngState rng, out float3 gShift) {
    gShift = 0.0.xxx;
    const ReconnectionCapture rec = neighbor.rec;
    if (rec.kLevel < 2u || (rec.flags & 0x3Fu) != 0x3Fu || rec.opacityXk < 1.0) {
        return false;
    }
    // Prefix-replay invertibility, reference read (DQLin/ReSTIR_PT PathTracer.slang
    // handleHit 1196-1258 + invalidateAndTerminateReplayPath; Shift.slang):
    //  - NEE-bounce prefix case: N/A BY ARCHITECTURE - this estimator's path edges
    //    are BSDF-sampled exclusively (the hop capture stores `dir`/`nextDirection`
    //    BSDF samples; NEE is a separate shadow-ray term in integrateSurface), so
    //    no prefix edge can carry NEE provenance to invalidate.
    //  - delta-edge case: covered by the roughness gates (capture pairRough >= 0.2,
    //    rough2 >= 0.2 below, x_k capture-time roughness).
    //  - distance-condition case: implemented as the hop-edge far-field reject
    //    below (the prefix counterpart of the connection-edge distXk reject).
    //  - diffuse-assignment condition (reference line 1210): NOT ported - its
    //    literal readings nullify adaptive-k entirely (given our capture gates),
    //    which the paper demonstrably retains; mapping needs the Enhanced paper's
    //    own formulation (recorded in Theia/PLAN.md gap 1). The reference's
    //    invalid-value guards (isJacobianInvalid / isfinite) are already present
    //    at the tail (reconnectionJacobianValid + isfinite + positivity).
    // Opacity-gate mixture at MY primary (same convention as k=2).
    const float primaryOpacity = saturate(primary.mat.opacityFlagsPad.x);
    if (randFloat(rng) < (1.0 - primaryOpacity)) {
        return false;
    }

    // ── N-hop prefix replay (Gap A stage 2b): walk the recorded hops x'_1 -> ... -> x'_{k-1}
    // in the source's hop directions. At kHopCapacity == 1 this replays exactly one hop and
    // every accumulator below collapses to the old single-hop expression, in the same float
    // operation order - so raising kMaxHybridK is the only thing that can change output.
    const uint hopCount = min(rec.kLevel - 1u, kHopCapacity);
    if (hopCount == 0u) {
        return false; // kLevel >= 2 is guarded above and kHopCapacity >= 1, so unreachable
    }
    TheiaTracer tracer;
    SurfaceHit hopFrom = primary;      // origin surface of the hop being replayed
    SurfaceHit surf2 = primary;        // last replayed surface = connection origin below
    float3 wHop = 1.0.xxx;             // prod_j of the target-side hop weights
    float jacHopNum = 1.0;             // prod_j (pdfY_j * geomGTarget_j)
    float jacHopDen = 1.0;             // prod_j (hopPdf_j * hopGSource_j)
    float footprintHop = 1.0e30;       // min_j 1/(hopPdf_j * hopGSource_j)
    float minHopDist2 = 1.0e30;        // min_j |hop j|^2 - coincident-vertex guard
    for (uint j = 0u; j < hopCount; ++j) {
        const float3 hopDir_j = normalize(rec.hopDir[j]);
        const float3 hopOrigin_j = surfaceContinuationOrigin(hopFrom.position, hopFrom.geoNormal, hopDir_j, false);
        GiHit hj = traceClosestHit(hopOrigin_j, hopDir_j, kInf, 0.0);
        if (!hj.hit) {
            return false;
        }
        SurfaceHit surfJ = makeSurfaceHit(hj, -hopDir_j);
        // Per-hop eligibility: the same two gates the single-hop code applied, now at every
        // replayed vertex (roughness guard + the prefix far-field test).
        if (saturate(surfJ.mat.specularRoughAnisoIor.x) < 0.2) {
            return false;
        }
        const float dHop_j = dot(hj.worldPos - hopFrom.position, hj.worldPos - hopFrom.position);
        if (dHop_j < 0.1F * 0.1F) {   // d_min = nearFieldDistance (Params.slang), squared
            return false;
        }
        // Target-side weight of this hop, evaluated at its ORIGIN surface toward hopDir_j.
        const float pdfY_j = max(pdfBSDF(hopFrom.mat, hopFrom.wo, hopDir_j,
            hopFrom.normal, hopFrom.T, hopFrom.B, hopFrom.coatN, hopFrom.coatT, hopFrom.coatB,
            hopFrom.backface, hopFrom.meshNormal, hopFrom.geoNormal), 1.0e-10);
        const float3 f_j = evalBSDF(hopFrom.mat, hopFrom.wo, hopDir_j,
            hopFrom.normal, hopFrom.T, hopFrom.B, hopFrom.coatN, hopFrom.coatT, hopFrom.coatB,
            hopFrom.backface, false, -1, hopFrom.meshNormal, hopFrom.geoNormal);
        wHop *= f_j * max(dot(hopDir_j, hopFrom.normal), 0.0) / pdfY_j;
        // Telescoping terms for THIS hop: destination geometry over source density.
        jacHopNum *= pdfY_j * (max(dot(hj.shadingNormal, -hopDir_j), 0.0) / max(dHop_j, 1.0e-12));
        jacHopDen *= rec.hopPdf[j] * rec.hopGSource[j];
        footprintHop = min(footprintHop, 1.0 / max(rec.hopPdf[j] * rec.hopGSource[j], 1.0e-20));
        minHopDist2 = min(minHopDist2, rec.hopDist2[j]);
        hopFrom = surfJ;   // the next hop starts here
        surf2 = surfJ;     // the connection origin is the LAST replayed surface
    }

    // ── Rebuild x_k's surface (same as k=2). ──
    // A material that projects its maps needs the object-space data the record does not carry: x_k
    // would be rebuilt without it, so the shift falls back to the full replay.
    if (materials[rec.xkMaterialIdx].fuzzRoughPad.z != 0.0) return false;
    GiHit hK;
    hK.hit = true;
    hK.materialIdx = rec.xkMaterialIdx;
    hK.worldPos = rec.xkPos;
    hK.shadingNormal = rec.xkNormal;
    hK.geoNormal = rec.xkGeoNormal;
    hK.uv = rec.xkUv;
    hK.tangent = rec.xkTangent;
    hK.dist = 0.0;
    // The record carries no object-space data: a material whose maps project would resolve NaN
    // below, so it takes the full replay shift instead (the guard above).
    hK.objectPosition = asfloat(0x7FC00000u).xxx;
    hK.objectNormal = asfloat(0x7FC00000u).xxx;
    const float3 toXk = rec.xkPos - surf2.position;
        const float distXk = max(length(toXk), 1.0e-6);
        // Paper: "Shift invertibility is checked when connecting from y_{k-1} to x_k." The
        // reference implements the connection-time half of that as a near-field rejection in
        // computeShiftedIntegrandReconnection - `if (!isFarField) return 0.f` - on the SHIFTED
        // edge ||x_k - y_{k-1}||, which is distinct from the selection criterion on the BASE
        // edge ||x_k - x_{k-1}||. It is also gated on the Hybrid shift there (`&& useHybridShift`),
        // so it belongs to this shift only. Rejecting falls back to the unbiased replay.
        if (distXk < 0.1F) {
            return false;   // d_min = nearFieldDistance (Params.slang)
        }
    const float3 wp = toXk / distXk;  // connection direction x'_2 → x_k
    const float3 woK = -wp;           // x_k's outgoing toward x'_2
    const SurfaceHit surfK = makeSurfaceHit(hK, woK);
    if (hasPositiveFrontFaceEmission(surfK.mat, woK, surfK.geoNormal)) {
        return false; // same EDF ownership rule as k=2: fall back to complete replay
    }

    // ── Footprint criteria (Eq. 5, k=3 form): all three source-side footprints must
    // reach the primary footprint scaled by c/100. Inverse test skipped for diffuse/emissive. ──
    const float3 toCamN = normalize(primary.position - cameraPos.xyz);
    const float distCam2 = max(dot(primary.position - cameraPos.xyz, primary.position - cameraPos.xyz), 1.0e-6);
    const float rPri2 = distCam2 * max(dot(primary.normal, -toCamN), 0.0) * (1.0 / (4.0 * kPi));
    const float footprint1 = footprintHop;   // min over hops (Gap A); == old single hop
    const float footprint2 = 1.0 / max(rec.pdfInK * rec.geomGInKSource, 1.0e-20);       // reconnection edge
    const float footprint3 = 1.0 / max(rec.pdfOmegaK * rec.geomGInKReverse, 1.0e-20);   // continuation
    const float roughK = saturate(surfK.mat.specularRoughAnisoIor.x);
    const float emisK = maxComp(max(surfK.mat.emissionColorLum.xyz, 0.0.xxx) *
                                max(surfK.mat.emissionColorLum.w, 0.0));
    const bool skipInverse = (roughK >= 0.5) || (emisK > 0.0);
    const float footprint = skipInverse ? min(footprint1, footprint2)
                                        : min(footprint1, min(footprint2, footprint3));
    if (footprint < 2.0e-4 * rPri2) {
        return false;
    }

    // ── Connection visibility x'_2 → x_k (C14 transmittance-aware). ──
    const float3 shadowOrigin = surfaceShadowOrigin(surf2, wp);
    const float vis = tracer.traceTransmittance(shadowOrigin, wp, max(distXk - 2.0 * kRayEpsilon, 0.0));
    if (vis <= 0.0) {
        return false;
    }


    // ── Target-side reconnection-edge weight at x'_2 (direction ω_2 → x_k). ──
    const float pdfY2 = max(pdfBSDF(surf2.mat, surf2.wo, wp,
        surf2.normal, surf2.T, surf2.B, surf2.coatN, surf2.coatT, surf2.coatB, surf2.backface,
        surf2.meshNormal, surf2.geoNormal), 1.0e-10);
    const float3 f2 = evalBSDF(surf2.mat, surf2.wo, wp,
        surf2.normal, surf2.T, surf2.B, surf2.coatN, surf2.coatT, surf2.coatB, surf2.backface,
        false, -1, surf2.meshNormal, surf2.geoNormal);
    const float3 wEdge = f2 * max(dot(wp, surf2.normal), 0.0) / pdfY2;

    // ── x_k's vertex sum (NEE + continuation) — identical to k=2, split by technique. ──
    // As in tryReconnectionShift: a path ending at x_k (k = d, the NEE events) carries no
    // continuation-density ratio (paper Eq. 2: p^x_k(ω_k) "is replaced with 1 for k = d"),
    // while the continuation past x_k carries p^y_k(ω_k)/p^x_k(ω_k).
    float3 vertexNee = 0.0.xxx;
    float3 vertexCont = 0.0.xxx;
    if (rec.tri.valid != 0u) {
        const float3 fTri = evalBSDF(surfK.mat, woK, rec.tri.wi,
            surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
            false, -1, surfK.meshNormal, surfK.geoNormal);
        vertexNee += fTri * rec.tri.raw;
    }
    if (rec.env.valid != 0u) {
        const float3 fEnv = evalBSDF(surfK.mat, woK, rec.env.wi,
            surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
            false, -1, surfK.meshNormal, surfK.geoNormal);
        float misW = 1.0;
        if (envImportanceWidth > 0u && envImportanceHeight > 0u) {
            const float bsdfPdfK = pdfBSDF(surfK.mat, woK, rec.env.wi,
                surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
                surfK.meshNormal, surfK.geoNormal);
            misW = rec.env.srcPdf / max(rec.env.srcPdf + bsdfPdfK, 1.0e-6);
        }
        vertexNee += fEnv * rec.env.raw * misW;
    }
    // GI-PG: mixed density for x_k's continuation edge (the walk sampled it from
    // the one-sample-MIS mixture — re-evaluating with the raw BSDF pdf would skew
    // the reconnection Jacobian and the suffix-weight MIS).
    const float pdfYk = max(pdfBSDF(surfK.mat, woK, rec.omegaK,
        surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
        surfK.meshNormal, surfK.geoNormal), 1.0e-10);
    const float3 fK = evalBSDF(surfK.mat, woK, rec.omegaK,
        surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
        false, -1, surfK.meshNormal, surfK.geoNormal);
    const float3 wCont = fK * max(dot(rec.omegaK, surfK.normal), 0.0) / pdfYk;
    vertexCont += wCont * rec.suffixRadiance;

    // ── GRIS telescoping Jacobian (Eq. 2, k=3): target/source ratio over hop + edge + cont. ──
    // G-target terms computed at shift time (destination cosine / dist², same measure).
    // Technique split as in k=2: the k = d (NEE) terms take jacEnd, the continuation past
    // x_k takes jacCont carrying p^y_k(ω_k)/p^x_k(ω_k) (paper Eq. 2, k = d ⇒ p^x_k ≡ 1).
    const float geomGTargetEdge = max(dot(surfK.normal, woK), 0.0) / max(distXk * distXk, 1.0e-12);
    // Gap A: products over ALL replayed hops (single hop => identical to the old
    // `pdfEdgeIn * hopGSource[0]` and `pdfY1 * geomGTargetHop`, same operand order).
    const float jacEndDenom = jacHopDen * rec.pdfInK * rec.geomGInKSource;
    const float jacEnd = (jacHopNum * pdfY2 * geomGTargetEdge) / max(jacEndDenom, 1.0e-20);

    const float jacCont = jacEnd * pdfYk / max(rec.pdfOmegaK, 1.0e-20);
    // Reject (not clamp) on degenerate Jacobian inputs — see reconnectionJacobianValid.
    if (!reconnectionJacobianValid(jacEnd, jacEndDenom, minHopDist2)) {
        return false;
    }
    if (!reconnectionJacobianValid(jacCont, rec.pdfOmegaK, rec.dist2InK)) {
        return false;
    }

    float3 value = (wHop * wEdge * vis) * (vertexNee * jacEnd + vertexCont * jacCont) * exposure;
    if (!all(isfinite(value)) || any(isnan(value))) {
        return false;
    }
    gShift = max(value, 0.0.xxx);
    if (fireflyClampEnabled != 0u) {
        const float avg = (gShift.x + gShift.y + gShift.z) * (1.0 / 3.0);
        if (avg > adaptiveClamp) {
            gShift *= adaptiveClamp / avg;
        }
    }
    return maxComp(gShift) > 0.0;
}

// ── GI-ENH §6.2.3: forced NEE light reconnection. ─────────────────────────────
// When the full reconnection shift (k=2/k=3) fails but the neighbour's NEE event
// fired at x_k, reconnect to x_k and use ONLY the NEE contribution — no suffix
// continuation needed. Higher eligibility than the full shift (no suffix requirement).
// Per the paper: "force reconnection to such vertices if no earlier reconnection
// is found — removes light sampling from random replay." The MIS weights correct
// for any variance increase (surfaces are typically glossy).
bool tryForcedNEEReconnection(SurfaceHit primary, PathReservoir neighbor, float adaptiveClamp,
                               inout RngState rng, out float3 gShift) {
    gShift = 0.0.xxx;
    const ReconnectionCapture rec = neighbor.rec;
    // Eligibility: at least one NEE event fired, opaque x_k.
    if ((rec.tri.valid == 0u && rec.env.valid == 0u) || rec.opacityXk < 1.0) {
        return false;
    }
    // Opacity-gate mixture at MY primary.
    const float primaryOpacity = saturate(primary.mat.opacityFlagsPad.x);
    if (randFloat(rng) < (1.0 - primaryOpacity)) {
        return false;
    }

    // Rebuild x_k's surface.
    // A material that projects its maps needs the object-space data the record does not carry: x_k
    // would be rebuilt without it, so the shift falls back to the full replay.
    if (materials[rec.xkMaterialIdx].fuzzRoughPad.z != 0.0) return false;
    GiHit hK;
    hK.hit = true;
    hK.materialIdx = rec.xkMaterialIdx;
    hK.worldPos = rec.xkPos;
    hK.shadingNormal = rec.xkNormal;
    hK.geoNormal = rec.xkGeoNormal;
    hK.uv = rec.xkUv;
    hK.tangent = rec.xkTangent;
    hK.dist = 0.0;
    // The record carries no object-space data: a material whose maps project would resolve NaN
    // below, so it takes the full replay shift instead (the guard above).
    hK.objectPosition = asfloat(0x7FC00000u).xxx;
    hK.objectNormal = asfloat(0x7FC00000u).xxx;
    const float3 toXk = rec.xkPos - primary.position;
    const float distXk = max(length(toXk), 1.0e-6);
    const float3 wp = toXk / distXk;
    const float3 woK = -wp;
    const SurfaceHit surfK = makeSurfaceHit(hK, woK);

    // Connection visibility.
    TheiaTracer tracer;
    const float3 shadowOrigin = surfaceShadowOrigin(primary, wp);
    const float vis = tracer.traceTransmittance(shadowOrigin, wp, max(distXk - 2.0 * kRayEpsilon, 0.0));
    if (vis <= 0.0) {
        return false;
    }

    // Target-side primary-edge weight.
    const float pdfY1 = max(pdfBSDF(primary.mat, primary.wo, wp,
        primary.normal, primary.T, primary.B, primary.coatN, primary.coatT, primary.coatB, primary.backface,
        primary.meshNormal, primary.geoNormal), 1.0e-10);
    const float3 f1 = evalBSDF(primary.mat, primary.wo, wp,
        primary.normal, primary.T, primary.B, primary.coatN, primary.coatT, primary.coatB, primary.backface,
        false, -1, primary.meshNormal, primary.geoNormal);
    const float3 w1 = f1 * max(dot(wp, primary.normal), 0.0) / pdfY1;

    // NEE vertex sum at x_k (no suffix continuation).
    float3 vertexSum = 0.0.xxx;
    if (rec.tri.valid != 0u) {
        const float3 fTri = evalBSDF(surfK.mat, woK, rec.tri.wi,
            surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
            false, -1, surfK.meshNormal, surfK.geoNormal);
        vertexSum += fTri * rec.tri.raw;
    }
    if (rec.env.valid != 0u) {
        const float3 fEnv = evalBSDF(surfK.mat, woK, rec.env.wi,
            surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
            false, -1, surfK.meshNormal, surfK.geoNormal);
        float misW = 1.0;
        if (envImportanceWidth > 0u && envImportanceHeight > 0u) {
            const float bsdfPdfK = pdfBSDF(surfK.mat, woK, rec.env.wi,
                surfK.normal, surfK.T, surfK.B, surfK.coatN, surfK.coatT, surfK.coatB, surfK.backface,
                surfK.meshNormal, surfK.geoNormal);
            misW = rec.env.srcPdf / max(rec.env.srcPdf + bsdfPdfK, 1.0e-6);
        }
        vertexSum += fEnv * rec.env.raw * misW;
    }

    // Simplified Jacobian (NEE-only, no continuation term).
    const float geomGTarget = max(dot(surfK.normal, woK), 0.0) / max(distXk * distXk, 1.0e-12);
    const float jacDenom = rec.pdfEdgeIn * rec.geomGSource;
    const float jac = (pdfY1 * geomGTarget) / max(jacDenom, 1.0e-20);
    // Reject (not clamp) on degenerate Jacobian inputs — see reconnectionJacobianValid.
    if (!reconnectionJacobianValid(jac, jacDenom, rec.dist2X1Xk)) {
        return false;
    }

    float3 value = (w1 * vis) * vertexSum * jac * exposure;
    if (!all(isfinite(value)) || any(isnan(value))) {
        return false;
    }
    gShift = max(value, 0.0.xxx);
    if (fireflyClampEnabled != 0u) {
        const float avg = (gShift.x + gShift.y + gShift.z) * (1.0 / 3.0);
        if (avg > adaptiveClamp) {
            gShift *= adaptiveClamp / avg;
        }
    }
    return maxComp(gShift) > 0.0;
}

void restirPtEmit(SurfaceHit primary, uint2 px, float adaptiveClamp, inout RngState rng) {
    const uint pixelIdx = px.y * screenWidth + px.x;

    PtEmitParams emitState;
    emitState.localG  = float4(0.0.xxx, 0.0);
    emitState.gShift0 = float4(0.0.xxx, 0.0);
    emitState.gShift1 = float4(0.0.xxx, 0.0);
    emitState.gShift2 = float4(0.0.xxx, 0.0);
    emitState.off0    = int4(0, 0, 0, 0);
    emitState.off1    = int4(0, 0, 0, 0);
    emitState.off2    = int4(0, 0, 0, 0);
    emitState.misc    = uint4(0u, asuint(adaptiveClamp), 1u, 0u); // z = ptActive

    // ── Local candidates — stored UNMERGED for next frame's spatial reuse. ──
    PathReservoir rLocal = makeEmptyPathReservoir();
    {
        const RngState candSeed = pathCandidateSeed(px, 0u);
        float3 g;
        ReconnectionCapture recL = makeEmptyReconnectionCapture();
        bool localHoldout = false;
        const bool valid =
            traceGiPathCandidate(primary, candSeed, adaptiveClamp, g, recL, localHoldout);
        if (localHoldout) {
            emitState.misc.w = 1u; // explicit primary-holdout metadata, independent of radiance
        }
        float3 shadeScratch = 0.0.xxx; // the merge coin lives in restirPtComplete's dedicated stream now
        pathReservoirUpdate(rLocal, candSeed, g, valid, shadeScratch, recL, rng);
        // Unbiased weight of the local reservoir (neighbours merge with w = p̂·W·M).
        const float pHatL = restirTargetLuma(rLocal.g);
        rLocal.W = (rLocal.M > 0u && pHatL > 0.0)
            ? rLocal.w_sum / max(float(rLocal.M) * pHatL, 1.0e-10) : 0.0;
        emitState.localG = float4(g, valid ? 1.0 : 0.0);
    }
    t_pathReservoirsCur[pixelIdx] = rLocal;

    // ── Spatial reuse: gate neighbours, attempt shifts inline, emit replay jobs. ──
    if (restirDiSpatial != 0u) {
        const float kSpatialRadius   = 32.0;
        const float kPosThresholdRel = 0.01;
        const float kNormalThreshold = 0.98;

        const float3 curWorldPos = t_giBuffer.Load(int3(int(px.x), int(px.y), 0)).xyz;
        const float3 curViewN    = t_gbuffer.Load(int3(int(px.x), int(px.y), 0)).xyz * 2.0 - 1.0;
        const float  viewDist    = length(curWorldPos - cameraPos.xyz);
        const float  posThresh   = max(viewDist * kPosThresholdRel, 1.0e-3);

        // Duplication map (GI2.5): skip a neighbour whose selected candidate was
        // already merged from a different neighbour (same replay token).
        uint seenHashes[4]; // 1 (own) + up to 3 neighbours
        seenHashes[0] = rLocal.candidateHash;
        uint seenCount = 1u;

        for (uint n = 0u; n < kPathSpatialNeighbors; ++n) {
            // GI-CG (CGNS): score K disk candidates against MY primary (position
            // falloff scaled by camera distance + normal^β) and A-Chao-pick one
            // per slot — replaces the former pairing/uniform-offset choice.
            const int2 off = cgnsSelectNeighbor(px, curWorldPos, curViewN, viewDist, kSpatialRadius, n);
            if (n == 0u)      emitState.off0 = int4(off.x, off.y, 0, 0);
            else if (n == 1u) emitState.off1 = int4(off.x, off.y, 0, 0);
            else              emitState.off2 = int4(off.x, off.y, 0, 0);

            const int2 nCoord = int2(int(px.x) + off.x, int(px.y) + off.y);
            if (nCoord.x < 0 || nCoord.y < 0 ||
                nCoord.x >= int(screenWidth) || nCoord.y >= int(screenHeight)) {
                continue; // decision stays kPtSlotSkip
            }
            const float3 nWorldPos = t_giBuffer.Load(int3(nCoord.x, nCoord.y, 0)).xyz;
            const float3 nViewN    = t_gbuffer.Load(int3(nCoord.x, nCoord.y, 0)).xyz * 2.0 - 1.0;
            if (length(curWorldPos - nWorldPos) > posThresh) continue;
            if (dot(curViewN, nViewN) < kNormalThreshold) continue;

            PathReservoir neighbor = t_pathReservoirsPrev[uint(nCoord.y) * screenWidth + uint(nCoord.x)];
            if (neighbor.M == 0u) continue;
            if (neighbor.W == 0.0) {
                // Empty local reservoir (dark walk): counts as a candidate attempt
                // but carries no sample — no replay walk needed.
                emitState.misc.x |= kPtSlotEmptyW << (2u * n);
                continue;
            }
            bool duplicate = false;
            for (uint h = 0u; h < seenCount; ++h) {
                if (seenHashes[h] == neighbor.candidateHash) { duplicate = true; break; }
            }
            if (duplicate) continue;
            if (seenCount < 4u) seenHashes[seenCount++] = neighbor.candidateHash;

            float3 gShift = 0.0.xxx;
            bool vShift = false;
            if (reconnectShiftEnabled != 0u) {
            // Dispatch on the CAPTURED k (neighbor.rec.kLevel), not on the mask bits. The
            // mask selects the MODE (how x_k is chosen); the record's kLevel selects which
            // shift body handles it - mirroring the reference, whose single
            // computeShiftedIntegrandReconnection serves any rcVertexLength. Gating the
            // body by mask made Hybrid mode unable to use the k=2 shift when its own
            // criteria selected a k=2 capture, silently degrading it to replay.
            if (reconnectShiftEnabled != 0u) {
                if (neighbor.rec.kLevel == 1u) {
                    vShift = tryReconnectionShift(primary, neighbor, adaptiveClamp, rng, gShift);
            } else if (neighbor.rec.kLevel == 2u ||
                       (neighbor.rec.kLevel >= 3u && (reconnectShiftEnabled & 4u) != 0u)) {
                    vShift = tryReconnectionShiftK3(primary, neighbor, adaptiveClamp, rng, gShift);
                }
            }
            }
            // Paper-faithful resampling (Zeltner §3 / Lin §6): shift OR replay.
            // No pairwise MIS averaging — the paper uses one technique per candidate.
            // Variance reduction comes from footprint criteria + k≥3 hit rate.
            if (vShift && reconnectShiftEnabled != 0u) {
                emitState.misc.x |= kPtSlotShift << (2u * n);
                if (n == 0u)      emitState.gShift0 = float4(gShift, 1.0);
                else if (n == 1u) emitState.gShift1 = float4(gShift, 1.0);
                else              emitState.gShift2 = float4(gShift, 1.0);
            } else {
                emitState.misc.x |= kPtSlotReplay << (2u * n);
                // Compacted replay job: the walk runs uniformly in replayMain.
                uint recordSlot = 0u;
                InterlockedAdd(t_replayCount[4u], 1u, recordSlot);
                t_replayRecords[recordSlot] = pixelIdx * kPathSpatialNeighbors + n;
                const uint neededGroups = (recordSlot + 1u + 63u) >> 6u;
                // vkCmdDispatchIndirect reads VkDispatchIndirectCommand {x, y, z}
                // from words 0-2: group count covers the live records, y/z = 1.
                InterlockedMax(t_replayCount[0u], neededGroups); // dispatch x
                t_replayCount[1u] = 1u; // y (benign same-value race)
                t_replayCount[2u] = 1u; // z
            }
        }
    }
    t_ptParams[pixelIdx] = emitState;
}

// The per-pixel thin-lens primary ray, reconstructed from the raster record with the same
// deterministic disk sample the forward pass used. Haze and the primary surface share it.
ThinLensPrimaryRay pixelPrimaryRay(int3 loadCoord) {
    const float3 worldPos = t_giBuffer.Load(loadCoord).xyz;
    const float3 pinDirection = normalize(worldPos - cameraPos.xyz);
    RngState lensSeed = composeRngSeed(uint2(loadCoord.xy), frameSampleIndex, 0xD0F0u, rngBaseSeed);
    return makeThinLensPrimaryRay(
        cameraPos.xyz, pinDirection, normalize(view[0].xyz), normalize(view[1].xyz),
        lensParams.lensRadius, lensParams.focusDistance, sampleDisk(randFloat2(lensSeed)));
}

bool rasterPrimaryMatte(int3 loadCoord) {
    const uint instancePlus1 = asuint(t_giBuffer.Load(loadCoord).w);
    return instancePlus1 != 0u &&
           (instances[instancePlus1 - 1u].flags & kInstanceFlagMatte) != 0u;
}

// Primary-surface reconstruction shared by the emit stage (main) and the
// uniform replay pass: camera-ray re-trace to the recorded world position with
// the view-space G-buffer-normal fallback (transparent pixels). Returns false
// when the pixel has no usable primary (background, visibility miss without a
// usable normal, non-finite material). Deterministic —
// both stages construct identical SurfaceHits.
bool buildPrimarySurface(uint2 px, out GiHit primaryHit, out SurfaceHit primary, out bool primaryHitValid) {
    primaryHit = {};
    primary = {};
    primaryHitValid = false;
    const int3 loadCoord = int3(int(px.x), int(px.y), 0);

    const float4 giSample = t_giBuffer.Load(loadCoord);
    // w = asfloat(instanceIdx+1): 0 means background / sky (A1b: changed from materialIdx+1).
    const uint instIdxPlus1 = asuint(giSample.w);
    if (instIdxPlus1 == 0u) {
        return false; // background / non-geometry pixel (and transparent pixels keep the sentinel)
    }
    const uint primaryInstIdx = instIdxPlus1 - 1u;
    // Derive the material index from the instance table — the ray-query primary hit
    // below will use its own instIdx, but the fallback path needs this as a best-guess.
    const uint materialIdx = instances[primaryInstIdx].materialIndex;
    const float3 worldPos = giSample.xyz;

    // Reconstruct the primary surface by re-tracing the camera ray to the recorded world
    // position; this works for opaque AND transparent (glass) pixels alike. The view-space
    // G-buffer normal is only needed as a fallback when the re-trace misses (e.g. the
    // transparent pass does not write the normal G-buffer), so it is computed lazily below.
    const ThinLensPrimaryRay primaryRay = pixelPrimaryRay(loadCoord);
    primaryHit = traceClosestHit(primaryRay.origin, primaryRay.direction, kInf, kRayEpsilon);
    // Trust the re-traced closest hit as the authoritative nearest surface. The rasterized
    // G-buffer materialIdx is draw-order dependent for transparent geometry (depth-write
    // disabled), so overlapping transparent surfaces can record the farther one; the inline
    // ray query is order-independent and always returns the geometrically nearest surface.
    // Matches industry practice (Q2RTX reflect_refract, PowerVR HybridTransparency, SEED
    // "Hybrid Rendering for Real-Time Ray Tracing" RTG ch.25). The matIdxPlus1==0 sentinel
    // check above already handles background pixels; for non-background, the re-trace wins.
    primaryHitValid = primaryHit.hit;
    const float3 primaryWorldPos = primaryHitValid ? primaryHit.worldPos : worldPos;

    const float3 wo = normalize(primaryRay.origin - primaryWorldPos);
    if (primaryHitValid) {
        primary = makeSurfaceHit(primaryHit, wo);
    } else {
        // Fallback: reconstruct the shading normal from the view-space G-buffer normal.
        // viewN = mul(viewRot, N) in the forward pass (R_cpu·N = N_view, column-vector form).
        // The inverse for an orthonormal rotation is mul(viewN, viewRot) (row-vector form;
        // computes R_cpu^T·viewN = N_world). When the normal G-buffer is unavailable
        // (zero, e.g. a transparent pixel against the sky), there is nothing to reconstruct
        // here → skip the pixel.
        const float3 viewN = t_gbuffer.Load(loadCoord).xyz * 2.0 - 1.0;
        const float3x3 viewRot = float3x3(view[0].xyz, view[1].xyz, view[2].xyz);
        float3 worldN = mul(viewN, viewRot);
        if (dot(worldN, worldN) < 1.0e-8) {
            return false;
        }
        worldN = normalize(worldN);
        GpuMaterial mat = materials[materialIdx];
        // Guard against a materialIdx that indexes uninitialized / garbage material data in
        // the GI compute's descriptor set: a non-finite material would feed NaN/Inf straight
        // into the BSDF eval, ahead of the downstream isfinite() guards.
        if (!all(isfinite(mat.baseColorWeight.xyz)) || !all(isfinite(mat.emissionColorLum.xyz))) {
            return false;
        }
        if (dot(worldN, wo) < 0.0) {
            worldN = -worldN;
        }
        const float3x3 tbn = buildTBN(worldN);
        primary.position = primaryWorldPos;
        primary.shadowPos = primaryWorldPos;
        primary.normal = worldN;
        primary.geoNormal = worldN;
        primary.T = tbn[0];
        primary.B = tbn[1];
        primary.coatN = worldN;
        primary.coatT = tbn[0];
        primary.coatB = tbn[1];
        primary.backface = false; // G-buffer fallback: rasterized camera-facing surface
        primary.mat = mat;
        primary.wo = wo;
        primary.matte = (instances[primaryInstIdx].flags & kInstanceFlagMatte) != 0u;
    }
    return true;
}

// Kernel-3 stage (combineMain): re-merge every candidate per pixel in the
// ORIGINAL neighbour order — shift results from the emit stage, replay results
// from the compacted replay pass — so the estimator sequence is preserved
// exactly. The merge acceptance coin uses a DEDICATED per-pixel RNG stream
// (magic 0xC7): independent uniform stream, unbiased; the loop stream's draws
// (offsets, shift internals) stay in the emit stage and are not replayed.
float4 restirPtComplete(uint2 px, out bool matteHoldout) {
    const uint pixelIdx = px.y * screenWidth + px.x;
    const PtEmitParams emit = t_ptParams[pixelIdx];
    matteHoldout = emit.misc.w != 0u;
    const float adaptiveClamp = asfloat(emit.misc.y);

    RngState mergeRng = composeRngSeed(px, frameSampleIndex, 0xC7u, rngBaseSeed);
    PathReservoir r = makeEmptyPathReservoir();
    float3 shadeSum = 0.0.xxx; // GI-ENH §6.3: vector-valued resampling weights (RGB)

    // Local candidate: reservoir (incl. selected rec) is stored by the emit
    // stage; the update re-runs against the dedicated stream.
    const PathReservoir rLocal = t_pathReservoirsCur[pixelIdx];
    pathReservoirUpdate(r, pathCandidateSeed(px, 0u), emit.localG.xyz, emit.localG.w > 0.0,
                        shadeSum, rLocal.rec, mergeRng);
    // Unbiased weight of the local reservoir (neighbours merge with w = p̂·W·M).
    {
        const float pHatL = restirTargetLuma(rLocal.g);
        r.W = (r.M > 0u && pHatL > 0.0)
            ? r.w_sum / max(float(r.M) * pHatL, 1.0e-10) : 0.0;
    }

    if (restirDiSpatial != 0u) {
        const float kPosThresholdRel = 0.01;
        const float kNormalThreshold = 0.98;

        const float3 curWorldPos = t_giBuffer.Load(int3(int(px.x), int(px.y), 0)).xyz;
        const float3 curViewN    = t_gbuffer.Load(int3(int(px.x), int(px.y), 0)).xyz * 2.0 - 1.0;
        const float  viewDist    = length(curWorldPos - cameraPos.xyz);
        const float  posThresh   = max(viewDist * kPosThresholdRel, 1.0e-3);

        uint seenHashes[4]; // 1 (own) + up to 3 neighbours — same bookkeeping order as the emit stage
        seenHashes[0] = rLocal.candidateHash;
        uint seenCount = 1u;

        int2 offs[3] = {emit.off0.xy, emit.off1.xy, emit.off2.xy};
        for (uint n = 0u; n < kPathSpatialNeighbors; ++n) {
            const uint decision = (emit.misc.x >> (2u * n)) & 3u;
            if (decision == kPtSlotSkip) continue;
            const int2 nCoord = int2(int(px.x) + offs[n].x, int(px.y) + offs[n].y);
            PathReservoir neighbor = t_pathReservoirsPrev[uint(nCoord.y) * screenWidth + uint(nCoord.x)];
            if (decision == kPtSlotEmptyW) {
                r.M += neighbor.M;
                continue;
            }
            if (seenCount < 4u) seenHashes[seenCount++] = neighbor.candidateHash;

            float3 gN;
            bool vn;
            if (decision == kPtSlotShift) {
                gN = (n == 0u) ? emit.gShift0.xyz : (n == 1u) ? emit.gShift1.xyz : emit.gShift2.xyz;
                vn = true;
            } else {
                const float4 replayed = t_replayResults[pixelIdx * kPathSpatialNeighbors + n];
                gN = replayed.xyz;
                vn = replayed.w > 0.0;
                matteHoldout = matteHoldout || replayed.w == 2.0;
            }
            pathReservoirCombine(r, neighbor, gN, vn, shadeSum, mergeRng);
        }
    }

    // ── Final shade: GI-ENH §6.3 vector-valued resampling weights. ──────────
    // Every merged candidate is FULLY evaluated at this surface (the replay is a
    // complete walk), so the WRS selection among candidates is pure variance:
    // `g_sel · W` and `Σ_j g_j·s_j / M` (s_j = w_j/p̂_j — 1 for local candidates,
    // W_src·M_src for merged sources) have IDENTICAL conditional expectation, the
    // latter being the exact marginalisation over the selection ("accumulate
    // Σ m_i·F(Y_i)·W_i·|J| as RGB" of the paper). Shade with the marginalised sum:
    // same estimator, strictly less variance, no per-candidate chroma decorrelation.
    float3 contribution = (r.M > 0u) ? (shadeSum / float(r.M)) : 0.0.xxx;
    if (!all(isfinite(contribution)) || any(isnan(contribution))) {
        contribution = 0.0.xxx;
    }
    if (fireflyClampEnabled != 0u) {
        // Hard firefly ceiling matching the DI reservoir / indirect path.
        contribution = clamp(contribution, 0.0.xxx, (adaptiveClamp * 3.0).xxx);
    }
    return float4(contribution, float(r.M));
}

// Kernel-2 entry (uniform replay pass over the compacted stream): every active
// thread runs one multi-bounce replay walk — no divergent branches. Results are
// keyed by (pixel, slot); stream order never enters a result.
[shader("compute")]
[numthreads(64, 1, 1)]
void replayMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= t_replayCount[4u]) {
        return; // guard: the indirect dispatch is group-granular over the live count
    }
    const uint packed = t_replayRecords[tid.x];
    const uint pixelIdx = packed / kPathSpatialNeighbors;
    const uint slot = packed % kPathSpatialNeighbors;
    const uint2 px = uint2(pixelIdx % screenWidth, pixelIdx / screenWidth);

    const PtEmitParams emit = t_ptParams[pixelIdx];
    const float adaptiveClamp = asfloat(emit.misc.y);

    // Rebuild this pixel's primary surface (deterministic camera-ray re-trace —
    // identical to the emit stage's construction).
    GiHit primaryHitUnused;
    bool primaryHitValid = false;
    SurfaceHit primary;
    if (!buildPrimarySurface(px, primaryHitUnused, primary, primaryHitValid)) {
        t_replayResults[pixelIdx * kPathSpatialNeighbors + slot] = float4(0.0.xxx, 0.0);
        return;
    }

    const int2 offs[3] = {emit.off0.xy, emit.off1.xy, emit.off2.xy};
    const int2 nCoord = int2(int(px.x) + offs[slot].x, int(px.y) + offs[slot].y);
    const PathReservoir neighbor = t_pathReservoirsPrev[uint(nCoord.y) * screenWidth + uint(nCoord.x)];

    float3 gN;
    ReconnectionCapture recNUnused = makeEmptyReconnectionCapture();
    bool replayHoldout = false;
    const bool vn = traceGiPathCandidateNoRR(primary, pathReplaySeed(neighbor.rngKey, neighbor.rngIndex),
                                             adaptiveClamp, gN, recNUnused, replayHoldout);
    // Replay metadata: 0 invalid, 1 valid, 2 valid/invalid primary holdout. The RGB estimate
    // remains separate; the completion pass must suppress haze and every previous contribution.
    t_replayResults[pixelIdx * kPathSpatialNeighbors + slot] = float4(gN, replayHoldout ? 2.0 : (vn ? 1.0 : 0.0));
}

// ── Distance haze (shaders/haze.slang) ───────────────────────────────────────
// The scene's [haze] lies between the camera and the surface a pixel shows.
// The GI stage owns the pixel's final radiance (the forward pass wrote direct
// light and emission into the same HDR texel), so the haze is composited here,
// once per pixel: main composites the sum of the terms it adds, and the
// path-reservoir term that combineMain adds later is attenuated by the same
// transmittance. The sky is the radiance at infinity and stays as drawn.
// Both kernels read the raster record of the pixel, so they see one surface.

/// The medium, from the push constants.
Haze sceneHaze() {
    return Haze(hazeDensity, hazeHeight);
}

/// Optical depth from the camera to the surface the pixel shows.
float pixelHazeDepth(int3 loadCoord) {
    return hazeOpticalDepth(sceneHaze(), pixelPrimaryRay(loadCoord).origin, t_giBuffer.Load(loadCoord).xyz);
}

/// The blurred sky in the direction of the pixel's camera ray: the light the
/// haze scatters into the pixel. The HDR image holds exposed radiance, so the
/// sky carries the exposure. The blur is an angle, so the mip level is taken
/// from the width of the environment map (hazeSkyLod).
float3 pixelHazeSky(int3 loadCoord) {
    const float3 direction = pixelPrimaryRay(loadCoord).direction;
    uint envWidth = 0u;
    uint envHeight = 0u;
    t_envMap.GetDimensions(envWidth, envHeight);
    return exposure * envLuminanceScale *
           sampleEnvMapLatLongLevel(t_envMap, s_env, direction, hazeSkyLod(float(envWidth)),
                                    lensParams.environmentRotation);
}

/// A pixel's radiance seen through the haze; unchanged when the scene has none.
float3 hazePixel(float3 radiance, int3 loadCoord) {
    if (!hazeActive(sceneHaze())) {
        return radiance;
    }
    return hazeComposite(radiance, pixelHazeDepth(loadCoord), pixelHazeSky(loadCoord));
}

/// Adds @p added to what the forward pass wrote for the pixel, through the haze, and
/// stores @p alpha as the pixel's alpha. Every term the main kernel adds to a pixel
/// leaves through here, and the one term combineMain adds later through the haze's
/// transmittance; a term that takes neither road is too bright in a hazed scene.
void compositePixel(uint2 px, int3 loadCoord, float3 added, float alpha) {
    hdrImage[px] = float4(hazePixel(hdrImage[px].xyz + added, loadCoord), alpha);
}

/// A pixel that leaves the main kernel before any of its terms is added keeps what the
/// forward pass wrote, seen through the haze: the medium lies in front of that surface
/// too. Nothing is written for a scene without haze.
void hazeForwardRadiance(uint2 px, int3 loadCoord) {
    if (hazeActive(sceneHaze())) {
        compositePixel(px, loadCoord, 0.0.xxx, hdrImage[px].w);
    }
}

// Kernel-3 entry: per-pixel completion (combine + shade + HDR composite of the
// path-reservoir indirect term on top of the emit stage's partial composite).
[shader("compute")]
[numthreads(8, 8, 1)]
void combineMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= screenWidth || tid.y >= screenHeight) {
        return;
    }
    const uint2 px = tid.xy;
    const uint pixelIdx = px.y * screenWidth + px.x;
    if (t_ptParams[pixelIdx].misc.z == 0u) {
        return; // not a path-reservoir pixel (feature off / early-out in main)
    }
    bool matteHoldout = false;
    const float4 ptResult = restirPtComplete(px, matteHoldout);
    if (matteHoldout) {
        hdrImage[px] = 0.0.xxxx;
        return;
    }
    // GI2.7: M in alpha — the emit stage left the DI reservoir's M in alpha;
    // overwrite with the combined total exactly as the fused path did.
    // Distance haze: main composited the pixel's other terms with the haze, so
    // this term only loses what the medium extincts on the way.
    float3 hazedIndirect = ptResult.xyz;
    if (hazeActive(sceneHaze())) {
        hazedIndirect *= hazeTransmittance(pixelHazeDepth(int3(int(px.x), int(px.y), 0)));
    }
    hdrImage[px] = float4(hdrImage[px].xyz + hazedIndirect, hdrImage[px].w + ptResult.w);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= screenWidth || tid.y >= screenHeight) {
        return;
    }
    const uint2 px = tid.xy;
    initializeSmsPixel(px); // all slots, including pixel zero/background, get valid frozen metadata
    // The path-reservoir block of a pixel starts the frame as "no work"
    // (misc.z = 0). combineMain reads the block after this kernel, for every
    // pixel, and adds the stored candidates to the pixel. A pixel that leaves
    // this kernel early (background or visibility miss)
    // never reaches its emit stage, so without this line it kept the block of
    // a frame in which it showed geometry, and the light of a surface that is
    // no longer there was added to whatever the pixel shows now. The emit
    // stage sets the flag again when it runs.
    if (restirPtPathEnabled != 0u) {
        t_ptParams[px.y * screenWidth + px.x].misc.z = 0u;
    }
    const int3 loadCoord = int3(int(px.x), int(px.y), 0);
    // The sky is the radiance at infinity and stays as drawn. Every other pixel shows a
    // surface the forward pass shaded, and the haze lies in front of it whatever this
    // kernel can add to it.
    const bool background = asuint(t_giBuffer.Load(loadCoord).w) == 0u;

    // --- Primary surface (shared reconstruction with the replay pass — GI-ENH §6.2.2) ---
    GiHit primaryHit;
    bool primaryHitValid = false;
    SurfaceHit primary;
    if (!buildPrimarySurface(px, primaryHit, primary, primaryHitValid)) {
        // No surface to shade (no view-space normal to fall back on or a non-finite
        // material): the pixel keeps the forward pass's radiance.
        if (rasterPrimaryMatte(loadCoord)) {
            hdrImage[px] = 0.0.xxxx;
        } else if (!background) {
            hazeForwardRadiance(px, loadCoord);
        }
        return;
    }
    if (primary.matte) {
        // The forward raster writes black too. Clear it here before any SMS/ReSTIR/indirect work
        // so an opaque primary holdout cannot retain direct light or a previous frame's reservoir.
        hdrImage[px] = 0.0.xxxx;
        return;
    }
    if (smsEnabled!=0u && !primaryHitValid) { // no synthetic SMS/ownership domain on a visibility miss
        hazeForwardRadiance(px, loadCoord);
        return;
    }

    if (primaryHitValid) produceSmsReceiver(px,primaryHit,primary);

    // Primary emission remains owned by the forward pass. GI still evaluates this surface's
    // environment NEE and BSDF continuation: the OpenPBR EDF and BSDF coexist.

    // A3(b): variance-aware adaptive firefly clamp. When the A-SVGF gradient/variance guide is
    // bound, high local variance (genuine bright/complex region) relaxes the clamp while low
    // variance keeps the tight legacy threshold, suppressing isolated outliers. With
    // hasGradientVariance == 0 this reduces exactly to the legacy fixed kFireflyClampDisplay.
    float variance = 0.0;
    float adaptiveClamp = kFireflyClampDisplay;
    if (hasGradientVariance != 0u) {
        variance = t_gradientVariance.Load(loadCoord).g;
        // Higher local variance → allow higher values (genuine bright spot);
        // lower local variance → tighter clamp (isolated outlier).
        adaptiveClamp = kFireflyClampDisplay * max(1.0, 1.0 + variance * 20.0);
    }

    // c1: variance-guided adaptive sampling. Spend extra unbiased GI samples in high-variance
    // pixels (as flagged by the A-SVGF guide from prior frames — independent of this frame's
    // realizations, so the per-pixel average stays unbiased). Without the guide, maxSamples
    // collapses to 1 and the seed reduces to composeRngSeed(px, frameSampleIndex, ...): the
    // estimator is then bit-identical to the legacy single-sample path.
    const uint maxSamples = (hasGradientVariance != 0u) ? max(giAdaptiveMaxSamples, 1u) : 1u;
    uint sampleCount = 1u;
    if (maxSamples > 1u) {
        const float t = saturate(variance * kAdaptiveVarianceScale);
        sampleCount = 1u + uint(float(maxSamples - 1u) * t + 0.5);
    }

    // A4/GI2: direct lighting from emissive triangles at the primary vertex. Both the
    // legacy ReSTIR DI and the GI2 ReSTIR PT paths route through the SAME reservoir
    // (restirDiDirect) — PT absorbs DI per the sprint plan GI2 conflict resolution. The
    // reservoir does initial-candidate RIS + temporal reuse + spatial reuse (Phase 2),
    // computes the unbiased weight W, and traces ONE shadow ray. The forward pass skips
    // its emissive-derived rect lights for both paths (shared setRestirDiActive semantic).
    //    restirDiEnabled is set by GiPass when EITHER useRestirDi OR useRestirPt is true
    //    and the reservoir buffers are valid; restirDiSpatial is set when EITHER path
    //    requests spatial reuse. PT enables spatial reuse by default (Application.cpp).
    float3 restirDirect = 0.0.xxx;
    float  restirM = 0.0;  // GI2.7: reservoir effective sample count for the M-aware denoiser
    // GI2.6: reservoir runs for BOTH scene types. Emissive-lit scenes: reservoir handles
    // emissive-triangle direct only (v0.7.0 behaviour — env NEE stays in estimateGiSample
    // because the reservoir's single-shadow-ray scheme wastes candidates on occluded env
    // directions in enclosed scenes). IBL-only scenes: reservoir handles env direct
    // (giving it spatiotemporal reuse for the first time). The gate is the scene property
    // emissiveTriangleCount, evaluated inside restirDiDirect's candidate generation.
    if (restirDiEnabled != 0u && (emissiveTriangleCount > 0u || hasEnvMap != 0u)) {
        RngState restirSeed = composeRngSeed(px, frameSampleIndex, 0xA4u, rngBaseSeed);
        const float4 restirResult = restirDiDirect(primary, px, restirSeed);
        restirDirect = restirResult.xyz * exposure;
        restirM = restirResult.w;  // GI2.7: carry M via the HDR alpha channel
        if (!all(isfinite(restirDirect)) || any(isnan(restirDirect))) {
            restirDirect = 0.0.xxx;
        }
        // Hard firefly ceiling matching the indirect path (adaptiveClamp*3).
        if (fireflyClampEnabled != 0u) {
            restirDirect = clamp(restirDirect, 0.0.xxx, (adaptiveClamp * 3.0).xxx);
        }
    }

    // GI2 full PT: multi-bounce path reservoir owns the indirect walk. GI-ENH
    // §6.2.2: this is now the EMIT stage — neighbour gates + shift attempts run
    // here, replay jobs go to the compacted stream, and the per-pixel completion
    // (combine + shade + HDR composite of the PT term) runs in combineMain after
    // the uniform replay pass. The alpha channel leaves this kernel holding the
    // DI reservoir's M; combineMain adds the path reservoir's M.
    if (restirPtPathEnabled != 0u) {
        RngState pathSeed = composeRngSeed(px, frameSampleIndex, 0xB7u, rngBaseSeed);
        restirPtEmit(primary, px, adaptiveClamp, pathSeed);
        if (t_ptParams[px.y * screenWidth + px.x].misc.w != 0u) {
            hdrImage[px] = 0.0.xxxx;
            return;
        }
    }

    float3 sumIndirect = 0.0.xxx;
    float3 sumEnvNee = 0.0.xxx;
    for (uint s = 0u; s < sampleCount; ++s) {
        // Decorrelate each extra sample with a distinct Sobol' index. Reserving maxSamples
        // indices per frame keeps samples from overlapping across frames or within a pixel.
        RngState sampleSeed = composeRngSeed(px, frameSampleIndex * maxSamples + s, 0u, rngBaseSeed);
        if (restirPtPathEnabled != 0u) {
            // Path reservoir owns the multi-bounce walk; only primary env NEE remains.
            sumEnvNee += primaryEnvNeeOnly(primary, sampleSeed);
            continue;
        }
        float3 sampleIndirect;
        float3 sampleEnvNee;
        bool sampleMatteHoldout = false;
        const bool valid = estimateGiSample(primary, sampleSeed, adaptiveClamp, sampleIndirect, sampleEnvNee,
                                            sampleMatteHoldout);
        if (sampleMatteHoldout) {
            hdrImage[px] = 0.0.xxxx;
            return;
        }
        // Preserve legacy behaviour on the non-adaptive path: a single invalid sample leaves
        // the pixel's accumulated indirect value untouched. The direct term (ReSTIR DI or
        // ReSTIR PT — whichever ran above) is still composited so direct keeps converging
        // even when the GI bounce degenerates.
        if (maxSamples == 1u && !valid) {
            if (restirDirect.x != 0.0 || restirDirect.y != 0.0 || restirDirect.z != 0.0) {
                // GI2.7: M in alpha — OVERWRITE (not +=) so the forward pass's
                // indirectWeight doesn't pollute the M channel. RGB still adds to
                // the forward pass's base color via the read in the same expression.
                compositePixel(px, loadCoord, restirDirect, restirM);
            } else if (hazeActive(sceneHaze())) {
                // Nothing to add: only the haze lies over the forward pass's color.
                compositePixel(px, loadCoord, 0.0.xxx, hdrImage[px].w);
            }
            return;
        }
        // Invalid samples on the adaptive path contribute zero (degenerate/non-finite outcome).
        sumIndirect += sampleIndirect;
        sumEnvNee += sampleEnvNee;
    }

    const float invN = 1.0 / float(sampleCount);
    // GI2.7: M in alpha — OVERWRITE (not +=) so the forward pass's indirectWeight
    // doesn't pollute the M channel. RGB still adds to the forward pass's base color.
    // GI-ENH §6.2.2: this is the PARTIAL composite — the path-reservoir indirect
    // term and its M are added by combineMain (kept out of the alpha overwrite).
    // The distance haze covers everything this pixel shows.
    compositePixel(px, loadCoord, (sumIndirect + sumEnvNee) * invN + restirDirect, restirM);
}