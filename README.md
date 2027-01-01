# Theia

[![Build](https://github.com/McNopper/Theia/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/McNopper/Theia/actions/workflows/build.yml)

GPU-driven accumulation path-traced renderer for OpenPBR materials.

> *[Theia](https://en.wikipedia.org/wiki/Theia_(mythology)) — Titaness of heavenly light, mother of Helios, Selene and Eos.*

Theia is a Vulkan 1.4 renderer that draws each frame with a mesh-shader rasterizer and hardware ray
tracing, and converges to the image of [Hyperion](https://github.com/McNopper/Hyperion), the family's
offline path tracer, by accumulating jittered frames. Both renderers evaluate the OpenPBR Surface
1.1.2 material model with the same BSDF and the same path integrator, so they compute the same light
transport and differ only in how they sample it.

- [Screenshots](#screenshots)
- [The repository family](#the-repository-family)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Building](#building)
- [Testing](#testing)
- [Running](#running)
- [Scenes](#scenes)
- [Conventions](#conventions)
- [Known limitations](#known-limitations)
- [Where to read more](#where-to-read-more)
- [Dependencies](#dependencies)
- [References](#references)

## Screenshots

Thirty of the scenes Theia shares with [Hyperion](https://github.com/McNopper/Hyperion), each rendered
with 256 accumulated frames at 1280×720 and validation layers on, plus the 4 OpenPBR Shader
Playground views and 2 static Bistro views below (36 README PNGs in all). Repeat captures of
`cornell_classic` are byte-identical; some other scenes repeat only within a small Monte-Carlo
envelope ([Known limitations](#known-limitations)).

| cornell_classic | cornell_classic_rec709 | cornell_empty |
|:---:|:---:|:---:|
| ![cornell_classic](screenshots/cornell_classic.png) | ![cornell_classic_rec709](screenshots/cornell_classic_rec709.png) | ![cornell_empty](screenshots/cornell_empty.png) |

| cornell_spheres | cornell_suzanne | cornell_textured_cube |
|:---:|:---:|:---:|
| ![cornell_spheres](screenshots/cornell_spheres.png) | ![cornell_suzanne](screenshots/cornell_suzanne.png) | ![cornell_textured_cube](screenshots/cornell_textured_cube.png) |

| openpbr_metals | openpbr_dielectrics | openpbr_coat |
|:---:|:---:|:---:|
| ![openpbr_metals](screenshots/openpbr_metals.png) | ![openpbr_dielectrics](screenshots/openpbr_dielectrics.png) | ![openpbr_coat](screenshots/openpbr_coat.png) |

| openpbr_fuzz | openpbr_specular | openpbr_organics |
|:---:|:---:|:---:|
| ![openpbr_fuzz](screenshots/openpbr_fuzz.png) | ![openpbr_specular](screenshots/openpbr_specular.png) | ![openpbr_organics](screenshots/openpbr_organics.png) |

| openpbr_thinfilm | openpbr_advanced | shaderball_base |
|:---:|:---:|:---:|
| ![openpbr_thinfilm](screenshots/openpbr_thinfilm.png) | ![openpbr_advanced](screenshots/openpbr_advanced.png) | ![shaderball_base](screenshots/shaderball_base.png) |

| shaderball_coat | shaderball_fuzz | shaderball_metal |
|:---:|:---:|:---:|
| ![shaderball_coat](screenshots/shaderball_coat.png) | ![shaderball_fuzz](screenshots/shaderball_fuzz.png) | ![shaderball_metal](screenshots/shaderball_metal.png) |

| shaderball_opacity | shaderball_specular | shaderball_subsurface |
|:---:|:---:|:---:|
| ![shaderball_opacity](screenshots/shaderball_opacity.png) | ![shaderball_specular](screenshots/shaderball_specular.png) | ![shaderball_subsurface](screenshots/shaderball_subsurface.png) |

| shaderball_thinfilm | shaderball_transmission | shaderball_emission |
|:---:|:---:|:---:|
| ![shaderball_thinfilm](screenshots/shaderball_thinfilm.png) | ![shaderball_transmission](screenshots/shaderball_transmission.png) | ![shaderball_emission](screenshots/shaderball_emission.png) |

| shaderball_checker | shader_ball | bunny_shaderball |
|:---:|:---:|:---:|
| ![shaderball_checker](screenshots/shaderball_checker.png) | ![shader_ball](screenshots/shader_ball.png) | ![bunny_shaderball](screenshots/bunny_shaderball.png) |

| camera_suzanne | ABeautifulGame | dragon_teapot |
|:---:|:---:|:---:|
| ![camera_suzanne](screenshots/camera_suzanne.png) | ![ABeautifulGame](screenshots/ABeautifulGame.png) | ![dragon_teapot](screenshots/dragon_teapot.png) |

---

| playground_meetmat | playground_scissorsmug |
|:---:|:---:|
| ![playground_meetmat](screenshots/playground_meetmat.png) | ![playground_scissorsmug](screenshots/playground_scissorsmug.png) |

| playground_topdown | playground_title |
|:---:|:---:|
| ![playground_topdown](screenshots/playground_topdown.png) | ![playground_title](screenshots/playground_title.png) |

| bistro_exterior | bistro_wine |
|:---:|:---:|
| ![bistro_exterior](screenshots/bistro_exterior.png) | ![bistro_wine](screenshots/bistro_wine.png) |

Two external scenes, converted to Aether TOML and loaded like any other scene: the **OpenPBR Shader
Playground** in its four camera views, and **Amazon Lumberyard Bistro** (ORCA core) as static scenes
without analytic lights — the environment and the emissive surfaces light them — in the exterior and
wine cellar views. Both TOML packages are a separate download from the Aether repository
(`scenes-v1.1.0-pre-alpha`), as TOML only. The 30 gallery scenes are rendered by
`tools/generate_gallery.ps1`; these six external-scene screenshots are rendered from their converted
scene TOMLs at the same gallery budget (1280×720, 256 accumulated frames, validation layers on).

OpenPBR Shader Playground Copyright 2024 Adobe. All rights reserved.

*Amazon Lumberyard Bistro* by Amazon Lumberyard, distributed through NVIDIA's Open Research Content
Archive (ORCA), licensed under CC BY 4.0.

## The repository family

Theia is the real-time renderer in a family of five repositories: slang-math (the header-only math
library), Aether (the file-format library), Harmonia (the shared Vulkan library), Hyperion (the
offline path tracer and the reference renderer Theia converges to) and Theia. Each repository
depends only on the ones below it in the chain
slang-math → Aether → Harmonia → Theia and Hyperion; the two renderers never depend on each
other. The whole engine — its system architecture, software architecture and the host contract a
renderer plugs into — is described once, top-down with static and dynamic views, in
[Harmonia's ARCHITECTURE.md](https://github.com/McNopper/Harmonia/blob/main/ARCHITECTURE.md).
Theia's own detailed design (layers, the frame, the GPU scene, the host wiring) is in
[ARCHITECTURE.md](ARCHITECTURE.md).

Theia fetches Aether and Harmonia with CMake `FetchContent`, pinned to release tags in
`CMakeLists.txt`; slang-math arrives through Harmonia. The current released version is
**`v1.3.0-pre-alpha`** (`project(theia VERSION 1.3.0)`); its release commit pins Aether and
Harmonia `GIT_TAG` to `v1.3.0-pre-alpha` (slang-math `v1.0.0-pre-alpha` via Harmonia; GoogleTest
`v1.15.2`). The application is a thin subclass of the shared `harmonia::app::App` host: Harmonia
owns the window, swapchain, HDR image, scene loading, accumulation, denoiser, tone mapping and
presentation; Theia owns everything specific to a rasterizer: the meshlet scene layout, the
culling, the forward pass and the global-illumination pass.

## How it works

### Converging to the reference

Theia and Hyperion evaluate the same integral with the same code: both call `integrateSurface` from
`Harmonia/shaders/path_integrator.slang` and import the same BSDF (`evalBSDF`/`pdfBSDF`/`sampleBSDF`
from `Harmonia/shaders/bsdf.slang`, re-exporting `Harmonia/shaders/bsdf_shared.slang`). Theia renders
each frame as one stochastic sample. The projection is jittered with a Halton (2,3) sequence, and
cutout coverage, light candidates and path directions are random. The shared accumulation stage
averages the frames for as long as the view is unchanged. In the interactive window and in a single
capture, a change of camera position, target, up vector or exposure, a new animation tick or a
resize restarts the accumulation (`ViewAccumulationGate` in `src/demo/ViewAccumulation.hpp`); a
sequence capture restarts it once per output frame. Convergence comes from the frame count and from
nothing else.

Resolution and frame count are the two knobs between speed and quality: lower them for iteration (the
parity budget is 320×240 with 256 frames), raise them for final images. The design assumes a GPU with
hardware ray tracing and ample memory, so ray-traced techniques are preferred over raster
approximations; slower hardware is served by scaling resolution and frame count down.

Both renderers take the following from shared code, so the two cannot drift apart: the path
integrator and the BSDF, scene parsing, camera assembly (`CameraAssembly`), exposure
(`PhysicalCamera`), the emissive-triangle list with its power-proportional CDF (`harmonia::scene_rt`),
and the host stages for accumulation and tone mapping. Only Theia rasterizes the primary surface
and jitters the projection once per frame with a Halton (2,3) sequence, where Hyperion draws a
random jitter for every sample in the shader; shades analytic lights in a forward pass; and
resamples light with reservoirs.

The renderer therefore has two output modes:

| | Interactive window | Capture (`--output`) |
|---|---|---|
| Purpose | a stable image at interactive frame rates | the raw estimator result, compared with Hyperion |
| A-SVGF denoiser | on | off |
| TAA | on while the camera moves | off (never created) |
| Firefly clamps | on | off |
| Secondary-bounce roughness regularization | on | off |
| Material LOD tier and radiance cache | on | off |
| Camera jitter | can be switched off with `--no-camera-jitter` | always on (`--no-camera-jitter` is ignored) |

Everything in the middle column is a presentation aid whose effect does not shrink with more
samples, so none of it is allowed on the converging path. Bright speckle in a capture is the true
variance of the estimator, not a defect. `--no-postfx` gives the interactive window the capture
identity (denoiser, lens glare and TAA off). The shared denoiser and presentation contract are
described in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#presentation-stages-and-the-two-tier-output-contract).

### Frame pipeline

The stage order is a diagram in [ARCHITECTURE.md, The frame in Theia](ARCHITECTURE.md#the-frame-in-theia):
animation tick, light culling, instance frustum cull, opaque pass 1, Hi-Z pyramid, opaque pass 2,
transparent pass, GI pass, motion vectors, TAA, then the shared accumulation, denoiser, glare and
tone map. The renderer-owned stages are recorded in `src/demo/Application.cpp`. Accumulation, denoiser, glare
and tone mapping belong to Harmonia's `App`. The order is fixed: motion vectors and TAA are recorded in
`Application::onSceneFrameReady`, after the GI pass and all of its continuation batches have
completed, because both read the HDR image the GI pass writes. When the device has a dedicated
compute queue family, the GI pass is submitted to that queue and overlaps the next frame's raster
work (`src/demo/ApplicationCompute.cpp`). Frames that run manifold sampling use the single-queue
path, because their work spans several batches.

### Forward pass

Geometry is stored as meshlets of at most 64 vertices and 124 triangles, built with meshoptimizer.
Each frame, one task-shader workgroup per visible instance emits one mesh workgroup per meshlet
(`shaders/forward_render.task.slang`), and the mesh shader transforms the vertices
(`shaders/forward_render.mesh.slang`). The forward pass uses dynamic rendering
(`vkCmdBeginRendering`, no render pass objects) and writes four attachments:

| Attachment | Format | Content |
|---|---|---|
| HDR color | RGBA32F | direct light and emission from the forward pass; the GI pass adds its terms. The alpha channel ends up holding the reservoir sample count that the denoiser reads |
| G-buffer | RGBA16F | view-space normal (xyz) and roughness (w) |
| GI buffer | RGBA32F | world-space position (xyz) and the instance index (w); 0 means background |
| Depth | D32 | depth |

The opaque pipeline writes depth. The transparent pipeline, used for instances with transmission or
with an opacity below 1, tests depth but does not write it and leaves the G-buffer untouched. A
fullscreen pass draws the environment panorama as background when the scene has an environment map.

`shaders/forward_render.frag.slang` shades a fragment with:

- the material populated by the shared OpenPBR surface module
  (`Harmonia/shaders/surface.slang`, `applyOpenPbrTextureMaps`), the call the GI pass
  (`shaders/gi.comp.slang`) and Hyperion (`Hyperion/shaders/closesthit.slang`) make for the same surface:
  every value map, the emission maps, the opacity mask, the normal map in the frame of the texture
  tangent, the tangent maps, the coat frame and the authored OpenPBR vectors, each map sampled
  explicitly at mip level 0, at its own texture coordinates (UV transform, projection) and through
  its own combined image sampler (wrap modes, filter), so direct lighting under the analytic lights
  reads the material exactly as indirect lighting does ([Material model](#material-model));
- a stochastic coverage test for `geometry_opacity`: the fragment is discarded with probability
  1 − α, so a cutout converges to the same image as in Hyperion;
- one-sided emission, visible only from the emitting side;
- direct lighting from the scene's analytic lights: point, spot and directional lights are
  evaluated analytically, rect lights are integrated numerically over an 11×11 grid. Each light is
  shadowed by a ray-traced shadow ray (an inline ray query that accumulates the transmittance of
  cutouts it crosses, each cutout's opacity read through the same shared module) and modulated by
  the per-lobe bump/terminator factor inside shared `evalBSDF`, which evaluates the coat lobe in
  the coat frame and the base lobe in the base frame. The lights are binned per frame
  into 16×16-pixel screen tiles with at most 128 lights per tile (`LightCuller`,
  `shaders/light_cull.comp.slang`); directional lights go into every tile. When no tile data exists,
  the fragment loops over all lights.

Camera exposure (EV100) is applied here. Indirect lighting is left entirely to the GI pass. When
the scene declares no lights, emissive meshes become analytic rect or point lights at load
(`Scene::synthesizeEmissiveLights`); the forward pass skips these rect lights whenever the GI
pass's direct-light reservoir is active, which is the default, so that emissive direct lighting is
counted once.

### GPU culling and Hi-Z occlusion culling

The CPU never reads back how much is visible. Every count that the draws consume is written by the
GPU; the host only waits for completion.

- Instance frustum culling (`GpuCullPass`, `shaders/forward_cull.comp.slang`): a 64-thread compute
  group per 64 instances; one thread per
  instance tests the instance's world-space bounding box against the four side planes and the near
  plane of the view frustum. The bounding box is computed when the scene is built and recomputed
  and uploaded whenever an animation changes the instance's transform
  (`Scene::syncInstanceTransforms`), so a moved instance is culled at its current position.
  Before each dispatch the 12-byte draw command is zeroed with
  `vkCmdFillBuffer`; thread 0 of the shader restores the constant fields (`groupCountY = 1`,
  `groupCountZ = 1`). Every visible instance claims a slot in the compact instance list with one
  atomic add on the command, so its `groupCountX` equals the number of visible instances.
- One draw (`GpuDrivenState::issueDraw`): a single mesh-task draw whose command is
  `{visibleCount, 1, 1}`. With `VK_EXT_device_generated_commands` available this is
  `vkCmdExecuteGeneratedCommandsEXT` with one sequence over an indirect-commands layout of one
  `DRAW_MESH_TASKS_EXT` token of 12 bytes; otherwise it is `vkCmdDrawMeshTasksIndirectEXT`. A
  barrier between the cull and the draw makes the GPU-written count visible to both consumers. Both
  paths share the task-shader entry point, where workgroup `gid.x` indexes the compact instance list.

The draw is one sequence on purpose. With one draw per sequence, `SV_DrawIndex` is always 0, because
it counts within a sequence and not across sequences, so a sequence per instance would make every
sequence read entry 0 of the list and only instance 0 would be drawn. The workgroup id in the task
shader is what selects the instance.
- Two-pass Hi-Z occlusion culling (`HiZPass`, `shaders/hiz_build.comp.slang`,
  `shaders/forward_render.mesh.slang`): pass 1 draws only the meshlets that were visible in the
  previous frame. A max-depth pyramid (R32F, halving down to 1×1) is built from that depth. Pass 2
  draws the remaining meshlets whose world-space bounding sphere is not completely behind the
  pyramid. Two per-meshlet visibility buffers alternate between frames.
- Camera cuts: after a large view change (more than about 10° of rotation, or a camera move of
  more than half the distance from camera to target) the occlusion test is skipped for one frame,
  so that newly revealed meshlets are drawn.
- Meshlets of transparent instances are drawn without occlusion culling.

The compact instance list starts with 4096 entries and has no fixed upper limit.
`GpuCullPass::reserve(instanceCount)` grows it to the instance count of the scene when a scene is
set (`ForwardRenderer::setScene`, and once more after initialization for a scene that was set
earlier). The capacity never shrinks. A dispatch with more instances than the list holds culls only
what fits and logs an error once; `reserve` keeps that off the normal path.

Acceleration structures are built on the device only (`vkCmdBuildAccelerationStructuresKHR`); the
host-side build function is never used.

### Global-illumination pass

The GI pass (`GiPass`, `shaders/gi.comp.slang`) runs one 8×8 thread group per 64 pixels after the
forward pass and adds the remaining light terms to the HDR image. It first rebuilds the primary
surface of each pixel by re-tracing the camera ray to the position the rasterizer recorded. This is
order-independent for overlapping transparent surfaces, so the re-traced hit is authoritative.
Background pixels and pixels on an emitter are skipped. The acceleration structure is bound for
each frame: the periodic TLAS rebuild replaces it (see [Animation](#animation)), so the pass writes
the current one into the descriptor buffer of the frame slot it records, like the reservoirs; the
other scene bindings are written once per slot. Per pixel the pass computes:

- Direct light from emissive triangles, or from the environment when the scene has no emitters,
  with a ReSTIR direct-light reservoir. Reservoir spatiotemporal importance resampling (ReSTIR)
  keeps one candidate per pixel in a weighted reservoir and reuses candidates instead of drawing all
  of them anew: 8 initial candidates from the emissive power CDF or the environment CDF, temporal
  reuse from the previous frame's reservoir at the reprojected pixel (its sample count is capped at
  20), and, with ReSTIR PT on, spatial reuse from 5 random neighbors within 32 pixels that pass a
  position test (1 % of the view distance) and a normal test (dot ≥ 0.98) and are not duplicates.
  The temporal merge applies no surface test: it merges the previous reservoir whenever its sample
  lies above the current surface's horizon, so a pixel whose surface changed since the previous
  frame inherits candidates that were chosen for the old surface (see
  [Known limitations](#known-limitations)). One shadow ray is traced for the surviving candidate.
- Direct light from the environment at the primary surface through next-event estimation of the
  shared estimator, combined with BSDF sampling by multiple importance sampling. The environment is
  importance-sampled through its marginal and conditional CDF; the sky background is sampled raw.
- Indirect light from a multi-bounce path reservoir (ReSTIR PT). The reservoir sample of a pixel is
  the random-number seed of one full light path. Per pixel, 3 neighbors are resampled with it.
  Each neighbor path is either replayed at this pixel (the same random numbers, walked again from
  this surface) or reconnected: the recorded prefix is replayed and the last segment is attached to
  the new surface with a Jacobian that keeps the estimate unbiased. Neighbors are chosen by a
  compatibility score (distance and normal similarity, compatibility-guided neighbor selection)
  from 8 candidates on a disk of radius 32 pixels, and filtered by the same position, normal and
  duplicate tests. The reconnection vertex is the first pair of consecutive path vertices whose
  sampled lobes are both rough (roughness ≥ 0.2) and that lie at least 0.1 scene units apart, up to
  the fourth vertex; when no pair qualifies, the path is replayed. The path reservoir has spatial
  reuse only and no temporal merge (see [Conventions](#conventions)).

The pass runs as three kernels sharing one pipeline layout. `main` draws the candidates, tests the
neighbors and attempts the shifts. Replay walks are appended to a GPU-compacted stream and executed
uniformly by `replayMain`, which is dispatched indirectly with the GPU-written count. `combineMain`
merges the candidates in their original order and adds the indirect term.

Two further tiers run in the interactive window only, because both are biased by design; they are
listed in the two-mode table above:

- Material LOD: rays spawned from rough, non-specular lobes evaluate a reduced material (no coat or
  fuzz) at diffuse secondary hits and sample mip levels chosen from the ray-cone footprint, capped
  at level 6. Delta, glass, near-specular and manifold-sampled rays and the first secondary always
  get the full material.
- Radiance cache: a hashed table of 2¹⁷ world cells (2 MiB) holds an exponential moving average
  (α = 0.25) of the outgoing radiance seen by finished walks. Diffuse secondary hits from the first
  bounce on may terminate with the cached value.

Emission coexists with the OpenPBR BSDF. The forward pass owns primary emission and analytic direct
lighting; GI adds primary environment NEE and BSDF continuation. Secondary vertices use the shared
integrator's emission/MIS guard and continue through the emitter's BSDF. No emissive-primary early
return discards its surface response, and the forward opacity gate covers both direct lighting and EDF.
Both k=2 and k≥3 reconnection shifts reject a positive front-face emissive x_k: their cached suffix
contains NEE/continuation but not the target-side EDF/MIS state. Rejection selects the existing complete
replay shift, preserving the emitter's contribution without approximating or double-counting it.

Transmission, refraction, subsurface scattering and scattering media are evaluated by the shared
path integrator and its volumetric random walk (`runMediumWalk`) on the primary and on every
secondary vertex; pure absorbers take the exact Beer–Lambert branch.

Where the denoiser's variance buffer is available, up to 4 samples per pixel are spent in
high-variance pixels, and the firefly clamp is relaxed there.

A scene with a `[haze]` section (see Aether's format reference) has distance haze between the camera
and the scene. It is part of the estimator: the pass applies the shared module
`Harmonia/shaders/haze.slang` at every site where it composites a pixel. The main kernel composites
the radiance of a pixel with the transmittance from the camera to the primary surface and with the sky
in the direction of the camera ray, read from a strongly blurred level of the environment map; a
self-emissive surface is hazed like any other; the path-reservoir term that `combineMain` adds later
only loses the transmittance. Shadow and secondary rays do not pass through the medium, and the sky
is the radiance at infinity and stays as drawn. Hyperion applies the same module to the radiance of its
camera rays, so the haze is compared like every other estimator change, as EXR. At load Theia logs
`Haze: density <d> per metre at height zero, scale height <h> m`.

### Specular manifold sampling

Specular manifold sampling (SMS) adds samples that travel along chains of specular events (mirrors,
glass interfaces) toward an emitter, which lowers the variance of caustics that plain path tracing
rarely finds. It follows PSMS-ReSTIR (Hong et al., SIGGRAPH Asia 2025). The sampler, the shift and
the resampling are shared with Hyperion through Harmonia; Theia contributes the scene adapter
(`shaders/sms_scene.slang`, which reads Theia's own descriptor layout) and the frame wiring
(`src/theia/gi/GiPassSms.cpp`).

Manifold sampling runs only on scenes that have emissive triangles and a `max_depth` of at least 3.
`--sms-mode local` (the default) evaluates one independent receiver chain per pixel; `reuse` adds a
temporal merge and spatial reservoir reuse and is experimental. The work runs in resumable batches
on the graphics queue; the host drains the batches and waits for completion before it accumulates,
and never accumulates an unfinished estimate. The completion is bounded: a queue that has not
reached Ready after `HARMONIA_SMS_FRAME_DEADLINE_S` (default 60 s, about thirty times the heaviest
measured frame) fails the frame with its diagnostics dumped, and the host's drain of the batches
fails it at `HARMONIA_DRAIN_DEADLINE_S` (default 60 s) at the latest; both end the run with exit
code 1 instead of submitting batches forever. A failed vertex deformation or TLAS update of an
animated frame is latched and fails that frame the same way: no frame is ever recorded against a
stale acceleration structure.

### Light-path AOV

With `--aov` (`GiPass::Config::aov`) the light-path AOV of the family
([Harmonia: Light-Path AOV Decomposition](https://github.com/McNopper/Harmonia/blob/main/LIGHT_PATH_AOV_DESIGN.md))
is written as a second dispatch of the GI pass: `aovMain` (`shaders/gi_aov.comp.slang`) rebuilds
the primary surface of each pixel (skipping background and matte pixels) and runs its own
deterministic per-vertex loop (RNG stream `0xA0`) calling `integrateSurface` at each surface
vertex with `state.aovEnabled = 1` and analytic-light NEE enabled for `depth != 0` (primary
analytic direct light belongs to the raster forward pass). Continuation misses follow Hyperion's
miss rule using the loop's local `depth` counter (the number of surfaces spawned through,
pass-throughs excluded): `depth == 0` (the camera ray itself, after opacity pass-throughs) goes to
`environment`, otherwise the hit is a light-source hit routed through `aovAccumLightHitW`
(`depth <= 1` → direct else indirect). Both renderers split with the per-channel `float3`
diffuse/glossy pass weights from `evalBSDFPassWeights` (`wT = 1 - wD - wG` in
`Harmonia/shaders/aov_types.slang`) so the eight `AovBuckets` partition `Combined`, and route
light-source hits by Cycles' rule (`direct` while no surface intervenes).

**Scope.** The eight buckets decompose **`aovMain`'s `state.radiance`**, the AOV walk's own
shared-estimator path trace — not `main`'s `(sumIndirect + sumEnvNee)`, not the production
ReSTIR-PT estimate, and not the raster forward base (primary emission + raster direct), the
ReSTIR DI/PT reservoir terms, buckets on reservoir/replay candidates, or any primary term
outside `integrateSurface`. Because `aovMain` runs this walk itself, its buckets do **not** depend
on the ReSTIR mode flags (`--no-restir-pt` is not needed to populate them).

**Conservation and output.** Conservation is checked per pixel per frame as
`|sum(buckets) - state.radiance| <= 1e-3 * max(|state.radiance|, 1)` per channel, with a flag
(`0` ok, `1` violated) accumulated into bucket 0's spare `.w` across frames. A capture writes the
accumulated buckets, divided by the frame count, in the same 27-channel `<stem>_aov.exr` layout
as Hyperion (`Combined` plus the eight buckets) through Harmonia's `saveExrAov`. The AOV kernel's
first pipeline JIT can take minutes on the development machine's NVIDIA driver (the pipeline-JIT
sensitivity in [PLAN.md](PLAN.md#known-limitations)); the production kernel's JIT stays fast. The
tests are listed in [Module tests](#module-tests); how the dispatch is built is in
[ARCHITECTURE.md, The frame in Theia](ARCHITECTURE.md#the-frame-in-theia).

### Denoiser, TAA and accumulation

- Motion vectors (`MotionVectorPass`, `shaders/motion_vector.comp.slang`) reproject each pixel into
  the previous frame's view-projection. Background pixels reproject as infinitely distant points,
  and instance motion is undone with the previous instance transforms.
- TAA (`TaaPass`, `shaders/taa.comp.slang`) runs only in the interactive window and only in frames
  in which the view changed. It reprojects the history, clamps it to the 3×3 neighborhood in
  YCoCg space and blends 90 % history with 10 % of the current frame. A stationary camera is
  stabilized by accumulation instead.
- The shared A-SVGF denoiser is an à-trous wavelet filter guided by the normal and depth buffers,
  the motion vectors and a gradient/variance buffer. Theia raises its default strength from 0.45 to
  0.55 while ReSTIR PT is on, because the spatial reuse correlates neighboring pixels; an explicit
  `--denoiser-strength` is kept. The GI pass writes the reservoirs' effective sample count into the
  HDR alpha channel, and the denoiser weights its temporal blend with it.
- Accumulation is Harmonia's shared stage.

### Animation

Animated scenes (transform tracks, skinning, morph targets, a camera bound to a node) advance on one
tick clock, `App::animationClock`, which provides a time in seconds and a tick index. On a new tick
Theia stamps the scene, runs the shared deformation pass (linear-blend or dual-quaternion skinning
and morph targets) and updates the TLAS: a refit in place on each update, and a full rebuild on
every 128th update of an animated scene and on every update of a scene that was not built for
updates. A rebuild creates a new acceleration structure, so the handle and the device address
change; the GI pass therefore binds the current structure for each frame, and the forward pass
rewrites its own binding each frame. In the interactive window a new tick also restarts the
accumulation; a sequence capture accumulates each output frame on its own. The camera controller is
disabled while the camera is bound to a node. Skinned and morphed meshes are not culled until a
per-frame bounds update exists (see [Known limitations](#known-limitations)).

A camera with a positive `lens_radius` uses thin-lens depth of field. The forward pass and GI
reconstruction compute the same per-pixel lens origin and direction through a shared lens buffer;
the forward pass adopts the hit surface's material, UVs, normal and instance, and the GI pass and
haze retrace the same primary ray. A radius of zero is the unchanged pinhole camera. Analytic
lights are sampled in the shared path integrator on secondary bounces, while the forward pass owns
their primary direct contribution.

### Material model

Theia uses OpenPBR Surface 1.1.2 (Academy Software Foundation) through the shared BSDF
(`evalBSDF`/`pdfBSDF`/`sampleBSDF` in `Harmonia/shaders/bsdf.slang`, primitives in
`Harmonia/shaders/bsdf_shared.slang`). The layer stack (base, specular, coat, fuzz, emission,
thin film, transmission, subsurface) and the volumetric subsurface and transmission walk are described in
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#material-model--openpbr-surface-v112). Theia adds only how
the material is evaluated on the rasterized primary:

- `geometry_opacity` is a presence weight α. The rasterizer discards a fragment with probability
  1 − α, shadow rays multiply the transmittance by (1 − α) for every cutout they cross, and the GI
  pass applies the same coverage test at the primary vertex. A mesh may carry an authored opacity
  micromap. It only accelerates ray traversal and does not change the result; a scene that uses one
  needs `VK_KHR_opacity_micromap`.
- The raster primary samples its maps explicitly at mip level 0 (as Hyperion does). The forward
  pass applies all 41 `map_*` slots through the shared `Harmonia/shaders/surface.slang`
  (`applyOpenPbrTextureMaps` in `shaders/forward_render.frag.slang`), the same call the GI pass and
  Hyperion make: the value maps, the emission maps, the opacity mask, the normal map, the
  tangent maps (`map_geometry_tangent`, `map_geometry_coat_tangent`), the coat normal map and the
  authored coat vectors, with `map_specular_roughness` and `map_base_metalness` overriding the ORM
  channels. The analytic lights therefore evaluate the coat lobe in the coat frame and the base lobe
  in the base frame, as every traced path does, and a map's UV transform and projection
  (`<map>_uv_*`, `<map>_projection`) apply to direct light as to indirect light. The object-space
  half of the texture coordinates (the box, sphere and tube projections) comes from the mesh stage:
  the object-space position is a varying (`shaders/forward_render.mesh.slang`), and the
  object-space geometric normal is taken from its screen-space derivatives and the winding side
  (`fragmentObjectNormal`, `shaders/forward_tangent.slang`); a thin-lens primary, which re-traces
  its hit, takes both from the traced triangle.
- Textures are bindless: one combined image–sampler array with up to 2048 entries
  (`kMaxBindlessTextures` in `src/theia/renderer/RendererConstants.hpp`), bound to the forward pass
  as descriptor set 3 and to the GI pass at binding 13, and indexed with
  `NonUniformResourceIndex`. Each entry is the texture's own sampler, so its wrap modes and filter
  (`<map>_wrap_u`, `<map>_wrap_v`, `<map>_filter`) apply wherever it is sampled. The per-map
  texture-metadata table (UV transform and projection) reaches the forward pass on set 1, binding 6
  (`src/theia/pipelines/ForwardRendererPipelines.cpp`) and the GI pass on its reserved binding 22. A
  scene with more textures than the capacity logs an error that names both counts (which fails the
  validation gate) and binds only the first 2048.

### Color pipeline

Scenes are rendered scene-referred in the working color space the scene selects
(`working_color_space`: linear Rec.2020, linear Rec.709 or linear AP1, named by the library's
`lin_rec2020_scene`, `lin_rec709_scene` and `lin_ap1_scene` tokens). Exposure follows EV100 (`ev100`), the
environment map is scaled by `environment_unit_nits`. Its `environment_rotation` quaternion (xyzw)
rotates map-local directions into world space: sky/radiance/PDF lookups use the inverse and CDF
samples use the forward rotation. Tone mapping and display output are shared Harmonia stages; the
tone mappers and the display outputs are listed once in
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#scene-output-and-resolution).
A capture writes the scene-referred EXR, which is not tone-mapped,
and a PNG produced by the same tone mapping stage the window uses.

---

## Repository layout

| Path | Content |
|------|---------|
| `src/demo/` | The application: `Application.cpp` (frame recording, camera, resize), `ApplicationInput.cpp` (input handling), `ApplicationCompute.cpp` (GI dispatch, async-compute path, camera placement, `buildGiFrameParams`), `ApplicationDiagnostics.cpp` (the per-stage fault isolation of `THEIA_FAULT_STAGE_ISOLATION`), `FaultDiagnostics.hpp` and `FaultDiagnostics.cpp` (the opt-in instrumentation behind it: submissions observed with finite waits, 64-bit timestamp intervals), `RestirDiCli.hpp` (the `--no-restir-di` and `--no-restir-di-temporal` options), `main.cpp` (argument parsing), `ViewAccumulation.hpp`, `EnvImportanceResources.hpp` |
| `src/theia/scene/` | `Scene`: meshlet build, GPU buffers, BLAS and TLAS build and update |
| `src/theia/camera/` | `CameraController.hpp` (first-person camera), `CameraJitter.hpp` (Halton jitter) |
| `src/theia/depth/` | `HiZPass`: the depth pyramid |
| `src/theia/cull/` | `GpuCullPass` (frustum cull), `GpuDrivenState` (draw issue, meshlet visibility), `LightCuller` (Forward+) |
| `src/theia/renderer/`, `src/theia/pipelines/` | `ForwardRenderer` (the rasterizer) and `PassTimer` |
| `src/theia/gi/` | `GiPass`: the GI compute stage and its manifold-sampling wiring |
| `src/theia/postfx/` | `MotionVectorPass`, `TaaPass` |
| `shaders/` | The entry shaders and shader modules; compiled to `build/shaders/` |
| `tests/module/`, `tests/shaders/` | The module suite and its test shaders |
| `tools/` | Analysis and qualification scripts, see [tools/README.md](tools/README.md) |
| `screenshots/` | The gallery |
| `CMakeLists.txt` | Build graph, dependency pins, `THEIA_ENTRY_SHADERS` |

The module boundaries and the allowed dependencies are defined in
[ARCHITECTURE.md](ARCHITECTURE.md).

---

## Building

Requirements: the Vulkan SDK 1.4 (`VULKAN_SDK` must be set; it provides SDL3, slangc, volk and the
VMA header), CMake 3.28+, Ninja, vcpkg (tomlplusplus, OpenImageIO, meshoptimizer) and either clang-cl
in a Visual Studio command prompt or g++ on Linux. The GPU needs Vulkan 1.4, hardware ray tracing
and mesh shaders: `VK_EXT_mesh_shader` is required, `VK_EXT_device_generated_commands` is optional.
The features and extensions the device needs are listed in
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#device-layer).

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
      -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
      -DCMAKE_TOOLCHAIN_FILE="<vcpkg-root>/scripts/buildsystems/vcpkg.cmake"
cmake --build build
```

The same configure, build and test steps exist as presets: `cmake --preset win`,
`cmake --build --preset win`, `ctest --preset win`. The preset `win-shared` is `win` with a
Ninja job pool of at most 8 compile jobs (`clang-cl` and `slangc`) and 2 link jobs, for a
machine other people or agents build on: `cmake --preset win-shared`, then
`cmake --build --preset win-shared` (the same `build` tree; the pools stay in its cache until
`cmake --preset win -U CMAKE_JOB_POOLS -U CMAKE_JOB_POOL_COMPILE` removes them).

On Linux, configure with `-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++` and run the tests with
`ctest --test-dir build`. The Linux SDK does not contain SDL3; the distribution package is linked
into the SDK directory. The recipe is in
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#linux). macOS is not supported.

To develop against working copies of the sibling repositories instead of the pinned release tags,
add `-DFETCHCONTENT_SOURCE_DIR_AETHER=<path>` and `-DFETCHCONTENT_SOURCE_DIR_HARMONIA=<path>` to the
configure (CI also sets `FETCHCONTENT_SOURCE_DIR_SLANG_MATH`).

Slang shaders in `shaders/` are compiled at build time into `build/shaders/` by Harmonia's
`compile_slang_shaders` rule and loaded from that directory through the `THEIA_SHADER_DIR` compile
definition, never from the working directory.

---

## Testing

### Module tests

```powershell
cd build
ctest --output-on-failure      # module suite and analysis tests (runs the 15 long tests too!)
ctest -E "FrameFixture" --output-on-failure   # non-long selection (110 or 111 entries; see below)
ctest -R "FrameFixture" --output-on-failure   # on demand only: the 15 long SMS/GI tests
ctest -LE analysis              # module suite only (excludes label analysis)
```

The long SMS/GI `FrameFixture` class (15 tests) is **on demand only** and **never a release
gate**: never run for releases or default verification, only when investigating a bug or on
explicit owner request, with validation layers on to completion.

What `ctest` registers depends on the checkout, so the counts are given with their rule (counted
on 2027-01-01 from the newest `build/tests/theia_module_tests_*_tests.cmake` and the `add_test`
lines of `CMakeLists.txt`). The module binary registers **120 gtest entries = 105
non-`FrameFixture` + 15 `FrameFixture`**; the 5 AOV contract tests of
`tests/module/test_light_path_aov.cpp` are among the 105, and the sixth AOV test,
`SmsAovFrameFixture.*`, is one of the 15 long ones. `CMakeLists.txt` adds the check entries with
the label `analysis`: `test_tidy`, `test_arch`, `test_docs_refs`, `test_seams`, `test_check_seams`,
`test_check_dead` and `test_mermaid` in every checkout
(their engines and the Mermaid install are vendored in `tools/`), and `test_dead` only where the
sibling repositories exist next to this one. The non-long selection `ctest -E "FrameFixture"` is
therefore **112 entries without `test_dead` and 113 with it** (105 gtest entries plus 7 or 8
analysis entries, counted on 2027-01-01 from the discovery file and `build/CTestTestfile.cmake`);
`ctest -N` lists a build exactly.
The v1.3.0-pre-alpha release run passed the non-long selection with 0 failed and 0 skipped
([RELEASE_NOTES.md](RELEASE_NOTES.md)). OpenPBR BSDF conformance runs on GPU in Harmonia's
real-shader suites.

The module suite is one GoogleTest binary, `theia_module_tests` (`tests/module/`). It creates a
hidden window and one Vulkan device with validation enabled, and covers:

- scene build (meshlets, spheres, emissive-light synthesis) and the GPU cull pass (the compact list
  grows for a scene past its initial capacity and is never written past its end);
- animation (TLAS refit, instance transform synchronization);
- CPU contracts: RNG streams, Halton camera jitter, environment sampling, BSDF sampling, the
  accumulation-reset decision, the `--frames-per-flip` flag and the pass-timing toggle;
- manifold-sampling fixtures: the scene adapter, the shift, the resampling weights and whole GI
  frames compared with independent reference integrals;
- the light-path AOV source contracts (`tests/module/test_light_path_aov.cpp`, in every non-long
  run): `AovBuckets` has the eight `float3` fields in the documented order;
  `shaders/gi_aov.comp.slang` writes all eight into `t_aovBuckets[aovBase + 0u..7u]` with no ninth
  write; bucket 0's `.w` carries the conservation flag against `state.radiance` while buckets 1–7
  write `.w = 0.0`; the file declares no `[[vk::push_constant]]` of its own (it shares
  `shaders/gi.comp.slang`'s block); and its walk sets `state.aovEnabled`, initializes
  `state.aov = aovEmpty()` and `state.radiance = 0.0`, and never assigns `state.radiance` after
  initialization;
- the light-path AOV on the GPU (one of the on-demand `FrameFixture` tests):
  `SmsAovFrameFixture.BucketsConserveTheWalkAndCarryItsEnergy` runs frames and asserts that the
  conservation flag is zero on every pixel and that the buckets are populated.

Tests that need the device skip when no Vulkan context can be created. Every test is registered
with `RUN_SERIAL`.

### Static analysis and checks

| Command | What it does | Exit codes |
|---------|--------------|------------|
| `python tools/check_arch.py` | Measures the include graph of `src/` against the contract in `ARCHITECTURE.md`: declared edges only, layer order, no cycles, no file of 1000 lines or more | 0 clean, 1 violations, 2 usage error, 77 skipped |
| `python tools/check_seams.py` | Checks the include lines of the sources and the tests against the rules in `tools/check_seams.toml`; here: no `aether/` include in a renderer | 0 clean, 1 findings or a broken contract, 77 no contract or nothing scanned |
| `python tools/check_dead.py --family ..` | Finds orphan headers, sources that are never compiled and FetchContent declarations that are never consumed; with `--family`, a header used by a sibling repository is not an orphan | 0 clean, 1 findings, 77 nothing scanned |
| `python tools/check_tidy.py` | Runs clang-tidy over `build/compile_commands.json`; `clang-diagnostic-*`, `clang-analyzer-*` and `bugprone-*` findings fail, the rest are reported; the log is `build/clang_tidy.log`. Without `--jobs`, at most `min(cpu_count - 2, HARMONIA_CPU_THREADS)` processes run in parallel (half of the machine, at most 8), so the lane leaves a shared machine its other half | 0 clean, 1 findings, 77 toolchain or database missing |
| `cmake --build build --target verify-full` | Build, unfiltered `ctest` (includes on-demand `FrameFixture` tests!), `format-check`, `cppcheck` and `tidy`; use `ctest -E "FrameFixture"` plus the check targets for the non-long selection | non-zero on any failure |
| `python tools/coverage.py` | Builds an instrumented tree configured with `-DTHEIA_COVERAGE=ON`, runs the tests and prints the coverage report for `src/` | 0 report, 1 failure, 77 LLVM tools missing, 2 usage |

`ctest` registers `check_tidy.py` as `test_tidy`, the architecture check as `test_arch`, the
documentation-reference check (`tools/check_docs_refs.py`, vendored like the others) as
`test_docs_refs`, the seam gate (`tools/check_seams.py`) as `test_seams` with its receipts as
`test_check_seams`, and the dead-code check as `test_dead` with its receipts as `test_check_dead` (all
with label `analysis`). `test_arch`, `test_docs_refs`, `test_seams`, `test_check_seams`, `test_check_dead` and the Mermaid check (`tools/mermaid/check_mermaid.mjs`, `test_mermaid`) are registered in every checkout with Node and the Mermaid install, and the CI lint job runs the gates;
`test_dead` is registered where the sibling checkouts exist next to the repository. Sanitizers are
available for Clang and GCC configures with `-DTHEIA_SANITIZER=address`, `undefined` or `thread`.
The tools are described in [tools/README.md](tools/README.md).

### Lint and continuous integration

`.github/workflows/build.yml` runs on pushes to `main`, on pull requests targeting `main` and on
manual dispatch:

- A blocking lint job on `ubuntu-latest`, in this order:
  1. clang-format 22.1.3 in check mode over `src/` and `tests/`; a different version reformats
     differently and fails, so run the same version locally.
  2. cppcheck over `src/` (`--enable=warning,portability --inline-suppr`); one `error` finding
     fails the job.
  3. ruff and bandit over `tools/`.
  4. The dependency advisory check: `Harmonia/tools/check_vcpkg_advisories.py vcpkg.json`, after
     a checkout of Harmonia for this step. It resolves the pinned vcpkg closure and queries the
     OSV `vcpkg` ecosystem, fail-closed.
  5. The architecture gate (`python tools/check_arch.py --repo . --doc ARCHITECTURE.md`), the
     seam gate (`python tools/check_seams.py --repo .`) and the
     documentation gate (`python tools/check_docs_refs.py . --strict`), the same commands as
     `test_arch`, `test_seams`, `test_docs_refs` and `test_mermaid` ([Static analysis and checks](#static-analysis-and-checks)).
  6. The Mermaid gate: `npm ci` and `node check_mermaid.mjs ../..` in `tools/mermaid`; every
     Mermaid block of the tracked Markdown must parse and render with the pinned Mermaid 13.
  7. actionlint over the workflow and yamllint (`-d relaxed`) over the workflow directory.
- Build jobs for Windows (clang-cl) and `ubuntu-26.04` (g++). They build only, because the tests
  need a GPU. They check out the sibling repositories at their `main` heads through
  `FETCHCONTENT_SOURCE_DIR_*` (for the development branches dev/gi-sms-restir and
  wip/gi-sms-spatial-reuse, Harmonia at the branch of the same name), and fetch Aether without its
  LFS assets. Every shader compiles at `-O2`, the GI kernel included: Slang 2026.23.1 compiles its
  `main` entry in 4.6 GiB (Slang 2026.17 needed 23.8 GiB, which forced a -O0 CI kernel; the switch
  is gone with the SDK 1.4.370.0 toolchain).

A local Windows build does not prove a Linux build or a passing CI run; build and lint locally
before pushing.

### Parity against Hyperion

Parity compares a Hyperion EXR (the reference) with a Theia EXR (the candidate). Both are linear EXRs before tone
mapping, at the same resolution and in the same working color space, over the 15 scenes of
`Harmonia/tools/validation_manifest.toml` at 320×240, with 256 samples per pixel from Hyperion and
256 accumulated frames from Theia. The comparison passes only when all four thresholds hold: mean
difference ≤ 120 (in 1/255 units), relative MSE ≤ 250, SSIM ≥ 0.6 and luminance-histogram
correlation ≥ 0.8. The thresholds belong to this budget and are recalibrated when it changes. The
method and the scripts (`Harmonia/tools/compare_renders.py`,
`Harmonia/tools/render_and_validate.py`, `Harmonia/tools/check_vulkan_validation.py`) are described
in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#parity-methodology) and
[Harmonia's tools/README.md](https://github.com/McNopper/Harmonia/blob/main/tools/README.md); the measured values behind the
thresholds are in [Harmonia's PLAN.md](https://github.com/McNopper/Harmonia/blob/main/PLAN.md#7-parity-methodology).

A reference must be clean: render Hyperion at high sample counts (`hyperion --spp 256`). A
low-sample reference is noisy and inflates the difference; see
[Aether's AGENTS.md](https://github.com/McNopper/Aether/blob/main/AGENTS.md#render-presets--sample-counts-the-low-spp-reference-trap).

Hyperion's Vulkan validation script (`Harmonia/tools/check_vulkan_validation.py`) has a default gate
of **60 runs** (15 manifest scenes × 2 renderers × plain and `--glare`), checking both Vulkan
validation messages and app-level `][WARNING`/`][ERROR` tags; it was **60/60 clean** on
v1.3.0-pre-alpha with validation layers on.

For the light-path AOV (`--aov`, see [Light-path AOV](#light-path-aov)), Cycles comparisons need
**Blender 5.4 Alpha or newer**; `hyp4` has not been run after the v1.2.3 bump/terminator and
per-channel AOV changes, so pre-v1.2.3 Cycles numbers are historical only (`PLAN.md`). The shared
decomposition, the Theia-AOV-against-Hyperion-AOV check and the Cycles comparison procedure are in
[Harmonia's AOV design](https://github.com/McNopper/Harmonia/blob/main/LIGHT_PATH_AOV_DESIGN.md).

### Screenshots

`tools/generate_gallery.ps1` renders the 30 gallery scenes at 1280×720 with 256 frames into
`screenshots/`; the 4 Playground views and 2 static light-off Bistro views are rendered from their
converted scene TOMLs at the same budget with validation layers on (36 README PNGs in all).
Hyperion's gallery of the same scenes uses 64 samples per pixel, because 256 is too slow for the
whole set and fireflies are acceptable in a showcase image. A parity reference is a separate
artifact: a clean Hyperion EXR at 256 samples per pixel and 320×240. A release regenerates the
gallery with validation on and runs the Vulkan validation gate.

### Running on a shared machine

Tests are serialized and the GPU jobs (renders, the gallery, parity comparisons) saturate the GPU.
Run one job at a time and one repository's test suite at a time. A capture lowers its own CPU
priority, which helps during the capture but is no license for two captures at once. On a desktop
machine that must stay responsive to other applications while a batch capture runs, set
`HARMONIA_GPU_THROTTLE_PROFILE=courteous` (low Vulkan global queue priority, low per-queue priority,
WDDM below-normal GPU process priority, and a `80%` duty-cycle target; `HARMONIA_THROTTLE_DUTY_PCT`
adjusts the duty cycle, `server` stays full speed). See [Running](#running) and
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#environment-variables).

On a machine another person, process or agent works on, set
`HARMONIA_GPU_THROTTLE_PROFILE=shared`: the courteous values, the below-normal CPU class also
for the interactive window, the device-memory budget guard everywhere (`always`), the
foreign-pressure warning (`memory pressure:` lines that split the device-local usage into this
process's own part and the other processes'), the thread cap of `HARMONIA_CPU_THREADS` and the
host-commit warning, with every explicit variable winning over the profile. One INFO line at
start-up names the profile and the source of every value. The rule above does not change: the
profile makes one GPU job courteous, it does not make two fit. The profile and the advisories
are documented in
[Harmonia's README, Shared machine](https://github.com/McNopper/Harmonia/blob/main/README.md#shared-machine).

---

## Running

```powershell
build/theia.exe --scene cornell_classic                               # interactive window
build/theia.exe --scene cornell_classic --output out.exr               # headless capture
build/theia.exe --scene shaderball_base --width 640 --height 480      # smaller window
```

There is no `--offscreen` flag: a capture starts when `--output` is given. The window stays black
while the scene uploads and the pipelines are built (several seconds on heavy scenes such as
`ABeautifulGame`), and every resize rebuilds the passes at the new resolution and restarts the
accumulation.

### Flags parsed by Theia

These flags are read in `src/demo/main.cpp`.

| Flag | Default | Meaning |
|------|---------|---------|
| `--sms-mode off\|local\|reuse` | `local` | Manifold sampling: `off` is plain path tracing, `local` evaluates one independent receiver chain per pixel, `reuse` adds a temporal merge and spatial reservoir reuse (experimental) |
| `--no-restir-pt` | ReSTIR PT on | Falls back to the direct-light reservoir alone (temporal reuse only) and the classic per-sample multi-bounce walk |
| `--no-restir-pt-path` | on | Keeps ReSTIR PT but replaces the path reservoir with the classic per-sample multi-bounce walk |
| `--no-restir-di` | on | Disables the direct-light reservoir. It has no effect while ReSTIR PT is on, because that reservoir already holds the direct-light candidates. Together with `--no-restir-pt`, the forward pass's rect lights remain the only emissive direct lighting; on IBL-only scenes the ordinary path retains primary environment NEE |
| `--no-restir-di-temporal` | temporal merge on | Diagnostic: disables only the previous-frame merge in `restirDiDirect`; initial candidates, primary environment NEE, visibility and final normalization stay unchanged. This also applies to the direct reservoir used by ReSTIR PT; PT's spatial reuse remains enabled |
| `--taa`, `--no-taa` | on | TAA in the interactive window. `--taa` combined with `--output` is rejected (exit code 2), because TAA would double-filter the accumulation |
| `--no-camera-jitter` | jitter on | Disables the sub-pixel camera jitter in the interactive window; ignored in a capture |

An unknown argument is an error (exit code 2).

| Exit code | Meaning |
|-----------|---------|
| `0` | The capture was written, or the window was closed |
| `1` | A frame, a wait or a load failed; a resize could not be completed; a presentation error other than a resize was reported; a memory guard refused the load or the run. The device is brought to rest first, and a capture never exports a partial image |
| `2` | A command-line error |
| `3` | The host ran out of memory: a failed host allocation (`std::bad_alloc`) ends with one `host memory exhausted` ERROR line that names the available host commit and this exit code instead of terminating the process. `HARMONIA_FAIL_OVER_HOST_BUDGET=1` refuses such a load earlier with exit code 1 |

### Shared flags Theia relies on

The remaining flags are parsed by Harmonia's `CliParser`. The complete list, including the
`--denoiser-*` options, is in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#command-line-flags).
The ones that matter for Theia:

| Flag | Default in Theia | Meaning in Theia |
|------|------------------|-------------------|
| `--scene <name\|path>` / `-s` | `cornell_classic` | A bare name resolves against the assets directory (below); a bare argument without a flag also names the scene |
| `--output <file>` / `-o` | — | Capture mode: accumulate `--offscreen-frames` frames, write, exit. With a `.png` path only the PNG is written; with any other path an EXR at that path and a PNG with the same stem |
| `--offscreen-frames <n>` | `4` | Frames accumulated in a capture (at least 1). This is the convergence quality |
| `--width <n>`, `--height <n>` | `1024`, `768` | Window size, and the image size of a capture |
| `--frames-per-flip <n>` | `1` | Accumulation frames per swapchain flip in the window |
| `--sequence-frames <N>`, `--frame <n>`, `--capture-every-ms <f>`, `--start-seconds <f>` | off, `0`, –, – | Animation sequences and time-based captures |
| `--rng-seed <n>` | `305419896` (`0x12345678`) | Base seed of the stochastic stages. Same seed, binary, scene, frame count and resolution repeat `cornell_classic` pixel for pixel; some scenes repeat only within a small Monte-Carlo envelope, and a local stress-test scene does not repeat pixel for pixel ([Known limitations](#known-limitations)) |
| `--no-postfx` | off | Denoiser, lens glare and TAA off in the window, and the glare in a capture |
| `--glare <f>`, `--glare-threshold <f>` | `0`, `1.0` | Lens glare, a presentation stage of Harmonia ([Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#lens-glare)). It is in the PNG of a capture and never in its EXR |
| `--validation` / `--no-validation` | on | Vulkan validation layers (`VK_LAYER_KHRONOS_validation`). On by default; `--no-validation` is an interactive-only opt-out, never used in tests, captures or gates. A VUID is a defect to fix |
| `--aov` | off | Opt-in light-path AOV second dispatch (`shaders/gi_aov.comp.slang` `aovMain`): writes `<stem>_aov.exr` on an EXR capture (`Combined` + 8 buckets). Decomposes the AOV walk's own shared-estimator path trace, not the production ReSTIR terms or raster base ([Light-path AOV](#light-path-aov); [Harmonia AOV design](https://github.com/McNopper/Harmonia/blob/main/LIGHT_PATH_AOV_DESIGN.md)) |
| `--indirect-ambient <f>` | `0.0` | Accepted by the shared parser and forwarded to the forward pass's push constants; no Theia shader reads it, so it does not change the image |
| `--deterministic-replay`, `--rng-debug` | off | Accepted by the shared parser; no Theia shader reads the flags they set |

Scenes and assets are resolved relative to the Aether assets directory that CMake baked into the
executable (`THEIA_ASSETS_DIR`). Without an override that is the clone that FetchContent makes of
Aether inside the build directory; with `-DFETCHCONTENT_SOURCE_DIR_AETHER=<path>` it is that working
tree. Editing any other Aether checkout has no effect on the render, and two "different" edits then
give identical metrics.

### Interactive window

```text
WASD          move the camera
Right mouse   hold to look around
Q / E         move down / up
Mouse wheel   slower / faster movement
[ / ]         decrease / increase exposure (EV100) by 0.5 stops
ESC           release the mouse; press again to quit
```

A stationary camera accumulates; moving it shows TAA-stabilized single samples. The window title
shows the frame rate, frame time and EV100.

### Debug environment variables

All of them are read once at start-up. "Set" means any value except an empty one or one starting
with `0`. `THEIA_SMS_DIAGNOSTICS`, `THEIA_PASS_TIMING` and `THEIA_FAULT_STAGE_ISOLATION` take
exactly the value `1`; every other value keeps the feature off.

| Variable | Default | Meaning |
|----------|---------|---------|
| `THEIA_FORCE_GD3` | unset | Set: skip device-generated commands and use the indirect mesh-task draw |
| `THEIA_SINGLE_PASS` | unset | Set: bypass the two-pass occlusion culling; one opaque pass draws every meshlet |
| `THEIA_DISABLE_HIZ` | unset | Set: keep the two passes but skip the occlusion test, so every meshlet is drawn |
| `THEIA_NO_RECONNECTION` | unset | Set: disable the reconnection shift; every reused path is replayed in full |
| `THEIA_SHIFT_MASK=<n>` | `3` | Bit mask of the reconnection shift. `0`: replay only. Bit 1 (`2`): hybrid rule for the reconnection vertex (see the GI pass); without it the first secondary vertex is always used. Bit 2 (`4`): allow the multi-hop shift for reconnections at the fourth vertex; without it those records fall back to replay. Bit 0 (`1`) is not read on its own, so `2` and `3` behave alike |
| `THEIA_BIAS_CORRECTION=<n>` | `1` | Bias correction of the direct-light reservoir's temporal and spatial merges. `1` (default) and `0` compute the same formula, `w_sum / (p_hat · M)`, which is the `OFF` mode of NVIDIA's RTXDI. `2` additionally rejects a reused sample that its source pixel could not have generated (one conservative visibility test per source). Larger values are clamped to `2` |
| `THEIA_MATERIAL_LOD=<0\|1>` | on in the window, off in captures | Force the material LOD tier |
| `THEIA_RADIANCE_CACHE=<0\|1>` | on in the window, off in captures and for animated or deforming scenes | Force the radiance cache |
| `THEIA_SMS_PARTITION=<1..32>` | `16` | Resolution of the trust-region partition that builds the manifold-sampling prior; `1` removes the partition. Out-of-range values keep the default |
| `THEIA_SMS_DIAGNOSTICS=1` | unset | Allocate a 64-slot diagnostics buffer and log manifold-sampling counters after each frame |
| `THEIA_DEBUG_RAY_HIT_MODE=<f>` | `0` | Debug view of the primary ray hit, drawn by the forward pass instead of its shading. `1`: base color of the re-traced hit. `2`: its shaded radiance without normal maps, which is direct light and emission only, so a scene lit only by the environment renders black. `3`: on the transparent pass the material index as color (0 red, 1 green, 2 blue, anything else yellow); on the opaque pass it behaves as `2`. Clamped to 0..6; values above 3 have no effect |
| `THEIA_PASS_TIMING=1` | unset | Log the GPU time of the GI, motion-vector and TAA passes once per frame, for example `timing: gi 4.32 ms \| motion 0.10 ms \| taa 0.62 ms` |
| `THEIA_FAULT_STAGE_ISOLATION=1` | unset | Offscreen, non-SMS async-capture fault localization: submit and observe initial graphics, GI emit, indirect replay, GI combine, motion and final graphics separately. Log 64-bit GPU timestamp intervals, finite host waits, frame/slot/queue/signal identities and total frame wall time. Query timeout/unavailability is pending, not a TDR diagnosis. This diagnostic changes scheduling and is not a production performance or parity mode |
| `HARMONIA_FRAME_TIMING=1` (a switch of the shared library) | unset | With `--output`: wait for each accumulation frame and log its render time (`frame_timing_ms:<i>:<ms>`); Theia adds `camera_timing_ms:<ms>` for extracting a node-bound camera's pose from the evaluated scene and `tick_timing_ms: stamp <ms> \| tlas <ms>` for evaluating and stamping the instances, then synchronizing their transform/bounds buffers and updating the acceleration structure |
| `HARMONIA_TEXTURE_MIP_CHAIN` (shared library) | capture: level-0-only, interactive: full chain | Material-texture mip policy (`1`/`on` full chain, `0`/`off` level 0 only). `--output` captures disable material LOD and only sample LOD 0, so they skip storing unused mip levels (~25 % texture memory saved; mip 0 and pixels unchanged). Set `1` when forcing `THEIA_MATERIAL_LOD=1` in a capture. Non-crash budget guards `HARMONIA_FAIL_OVER_BUDGET=1` and `HARMONIA_MAX_DEVICE_MEMORY_MIB` are documented in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#environment-variables) |
| `THEIA_STATIC_HOST_MESH_DATA` | `release` (default) | Static CPU vertex/index host arrays (`MeshData`) are released after scene build (meshlets, emissive inventory, BLAS/TLAS already built; bounds cached so `objectAabb()` is unchanged), cutting host RAM/commit pressure by hundreds of MiB on heavy scenes. Dynamic (skinned/morphed) meshes always keep host arrays for deform/refit. Set `0` or `keep` to retain static host arrays for debugging/inspection. Never changes GPU buffers or images |
| `HARMONIA_GPU_THROTTLE_PROFILE` (shared library) | `server` (full speed) | Set `courteous` or `desktop` on a desktop machine so renders yield GPU scheduling and give other apps idle time: low Vulkan 1.4 global queue priority (probed, with fallback), low per-queue priority, WDDM below-normal GPU process class on Windows, and `80%` duty-cycle captures. Set `shared` on a machine other agents work on: the same values plus the below-normal CPU class for the interactive window and the budget guard everywhere, every explicit variable winning over it ([Running on a shared machine](#running-on-a-shared-machine)). Individual overrides: `HARMONIA_GPU_LOW_PRIORITY=0\|1`, `HARMONIA_THROTTLE_DUTY_PCT=1..100` (`100` = no sleeps), `HARMONIA_THROTTLE_MAX_SLEEP_MS` (default `100`). Never changes pixels or frame indices; details in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#environment-variables) |
| `HARMONIA_SMS_FRAME_DEADLINE_S` | `60` | Bound of one manifold-sampling frame in seconds (a finite number between 1 and 86400; anything else keeps the default and is warned once): a queue that has not reached Ready by then fails the frame with its diagnostics dumped. It reaches `GiPass::Config::smsFrameDeadlineSeconds` through `smsFrameDeadlineSeconds()` in `src/theia/gi/GiPass.hpp` |
| `HARMONIA_DRAIN_DEADLINE_S`, `HARMONIA_ONE_SHOT_TIMEOUT_S`, `HARMONIA_QUIESCE_TIMEOUT_S`, `HARMONIA_PIPELINE_CREATE_TIMEOUT_S` (shared library) | `60`, `60`, `60`, `1200` | The other bounded waits of a run, in seconds: the host's drain of a frame's continuation batches, every one-shot submission, the device-quiescence retry and one pipeline creation (the last with margin over a fresh `theia.gi` driver JIT of 512 s). Same parsing rule; details in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#environment-variables) |
| `HARMONIA_HOST_BUDGET_MIB`, `HARMONIA_HOST_COMMIT_FLOOR_MIB`, `HARMONIA_FAIL_OVER_HOST_BUDGET` (shared library) | `12288`, `2048`, off | The host-commit guard of a scene load: less available host commit than the budget is warned about (or refused with `=1`), under the floor the load is refused or stops, each with exit code 1, before a host allocation can throw. Details in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#memory-guards) |
| `HARMONIA_BUDGET_GUARD_SCOPE`, `HARMONIA_FOREIGN_PRESSURE_WARN_MIB` (shared library) | `capture`, `1536` | Where the device-memory budget guard of `HARMONIA_FAIL_OVER_BUDGET` / `HARMONIA_MAX_DEVICE_MEMORY_MIB` runs (`off`, `capture`, `always`: also the scene load and every 30 frames of the window) and the budget other processes must leave to this one before a `memory pressure:` WARNING reports the own/foreign split of the heap. Details in [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#memory-guards) |

The toggles of the shared library that Theia runs with — the pipeline binary cache
(`HARMONIA_PIPELINE_BINARY_CACHE`), frame timing and present-timing telemetry — are documented in
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#environment-variables).

### Captures

- A capture is the raw estimator result (see the two-mode table above). Raise `--offscreen-frames`
  to converge; 256 frames at 320×240 is the budget the parity thresholds are calibrated for.
- An animated scene captured with `--output` but without `--sequence-frames` restarts the
  accumulation on every tick; the result is a single-sample image of the last tick. Theia logs a
  warning that says so once.
- Motion blur: with Harmonia's `--shutter <0..1>` and `--time-samples <n>` the accumulation frames
  of an output frame are spread over the frame's exposure and the animation is advanced to each
  time sample, so one capture integrates the motion blur. All time samples of an output frame
  accumulate together. The scene needs an animation, the capture `--sequence-frames`, and at
  least `n` accumulation frames per output frame. A shuttered frame is compared with a Hyperion
  frame rendered with the same two flags and the same `--rng-seed`: the position of each time
  sample inside its interval depends on the seed, and two seeds give two different estimates of
  the same blur. The Aether scene `motion_blur` is made for this comparison.
- Distance haze: a scene with a `[haze]` section is captured with it; nothing is switched on for
  it. The Aether scene `haze` is made for the comparison with Hyperion.
- Lens glare: with `--glare <f>` above zero the PNG of every captured frame carries the glare of
  Harmonia's stage, and the EXR does not. The threshold is a luminance of the exposed frame: choose
  it from the frame's values, not from the flag's default (see
  [Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#lens-glare)).
- The capture lowers its own CPU priority for its duration so that the desktop stays usable.

---

## Scenes

Theia loads every scene of the Aether asset collection, the same scenes Hyperion renders. The file
format (`.scene.toml`, `.materials.toml`, OBJ geometry, TOML presets) is described in
[Aether's README](https://github.com/McNopper/Aether/blob/main/README.md#file-format-reference); materials carry `model = "openpbr"`.
Theia has one requirement of its own: a scene must contain a camera placement, that is a `[camera]`
table with `translate` and a rotation, inline or through a preset that provides both. Harmonia's
scene loader rejects a scene without one; a preset that only sets `vertical_field_of_view` or
`ev100` does not satisfy the requirement. An instance/node with `matte = true` is an opaque primary
camera holdout: its raster direct/emissive output and GI contributions are black, while secondary
and shadow visibility remain. Partially opaque matte materials are rejected.

| Use | Scenes |
|-----|--------|
| Quick iteration (small Cornell boxes) | `cornell_classic`, `cornell_spheres`, `cornell_suzanne`, `dragon_teapot` |
| Parity comparison (15 scenes) | the 15 scenes listed in `Harmonia/tools/validation_manifest.toml` (4 Cornell scenes, `dragon_teapot`, `bunny_shaderball`, 8 `shaderball_*`/`openpbr_*` material fixtures and `haze`) |
| Screenshot gallery (30 scenes) | the list in `tools/generate_gallery.ps1` |
| Expensive | `ABeautifulGame`: avoid it for quick test renders; it is used only in gallery renders |

---

## Conventions

- Defects are fixed in the code that owns them. A tolerance is never loosened, and no special case
  or clamp is added, to make a test pass. A compiler warning fails the build and a Vulkan
  validation message is a bug.
- Behavior is parameter-driven. A change in behavior flows through a flag, a config struct, a
  push constant or a `THEIA_*` toggle, and each knob is documented where it lives.
- The path reservoir has no temporal merge, and none is added back. A streamed temporal merge
  re-selects history and double-counts it on heavy-tailed path candidates; measured, it rendered
  cornell indirect lighting 2.8 % too dark at 1024 frames, and capping the sample count does not
  help. Spatial reuse reads the neighbors' unmerged local reservoirs, and accumulation already
  integrates over time. The direct-light reservoir's temporal merge has the same latent bias, which
  is invisible on light-tailed direct lighting.
- The denoiser, TAA and the interactive tiers are presentation stages, never part of the estimator.
  A technique belongs on the converging path only if its contribution vanishes as the sample count
  grows, or if it lives in the interactive-only tier that capture mode bypasses. Neural and
  AI-based techniques are not used.
- Reproducibility is a measured contract, never assumed: `cornell_classic` repeats byte-identical
  run to run, some scenes repeat only within a small Monte-Carlo envelope, and the local stress-test
  scene is known not to repeat pixel for pixel ([Known limitations](#known-limitations)). Theia's
  random numbers come from the pixel, the frame index, the bounce and the base seed. `GiPass` needs
  its per-frame-slot descriptor buffers and the reservoir barrier in `GiPass::record`; both protect
  the frame slots.
- The GPU decides what is drawn. Dispatch counts and per-draw indices are GPU-resident, and the host
  reads back only completion and error status.
- Vulkan features are core or `KHR`/`EXT` only. Vendor extensions (`VK_NV_*`, `VK_AMD_*`,
  `VK_INTEL_*`) are not used. An optional capability is probed and enabled, and its absence must
  leave the image identical.
- Code shared 1:1 with Hyperion goes down into Harmonia; Theia never depends on Hyperion. Includes
  follow the contract in [ARCHITECTURE.md](ARCHITECTURE.md): declared edges only, no cycles, and no
  source file of 1000 lines or more (split along a seam, as `Application.cpp` is: its GI dispatch and
  async-compute path are in `ApplicationCompute.cpp`, its input handling in
  `ApplicationInput.cpp`). Theia's classes live in `namespace theia`.
- A new compute entry point is added to `THEIA_ENTRY_SHADERS` in `CMakeLists.txt`; without it the
  SPIR-V is never compiled and the shader fails to load at runtime. A new Slang module that is not
  every `*.slang` of `shaders/` and of Harmonia's shader directory is already a dependency of every entry (`compile_slang_shaders` globs them).
- Flags specific to Theia go into `src/demo/main.cpp`; flags shared with Hyperion go into
  Harmonia's `CliParser`.
- The contracts of the shared BSDF apply unchanged: hit records carry the raw outward-winding
  normal (`GiHit.geoNormal` is never pre-flipped; consumers flip a local copy by the outgoing
  direction), unperturbed `meshNormal` and `geoNormal` are passed to the shared BSDF so Cycles fd544's
  per-closure bump/terminator multiplier `M_c` inside `evalBSDF`/`sampleBSDF` is applied identically
  at every NEE and continuation site (`pdfBSDF` keeps the exact proposal pdf, no outer Chiang scalar,
  and a zero `meshNormal` default is bit-identical to the legacy BSDF), transmission tints follow
  MaterialX, pure absorbers use the exact Beer-Lambert law, and acceleration structures are built on
  the device only.
- Work is committed per repository and pushed only on request. Dependencies move in coordinated
  releases in the order slang-math, Aether, Harmonia, then Hyperion and Theia; the release commit
  bumps the `FetchContent` `GIT_TAG` pins and project version. Tags are annotated and pushed with
  their commits. GitHub Releases are published as prereleases only after hosted `Build` CI passes
  on both `windows-latest` and `ubuntu-26.04` on the exact release commit (`build.yml` triggers on
  pushes to `main`, not on tags). `git ls-remote --tags origin` equals `git tag -l`.

## Known limitations

- Skinned and morphed meshes skip frustum and occlusion culling until a per-frame bounds update
  exists.
- Motion vectors cover instance transforms only. Per-vertex deformation is not in the motion
  vectors, so TAA can ghost on fast deformation; the accumulation renders each animation state on
  its own and is not affected.
- The manifold-sampling reuse mode is experimental.
- Reproducibility envelope: with the same binary, seed, scene, frame count and resolution,
  `cornell_classic` and `haze` repeat pixel for pixel (`cornell_classic` is byte-identical on repeat
  capture). Some other scenes repeat only within a small Monte-Carlo envelope: measured on v1.2.3
  at 1280×720 and 256 frames, a `shaderball_specular` repeat differed on **0.0027% of pixels by at
  most 3 code values**. A local stress-test scene (not part of the repository) does not repeat pixel
  for pixel: two runs of the same command differ at about **0.1 to 1 percent** of the pixels, at most
  by a few hundredths of a scene-linear unit. The cause is not found ([PLAN.md](PLAN.md#known-limitations)).
  Until it is, do not assume two Theia runs are pixel-equal in a comparison without checking: compare
  against Hyperion (which repeats exactly) or prove a flag leaves the EXR unchanged within one run.

The open items and the measured baselines are listed in [PLAN.md](PLAN.md).

## Where to read more

| Document | Content |
|----------|---------|
| [AGENTS.md](AGENTS.md) | The orientation for coding agents: where things are and which mistakes are easy to make |
| [PLAN.md](PLAN.md) | Outstanding work, working rules, measured baselines and the release history |
| [ARCHITECTURE.md](ARCHITECTURE.md) | The detailed design and the module contract: the layers, modules, the frame, the GPU scene, the host wiring and the machine-checked include contract |
| [tools/README.md](tools/README.md) | Every tool in `tools/`: purpose, call, output, exit codes |
| [RELEASE_NOTES.md](RELEASE_NOTES.md) | Notes of the recent releases |
| [Harmonia README](https://github.com/McNopper/Harmonia/blob/main/README.md) | Command-line flags, scene loading, the material model, the shared shaders, the denoiser and the two-tier output contract, the device layer and the pipeline binary cache, the parity methodology |
| [Harmonia tools](https://github.com/McNopper/Harmonia/blob/main/tools/README.md) | The parity, validation and source-checking tools |
| [Harmonia PLAN.md](https://github.com/McNopper/Harmonia/blob/main/PLAN.md) | The estimator roadmap and the measured parity method (section 7) |
| [Aether README](https://github.com/McNopper/Aether/blob/main/README.md) | The scene, material and preset file formats |
| [Aether AGENTS.md](https://github.com/McNopper/Aether/blob/main/AGENTS.md) | The asset tree and render presets |

## Dependencies

| Library | Purpose |
|---------|---------|
| [Aether](https://github.com/McNopper/Aether) | Scene and material file formats (`.scene.toml` / `.materials.toml` / OBJ), GPU-agnostic CPU data |
| [Harmonia](https://github.com/McNopper/Harmonia) | Shared Vulkan foundation (`harmonia::app::App` host, core, presentation, color, tone mapping, shared GPU types) |
| [Vulkan SDK](https://vulkan.lunarg.com/) | Vulkan 1.4 API, SDL3, volk, VMA, Slang compiler |
| [volk](https://github.com/zeux/volk) | Vulkan loader |
| [VMA](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | GPU memory allocation (via Harmonia) |
| [SDL3](https://libsdl.org/) | Window management and surface |
| [slang-math](https://github.com/McNopper/slang-math) | Mathematics, via Harmonia (transitive FetchContent) |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) | Meshlet generation and mesh optimization |
| [OpenImageIO](https://openimageio.readthedocs.io/) | Image I/O: PNG/JPEG/EXR load and save (via Harmonia; stb and OpenEXR are transitive dependencies) |
| [Slang](https://shader-slang.com/) | Shader compilation (Slang → SPIR-V) |

The `version` in `vcpkg.json` is the manifest's own version, not the project version; it is
not kept in step with `project(... VERSION)`.

## References

The BSDF, volumetric, color-science and denoising references are listed in
[Harmonia's README](https://github.com/McNopper/Harmonia/blob/main/README.md#references), the shared implementation. Below are the
references specific to a real-time renderer.

### Real-time rendering and GPU-driven

| Resource | Relevance |
|----------|-----------|
| Haar & Aaltonen — ["GPU-Driven Rendering Pipelines" (SIGGRAPH 2015, Advances course)](https://advances.realtimerendering.com/s2015/aaltonenhaar_siggraph2015_combined_final_footer_220dpi.pdf) | Indirect draw, GPU command generation, per-cluster culling |
| Khronos — [Mesh Shading for Vulkan](https://www.khronos.org/blog/mesh-shading-for-vulkan) | `VK_EXT_mesh_shader` task/mesh pipeline, `EmitMeshTasksEXT` |
| [Meshoptimizer — Arseny Kapoulkine](https://github.com/zeux/meshoptimizer) | `meshopt_buildMeshlets`, `meshopt_computeMeshletBounds`, cone culling |
| Bitterli, Wyman, Pharr, Shirley, Lefohn & Jarosz — ["Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting" (ACM TOG / SIGGRAPH 2020)](https://doi.org/10.1145/3386569.3392481) | ReSTIR for emissive-triangle direct lighting |
| Lin, Kettunen & Wyman — ["ReSTIR PT Enhanced: Algorithmic Advances for Faster and More Robust ReSTIR Path Tracing" (PACMCGIT 2026)](https://doi.org/10.1145/3804494) | The multi-bounce path reservoir and its reconnection shift |
| Junkins, Kettunen, Lin, Ramamoorthi & Wyman — [Compatibility-Guided Neighbor Selection (HPG 2026)](https://research.nvidia.com/labs/rtr/publication/junkins2026compatibility/) | Neighbor choice for spatial reuse |
| Hong et al. — ["Sample Space Partitioning and Spatiotemporal Resampling for Specular Manifold Sampling" (SIGGRAPH Asia 2025)](https://doi.org/10.1145/3757377.3763927) | Manifold sampling with reservoir reuse |
| Gribb & Hartmann — ["Fast Extraction of Viewing Frustum Planes from the World-View-Projection Matrix" (2001)](https://www.gamedevs.org/uploads/fast-extraction-viewing-frustum-planes-from-world-view-projection-matrix.pdf) | Frustum plane extraction in the cull shader |
| Olsson & Assarsson — ["Tiled Shading" (Journal of Graphics, GPU, and Game Tools 15(4), 2011)](https://doi.org/10.1080/2151237X.2011.621761) | Forward+ light lists |

### Vulkan and API

| Resource | Relevance |
|----------|-----------|
| [Vulkan Specification 1.4](https://registry.khronos.org/vulkan/specs/latest/html/) | `vkCmdBeginRendering`, mesh shaders, ray queries, descriptor indexing, timeline semaphores |
| [Vulkan Roadmap 2024](https://docs.vulkan.org/spec/latest/appendices/roadmap.html) | Khronos feature baseline for Theia (no vendor extensions) |
| [Khronos — VK_EXT_mesh_shader Specification](https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_mesh_shader.html) | Task shader payload, `EmitMeshTasksEXT`, output topology |
| [Khronos — Deprecating host-side acceleration structure builds](https://www.khronos.org/blog/vulkan-ray-tracing-deprecating-host-side-acceleration-structure-builds) | Why acceleration structures are built on the device only |
| [Slang Shading Language](https://shader-slang.com/) | Mesh shader `[outputtopo]`, task payload, `DispatchMesh`, SPIR-V emission |

### Scene and asset formats

| Resource | Relevance |
|----------|-----------|
| [Wavefront OBJ](http://paulbourke.net/dataformats/obj/) | Geometry-only OBJ import (no MTL; materials are assigned in the scene TOML) |
