# Architecture

This document is the detailed design of Theia, the real-time renderer of the family: its layers,
its module contract, the order of its passes, its GPU scene and the way it plugs into Harmonia's
application host. How Theia sits in the whole engine (the five repositories, the layer stack of
the engine, the host contract, the start-up and capture sequences) is described once, in
[Harmonia's ARCHITECTURE.md][harmonia-arch]; this document does not repeat it.

Theia is built in three layers. The bottom layer, `scene`, holds the GPU scene layout. The middle
layer, `renderer`, holds the culling, depth, rasterizer, global-illumination and post-processing
modules that consume the scene. The top layer, `host`, holds the thin demo application.
Dependencies point downward only.

Theia never depends on Hyperion. The two renderers are siblings: code that both of them needs goes
down into Harmonia, and a `hyperion/` include violates the contract.

The diagrams below are generated from the contract by `tools/check_arch.py --diagram` and are
compared with it on every check. The hand-written diagrams are written for Mermaid v13 with the
grid layout, like every diagram of the family.

[harmonia-arch]: https://github.com/McNopper/Harmonia/blob/main/ARCHITECTURE.md

<!-- check_arch: diagram BEGIN -->
### the layers

```mermaid
block-beta
    columns 7
    host["host"]:7
    renderer["renderer"]:5
    space:2
    scene["scene"]
    space:6
```

### layer host - the modules

```mermaid
block-beta
    columns 7
    demo["demo"]:7
```

### layer renderer - the modules

```mermaid
block-beta
    columns 22
    theia_cull["theia/cull"]:4
    theia_depth["theia/depth"]:2
    theia_gi["theia/gi"]:4
    theia_pipelines["theia/pipelines"]:4
    theia_postfx["theia/postfx"]:3
    theia_renderer["theia/renderer"]:5
    theia_camera["theia/camera"]
    space:21
```

### layer scene - the modules

```mermaid
block-beta
    columns 1
    theia_scene["theia/scene"]
```
<!-- check_arch: diagram END -->

## The machine contract

```arch
scan: src
extensions: .hpp, .cpp
exclude: build, _deps, .git
unclassified: error
external: SDL3, harmonia, slang-math, vma, volk
forbidden: hyperion, aether
quotes_relative: true
repo_fallback: false
cycles: true
namespace_root:
namespace_module:
namespace_require:
unresolved: info
within_layer: deny              # undeclared same-layer edges: violations
header_size: error               # the standing bloat rule (hard gate; the bloat queue is drained)
smells: report                 # refactoring-catalog proxies: report-only signals

layer scene
layer renderer
layer host

module theia/scene in scene
module theia/renderer in renderer
module theia/pipelines in renderer
module theia/cull in renderer
module theia/postfx in renderer
module theia/gi in renderer
module theia/depth in renderer
module theia/camera in renderer
module demo in host

allow theia/renderer -> theia/scene
allow theia/renderer -> theia/camera
allow theia/pipelines -> theia/renderer
allow theia/pipelines -> theia/camera
allow theia/cull -> theia/scene
allow theia/pipelines -> theia/scene
allow theia/renderer -> theia/cull
allow theia/renderer -> theia/depth
allow theia/cull -> theia/renderer
allow theia/cull -> theia/depth
allow theia/depth -> theia/renderer
allow theia/postfx -> theia/renderer
allow theia/postfx -> theia/camera
allow theia/gi -> theia/renderer
allow theia/gi -> theia/scene
allow theia/gi -> theia/camera
allow demo -> theia/renderer
allow demo -> theia/scene
allow demo -> theia/cull
allow demo -> theia/postfx
allow demo -> theia/gi
allow demo -> theia/camera
```

The keys of the block mean the same in every repository of the family;
[Harmonia's ARCHITECTURE.md, The machine contract][harmonia-contract] explains them. Three lines
are specific to Theia:

- `external: SDL3, harmonia, slang-math, vma, volk`: the include roots of other
  repositories and libraries. They are counted and reported, never violations.
- `forbidden: hyperion, aether`: an include of a `hyperion/` path is a violation.
  `forbidden: aether`: seam 1 - a renderer consumes the engine's types and includes no header of
  the description library (`tools/check_seams.toml` states the same rule).
- The namespace knobs are not set. Theia's classes live in `namespace theia` by convention; the
  check does not enforce it.

[harmonia-contract]: https://github.com/McNopper/Harmonia/blob/main/ARCHITECTURE.md#the-machine-contract

## The modules

| Layer | Module under `src/` | Content |
|-------|----------------------|---------|
| `host` | `demo` | `Application`, the `harmonia::app::App` subclass that implements `IRenderer` and `IFrameCompletion`. Its code is split into `Application.cpp` (frame recording, camera, resize), `ApplicationInput.cpp` (input handling), `ApplicationCompute.cpp` (GI dispatch and the async-compute path) and `ApplicationDiagnostics.cpp` (optional isolated stage submission). `FaultDiagnostics` owns finite completion observation and timestamp queries. Also `main.cpp`, `ViewAccumulation.hpp` and `EnvImportanceResources.hpp` |
| `renderer` | `theia/renderer` | `ForwardRenderer`, the rasterizer (`ForwardRenderer.cpp`), `PassTimer`, and the two small headers the other modules of the layer share: `RendererConstants.hpp` and `ShaderPath.hpp` |
| `renderer` | `theia/pipelines` | The pipeline and descriptor-set-layout creation of `ForwardRenderer` (`ForwardRendererPipelines.cpp`) |
| `renderer` | `theia/cull` | `GpuCullPass`, `GpuDrivenState`, `LightCuller` |
| `renderer` | `theia/depth` | `HiZPass` |
| `renderer` | `theia/gi` | `GiPass` (`GiPass.cpp`, `GiPassSms.cpp`, `GiPassAov.cpp`) |
| `renderer` | `theia/postfx` | `MotionVectorPass`, `TaaPass` |
| `renderer` | `theia/camera` | Header only: `CameraController.hpp`, `CameraJitter.hpp` |
| `scene` | `theia/scene` | `Scene` and its GPU layouts `GpuInstance`, `GpuInstanceBounds`, `GpuMeshlet` |

Two facts explain edges that look surprising at first:

- `theia/renderer` holds the shared headers `RendererConstants.hpp` and `ShaderPath.hpp`. Every
  other module of the renderer layer includes them, which is why `theia/cull`, `theia/depth`,
  `theia/gi` and `theia/postfx` have edges into `theia/renderer`.
- `theia/pipelines` is the second source file of the `ForwardRenderer` class. The two files call
  each other's members, so they form one static library in the build.
- `theia/scene` implements the scene-builder hooks of Harmonia's scene layer
  (`createTriangleMesh`, `finishBuild`) and owns the top-level acceleration structure. Harmonia's
  scene layer has no ray-tracing code of its own; the shared ray-tracing helpers live in
  `harmonia::scene_rt`.

## The frame in Theia

The stage order is fixed. The columns name the module that records the stage; the last column is
Harmonia's host, which Theia does not change.

```mermaid
---
config:
  layout: grid
---
flowchart TB
  classDef demo fill:#e6f4ea,stroke:#2e7d32,stroke-width:1px,color:#1b5e20
  classDef ras fill:#fce4ec,stroke:#c2185b,stroke-width:1px,color:#880e4f
  classDef gi fill:#fff3e0,stroke:#ef6c00,stroke-width:1px,color:#e65100
  classDef host fill:#e8eaf6,stroke:#3f51b5,stroke-width:1px,color:#1a237e
  classDef hdr fill:none,stroke:none,color:#616161,font-weight:bold

  H1["Application (demo)"]@{ row: 1, column: 1 }
  H2["ForwardRenderer, cull, depth"]@{ row: 1, column: 2 }
  H3["GiPass, postfx"]@{ row: 1, column: 3 }
  H4["Harmonia host"]@{ row: 1, column: 4 }

  ANIM["animation tick<br/>setAnimationTime, camera, DeformPass,<br/>TLAS refit or rebuild"]@{ row: 2, column: 1 }
  JIT["RNG state, view and projection,<br/>Halton jitter, camera-cut check"]@{ row: 3, column: 1 }
  LCULL["light culling<br/>LightCuller, Forward+ tiles"]@{ row: 4, column: 2 }
  CULL["instance frustum cull<br/>GpuDrivenState"]@{ row: 5, column: 2 }
  OP1["opaque pass 1<br/>sky and last frame's visible meshlets"]@{ row: 6, column: 2 }
  HIZ["Hi-Z pyramid<br/>HiZPass"]@{ row: 7, column: 2 }
  OP2["opaque pass 2<br/>remaining meshlets, Hi-Z test"]@{ row: 8, column: 2 }
  TRANS["transparent pass"]@{ row: 9, column: 2 }
  GI["GI pass: main, replay, combine,<br/>SMS batches, AOV dispatch<br/>async compute unless an SMS frame"]@{ row: 10, column: 3 }
  MV["motion vectors<br/>MotionVectorPass (onSceneFrameReady)"]@{ row: 11, column: 3 }
  TAA["TAA<br/>while the camera moves (onSceneFrameReady)"]@{ row: 12, column: 3 }
  ACC["accumulation"]@{ row: 13, column: 4 }
  DEN["A-SVGF denoiser"]@{ row: 14, column: 4 }
  TM["glare, tone map, present"]@{ row: 15, column: 4 }

  ANIM --> JIT
  JIT --> LCULL
  LCULL --> CULL
  CULL --> OP1
  OP1 --> HIZ
  HIZ --> OP2
  OP2 --> TRANS
  TRANS --> GI
  GI --> MV
  MV --> TAA
  TAA --> ACC
  ACC --> DEN
  DEN --> TM

  class ANIM,JIT demo
  class LCULL,CULL,OP1,HIZ,OP2,TRANS ras
  class GI,MV,TAA gi
  class ACC,DEN,TM host
  class H1,H2,H3,H4 hdr
```

- **Animation tick** (`Application::record`). `Scene::setAnimationTime()` applies the host's
  animation clock, the camera bound to a node is placed, `DeformPass` writes skinned or morphed
  vertices, and `Scene::updateTlas()` refits the TLAS (a rebuild every 128th update of an animated
  scene). The accumulation restarts unless a sequence capture owns the frame.
- **Raster.** There is no depth prepass: opaque pass 1 shades fully, and its depth feeds the
  Hi-Z pyramid that pass 2 tests against. Draws are issued GPU-driven, through
  `vkCmdExecuteGeneratedCommandsEXT` or `vkCmdDrawMeshTasksIndirectEXT`; one draw sequence covers
  all instances of a mesh. The fragment populates its material through the shared OpenPBR surface
  module (`applyOpenPbrTextureMaps`, `Harmonia/shaders/surface.slang`), the call the GI pass and
  Hyperion make, with the mesh stage passing the object-space position of the vertex as a varying
  for the texture projections; direct lighting under the analytic lights therefore reads the same
  maps and texture metadata as indirect lighting and as the reference renderer.
- **GI.** The GI pass is the only source of indirect light, reflections, occlusion and
  transmission. When the device has a separate compute queue family and the frame runs no
  manifold sampling, the pass is submitted to that queue in `onBeforeSceneStages()` and overlaps
  the next frame's raster work; a frame with manifold sampling uses the single-queue path because
  its work spans several batches.
- **Light-path AOV dispatch (opt-in, `--aov`).** With `GiPass::Config::aov` set, `GiPass::initialize`
  creates a second compute pipeline from `gi.comp.aovMain.spv` (`src/theia/gi/GiPassAov.cpp`) and
  `GiPass::record` dispatches it once per frame at the end of the record, after the production
  kernels and the manifold-sampling batches; without the flag there is no buffer, no pipeline and
  no dispatch. `CMakeLists.txt` compiles the module with its own custom command from
  `shaders/gi.comp.slang` and `shaders/gi_aov.comp.slang` together as one module (entry `aovMain`),
  so the production kernel's compile inputs stay untouched; `shaders/gi_aov.comp.slang` declares no
  push-constant block of its own and shares the one of `shaders/gi.comp.slang`. The buckets live in
  a host-visible buffer (8 × `float4` per pixel, `VMA_MEMORY_USAGE_GPU_TO_CPU`) on their own
  descriptor set (`[[vk::binding(0, 1)]]`); the AOV pipeline layout is the production set 0 plus
  that set, and the production set-0 layout stays at 36 bindings. Both shapes are kept because the
  driver's pipeline JIT is sensitive to a change of the kernel's codegen or of the set-0 layout
  ([PLAN.md](PLAN.md#known-limitations)). A capture reads the buckets through
  `IRenderer::aovBuckets()` in Harmonia's `RenderSession::captureOffscreen` and writes `<stem>_aov.exr` with
  `saveExrAov`. What the walk computes is in [README: Light-path AOV](README.md#light-path-aov).
- **Post passes.** Motion vectors and TAA are recorded in `Application::onSceneFrameReady()`,
  after the GI pass and all of its continuation batches, because both read the HDR image the GI
  pass writes.
- **Capture identity.** A capture (`--output`) is the raw estimator: TAA is never created, the
  denoiser is off, camera jitter is forced on, and the firefly clamps, the roughness
  regularization and the material LOD tier are off. What each stage computes is in
  [README: How it works](README.md#how-it-works).

A camera move, an animation tick or a resize restarts the accumulation through
`ViewAccumulationGate` (`src/demo/ViewAccumulation.hpp`); TAA is enabled by the same signal.

## The GPU scene

`theia::Scene` subclasses Harmonia's `SceneBase` and so is the `ISceneBuilder` that
`SceneLoader` streams into. Three hooks are Theia's:

| Hook | What Theia does |
|------|-----------------|
| `createTriangleMesh()` | Creates the triangle mesh of Harmonia's `scene_rt` (vertices, indices, BLAS) |
| `buildSceneBuffers()` | Builds the meshlets with meshoptimizer (64 vertices, 124 triangles), uploads every GPU buffer below and synthesizes the emissive lights |
| `finishBuild()` | Builds the TLAS through `scene_rt` with the update flag and releases the static host copies of the meshes (`THEIA_STATIC_HOST_MESH_DATA=keep` keeps them) |

| GPU item | Layout | Content |
|----------|--------|---------|
| `GpuInstance` (40 bytes) | one row per instance | mesh and material index, vertex and index offset and count, meshlet offset and count, kind, flags |
| `GpuInstanceBounds` (24 bytes) | one row per instance | world-space AABB for the frustum cull; skinned meshes use an inflated radius so they are never culled |
| `GpuMeshlet` (32 bytes) | one row per meshlet | vertex and triangle offset and count, object-space center and radius for the Hi-Z test |
| Buffers | `instance`, `instanceBounds`, `material` (Harmonia `GpuMaterial`), `vertex` and `vertexRest`, `index`, `meshlet`, `meshletVertex`, `meshletTriangle`, `light`, `emissiveTriangle`, `emissiveCdf`, `instanceTransform` and `prevInstanceTransform` (motion), `objectId` | the whole scene in device-local memory; dynamic meshes keep their rest pose in `vertexRest` |
| Acceleration structures | one BLAS per unique mesh (Harmonia `scene_rt`), one TLAS owned by `Scene` | refit per animation tick, rebuild every 128th update |
| Descriptor sets | set 0 geometry, set 1 materials, lights, TLAS and the texture-metadata table (binding 6), set 2 environment and lens, set 3 bindless textures (2048 entries) | shared by the forward pass and the GI pass |

The per-frame update path is `syncInstanceTransforms()` for animated instances and the TLAS refit
or rebuild in `updateTlas()`; the rebuilt TLAS has a new address, so the current structure is
rebound into the frame slot's descriptor buffer every frame.

## The host wiring

`src/demo/Application.hpp` declares `class Application final : public harmonia::app::App,
public harmonia::app::IRenderer, public harmonia::app::IFrameCompletion`. The interfaces are
Harmonia's ([Static view of the interfaces][harmonia-interfaces]); Theia implements them as
follows. `App` is the window host of a `RenderSession` - Harmonia's frame orchestration
without a window - which it drives with this `Application` as the client, so the hooks below
are the session's `ISessionClient` and no source of Theia names the session.

| Interface member | Theia's implementation |
|------------------|------------------------|
| `App::renderer()`, `App::sceneBuilder()` | the `Application` itself, and its `Scene` |
| `App::onInitialize()` | creates the `ForwardRenderer`, the light culler, the GI pass and motion vectors, TAA for the interactive window only, and the async-compute pool and semaphores |
| `App::onSceneLoaded()` | builds the `Scene` (`SceneBase::build()`), creates the deformation pass when the scene has skins or morphs, hands the scene to the rasterizer, applies the scene camera and binds the environment-importance CDFs |
| `App::onSceneUnload()` | destroys the scene-side passes before a reload |
| `App::offscreenFrameCount()` | `max(1, --offscreen-frames)`: the convergence quality of a capture |
| `App::onBeforeSceneStages()` | submits the async-compute GI command buffer of the frame slot |
| `App::onSceneFrameReady()` | records motion vectors and, while the camera moves, TAA |
| `App::onUpdate()`, `App::onEvent()` | the camera controller, the accumulation gate, the keys and the mouse |
| `IRenderer::record()`, `IRenderer::onResize()` | one frame as in [The frame in Theia](#the-frame-in-theia); `onResize()` shuts the GI, motion-vector and TAA passes down, resizes the rasterizer and the light culler, and re-creates the passes |
| `IRenderer::outputStageMask()`, `outputAccessMask()` | compute-stage access while the GI pass writes the HDR image, color-attachment access otherwise |
| `IRenderer::gNormalView()`, `gDepthView()`, `motionVectorView()` | the G-buffers of the forward pass and the motion vectors, for the shared denoiser |
| `IRenderer::frameCompletion()`, `IFrameCompletion::ready()`, `recordContinuation()` | the `Application` itself; a frame with manifold sampling reports readiness through the SMS work queue and records one bounded batch per continuation |

Not overridden: `App::onResized()` and the capture diagnostics of `IRenderer`, which keep their
defaults.

[harmonia-interfaces]: https://github.com/McNopper/Harmonia/blob/main/ARCHITECTURE.md#static-view-of-the-interfaces

## Changing the contract

- Add an include only along a declared edge. A new dependency is first declared as an `allow` line
  in the contract, then used.
- New code goes into the module that owns the data or the pass. A new module is declared in the
  contract together with its layer.
- A file with 1000 lines or more is split along a responsibility. `Application.cpp` was split
  when the GI dispatch and the async-compute submission moved to `ApplicationCompute.cpp`, again
  when the input handling moved to `ApplicationInput.cpp`, and `ForwardRenderer.cpp` when the
  pipeline creation moved to
  `src/theia/pipelines/ForwardRendererPipelines.cpp`.
- The build follows the contract. `CMakeLists.txt` links every module as its own target
  (`theia_scene`, `theia_camera`, `theia_depth`, `theia_cull`, `theia_renderer`, `theia_gi`,
  `theia_postfx`, `theia_demo`) in the direction of the contract, so a symbol that is used across
  an undeclared edge also fails to link. `theia_renderer_core` is the header-only part of
  `theia/renderer`.
- The `arch` block and the generated diagrams between the `check_arch` markers are the only
  machine-read parts of this document. Change the block only when the architecture changes, then
  regenerate the diagrams with `python tools/check_arch.py --diagram`; a stale diagram is reported
  as diagram drift. How to change a contract, with the procedure and the `--derive` draft, is in
  [Harmonia's ARCHITECTURE.md][harmonia-change].
- The seam rule `forbidden: aether` is also checked by `python tools/check_seams.py --repo .`
  against `tools/check_seams.toml`, in every source file of the repository including the tests.

[harmonia-change]: https://github.com/McNopper/Harmonia/blob/main/ARCHITECTURE.md#changing-the-contract

## Shapes that are intentional

Some module relationships look like refactoring targets but are deliberate:

- The chain `demo` → `theia/renderer` → `theia/scene` is the layering itself, not a pass-through to
  collapse.
- The async-compute submission flow stays in `Application` (`onBeforeSceneStages`). It implements a
  hook of the host and submits to queues that the host provides; moving it into a renderer class
  would invert that relationship.
- `Scene::uploadBuffer` is an adapter between Harmonia's expected-value API and the `VkResult` plus
  output-parameter style of the scene build. It is applied uniformly and is not a layer to remove.
