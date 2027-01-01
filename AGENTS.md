# AGENTS.md — Theia

Short orientation for coding agents working in this repository. The reference for people, the full
description of the renderer, its flags, the build, the verification steps and the conventions, is in
[README.md](README.md). Outstanding work, measured baselines and the release history are in
[PLAN.md](PLAN.md).

## What this repository is

Theia is the real-time renderer of a five-repository family. It draws each frame with a GPU-driven
mesh-shader rasterizer and a hardware-ray-traced global-illumination pass, and it converges to
Hyperion, the family's offline reference renderer, through frame accumulation. Both renderers call
the same path integrator (`Harmonia/shaders/path_integrator.slang`) and the same OpenPBR BSDF
(`Harmonia/shaders/bsdf.slang` and `Harmonia/shaders/bsdf_shared.slang`), so
a parity difference is almost always caused by an input that one renderer assembles differently
(camera, exposure, scene data), not by the estimator.

```mermaid
---
config:
  layout: grid
---
flowchart LR
    SM["slang-math<br/>math"]@{ row: 2, column: 1 }
    A["Aether<br/>file format"]@{ row: 2, column: 2 }
    H["Harmonia<br/>shared Vulkan library"]@{ row: 3, column: 3 }
    Hy["Hyperion<br/>offline path tracer · reference"]@{ row: 2, column: 4 }
    T["<b>Theia</b><br/>real-time renderer"]@{ row: 4, column: 4 }
    SM --> A
    SM --> H
    A --> H
    H --> Hy
    H --> T
```

Aether and Harmonia are consumed through CMake `FetchContent`. The application is a thin
`harmonia::app::App` subclass that injects a `harmonia::app::IRenderer`; Harmonia owns the window,
accumulation, denoiser, tone mapping and presentation.

## Where things are

| Path | Content |
|------|---------|
| `src/demo/Application.cpp` | Frame recording, the camera, resize |
| `src/demo/ApplicationInput.cpp` | Input handling: the keys, the mouse look, the EV100 keys |
| `src/demo/ApplicationCompute.cpp` | GI dispatch (`buildGiFrameParams`), the async-compute path, camera placement |
| `src/demo/ApplicationDiagnostics.cpp`, `src/demo/FaultDiagnostics.hpp`, `src/demo/FaultDiagnostics.cpp` | The opt-in fault-stage isolation of `THEIA_FAULT_STAGE_ISOLATION=1`: per-stage submissions with finite waits and timestamp intervals |
| `src/demo/RestirDiCli.hpp` | The `--no-restir-di` and `--no-restir-di-temporal` options |
| `src/demo/main.cpp` | Flags specific to Theia; shared flags come from Harmonia's `CliParser` |
| `src/theia/renderer/`, `src/theia/pipelines/` | `ForwardRenderer`, the rasterizer (one class, two source files) |
| `src/theia/cull/`, `src/theia/depth/` | Instance frustum cull, draw issue, Forward+ light lists, Hi-Z pyramid |
| `src/theia/gi/` | `GiPass`: GI compute stage and manifold-sampling wiring |
| `src/theia/postfx/` | Motion vectors and TAA |
| `src/theia/scene/` | `Scene`: meshlets, GPU buffers, BLAS and TLAS |
| `shaders/gi.comp.slang` | The GI stage: direct-light reservoir, path reservoir, shifts |
| `shaders/forward_render.frag.slang` | Forward shading |
| `ARCHITECTURE.md` | Theia's detailed design: layers, modules and the machine-checked include contract, the frame, the GPU scene, the host wiring. The whole engine (system architecture, software architecture; static and dynamic views) is described once in [Harmonia's ARCHITECTURE.md](https://github.com/McNopper/Harmonia/blob/main/ARCHITECTURE.md) |

The stage order is fixed: GI pass, motion vectors, TAA, then the shared accumulation, denoiser and
tone mapper. Motion vectors and TAA are recorded in `Application::onSceneFrameReady`, after the GI
pass and all of its continuation batches. See [Frame pipeline](README.md#frame-pipeline).

## Running

```powershell
build/theia.exe --scene cornell_classic --output out.exr    # headless capture: EXR + PNG
build/theia.exe --scene shaderball_base                     # interactive window
build/theia.exe --scene cornell_classic --output out.exr --offscreen-frames 256 --width 320 --height 240
```

- There is no `--offscreen` flag; `--output` starts a capture. Convergence quality is
  `--offscreen-frames`.
- Flags specific to Theia: `--sms-mode`, `--no-restir-pt`, `--no-restir-pt-path`, `--no-restir-di`,
  `--no-restir-di-temporal`, `--taa` / `--no-taa`, `--no-camera-jitter`. They, the shared flags Theia relies on and every
  `THEIA_*` debug variable are listed in [Running](README.md#running); the complete table of
  shared flags is in Harmonia's README.
- A capture (`--output`) is the raw estimator result: denoiser, TAA, firefly clamps, the
  roughness regularization, the material LOD tier and the radiance cache are off, and camera jitter
  is forced on. Fireflies in a capture are true variance (`--denoise-capture` touches only
  presentation outputs, never the primary EXR).
- A scene with a `[haze]` section renders with distance haze through `Harmonia/shaders/haze.slang`.
  Haze is scene transport in the estimator, not postfx, so it is in the EXR; Hyperion applies the
  same module ([Global-illumination pass](README.md#global-illumination-pass)).
- Motion blur comes from Harmonia's `--shutter` and `--time-samples`: the accumulation frames of
  an output frame are spread over the exposure and all of them accumulate into one image. Compare
  a shuttered frame with Hyperion rendered with the same flags and the same `--rng-seed`.
- Lens glare comes from `--glare` / `--glare-threshold`: in the PNG of a capture, never in the EXR.
  `--no-postfx` turns off denoiser, glare and TAA.
- A black window at start-up and after every resize is normal while pipelines are built.

## Parity and screenshots

The parity budget is 320×240, a Hyperion reference at 256 samples per pixel and 256 Theia frames
(`--offscreen-frames 256`), over the 15 scenes in `Harmonia/tools/validation_manifest.toml`. The
limits (`mean_diff` ≤ 120, `rel_mse` ≤ 250, SSIM ≥ 0.6, `lum_hist_corr` ≥ 0.8, never loosened) and
scripts are Harmonia's ([README](https://github.com/McNopper/Harmonia/blob/main/README.md#parity-methodology),
[tools](https://github.com/McNopper/Harmonia/blob/main/tools/README.md)). A parity reference must be clean: Hyperion at 256 spp
EXR, never a low-spp reference. Harmonia's `check_vulkan_validation` default gate = 60 runs
(15 scenes × 2 renderers × plain+glare). Cycles references need Blender 5.4 Alpha+; `hyp4` is not run on
v1.2.3 yet. The gallery in `screenshots/` is 1280×720 at 256 frames, validation on (36 README
PNGs incl. 4 Playground + 2 Bistro); Hyperion gallery uses 64 spp. See
[Testing](README.md#testing) and
[Parity against Hyperion](README.md#parity-against-hyperion).

## Gotchas

Each of these has cost a debugging cycle.

- Assets come from `THEIA_ASSETS_DIR` baked at configure time (`build/_deps/aether-src` unless
  `-DFETCHCONTENT_SOURCE_DIR_AETHER` is set). Editing another Aether checkout gives byte-identical
  "different" renders ([Running](README.md#running)).
- The GI pass is the only source of indirect light, reflections, occlusion and transmission; there
  is no mode without it.
- Do not reintroduce a temporal merge of the path reservoir: it double-counts re-selected
  heavy-tailed history, and spatial reuse plus accumulation already integrates over time
  ([Conventions](README.md#conventions)).
- `GiHit.geoNormal` is raw outward-winding and never pre-flipped; `dot(geoNormal, wo) < 0` selects
  dielectric exit (inverted IOR, TIR). Forward `meshNormal` and `geoNormal` to shared BSDF calls
  ([Conventions](README.md#conventions)).
- Primary GI surface comes from the re-traced closest hit, not the rasterizer's instance index in
  the GI buffer. Do not reintroduce an index-equality check (black holes on overlapping glass):
  [Global-illumination pass](README.md#global-illumination-pass).
- Bulk subsurface/transmission scattering uses shared `runMediumWalk` with per-channel extinction;
  pure absorbers take exact Beer–Lambert: [Global-illumination pass](README.md#global-illumination-pass).
- Manifold sampling needs emissive triangles and `max_depth` ≥ 3 (adapter
  `shaders/sms_scene.slang`). A failed shading reconstruction never proves a shadow ray is clear.
  The host never accumulates an unfinished frame:
  [Specular manifold sampling](README.md#specular-manifold-sampling).
- Register new compute entries in `THEIA_ENTRY_SHADERS` in `CMakeLists.txt`, or their SPIR-V is never
  compiled; shared modules need no list, every `*.slang` of `shaders/` and of Harmonia's shader
  directory is already a dependency of every entry ([Conventions](README.md#conventions)).
- CI compiles every `THEIA_ENTRY_SHADERS` entry at `-O2` (Slang 2026.23.1; the old -O0 CI switch is
  gone) ([Lint and continuous integration](README.md#lint-and-continuous-integration)).
- One mesh draw sequence: `SV_DrawIndex` counts within a sequence, so a sequence per instance
  would read entry 0; the task shader uses workgroup id
  ([GPU culling](README.md#gpu-culling-and-hi-z-occlusion-culling)).
- Descriptor ranges carry buffer creation sizes, never rounded memory-requirement sizes.
  Per-slot descriptor buffers and the barrier in `GiPass::record` protect captures
  ([Conventions](README.md#conventions)).
- Camera placement is mandatory (`translate` + rotation, inline or preset);
  [Scenes](README.md#scenes). Animated `--output` captures need `--sequence-frames`, else
  accumulation restarts every tick ([Captures](README.md#captures)).
- TLAS rebuilds (every 128th update of an animated scene, every update of a non-updatable one)
  create a new structure/address: rebind the current TLAS into the frame slot's descriptor buffer
  each frame ([Animation](README.md#animation)).
- Non-skinned instance cull bounds are recomputed and uploaded with animated transforms
  ([GPU culling](README.md#gpu-culling-and-hi-z-occlusion-culling)). Skinned/dynamic meshes use an
  inflated `kSkinnedBoundsRadius` envelope (`Scene.cpp`) so they are effectively never culled
  ([Known limitations](README.md#known-limitations)).
- Repeatability is not universal: `cornell_classic` repeats byte-identical, other scenes can
  differ within a small Monte-Carlo envelope, and the local stress-test scene differs on 0.1–1 %
  of pixels. Never take two Theia runs as pixel-equal without checking
  ([Known limitations](README.md#known-limitations)).
- Every term the GI pass adds to a pixel goes through the haze of a scene with a `[haze]`
  section: the terms of the main kernel through `compositePixel` (`hazePixel`), a term added after
  that composite through `hazeTransmittance` (the path reservoir of `combineMain`, and the
  estimate of the manifold sampling, which carries it in the weight of its work record). A
  pixel that leaves the kernel before its terms keeps the forward pass's radiance through
  `hazeForwardRadiance`. A new term that takes none of these roads is too bright in a hazed
  scene.
- The main GI kernel returns early for a background pixel or a visibility miss under manifold
  sampling, before its emit stage. A later kernel that reads
  per-pixel state must get a valid value for those pixels too: `combineMain` runs for every
  pixel and trusts `t_ptParams[pixelIdx].misc.z`, which the kernel clears at its top;
  `initializeSmsPixel` does the same for the manifold-sampling slots. A new per-pixel buffer
  without such a reset keeps the state of the last frame in which the pixel showed geometry.

## Test scenes

- Quick iteration: `cornell_classic`, `cornell_spheres`, `cornell_suzanne`, `dragon_teapot`.
- `ABeautifulGame` is expensive; do not use it for quick test renders.

## Build and test

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
      -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl `
      -DCMAKE_TOOLCHAIN_FILE="<vcpkg-root>/scripts/buildsystems/vcpkg.cmake"
cmake --build build
ctest --test-dir build -E "FrameFixture" --output-on-failure
```

- **Owner test policy (2026-12-19).** The long `FrameFixture` tests are **on demand only**
  (bug investigation or owner request) and **never a release gate**. `ctest -E "FrameFixture"`
  is the non-long selection; what a build registers depends on the checkout, because the check
  entries (`test_tidy`, `test_arch`, `test_docs_refs`, `test_seams`, `test_check_seams`, `test_check_dead`, `test_mermaid` where Node and the Mermaid install exist, and `test_dead` where the sibling checkouts
  exist) sit next to the gtest entries. The counts live in one place:
  [Module tests](README.md#module-tests). Unfiltered `ctest` and `verify-full` run the slow
  `FrameFixture` tests too.
- **Validation stays on.** `VK_LAYER_KHRONOS_validation` is on by default; `--no-validation` is
  interactive-only, never for tests/captures/gates; a VUID is a defect.
- Tests are serialized (`RUN_SERIAL`) and GPU jobs saturate the GPU: **one job and one
  repository's suite at a time**. `ctest -LE analysis` runs tests without the `analysis` label.
- `tools/check_arch.py` measures `src/` against `ARCHITECTURE.md`. The `arch` block in that file is
  the contract and changes only when the architecture itself changes; the diagrams between the
  `check_arch` markers are regenerated with `--diagram`. `CMakeLists.txt` mirrors the module graph
  as target links, so using a symbol across an undeclared edge also fails to link. See
  [ARCHITECTURE.md](ARCHITECTURE.md).
- CI (`.github/workflows/build.yml`) builds on Windows and Linux and runs the lint job: the
  formatting, cppcheck, ruff, bandit and workflow lints, the vcpkg advisory check, the
  architecture, seam and documentation gates (the same commands as `test_arch`, `test_seams`
  and `test_docs_refs`)
  and the Mermaid check. It never runs the GPU module suite. Build warning-clean and run the lint
  commands locally before pushing
  ([Lint and continuous integration](README.md#lint-and-continuous-integration)).
- Details, the Linux recipe and the analysis lanes are in
  [Building](README.md#building) and [Testing](README.md#testing).

## Conventions

- Defects are fixed in the code that owns them. A tolerance is never loosened to make a test pass;
  a Vulkan validation message is a bug; a compiler warning fails the build.
- Behavior is parameter-driven (flags, config structs, push constants, `THEIA_*` toggles), and
  each knob is documented where it lives.
- Code shared 1:1 with Hyperion goes down into Harmonia. Theia never depends on Hyperion.
- Vulkan features are core or `KHR`/`EXT` only; no vendor extensions.
- The denoiser, TAA and the interactive tiers are presentation stages, never part of the
  estimator; no neural or AI-based techniques.
- The GPU decides what is drawn; the host reads back only completion and error status.
- No source file of 1000 lines or more (`header_size: error`, `>= 1000` fails); classes live in `namespace theia`.
- Commits are per repository; push only on request. See
  [Conventions](README.md#conventions).
