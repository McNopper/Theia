# Theia v1.3.0-pre-alpha (2026-12-28) - prerelease

Minor prerelease consuming **Harmonia v1.3.0-pre-alpha** and **Aether v1.3.0-pre-alpha** (both
`FetchContent` `GIT_TAG` pins bumped in the release commit; slang-math `v1.0.0-pre-alpha` via
Harmonia). Project version is `1.3.0`. Gains Harmonia's memory-footprint and budget-safety work
(static BLAS compaction on non-updateable BLAS, level-0-only material texture uploads in
estimator-pure captures where material LOD is off and every shader samples explicit LOD 0, VMA
budget-mode pool sizing, memory-priority default off, and non-crash budget guards); Theia also
sets the DGC preprocess buffer priority to neutral `0.5` (`ForwardRendererPipelines.cpp`).
Static host CPU mesh arrays are released after scene build by default (`THEIA_STATIC_HOST_MESH_DATA`
`0`/`keep` retains them; dynamic meshes always retain host arrays), cutting host private commit
before capture by 729.1 MiB and working set by 728.6 MiB on Playground in a
controlled same-binary A/B with identical GPU memory. Sampled LOD-0 pixels and estimator math
are unchanged (measured below). GitHub Release published as a prerelease only after hosted `Build`
CI passes on Windows and Linux on the exact release commit.

## Verification (local Windows, validation layers on)

- Release non-long selection (owner policy 2026-12-19; 15 `FrameFixture` long tests on demand
  only, never a release gate): `ctest -E "FrameFixture" --output-on-failure -j 1` **106/106 passed, 0 failed, 0 skipped**
  (exit 0, 65.6 s; `test_tidy` and `test_arch` and all 5 AOV contract tests green).
- 15-scene manifest parity against Hyperion (unchanged limits): **15/15 pass**
  (max mean_diff 71.671, max Rel-MSE 34.6357, min SSIM 0.6987, min histogram 0.9407);
  `shaderball_transmission` mean 43.336, Rel-MSE 29.7337, SSIM 0.879, histogram 0.9685.
- Official check_vulkan_validation.py default gate: **60/60 runs clean** (zero Vulkan validation
  warnings/errors and zero app warning/error tags in those 60 runs).
- README screenshots: 36/36 PNGs exit 0 and valid 1280x720 at 256 accumulated frames with validation layers on; **0 Vulkan validation lines, 0 app error lines, 0 unexpected warnings** (only 3 non-validation heap-budget app advisories on Playground captures (scenes: playground_title, playground_meetmat, playground_topdown)); baseline comparison 0 metric flags, 0 structural errors. Repeat captures:
  `cornell_classic` byte-identical = `True` (README contract);
  `shaderball_specular` repeat byte-identical = `False`, mean abs diff 6e-06/255,
  fraction of pixels differing by >16 code values 0.0. Visually inspected on contact montages.
- Builds and static/lint: warning-free `cmake --build` (`0` warning lines); `clang-format` 22.1.3
  CI-exact on src, include and tests, CMake `cppcheck` target, clean-export `ruff` and `bandit`,
  `actionlint`, `yamllint -d relaxed` (LF copies) and `docs-refs --strict` all pass.
- Local WSL Linux CI cross-check (clean index export, CI SDK `1.4.370.0` / Slang `2026.23.1`): build `rc=0` with 0 non-minizip warnings, `cppcheck` CI errors/warnings `0`/`0`, `ruff` CI exit `0`; family summary: all four WSL legs verified green (`hyp4` Cycles re-sweep not run; pre-v1.2.3 Cycles numbers remain historical.)

# Theia v1.2.3-pre-alpha (2026-12-26) - prerelease

Prerelease consuming **Harmonia v1.2.3-pre-alpha** and **Aether v1.2.3-pre-alpha** (both
`FetchContent` `GIT_TAG` pins move in the release commit; slang-math `v1.0.0-pre-alpha`
arrives via Harmonia). Project version is `1.2.3`. Local verification built against the
local sibling checkouts via `FETCHCONTENT_SOURCE_DIR_*` overrides matching the tagged
release commits.

## Changes
- Adapts to Harmonia's per-channel AOV pass weights (`shaders/gi_aov.comp.slang` carries
  per-channel diffuse/glossy weights matching Hyperion's pass routing).
- Shares Harmonia's Cycles-aligned effective BSDF (`meshNormal` / `geoNormal`) across
  `shaders/gi.comp.slang` and `shaders/forward_render.frag.slang`: `makeSurfaceHit` and SSS exit
  set `SurfaceHit.meshNormal`, NEE/reservoir/reconnection/shift weights pass `meshNormal` and
  `geoNormal` to `evalBSDF`/`pdfBSDF`/`sampleBSDF` and drop outer Chiang multipliers (no double
  or mismatched MIS weighting); raster forward pass computes pure biased-ray shadow visibility
  (`traceDirectShadow`) and evaluates per-lobe `M_c` inside shared `evalBSDF` with pre-normal-map
  smooth normal `meshN`.
- Regenerates all 36 README screenshot PNGs in `screenshots/` at 1280x720, 256 accumulated
  frames with validation layers on (30 gallery scenes, 4 Playground views, 2 static light-off
  Bistro views). Updates `README.md` budget/terminator text and `RELEASE_NOTES.md` path label.

## Verification (local Windows, validation layers on)
- Release test class per owner policy (2026-12-19: long SMS/GI `FrameFixture` class never run
  for releases; runs only on bug investigation): `ctest -E "FrameFixture" --output-on-failure -j 1`
  **106/106 passed, 0 failed, 0 skipped** (exit 0, 509.09 s). CTest `-N` inventory on this build:
  121 registered tests = 106 non-`FrameFixture` + 15 `FrameFixture` (so exactly the 15
  `FrameFixture` tests were excluded and all 106 other registered tests executed). The 106
  include `test_tidy` (38.37 s), `test_arch` (0.13 s), all 5 AOV contract tests (5/5: 3
  `TheiaAovBucketContract` + 2 `TheiaAovModuleContract`; `SmsAovFrameFixture` is inside the
  excluded long class per policy), scene/cull/instance/struct tests and the rest of the fast
  selection.
- 15-scene manifest parity against Hyperion (unchanged limits): **15/15 pass** (worst mean_diff
  71.671, worst Rel-MSE 34.6357, min SSIM 0.6987, min histogram 0.9407); `shaderball_transmission`
  mean 43.336, Rel-MSE 29.7337, SSIM 0.879, histogram 0.9685 (improved from recorded 67.028 /
  193.5173 / 0.8479 / 0.9109).
- Harmonia's Vulkan validation check script, default gate: **60/60 runs clean** (zero Vulkan
  validation warnings/errors on both renderers, base and glare modes; the gate also checks
  app-level warning/error tags, so 0 app warnings were recorded in the 60 validation runs at
  parity budget — the 4 heap-budget advisories below occurred only in the 1280x720, 256-frame
  Playground screenshot captures).
- README screenshots: all 36 promoted PNGs exit 0, valid 1280x720 PNGs, **0 Vulkan validation
  lines and 0 app error lines**. The only app warning lines (4, `[THEIA][WARNING]`) are Harmonia's
  pre-existing non-validation heap-budget advisory on the 4 Playground scenes, emitted by
  the shared offscreen capture app in Harmonia (AppOffscreen.cpp):
  GPU memory heap 0 at 92% / 93% of budget (9800.28 / 10527.73-10690.69 MiB) before capture
  — an app-level budget advisory, not a VUID or Vulkan validation message. Versus prior tracked
  PNGs: **0 metric flags, 0 structural errors**, luma ratios **0.9896 to 1.0147**
  (`cornell_classic` mean abs diff 0.001/255, PSNR 69.87 dB); `cornell_classic` repeat capture
  byte-identical as README documents, `shaderball_specular` repeat differs on 0.0027% of pixels
  by <=3 code values (25x tighter than the README's documented 0.1-1% envelope).
- Static/lint: warning-free build, `format-check`, `cppcheck` target, `ruff`, `bandit`,
  `actionlint`, `yamllint -d relaxed`, `docs-refs --strict` (0 findings, 0 warnings), `check_dead`
  all exit 0. `.github/workflows/build.yml` is unchanged in content (worktree CRLF restored from
  index after local LF yamllint run; zero git diff).
- Linux CI cross-check in WSL2 Ubuntu: Linux `cppcheck` CI and `ruff` CI legs **PASS** on
  Theia's sources. Theia's full Linux build did **not** run to completion in local WSL: host
  WSL2 VM sessions kept dropping under heavy `slangc` memory pressure (journal: `init.scope`
  14.9 GB RAM plus 3.9 GB swap peak, global OOM kill of `slangc`, systemd scope SIGKILL and
  Wsl/Service/E_UNEXPECTED during recovery; no Docker containers were running). Full Linux
  build verification runs on hosted `ubuntu-26.04` CI on this release commit, and the GitHub
  Release is published only after hosted CI passes on Windows and Linux (not claimed green
  from local WSL).

# Theia v1.2.2-pre-alpha (2026-12-20) - prerelease

Patch release (fixes only). Consumes **Harmonia v1.2.2-pre-alpha + Aether v1.2.2-pre-alpha**.

## Changes

- The light-path AOV's env-tail light hits follow the shared Cycles rule
  (`gi_aov.comp.slang` routes them through `aovAccumLightHit` and classifies with the loop
  counter — the surface count at the hit — matching Hyperion's miss shader 1:1; the
  Theia/Hyperion indirect bucket ratio on the nook is 1.030).
- The stale `tests/module/test_light_path_aov.cpp` WIP is replaced by five source-contract
  tests of the current second-dispatch design (the shared 8-field `AovBuckets` order and EXR
  layer order, the shader's eight ordered bucket writes, the bucket-0 `.w` conservation
  flag, the combined-module no-own-push-constants invariant, the walk gate with zero-init
  radiance) — registered in the module suite.
- `tools/check_arch.py` vendored at 1.5.2 (gate clean); `device_fault_*.bin` dumps ignored.

## Verification

- The AOV contract tests 5/5; the targeted fast selection (scene/cull/instance/struct) 21/21;
  architecture gate clean. The long SMS/GI fixture class is not executed for releases (owner
  policy 2026-12-19).

# Theia v1.2.1-pre-alpha (2026-12-19) — prerelease

Consumes **Harmonia v1.2.1-pre-alpha + Aether v1.2.1-pre-alpha**. It fixes the reported
rendering regressions; it is a prerelease.

## Changes

- The playground "objects partly not visible" glitch class (the pale veil, the mug showing
  pencils through it, cloth with serrated edges painting over the mug) is fixed at its root:
  `forward_render.task.slang` duplicated `GpuMaterial` inline at 20 fields (320-byte stride)
  while the shared definition had grown to 25 fields (400 bytes), so every `materials[i]`
  read in the task stage mis-strided and the transparent-routing decision read garbage —
  nearly the whole scene was routed into the depth-write-off transparent pass, which
  composites in submission order. The task and vertex shaders now import the single
  authoritative layouts (`import common;` → `Harmonia/shaders/gpu_types.slang`) and all inline struct copies
  are deleted. Drift-proofing: compile-time size checks on the shader side pinned to the CPU
  `static_assert` values (`GpuMaterial` 400, `GpuVertex` 48, `GpuInstance` 40, `GpuMeshlet`
  32) — a future layout change now fails the shader build instead of silently mis-routing.
- Fractional materials no longer route through the glass compositor: the instance mask uses
  the shared glass-flag semantics (`opacityFlagsPad.y == 2` ⇔ full transmission and metalless)
  plus the scalar cutout, so fractional substrate mixtures resolve on the ordinary path
  through the shared integrator (the figure, scissors, blade and handle render solid again).
- The raster presence gate and the shared integrator gate make ONE decision per (surface
  point, sample) — `rng.slang::presenceRoll` of Harmonia v1.2.1-pre-alpha — so a cutout
  decision is the same for the camera and every traced ray and the torn cutout chips are gone.
- Both 30-scene galleries and the four Shader Playground views are regenerated on the fixed
  renderer and the source-faithful four-view data (rendered sequentially).

## Verification

- The reported artifacts are gone from the playground views (the torn chips, the fractional
  glass routing, the veil/"objects partly not visible"); the dragon-class data defect is
  migrated in Aether v1.2.1-pre-alpha. The routing fix is proven by the transparent-pass mask:
  after the fix it covers only the true glass class (the bottle) where it previously covered
  nearly the whole scene, and the mug, scissors, papers and cloth render solid like Hyperion.
- Test suites: the targeted fast selection is run for this release — the scene/cull/instance/
  struct tests (21/21 passed) — alongside the shared Harmonia (448/448) and Hyperion suites.
  The long class (the 4096-frame SMS mirror integral and the multi-minute SMS/GI GPU fixtures)
  is **not executed for releases** — it runs only when really needed, e.g. for bug
  investigation (owner policy 2026-12-19).
- The architecture gate and the clang-tidy/dead-code gates are clean.

# Theia v1.2.0-pre-alpha (2026-12-19) — prerelease

Consumes the shared OpenPBR BSDF fix set of **Harmonia v1.2.0-pre-alpha** (the Aether pin
stays at v1.1.0-pre-alpha; the pins move in the release commit). It is a prerelease.

## Changes

- Coated thin-wall directional energy is conservative and the smooth absorbing sheet uses
  exact two-interface transport, both in shared Harmonia: the thin-glass Kulla-Conty
  transmission-alpha remap with its 1/E energy scale, the initial-reflection-only ladder
  tint, the closure-color Kulla-Conty key, the limit-corrected GGX directional albedo, and
  the evaluated-lobe coat estimate.
- The light-path AOV is available as an opt-in second dispatch (its own set-1 layout;
  `gi.comp.slang` and the 36-binding production descriptor layout are byte-untouched).
- The bindless-texture capacity regression guard (`test_bindless_texture_bounds.cpp`, the
  Bistro device-fault guard that had never been compiled) is wired into the module tests and
  passes 4 of 4.
- The module-test scheduling budget is derived from the tests' workloads (3600 s): the
  4096-frame SMS mirror integral measures 3171 s and passes; ctest's default 1500 s budget
  was below the family's legitimate runtime (its 2048-frame siblings measure 1425-1449 s).
  Assertions and tolerances are unchanged.
- The README gallery is regenerated with the corrected renderer: 30 of 30 scenes at
  1280x720 with 256 frames.

## Verification

- Test suites: 115 of 116 pass in the full run; the remaining test (the SMS mirror energy
  integral) passes standalone in 3171 s under its workload-derived budget - it had exceeded
  ctest's default scheduling budget in the full run, it did not fail an assertion.
- Harmonia's shared-BSDF suite: 171 of 171 pass (one opt-in DN3M4 skip).
- Two independent no-hacks audits of the full working tree find no hacks; the architecture
  gate (all four repositories) and the dead-code gates are clean.
- Gallery: 30 of 30 regenerated at 1280x720/256 frames.

---

# Theia v1.1.0-pre-alpha (2026-12-07) — prerelease

Consumes **Harmonia v1.1.0-pre-alpha + Aether v1.1.0-pre-alpha**: OpenPBR Surface 1.1.2 in name,
type, default and unit, converted when the scene is loaded. It is a prerelease: the Shader
Playground alignment is not complete.

## Changes

- The forward raster shading reads the same 18 texture maps as the GI pass, including the two maps
  of `specular_roughness` and `base_metalness` themselves, and takes an authored `geometry_normal`
  and `geometry_tangent`. The coat maps remain applied by the GI pass only (`PLAN.md`, known
  limitations).
- Every emitter is a light source: an emitter that was visible only is sampled like any other.
- Continuous integration compiles the GI kernel (`gi.comp.slang`) without Slang's optimizer
  (`THEIA_CI_GI_KERNEL_UNOPTIMIZED`): its `-O2` compile needs 431 s and 23.8 GiB of memory, more than a hosted
  runner has. Local and release builds keep `-O2`; the kernel is unchanged. The cost of that compile is a recorded
  work item (`PLAN.md`, known limitations).
- The README gallery is regenerated, and it gains the four Shader Playground views and the two Bistro scenes (exterior and wine cellar).

## Verification

- Test suites: 110 of 110 pass.
- Continuous integration: the lint job and the Windows and Linux build jobs pass.
- Parity with Hyperion over the manifest: 14 of 15 pass; `shaderball_transmission` fails Rel-MSE
  with 286.19 against 250, the same value as before this release (known variance; the limit is not
  changed).
- On the Shader Playground meetMAT and scissors views at 1280×720, Theia reports its device-local memory
  at 91 % of the budget before the capture (a notice, no validation message); both images are written.
- Vulkan validation over the complete gallery: 60 of 60 runs without a message (with Hyperion).

---

# Theia v1.0.0-pre-alpha (2026-11-28) — prerelease

Pre-alpha development snapshot and GitHub backup. Consumes Harmonia v1.0.0-pre-alpha and applies
the shared medium-exit radiance transport in the GI adapter. Verification: **94/94** tests pass.
The README gallery is regenerated: 30/30 renders complete and all 30 tracked/staged/diff triplets
are reviewed. Selected native title official-pixel SSIM is **0.684007**, and scene-linear title
parity with Hyperion passes. An optional agent-initiated 2880×1620 top-down experiment was not a
release acceptance case: device-local memory reached 121% of budget, frame completion failed, and
no partial image was exported. Detailed OpenPBR Shader Playground validation continues after the
prerelease.

---

# Theia v1.0.0 (2026-11-26) — major stable release

Stable public baseline for the real-time renderer. Coordinates with
**Harmonia v1.0.0 + Aether v1.0.0**.

## Changes

- The architecture contract declares Aether as an explicit external include boundary.
- Documentation references are checked strictly: a path that a document names but that does not
  exist fails the check.
- The architecture and dead-code checks are clean. The accepted file splits and large-module shapes
  are documented in `ARCHITECTURE.md` and unchanged.

## Verification

- Full suite: 67/67 tests pass.
- `verify-full`, `check_arch`, `check_dead` and `check_docs_refs --strict` are clean.

## Release state

- The release-preparation commits are local. Push and the `v1.0.0` tag require explicit
  authorization.

---

# Theia v0.12.0 (2026-11-24) — minor release

Real-time renderer release that consumes **Harmonia v0.12.0 + Aether v0.12.0**.

## Changes

- Scene-camera assembly and animated camera placement come from Harmonia's shared
  `CameraAssembly`. The camera assembly that each renderer used to keep privately is shared now.
  Controller navigation, camera jitter, the accumulation and view checks and the presentation are
  unchanged.

## Verification

- Shared camera assembly: 7/7 tests. Theia: 67/67.
- Qualification-tool tests: 11/11; ruff clean.
- Direct capture identity: `mean_diff=0`, `rel_mse=0`, `SSIM=1.0`, `PSNR=inf`.
- Parity: 14/14 pass. Vulkan validation over the full gallery: 60/60 clean.

## Gallery

- The README gallery is regenerated at 1280×720 with 256 frames.
- 23 of 30 images are byte-identical to the previous gallery. The other seven differ only at
  speckle level and were accepted after visual review.

## Release state

- The release-preparation commits are local. Push and the `v0.12.0` tags go together.

---

# Theia v0.9.0 (2026-11-16) — minor release

Real-time renderer release that consumes **Harmonia v0.9.0 + Aether v0.9.0**.

## Changes

- Deformation. The shared `DeformPass` runs from the animation tick; scenes with only skinning or
  only morph targets enter it as well. It stages the matrices and weights, runs the skinning
  dispatch (linear blend or dual-quaternion blending) or the morph dispatch over the immutable
  rest-pose copy of the vertices, copies the result into the mesh's BLAS input, refits the BLAS in
  place and updates the TLAS. Theia contributes the per-mesh vertex offsets, the rest-pose upload for
  deforming scenes, conservative culling bounds for skinned and morphed meshes, the radiance-cache
  exclusion for morph scenes, and the tie of the pass creation and reset to the scene lifetime.
- Dual-quaternion skinning needs no renderer code: the blend mode is carried by the shared job and
  staging.
- Parity thresholds recalibrated to a mean difference ≤ 120, relative MSE ≤ 250, SSIM ≥ 0.6 and
  luminance-histogram correlation ≥ 0.8. The manifest passes 14/14 with this renderer, without any
  validation message.
- Animated camera. A camera bound with `[camera] node` is re-placed on every tick. The
  re-placement has its own tick check, so a camera bound to a static node does not restart the
  accumulation. The camera controller is skipped while a camera is bound, and `--frame N` seeks
  the animation through the shared clock.
- One animation clock and time-based capture. Scene stamping, deformation, TLAS update and the
  scripted camera all read `App::animationClock` (a time in seconds and a tick index), so a camera
  can no longer lag behind an interval capture. The shared flags `--capture-every-ms` and
  `--start-seconds` sample the animation at arbitrary times.

## Verification

- Module suite 61/61. End-to-end sequence renders of the skin, morph and dual-quaternion fixtures:
  exit 0 and no validation message. Frame 0 against frame 2 differs by a mean difference of
  11.1–11.4, which shows the motion. clang-format clean.
- Animated camera: module suite 61/61; orbit sequences without validation messages; frame 0
  against Hyperion at 256 frames and 256 samples per pixel passes (mean 25.558, SSIM 0.938).
- One animation clock: module suite 61/61; tick-grid renders are bit-identical before and after the
  change; a classic capture with a static node camera converges (0.000 difference against the
  sequence render); no validation message.

## Known limitations

- Skinned and morphed meshes skip frustum and task-shader culling (conservative envelope) until a
  per-frame bounds refresh exists.
- Motion vectors cover instance transforms; per-vertex deformation is not in the motion vectors.
  TAA in the interactive window can ghost on fast deformation. The accumulation path restarts per
  tick and is unaffected.

## Release state

- Commits are local. Tag `v0.9.0`; push commits and tag together. The pins reference the new
  Harmonia and Aether tags; local builds use the `FETCHCONTENT_SOURCE_DIR_*` overrides.
