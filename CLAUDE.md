# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

This is a dual-workspace monorepo: a **Cargo workspace** and a **uv workspace**.

```
rust/fishsense-core/      # Pure Rust library — all compute-heavy algorithms
python/fishsense_core/    # PyO3/maturin bindings + Python wrappers
pyproject.toml            # Root uv workspace + fishsense-meta package
```

### Rust module map

```
src/
  errors.rs                        # FishSenseError enum
  models/mod.rs                    # Manifest (compiled-in ../models.toml), ModelRef, verify();
                                   #   model identity by sha256, no network
  world_point_handler.rs           # WorldPointHandler — projects image coords to 3D via K⁻¹;
                                   #   compute_world_point_from_laser_with_residual adds the
                                   #   camera-ray/laser closest-approach distance
  laser/calibration.rs             # calibrate_laser() — 3D laser origin + orientation
  fish/fish_segmentation.rs        # FishSegmentation — ONNX instance segmentation (FishIAL);
                                   #   new() = embedded, from_source() = bundled file (mobile)
  fish/fish_head_tail_detector.rs  # FishHeadTailDetector — PCA + geometry head/tail; predict_keypoint_depths method
  fish/fish_length_calculator.rs   # FishLengthCalculator — 3D fish length from depth map
  fish/fish_pca.rs                 # estimate_endpoints() — PCA on fish mask
  fish/fish_geometry.rs            # perimeter extraction, polygon splitting, endpoint correction
  fish/fish_plane_fit.rs           # predict_keypoint_depths() — mask-bounded RANSAC plane fit + local-median fallback
  spatial/types.rs                 # ImageCoord, DepthMap newtypes
  checkerboard/boardfit.rs         # Model-based board fit (locate -> checker search -> sheet
                                   #   ECC -> lattice -> per-corner ECC -> visible-corner field ->
                                   #   margin re-read that renumbers a turned+shifted board).
                                   #   Port of 2026-12-20_checkerboard_calibration's boardfit.py;
                                   #   parity on 9 FSL-07 frames recorded in its PR
  checkerboard/{imgproc,template,ecc,subpix,board}.rs
                                   # The OpenCV calls it needs, in Rust (INTER_AREA, GaussianBlur,
                                   #   warps, FFT masked matchTemplate, findTransformECCWithMask,
                                   #   cornerSubPix) and the board renderer. rayon + rustfft
```

### Python package map

```
python/fishsense_core/
  src/lib.rs                       # PyO3 _native module — register submodules here
  fishsense_core/
    models.py                      # fetch(name, version, store=, cache_dir=) — verified,
                                   #   cached model loading; the store is injected
                                   #   (LocalDirStore / HuggingFaceStore in core; credentialed
                                   #   stores live in the caller). `python -m ... prefetch`
    fish/sam3.py                   # SAM 3.1 loader; `sam3` itself is caller-installed
    fish/fish_at_dot.py            # The head/tail stage: 1800x1350 window at the first
                                   #   laser dot -> Segmenter (Sam3Segmenter, or
                                   #   FishialSegmenter without a GPU) -> the mask a dot
                                   #   lands on -> FishHeadTailDetector -> frame pixels;
                                   #   grow_cut_masks=True re-segments the whole frame
                                   #   when the window cut the fish (the automatic chain).
                                   #   Ported from fishsense-services' headtail_predict;
                                   #   the service keeps JPEG decode, rows and retries
    fish/headtail_keypoints.py     # SimCC snout/fork model (ConvNeXt-Tiny, 512-px crop
                                   #   cut by crop_from_box from FishAtDot.mask_bbox).
                                   #   Ported from 2026-10-22_headtail_keypoints; beats
                                   #   the SAM rule on reef length, loses on pool p90.
                                   #   `[headtail-keypoints]` extra; checkpoint pinned as
                                   #   headtail-keypoints/simcc-sam-e12 (public HF repo
                                   #   ucsde4e/fishsense-headtail-keypoint)
    laser.py                       # calibrate_laser() wraps _native.laser.calibrate_laser;
                                   #   re-exports the line fit below
    line_fit.py                    # Per-dive 2-D RANSAC laser line + outlier flags (numpy).
                                   #   Numbers pinned by test_line_fit_golden.py to v2's
                                   #   dive_laser_lines rows (fishsense-lite's copy). Two
                                   #   deliberate breaks: label_noise_mad (lite's was ~0.59
                                   #   sigma), and line_confidence is 0, not inf, when the
                                   #   inliers sit on < MIN_DISTINCT_LOCATIONS (3) pixels.
                                   #   ransac_line / consensus_line expose the search,
                                   #   parametrised, for services' other two fitters
    laser_reflection.py            # Two parallel lines = the laser and its specular
                                   #   reflection (prod dive 77); companion to line_fit
    laser_color.py                 # Red vs green read off the dot's pixels. The
                                   #   inverse point map is laser.unrectify_prediction,
                                   #   beside rectify_prediction (sensor <-> rectified)
    calibration_checks.py          # The guards calibrate_laser needs. Order: refuse
                                   #   below a minimum count, trim_outlying_observations,
                                   #   calibrate_laser, then the gates, observation
                                   #   geometry first (then self-consistency, baseline,
                                   #   describes-the-dive). Refusals are ValueErrors,
                                   #   malformed input TypeError; remedies= is the
                                   #   caller's message suffix
    size_constancy.py              # Label-free laser calibration by size constancy
                                   #   (no slate size, no labels): vanishing position
                                   #   along the dive line -> beam. The one estimator and
                                   #   beam services' automatic and shadow tracks both
                                   #   used; the shadow stage's evaluation metrics
                                   #   (angle errors vs a reference) stay in services
    board_fit.py                   # fit_board(): the Rust board fit (checkerboard/boardfit.rs).
                                   #   For calibration: run it on the UNRECTIFIED frame you
                                   #   calibrate in (unlike checkerboard.py). Board in metres
    checkerboard.py                # Checkerboard corners paired with board coordinates,
                                   #   feeding plane.plane_from_correspondences. Seeds
                                   #   OpenCV's per-thread RNG: a full board on seed 0
                                   #   ends it, else the largest passing grid of seeds
                                   #   0..7 (deterministic). Repairs up to 2 corners a
                                   #   laser dot dragged onto the lattice (`repaired`);
                                   #   a checker-parity gate refuses 2x-pitch lattices
    plane.py                       # Board plane: pose_from_correspondences (the one
                                   #   solvePnP, on RECTIFIED points), plane_from_pose,
                                   #   plane_from_correspondences, plane_difference,
                                   #   laser_point_on_plane
    world_point.py                 # WorldPointHandler wrapper; compute_laser_point
                                   #   (depth vs range vs residual vs parallax) and
                                   #   measure_length_at_depth. Gate a dot on
                                   #   LaserPoint.is_measurable(), not depth > 0 alone:
                                   #   near the laser's vanishing point the depth is
                                   #   finite, positive and wrong
    camera_intrinsics.py           # CameraIntrinsics (K + distortion), exported at the
                                   #   package root. Consumers duck-type on its two
                                   #   attributes; nothing may import fishsense_api_sdk
                                   #   (tests/test_no_api_sdk.py)
    image/image.py                 # Abstract Image base class
    image/decode.py                # DecodeConfig + the decode chain as functions;
                                   #   default is auto-gamma -> global CIELAB L*
                                   #   stretch (CLAHE is opt-in, was the default)
    image/raw_image.py             # RawImage(source, config=DecodeConfig())
    image/linear_raw_image.py      # Linear uint16 sensor-coord decode for the
                                   #   laser detector. Takes NO config on purpose
    image/rectified_image.py       # cv2.undistort via CameraIntrinsics
    image/contract.py              # guard() + probe_geometry() — an enhancer may
                                   #   not move a pixel (0.5 px hard limit)
    image/texture.py               # scale-texture retention — the metric that
                                   #   adjudicates denoisers
    image/denoise.py               # BM3D on L, measured noise PSD. Optional
                                   #   extra `[denoise]`; 15-36x the decode cost
    water/attenuation.py           # fit beta per channel off the dive slate
    water/seathru.py               # invert the formation model given beta + range
```

The Python package exposes Rust functions through `fishsense_core._native`. New Rust functions must be registered in `python/fishsense_core/src/lib.rs` before they are callable from Python.

laser_reflection, laser_color, calibration_checks, size_constancy,
checkerboard, and the line_fit, plane and world_point additions were ported
from fishsense-services v0.48.0 (and before it fishsense-lite), each
behaviour-preserving apart from the departures its module docstring lists,
with the parity check against the original recorded in its PR. Not all are
pure numpy: plane, checkerboard, size_constancy and laser_color (through the
detector module's inverse map) need OpenCV, size_constancy SciPy too, and
world_point wraps the native `WorldPointHandler`, so it needs `_native`.

## Adding a new algorithm

1. Implement in `rust/fishsense-core/src/<module>/`.
2. Add the module to `rust/fishsense-core/src/lib.rs`.
3. If Python access is needed, add a PyO3 wrapper in `python/fishsense_core/src/` and register the submodule in `python/fishsense_core/src/lib.rs`.
4. Add a Python convenience wrapper in `python/fishsense_core/fishsense_core/` that imports from `_native`.

## The decode extras

`image/contract.py`, `image/texture.py`, `image/denoise.py` and the `water/`
package all ship **unused**. Nothing in the default decode calls them:
`DecodeConfig.beta`/`range_m` (sea-thru) and `DecodeConfig.denoise` are `None`,
and only setting them turns the corresponding step on.

Two orderings inside `decode_rectified_stage` are forced rather than stylistic:

* `apply_seathru` runs on **linear radiance**, after `rawpy.postprocess` and
  before the auto-gamma. It inverts a radiance formation model, so applying it
  later would invert a curve that is not in the model. It is also called with
  `normalize=False` — `remove_water`'s rescale-to-peak makes the frame brighter,
  which makes the auto-gamma lift less, which undoes the correction.
* `apply_denoise` runs last, because the enhancer is defined over a finished
  uint8 frame.

Every enhancer must be geometrically inert: measurements here are pixel
coordinates, and 1 px of laser-dot error is 0.75% length error.
`probe_geometry` enforces that with a 0.5 px hard limit, calibrated by
measurement (identity/Gaussian/CLAHE all read <= 0.074 px; a one-pixel roll
reads 1.01; nothing legitimate lands in between).

## ONNX model (fish segmentation)

`build.rs` downloads the FishIAL model from HuggingFace at compile time and embeds it with `include_bytes!`. No network access is needed at runtime. The model is a Mask R-CNN variant; score threshold = 0.3, mask threshold = 0.5.

The download is pinned: `build.rs` takes the HF revision, sha256 and size from
`rust/fishsense-core/models.toml` and fails the build on any mismatch (a stale
cached copy is re-downloaded). Set `FISHSENSE_FISHIAL_MODEL=/path/fishial.onnx`
to build with no network; the file is still checked.

## Model manifest (`rust/fishsense-core/models.toml`)

The one list of model weights core knows, identified by sha256 per target
(`server`, `mobile-coreml`). Rust compiles it in; Python reads the same bytes via
`_native.models.manifest_toml()` (a test pins them equal). Changing a pinned
model means editing this file, which means a core release — deliberately, so
`core_version` determines the model. SAM 3.1 (`sam3/3.1`) is listed with no
public origin: its HF repo is gated, so only a credentialed store or a
`LocalDirStore` can serve it; the hash was measured on the checkpoint
fishsense-detector pins.

fishsense-mobile builds this crate `default-features = false, features =
["coreml"]` and must work offline. The `Mobile build has no runtime network code`
step in `rust.yml` fails if that build links an HTTP client.

## Build commands

**Rust**
```bash
cargo build            # build all workspace members
cargo test             # run Rust unit tests
# Lint default features only — NOT --all-features. `--all-features` fuses
# `cuda` (→ ort/load-dynamic) with the default (→ ort/download-binaries), two
# mutually-exclusive ORT linking modes; and under CI's ort resolution the
# `CUDAExecutionProvider`/`CoreMLExecutionProvider` types aren't exposed even
# with only their own feature on, so clippy over those sets fails (E0433). The
# cfg-gated EP blocks are compiled by the `+cu12` release build instead.
cargo clippy --all-targets -- -D warnings   # lint (CI standard)
```

**Python (uv)** — run from `python/fishsense_core/`
```bash
uv sync --group dev    # install all deps including dev extras
maturin develop        # compile and install the Rust extension into the active venv
uv run pytest          # run Python tests
uv run pytest fishsense_core/path/to/test_file.py::test_name   # run a single test
uv run pylint fishsense_core/**/*.py   # lint
```

`maturin develop` must be run before `import fishsense_core._native` will work.

## Fixing a reported bug

Write the regression test **first** and watch it fail against the unfixed code —
a test written after the fix passes without ever having proved what it pins.
Reproduce the reporter's numbers in the test where possible; e.g. the non-unit
`laser_axis` fix pins `compute_world_point_from_laser` recovering a 1.5 m dot
that the old code put at 1.35e-4 m.

If `cargo test` can't run (an ILP64 BLAS, see below), lift the new test onto
the pre-fix file and run it in the scratch crate below:

```bash
git show HEAD:rust/fishsense-core/src/world_point_handler.rs > /tmp/old.rs
# ...append the new #[test] to /tmp/old.rs, point the scratch crate at it, run
```

## Running tests locally

The dev shell links `openblasCompat`, not nixpkgs' default `openblas`. The
default is built `USE64BITINT` (ILP64) under the standard `cblas_*` names while
cblas-sys passes 32-bit ints, so `cargo test` and every native-calling Python
test SIGSEGV'd on the first `ndarray::dot`. A shell entered from an older
`flake.nix` still has the ILP64 one: re-enter it, and rebuild `_native`, before
reading a native segfault as a signal about the current edit.
`openblas_get_config()` on the loaded `libopenblas.so.0` says which you have.

Where the shell can't be fixed (a non-nix setup with an ILP64 BLAS), a module
that needs no linear algebra (`world_point_handler.rs`, the geometry helpers)
still tests in a scratch crate whose only dependency is `ndarray`, with no
`ndarray-linalg` and so no BLAS:

```rust
// scratch/src/lib.rs
#[path = "/abs/path/to/rust/fishsense-core/src/world_point_handler.rs"]
pub mod world_point_handler;
```

Python tests need `maturin develop` first, so they can't run against a venv
whose Python version has no matching `_native` build. Wrapper-level logic
(dtype coercion, input validation) can still be exercised by stubbing
`fishsense_core._native` with a numpy stand-in.

## CI workflows

| File | Trigger | Purpose |
|---|---|---|
| `.github/workflows/rust.yml` | every push | clippy → build → test |
| `.github/workflows/python.yml` | every push | pylint (3.12) + pytest (3.13, 3.14) |
| `.github/workflows/maturin.yml` | every push | smoke-test wheel build on ubuntu-latest (Linux x86_64 only; output discarded) |
| `.github/workflows/release-please.yml` | push to main; manual `workflow_dispatch` | opens release PRs and, on merge, builds + uploads manylinux_2_34 wheels to the GitHub Release |

## Versioning

Versioning is automated with **release-please** and **conventional commits**:

- `fix:` → patch bump, `feat:` → minor bump, `feat!:` / `BREAKING CHANGE:` → major bump
- `chore:`, `docs:`, `refactor:`, etc. produce no version bump
- One release-please package at the repo root (`release-type: simple`), so commits anywhere count — a Python-only `feat:` still bumps. Its `extra-files` set `package.version` in both `rust/fishsense-core/Cargo.toml` and `python/fishsense_core/Cargo.toml` (pyproject's version is dynamic from the latter). `Cargo.lock` is gitignored, so there is no lockfile to bump. If it is ever committed, bump its two workspace members with `toml` extra-files whose jsonpath filters on `@.name.value`, e.g. `$.package[?(@.name.value==='fishsense-core')].version`: release-please's TOML parser wraps every leaf as `{start, end, value}`, so the natural `@.name==` matches nothing, and only warns. The changelog continues in `rust/fishsense-core/CHANGELOG.md` and covers both packages; `python/fishsense_core/CHANGELOG.md` stops at 4.2.0.
- Each version bump produces **one** GitHub Release, `fishsense-core-v<X.Y.Z>` (hyphen), which carries the wheels. The `tag-python` job in `release-please.yml` also creates a bare `fishsense_core-v<X.Y.Z>` tag (underscore) on the same commit, with no release: fishsense-mobile pins that tag and records it as `core_version` provenance. It runs separately from the wheel build and is idempotent. Through 4.2.0 the underscore form was also an (empty) GitHub Release.
- Wheels published: cp312 / cp313 / cp314 manylinux_2_34 x86_64, in two flavors:
  - **CPU** (`fishsense_core-<X.Y.Z>-…`) — the default build; `ort/download-binaries` statically links pyke's CPU ONNX Runtime into `_native.so`.
  - **CUDA** (`fishsense_core-<X.Y.Z>+cu12-…`) — built `--features cuda` → `ort/load-dynamic`; the cdylib links no ORT. The wheel depends on `onnxruntime-gpu==1.24.*` (Microsoft's manylinux_2_27 build, which — unlike pyke's prebuilt ORT-CUDA — loads on glibc < 2.38); `__init__.py`'s `_set_ort_dylib_path()` points `ORT_DYLIB_PATH` at the installed `onnxruntime` package's `libonnxruntime.so`. The CUDA *runtime* (`libcudart`/`libcudnn`/…) still comes from `nvidia-*-cu12` pip packages, which `_preload_nvidia_libs()` loads — install those too. The `+cu12` build also gets two CI-only manifest tweaks (the local version and the `onnxruntime-gpu` dep) `sed`'d into `Cargo.toml`/`pyproject.toml` in `release-please.yml`.
  No Windows, macOS, or aarch64 wheels. No PyPI publish — wheels live only as GitHub Release assets (and PyPI would reject the `+cu12` local version anyway).
- Manual rebuild for an existing tag: trigger `release-please.yml` via `workflow_dispatch` and pass the **hyphen** tag name (e.g. `fishsense-core-v4.3.0`). It re-uploads the wheels and (re)creates the matching `fishsense_core-v<X.Y.Z>` tag if missing, so it is also the fix for a failed `tag-python` job.
