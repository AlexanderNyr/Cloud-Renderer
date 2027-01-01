# AGENTS.md — Cloud Renderer (cloud-renderer)

Instructions for AI agents (and future sessions) working on this repository. Read this
fully before making changes. It records the non-obvious build environment, the verified
architecture, what is already implemented vs. what is still missing, and the dead ends
that must not be retried.

---

## 0. TL;DR for a fresh agent

- **What it is:** an offline volumetric **path tracer for realistic clouds** (CPU + GPU
  together) in Rust, built on `wgpu` (Vulkan / Metal) with an `egui` GUI and a headless
  CLI. It also has a realtime ray-marcher (`live.rs`) and an MP4 video creator
  (`video.rs`). Version **1.4.0**, edition 2021.
- **Owner language:** the project owner writes in **Russian**. Reply to the user in
  Russian in chat; keep code, comments, and commit messages in English.
- **Two binaries:** `CloudRender` (GUI, `src/bin/gui.rs`) and `CloudRenderCli`
  (headless, `src/bin/cli.rs`). Crate and package name `cloud_render` (see `Cargo.toml`).
- **First commands** (a fresh shell already sources `~/.profile`, which puts cargo on
  `PATH`; if not, export the vars below):
  ```bash
  export CARGO_HOME=~/.cache/rusthome/.cargo RUSTUP_HOME=~/.cache/rusthome/.rustup PATH="$CARGO_HOME/bin:$PATH"
  cd /home/user/cloud-render
  cargo test -j1 --release --locked --no-fail-fast -- --test-threads=1   # needs GPU env, see §4
  cargo run --release --bin CloudRenderCli -- --preset cumulus --size 1280x720 --spp 128 --device both
  ```

---

## 1. Repository layout (verified)

| Path | Role |
|------|------|
| `src/lib.rs` | Module declarations only (`pub mod …`). |
| `src/settings.rs` | **Central data model.** `Settings` + sub-structs (`CloudLayer`, `SunCfg`, `Atmosphere`, `Ground`, `Camera`, `Quality`, `Post`, `Animation`, `Key`). Serde JSON, `#[serde(default)]`, `sanitize()`, `presets()`, `at(u)`, `frames()`, `parse()`. **Add new knobs here.** |
| `src/render.rs` | CPU path tracer + scene assembly. `Scene::build` (CPU voxelization), `Film`, `Hdr`, `ProgressBar`, `render()`, `trace()`, `TILE=16`. |
| `src/gpu.rs` + `gpu.wgsl` | wgpu compute pipeline; the **GPU half** of `both` mode. `get()`, `names()`, `Session`, pacing (`DISPATCH`, `DEPTH`), `PipelineCache`, env knobs. |
| `src/live.rs` + `live.wgsl` | Realtime ray-marcher (preview / video fast path). `Live`, `Sum`, `looks_like_the_path_tracer` ratio bound (0.65..1.4, diff < 0.45). |
| `src/flight.rs` | Realtime camera-thread (`Flight`, `Shot`); `VOXELS = 0.35`. |
| `src/video.rs` | MP4/H.264 writer (`make`, `Fast`, `State`, resume via `.frames`). Uses `openh264`. |
| `src/post.rs` | **Post pipeline + output.** `develop`, `develop_at`, `exposure`, `denoise`, `check_path`, `save` (by extension: png/jpg/tiff/exr/hdr), `straight`. |
| `src/atmosphere.rs` | Physical sky, Rayleigh/Mie haze, ozone, multi-scatter, god rays. Model-specific `ray_limits`, spherical LUT radius, direct height-field integration. |
| `src/earth.rs` | WGS-84 full local quadratic and EGM2008 full-grid-derived local geoid fit, surface/height/normal/ray intersections, shader coefficients. |
| `src/volume.rs` | Voxel grid (`Volume`, `DT`), memory accounting (`memory_mb`); non-repeating layers may be baked on the selected Earth surface, while periodic layers retain their tangent frame. |
| `src/noise.rs` | Value/simplex-ish `Field`, `lerp`, `smoothstep`, fbm. |
| `src/phase.rs` | Mie phase function (`around`). |
| `src/shapes.rs` | Cloud shape primitives (billows, turrets, coverage, shear); curved non-repeating shapes and the periodic-layer exception are documented here. |
| `src/rng.rs` | `Rng` (per-pixel PRNG). |
| `src/i18n.rs` | Translations: English = key/fallback; `LANGS` order; `locales/*.json`. |
| `src/bin/gui.rs` | `eframe` app (`App`, `Job`, `Movie`, `Developed`, `Flight`). 1657 lines. |
| `src/bin/cli.rs` | Argument parser + `run()`; `--set path=value` via JSON pointer. |
| `locales/*.json` | 9 translations: `zh-CN, ja, ru, es, de, pt, fr, ko` (+ English key inline). |
| `assets/OPENH264-LICENSE.txt`, `assets/fonts/` | Shipped license + bundled fonts. |
| `tests/cli.rs` | CLI integration tests (9). |
| `.github/workflows/build.yml` | CI: checkout@v7, rust-cache v2, native Windows MSVC build, copies OPENH264 license. |

---

## 2. Toolchain & build environment (READ CAREFULLY)

The Rust toolchain is **not** in `~/.cargo`. It was moved to keep the workspace snapshot
small. Current state:

- Toolchain lives in **`~/.cache/rusthome/`** (`.cargo` + `.rustup`). `~/.cache` is
  **excluded from the Arena workspace snapshot**, so it does not count against the
  1024 MB / 10 000-file budget — but it is present on disk and works.
- `~/.profile` exports `CARGO_HOME` / `RUSTUP_HOME` / `PATH` when that dir exists. A
  fresh interactive shell therefore has `cargo` on `PATH` (verified: `cargo 1.100.1`).
  If a non-interactive shell lacks it, export manually:
  ```bash
  export CARGO_HOME=~/.cache/rusthome/.cargo RUSTUP_HOME=~/.cache/rusthome/.rustup
  export PATH="$CARGO_HOME/bin:$PATH"
  ```
- The toolchain was backed up to `~/.cache/rusthome` and (best-effort) to
  `/home/user/rustup-cargo-backup.tar.zst`. If it is ever missing, reinstall from
  `https://static.rust-lang.org` (reachable, HTTP 200).

### Resource limits (the sandbox is small)
- **2 CPU cores, no real GPU.** Parallel `rustc` + `wgpu` link fills ~2 GB RAM → **always
  build with `-j1`** (or `--jobs 1`). A full run (release tests + Windows zigbuild) takes
  **~18–25 min**; run it as a background process, not a foreground `bash` call.
- **Never build in `/tmp`** — it is a 992 MB tmpfs in RAM and overflows. Build in
  `/home/user/cloud-render` (or `~/.cache`).
- **Never `grep -r` from `/home/user`** (it walks the huge `~/.cache/rusthome`). Grep
  inside `/home/user/cloud-render` only.
- Tool output is truncated at ~250 lines; read files with `read_file` instead of dumping.

---

## 3. Building

```bash
# Library + binaries (release, thin LTO per Cargo.toml)
cargo build -j1 --release --locked

# Windows x86_64 GNU cross-build (needs cargo-zigbuild + zig + a C++ compiler,
# because openh264 is compiled from source via the "source" feature). ~8.5 min.
cargo zigbuild -j1 --release --locked --target x86_64-pc-windows-gnu
#   -> target/x86_64-pc-windows-gnu/release/CloudRender.exe + CloudRenderCli.exe

# Faster test build (skip LTO, which a full test build does not need):
CARGO_PROFILE_RELEASE_LTO=off cargo test -j1 --release --locked --no-fail-fast
# Remember to unset it before the Windows zigbuild (Cargo.toml LTO must apply there).
```

Dependencies of note: `glam`, `rayon`, `serde`/`serde_json`, `image` 0.25
(`png,jpeg,tiff,exr,hdr`), `eframe` 0.31 (`glow,x11`), `rfd` 0.15, `wgpu` 31
(`vulkan,metal,wgsl`), `pollster`, `bytemuck`, `openh264` 0.9 (`source`).

---

## 4. Testing (CI-equivalent, no real GPU)

The repo has **146 `#[test]` attributes** (145 active + 1 `#[ignore]` benchmark) (library unit tests + an integration set + `tests/cli.rs`)
that must stay green. They run under **lavapipe** (software Vulkan) with the GPU forced
on so the wgpu path is exercised:

```bash
VK_ICD_FILENAMES=lvp CLOUD_RENDER_REQUIRE_GPU=1 \
  cargo test -j1 --release --locked --no-fail-fast -- --test-threads=1
```

- `VK_ICD_FILENAMES=lvp` selects the lavapipe ICD (`/usr/share/vulkan/icd.d/lvp_icd.json`).
- `CLOUD_RENDER_REQUIRE_GPU=1` makes the GPU path mandatory so its code is actually run.
- `--test-threads=1` + `-j1` keeps RAM under control.
- The `speed` test is intentionally `#[ignore]`d — do not treat its skip as failure.
- A slow-driver test exists: `CLOUD_RENDER_SLOW_DRIVER=<secs>` makes shader compile sleep,
  to exercise the async "Starting" state. `CLOUD_RENDER_SOFTWARE_GPU` keeps a CPU adapter.

### Running the Windows binary under Wine (for GUI/CLI smoke tests)
```bash
LANG=C.UTF-8 APPDATA="$HOME/.cache/ad" bash ~/.cache/w.sh CloudRenderCli.exe --version
# -> cloud-renderer 1.4.0
pkill -x CloudRender.exe   # stop a hung Wine GUI (use -x, never -f with the pattern)
```

---

## 5. Running

**CLI** (`src/bin/cli.rs`): `--preset`, `--settings FILE.json`, `--out`, `--size WxH`,
`--spp`, `--voxels`, `--noise`, `--denoise`, `--threads`, `--device both|cpu|gpu`,
`--gpu NAME`, `--gpus`, `--set path=value`, `--video FILE.mp4`, `--seconds`, `--fps`,
`--method fast|exact`, `--passes`, `--orbit`, `--sun-move`, `--wind`, `--dump`, `--list`,
`--version`, `--help`.

```bash
CloudRenderCli --preset cumulus --size 1280x720 --spp 128 --noise 0 --device both
CloudRenderCli --settings scene.json --out result.exr --device gpu
CloudRenderCli --preset cumulus --video clip.mp4 --seconds 5 --fps 24 --orbit 60 --sun-move -25 --passes 6
CloudRenderCli --preset cumulus --dump scene.json          # write Settings as JSON and exit
```

**GUI** on headless Linux needs a software GL stack:
```bash
LD_LIBRARY_PATH=~/.cache/root/usr/lib/x86_64-linux-gnu \
DISPLAY=:7 LIBGL_ALWAYS_SOFTWARE=1 Xvfb :7 & cargo run --release --bin CloudRender
```

---

## 6. Architecture & public API

Render flow:
```
Settings  --Scene::build()-->  Scene (CPU voxelization, in render.rs)
Scene + Film + Progress + spp  --render()-->  Film (accumulates Px samples; CPU tiles + GPU)
Film  --post::develop()/develop_at()-->  Vec<Vec3>  --post::save()-->  png/jpg/tiff/exr/hdr
                                          (optional post::denoise() first)
```
- `Scene::build(&Settings, &mut Cache, &Progress) -> Option<Scene>` — CPU-only voxel
  baking. The `Cache` keeps baked layers so moving the camera/sun does **not** re-voxelize.
- `render(&Scene, &Film, &Progress, target_spp)` — runs CPU tiles (16×16) via `rayon`,
  and (in `both`/`gpu`) the GPU concurrently; both write into the same `Film`.
- `Progress` is the shared progress/cancel struct (tiles, samples, GPU join/compile times,
  `cancel`, `discard`).
- **To add a setting:** put a field on the right struct in `settings.rs` with
  `#[serde(default)]` + a `Default` value; add bounds in `sanitize()`; the CLI `--set
  path=value` (JSON pointer, e.g. `layers.0.lwc=0.8`) works automatically; the GUI needs
  a widget in `src/bin/gui.rs`. Add a test that round-trips it through `Settings::parse`.
- **To add a GUI control:** extend `App` in `src/bin/gui.rs` (`update()` is the egui loop,
  `develop()` runs the post pipeline, `Job` is the render task). Mind the `busy`/`dirty`
  flags (see §12).

---

## 7. The Settings schema = the project file format

`Settings` is fully `Serialize`/`Deserialize` with `#[serde(default)]`, so a scene is a
JSON document. `Settings::parse()` tolerates a BOM and runs `sanitize()`. The GUI
**autosaves** the current `Settings` to the config dir; the CLI supports `--settings` (load)
and `--dump` (save). The GUI has explicit **Load project… / Save project / Save project as…** dialogs (see §11).

---

## 8. GPU model (`both` mode) — how it actually works

`gpu.rs` runs the **same integrator** as the CPU and adds its samples into the shared
`Film`; CPU and GPU results are averaged. Key points verified against a real GT 710 run:

- A background thread opens the device; `get()` returns `Starting` first (drivers take
  seconds to compile the shader), then `Ready(Arc<Gpu>)`.
- The GPU is fed in small dispatches (`DISPATCH = 0.03 s`, `DEPTH = 3` queued) to stay
  responsive; the feeder thread raises its OS priority (`raise_priority`, Windows).
- The CPU does **not** wait for the GPU (`joined after 0.1 s` in the log = CPU submitted
  and continued). This async overlap is what fixed the old "idle GPU" bug.
- **Reference benchmark (cumulus, 1280×720, 128 spp, `--noise 0`, GT 710):**
  - `cpu`: 381.7 s, 0.309 M/s.
  - `both`: 284.2 s, 0.415 M/s, **GPU 39%**, GPU computed 247.8 s → **1.34× faster**.
    (GPU ≈ 0.12 M/s vs CPU ≈ 0.31 M/s; the GT 710 is ~0.37 TFLOPS, so on a modern GPU the
    ratio flips.) A ~36 s tail remains where the CPU finishes its last tiles.
- Env knobs: `CLOUD_RENDER_SLOW_DRIVER=<s>` (shader-compile sleep, tests),
  `CLOUD_RENDER_SOFTWARE_GPU` (keep CPU adapter), `CLOUD_RENDER_REQUIRE_GPU=1` (tests).
- `gpu-only` is **not** worthwhile on weak cards (GPU alone was slower than CPU here).

---

## 9. Video (`video.rs`)

- `video::make(&Settings, &Path, &State)` renders frames and encodes MP4/H.264 via
  OpenH264 (`CameraVideoRealTime` usage type only; `RateControlMode::Quality` warns that
  bitrate can't be controlled when frame-skip is off — harmless).
- **Resume:** frames are written as PNG into `<video>.frames/`; re-running the same
  settings + filename continues from the last frame (`progress.json` stores version,
  settings, `done`, exposure). A stopped/interrupted render is recoverable.
- Limits: 16×16 .. 3840×2160; odd dimensions are cropped to even; BT.709 limited range;
  keyframe every 2 s; PNG frames kept until completion.
- **`assets/OPENH264-LICENSE.txt` must ship with every binary/zip** (BSD license of the
  encoder). The CI workflow copies it; include it in manual zips too.

---

## 10. Internationalization

- English is the **key and the fallback** (untranslated strings pass through unchanged).
- `locales/*.json` map English → translation. Order of priority in `i18n.rs` `LANGS`:
  **en, zh-CN, ja, ru, es, de, pt, fr, ko**. Keep this order; English stays first/default.
- Translations are **GUI-only**; the CLI is English. To add a language: drop a
  `locales/<code>.json` and add a `Lang` to `LANGS`. The selector label stays "Language".
- Do **not** machine-claim native quality — translations are not native-reviewed.

---

## 11. Feature completeness matrix (what's DONE vs MISSING)

**Already implemented (don't rebuild):**
- ✅ EXR / HDR output (`image` has `exr`+`hdr`; `post::save` picks format by extension).
- ✅ Tone mapping: AgX, ACES, Filmic (Hable), Reinhard, Linear (`ToneMap` enum, `post::develop`).
- ✅ Denoiser (`post::denoise`, `post.denoise` strength).
- ✅ Auto-exposure + EV, temperature/tint, contrast, saturation, bloom, vignette, grain (`Post`).
- ✅ Project file = `Settings` JSON (explicit GUI Save/Load, `--settings`, autosave; `--dump` to save).
- ✅ Undo/redo and sequential batch render queue in the window.
- ✅ Realtime preview (ray-march `live.rs`) + video creation with resume.
- ✅ CPU+GPU `both` mode with async GPU overlap (works; see §8).
- ✅ 7 cloud kinds, multi-layer `Vec<CloudLayer>`, 9 realtime scene presets, 5 quality presets.

**Implemented environment and camera features (expanded renderer patch):**
- ✅ **HDRI environment lighting** (`environment.rs`): Radiance HDR/OpenEXR/LDR equirectangular loading,
  background/lighting switches, rotation and linear strength; integrated in path tracing and realtime.
- ✅ **Depth of field / bokeh:** perspective thin-lens rays, focus/aperture/blade controls, CPU/GPU/realtime;
  circle or 3–16 blade bokeh. Other projections retain pinhole rays.
- ✅ **Evolving cloud shape:** per-layer `evolution_phase`, animated `animation.evolution`; phase-driven density
  and primitive-envelope evolution with phase-aware voxel cache invalidation.
- ✅ **Keyframe animation UI** beyond orbit/sun-move/drift remains outside this expanded patch.

**Still missing for a "professional" program (the roadmap, §15):**
- ❌ **Keyframe animation UI** beyond orbit/sun-move/drift (keys exist in schema, GUI minimal).
- ❌ **Distribution:** installer, code signing (SmartScreen warns on unsigned exe), auto-update,
  user manual. Release tags and Windows artifacts are handled by CI.

---

## 12. Known issues / review candidates (core fixes and remaining review)

- GUI stop **before the first full pass** now autosaves a partial frame when samples exist.
- A **panic in the develop thread** now sends an error completion instead of leaving `App.busy = true`.
- **JPEG + alpha** is flattened onto white; **preview scaling** preserves extreme aspect ratios.
- A primitive **wider than the domain** is deduplicated in periodic bins.
- README once claimed the renderer was "not CI-tested" — the workflow now does test;
  update that wording if still present.
- The `dirty` flag was fixed (v1.4.0) to clear when there is no job / when a flight or
  film exists, so the GUI idles correctly after a finished video. Keep that invariant.

---

## 13. Release & packaging

Two deliverable zips (top folder `cloud-renderer/` for the source zip):
- `cloud-renderer.zip` — source + assets + locales + `OPENH264-LICENSE.txt`.
- `CloudRender-Windows.zip` — Windows `CloudRender.exe` + `CloudRenderCli.exe` + `assets/`
  (incl. `OPENH264-LICENSE.txt`) + README.
- `demo.mp4` — a sample clip (e.g. cumulus 640×360, 120 frames).

CI (`.github/workflows/build.yml`): **`actions/checkout@v7`** (v4 FAILS on this SHA-256
repo), `Swatinem/rust-cache@v2`, `upload-artifact@v7`, native `cargo build` for Windows, and
a step that copies `assets/OPENH264-LICENSE.txt` next to the binaries.

---

## 14. Pitfalls — DO NOT retry these

- **Don't** run short foreground `tar|zstd` backups of `~/.cache/rusthome` — they stall on
  cold metadata (iowait). Use a background process that warms with `find` first, and allow
  ≥1500 s. If a child survives, `pkill -x tar` (never `pkill -f` with the pattern in the
  same command — it kills your own shell).
- **Don't** build in `/tmp` (RAM tmpfs) or `grep -r /home/user` (walks the toolchain).
- **Don't** use more than `-j1` for builds (RAM). Use a **background process** for any
  build/test that runs longer than ~2 min.
- **Don't** change `actions/checkout` to v4 (breaks the SHA-256 repo); keep v7.
- **Don't** rely on `/tmp/ed.py` or other `/tmp` scripts — `/tmp` is wiped between
  messages. For reliable file edits, **prefer the `edit_file` tool**; for bulk/multi-file
  rewrites use a Python one-liner that **asserts the replacement count** (naive
  `str.replace` edits have silently failed here).
- **Don't** forget `assets/OPENH264-LICENSE.txt` in any binary/zip.
- ImageMagick is unreliable here; use `cv2`/`PIL`/`ImageGrab` for image inspection.
- `xdotool windowquit` does not exist; use a Python `close.py` (or `pkill -x`) for GUI close.

---

## 15. Roadmap to "professional" (remaining work)

The core workflow patch and the expanded HDRI/DOF/evolution patch are implemented and
validated with release tests. The remaining candidate workstreams are:

1. **Keyframe animation UI** — the schema and video interpolation exist, but the GUI
   still offers only the minimal view list beyond orbit, Sun movement and drift.
2. **Distribution** — installer, code signing (kill SmartScreen), release tags,
   auto-update and user manual. Do not push, tag or create a release as part of the patch work.
3. **Hardware validation** — release tests use CPU and software Vulkan here; repeat the
   GPU/realtime comparisons on physical devices before publishing a new binary.

When implementing any of these, extend `settings.rs` (data + `sanitize`), add a GUI widget
in `src/bin/gui.rs` and a CLI flag/`-set` path, and add a round-trip test in the suite.
