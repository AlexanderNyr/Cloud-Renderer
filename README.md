# cloud-renderer

Renderer of realistic clouds, written in Rust: single frames of the highest quality, a realtime view to fly
around in, and videos. The CPU and the graphics card work together.

![Above the clouds](examples/above.png)

| Summer cumulus | Thunderstorm at sunset |
|---|---|
| ![](examples/cumulus.png) | ![](examples/storm.png) |

## Usage

- `CloudRender` opens the window. Pick a scene, drag the preview to aim the camera, press "Render".
- `CloudRenderCli` works without a window:
  `CloudRenderCli --preset storm --size 3840x2160 --spp 2048 --out storm.png`.
  See `--help` for all options. Any setting can be changed with `--set`, for example `--set sun.elevation=4`.

On Windows you need 64-bit Windows 10/11 and OpenGL (for the window). No installation is required.
The program is not signed, so SmartScreen may show a warning.

Finished and stopped frames are saved automatically to `renders` next to the program (16-bit PNG + EXR),
together with their settings (JSON): open that file to repeat or refine the frame. This includes a partial
frame stopped before its first complete pass.

Use **Load project…**, **Save project**, and **Save project as…** for explicit JSON project files.
**Undo** / **Redo** (Ctrl+Z / Ctrl+Shift+Z) restore edited settings. **Batch render queue** renders
several saved project snapshots sequentially and writes each result to its chosen image file.
JPEG has no alpha channel; when transparency is enabled, it is flattened onto white.

## Realtime

Turn on "Realtime" and fly: W A S D, Q and E (down and up), Shift for speed, drag the picture to look around.
The resolution follows the speed of the computer: small while moving, full and smooth after a few seconds of rest.
Every setting can be changed on the way; changes of the cloud shape take time, because the clouds are rebuilt.
HDRI lighting and depth of field use the same CPU/GPU realtime path as the rest of the scene.

This view uses ray marching instead of path tracing. The light scattered many times is approximated by a formula
fitted to the path tracer, so it is close but not equal: thick layers seen from above, storms and fog come out
darker (by up to about 30%). Press "Render" for the exact picture.

## Planet-scale and orbital view

Enable **Planetary / orbital view** for a separate Earth-centred renderer. Latitude and longitude are in degrees;
altitude is in kilometres and can go far beyond the local cloud camera's limits. **Look at Earth** centres the
planet; dragging the preview switches to free look. In realtime, W A S D follows great circles, Q/E changes
altitude, and Shift increases speed. The global procedural cloud shell, atmospheric limb, Sun/Moon and star field
do not depend on the local 500 km voxel domain. The original local cloud renderer remains available when this
mode is off.

The same mode can be rendered from the command line, for example:

    CloudRenderCli --set planet.enabled=true --set planet.altitude_km=35786 --size 1280x720 --spp 32 --device both --out earth.png

Project JSON stores the `planet` section (`enabled`, `latitude`, `longitude`, `altitude_km`, `look_at_earth`,
`clouds`, and `cloud_coverage`). Offline CPU and GPU rendering and the realtime CPU/GPU path use the same
Earth-centred camera and analytical scene.

## Video

The section "Video" makes MP4 files (H.264, no extra programs needed):

- Add views with "+ current view": the camera and the Sun move through them smoothly. Or use the flight around the
  cloud, the movement of the Sun and the wind. "Play" shows the result in realtime.
- "Fast" takes seconds per frame and looks like the realtime view. "Exact" path traces every frame with the settings
  of the frame quality, which takes minutes per frame: use a noise threshold of 2-3% and denoising of about 1.
- Finished frames are kept in the folder `NAME.mp4.frames` until the video is complete. After a stop or a power cut,
  create the video again with the same settings and name, and it continues.

On the command line:

    CloudRenderCli --preset cumulus --size 1280x720 --orbit 60 --seconds 10 --video orbit.mp4
    CloudRenderCli --preset storm --size 1280x720 --wind 150 --sun-move -5 --method exact --spp 128 --denoise 1 --video storm.mp4

The clouds can also evolve while they move. Set **Shape evolution / s** to a nonzero value to advance their
procedural shape phase during video and realtime playback. Each phase is voxelized on the CPU and the new
volumes are uploaded to the GPU/realtime renderer; complex scenes therefore need a lower voxel multiplier
or a slower playback rate.

## HDRI, depth of field and cloud evolution

- **HDRI environment** loads an equirectangular Radiance HDR or OpenEXR image. **Visible background** replaces
  the procedural sky seen by primary rays; **Environment lighting** independently replaces the sky contribution
  used by secondary rays and the realtime light grid. HDR/EXR data is linear; LDR images are converted from sRGB.
  The project JSON stores the image path, rotation and linear strength. Very large panoramas are downsampled to
  at most 1024×512 for predictable memory use.
- **Depth of field** is available with perspective projection. Choose the focus distance, aperture/bokeh strength
  and optionally 3–16 aperture blades. Lens samples are traced by the CPU path tracer, GPU path tracer and
  realtime renderer, producing depth-dependent bokeh rather than a flat post-process blur. Other projections
  retain their pinhole rays.
- **Shape evolution / s** advances both the procedural texture and the convective primitive envelopes. It works
  in exact video, fast video and realtime playback. A zero value keeps the original still-cloud behavior.

For example, the equivalent command-line settings can be supplied with `--set`, including
`environment.path`, `environment.enabled`, `camera.dof`, `camera.aperture` and `animation.evolution`.

## Astronomical sky

Enable **Calculate from date, time and place** to compute the Sun, Moon, stars and solar eclipses for an observer.
The hour is local civil time; the UTC offset includes daylight saving time, and longitude is east-positive.
**Time-lapse over video** advances that date and time during the animation.

**Show the Moon** controls the lunar disk, moonlight and occultation together: hiding it also removes its eclipse
geometry. **Solar eclipses** applies the eclipse while the Moon is visible. In automatic mode, video keyframes
override the calculated Sun elevation and azimuth, and **Sun rises/sets** is added afterwards; with no keyframes it
is an offset from the calculated elevation.

## CPU and GPU

| "Render on" | Command line | |
|---|---|---|
| CPU + GPU (default) | `--device both` | all cores and the graphics card share the samples |
| CPU only | `--device cpu` | the same seed gives the same picture |
| GPU only | `--device gpu` | the CPU stays free for other work |

- Any card with a Vulkan driver works (NVIDIA, AMD, Intel); on macOS it is Metal. No CUDA is needed.
- If there is no such card, the scene does not fit into its memory or the driver fails, the CPU finishes the
  frame alone. The status bar tells why, and shows how the work was divided.
- With several cards, choose one with "Graphics card" or `--gpu NAME`; `--gpus` lists them.
- The voxel grid is built on the CPU.

To compare devices, turn the noise threshold off, so that every run does the same work, and take a frame that
needs at least a minute. The last lines give when the card joined and how long it computed, the time, the speed
and the share of each device. The first run
after installation includes compiling the shader in the driver, so repeat it.

    CloudRenderCli --preset cumulus --size 1280x720 --spp 128 --noise 0 --device cpu
    CloudRenderCli --preset cumulus --size 1280x720 --spp 128 --noise 0 --device gpu
    CloudRenderCli --preset cumulus --size 1280x720 --spp 128 --noise 0 --device both

Both run the same algorithm: `src/gpu.wgsl` is a port of the Rust code. Threads and the card take small pieces
from one queue, so neither waits for the other, and `cargo test` checks that they converge to the same image
in every built-in scene.

## Interface languages

English, 简体中文, 日本語, Русский, Español, Deutsch, Português, Français, 한국어.
The choice is at the top of the settings panel and is remembered. The command line is English only.

Translations are in `locales/*.json`; the English text is the key. To add a language, create a JSON file
and add a line to `LANGS` in `src/i18n.rs`. `cargo test i18n` checks that all translations are complete.

## How it works

- Volumetric path tracing (delta tracking and ratio tracking) with up to thousands of scattering events per path.
- Droplet phase function: an approximation of Mie theory (Jendersie and d'Eon, 2023) by droplet diameter.
- Density is set by the water content in g/m³.
- Spherical atmosphere LUTs: Rayleigh, aerosol, ozone, multiple scattering, cloud shadows in haze. LUTs use the selected model's local geocentric radius; direct CPU/GPU ray integration samples the selected ellipsoid/geoid height field, and lookup directions use the local vertical frame.
- Earth geometry: **Astronomy → Earth model** selects WGS-84 ellipsoidal heights or EGM2008 orthometric heights. WGS-84 uses a full local quadratic (including mixed terms) for surface height, normals and intersections. The full 5 arc-minute GeographicLib grid in `assets/geoid/egm2008-5.u16` (16-bit samples, `N = -108 + 0.003 * sample`) is fitted to a local quadratic geoid height field shared by CPU and GPU; see `assets/geoid/README.txt` for provenance and height relationships. Non-repeating cloud volumes follow this surface; periodic layers retain their original tangent-periodic frame so tiling does not repeat a height patch.
- Realtime: ray marching through the same voxels, with optical depths to the Sun, up and down in a coarse grid.
  `src/live.wgsl` is a port of `src/live.rs`, and a test compares them in every scene.
- Cloud shapes are procedural (not a fluid simulation) and stored in a sparse voxel grid. A layer's
  `evolution_phase` warps the density field and expands or contracts its primitive envelopes; video and
  realtime animation advance that phase, while exact still renders remain deterministic.

Two approximations are on by default and can be switched off by setting them to 0:
"Diffuse mode from order" and "Firefly clamp". Color is computed in three RGB channels,
so there are no rainbows, glories or halos.

## Getting the best quality

1. Set up the frame in the preview.
2. Choose "Ultra" or "Maximum" quality and a noise threshold of 0.5–1%.
3. If noise remains, "Add samples" continues the same frame. Denoising at 0.3–0.7 removes the rest.

## Building

You need Rust ([rustup.rs](https://rustup.rs)) and a C++ compiler (for the video encoder).

    cargo build --release        # on Windows or Linux; output in target/release
    cargo test --release -- --test-threads=1

The tests cover the parts one by one (noise, phase function, atmosphere, cloud shapes, voxels, development,
file formats, settings, translations, realtime, video), whole renders with ordinary and extreme settings, and the command-line
program. The GPU test needs Vulkan; a software driver (Mesa lavapipe) is enough, and without one it is skipped.
With little memory (2 GB), add `-j1`.

Cross-compiling for Windows from Linux (output in `target/x86_64-pc-windows-gnu/release`):

    pip install ziglang cargo-zigbuild
    rustup target add x86_64-pc-windows-gnu
    cargo zigbuild --release --target x86_64-pc-windows-gnu

Every push to `main` is built and tested by GitHub Actions. Pushing a tag such as `1.4.0` or `v1.4.0`
publishes a release with the Windows build.

## Fonts

`assets/fonts` contains subsets of Noto Sans CJK under the SIL Open Font License 1.1 (see `OFL.txt`).

## Video encoder

[OpenH264](https://github.com/cisco/openh264) by Cisco (BSD license, see `OPENH264-LICENSE.txt`) is compiled into the program. H.264 is covered
by patents in some countries; commercial distribution may need a license.

## License

Apache License 2.0, see `LICENSE`.
