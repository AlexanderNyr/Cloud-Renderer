# cloud-renderer

Offline renderer for a single frame of realistic clouds. Written in Rust, runs on the CPU, uses all cores.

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

Finished and stopped frames are saved automatically to `renders` next to the program (16-bit PNG + EXR).

## Interface languages

English, 简体中文, 日本語, Русский, Español, Deutsch, Português, Français, 한국어.
The choice is at the top of the settings panel and is remembered. The command line is English only.

Translations are in `locales/*.json`; the English text is the key. To add a language, create a JSON file
and add a line to `LANGS` in `src/i18n.rs`. `cargo test --lib` checks that all translations are complete.

## How it works

- Volumetric path tracing (delta tracking and ratio tracking) with up to thousands of scattering events per path.
- Droplet phase function: an approximation of Mie theory (Jendersie and d'Eon, 2023) by droplet diameter.
- Density is set by the water content in g/m³.
- Spherical atmosphere: Rayleigh, aerosol, ozone, multiple scattering, cloud shadows in haze.
- Cloud shapes are procedural (not a fluid simulation) and stored in a sparse voxel grid.

Two approximations are on by default and can be switched off by setting them to 0:
"Diffuse mode from order" and "Firefly clamp". Color is computed in three RGB channels,
so there are no rainbows, glories or halos.

## Getting the best quality

1. Set up the frame in the preview.
2. Choose "Ultra" or "Maximum" quality and a noise threshold of 0.5–1%.
3. If noise remains, "Add samples" continues the same frame. Denoising at 0.3–0.7 removes the rest.

## Building

You need Rust ([rustup.rs](https://rustup.rs)).

    cargo build --release        # on Windows or Linux; output in target/release
    cargo test --release --lib

Cross-compiling for Windows from Linux (output in `target/x86_64-pc-windows-gnu/release`):

    pip install ziglang cargo-zigbuild
    rustup target add x86_64-pc-windows-gnu
    cargo zigbuild --release --target x86_64-pc-windows-gnu

## Fonts

`assets/fonts` contains subsets of Noto Sans CJK under the SIL Open Font License 1.1 (see `OFL.txt`).
