use serde::{Deserialize, Serialize};
use crate::earth::EarthModel;

macro_rules! named_enum {
    ($(#[$m:meta])* $name:ident { $($var:ident = $label:expr),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
        pub enum $name { $($var),+ }
        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$var),+];
            /// English name; the window translates it.
            pub fn label(self) -> &'static str { match self { $($name::$var => $label),+ } }
        }
    };
}

named_enum!(CloudKind {
    Cumulus = "Single cumulus",
    CumulusField = "Cumulus field",
    Cumulonimbus = "Thunderstorm with anvil",
    Stratocumulus = "Stratocumulus",
    Altocumulus = "Altocumulus",
    Stratus = "Stratus / fog",
    Cirrus = "Cirrus",
});
named_enum!(GroundKind { Land = "Land", Ocean = "Ocean" });
named_enum!(Device { Both = "CPU + GPU", Cpu = "CPU only", Gpu = "GPU only" });
named_enum!(Projection { Perspective = "Perspective", Fisheye = "Fisheye 180°", Panorama = "Panorama 360° (HDRI)" });
named_enum!(ToneMap { AgX = "AgX (film-like)", Aces = "ACES", Filmic = "Filmic (Hable)", Reinhard = "Reinhard", Linear = "Linear (no compression)" });

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudLayer {
    pub enabled: bool,
    pub kind: CloudKind,
    pub seed: u32,
    /// Altitude of the cloud base, m.
    pub base_alt: f32,
    /// Vertical extent, m.
    pub height: f32,
    /// Cloud width (or typical cell size of a layer), m.
    pub width: f32,
    pub pos_x: f32,
    pub pos_z: f32,
    /// Domain size for fields and layers, km.
    pub domain_km: f32,
    pub repeat: bool,
    pub coverage: f32,
    pub turrets: u32,
    /// Wind shear: offset of the top relative to the base, m.
    pub shear: f32,
    pub wind_dir: f32,
    pub billow_size: f32,
    pub billow_strength: f32,
    pub octaves: u32,
    pub gain: f32,
    pub warp: f32,
    pub edge: f32,
    pub wisp: f32,
    pub base_rough: f32,
    pub detail: f32,
    /// Liquid water content, g/m³.
    pub lwc: f32,
    /// Droplet diameter, µm.
    pub droplet: f32,
    pub adiabatic: f32,
    /// Fraction absorbed per scattering event (soot pollution).
    pub absorption: f32,
    /// Voxels along the longest side.
    pub voxels: u32,
    /// Phase of the procedural shape evolution. Video animation advances this
    /// value; keeping it in the layer makes every rendered phase cacheable.
    pub evolution_phase: f32,
}

impl Default for CloudLayer {
    fn default() -> Self {
        CloudLayer {
            enabled: true,
            kind: CloudKind::Cumulus,
            seed: 7,
            base_alt: 1200.0,
            height: 1300.0,
            width: 2200.0,
            pos_x: 0.0,
            pos_z: 0.0,
            domain_km: 16.0,
            repeat: true,
            coverage: 0.45,
            turrets: 9,
            shear: 150.0,
            wind_dir: 70.0,
            billow_size: 260.0,
            billow_strength: 0.85,
            octaves: 6,
            gain: 0.6,
            warp: 0.35,
            edge: 14.0,
            wisp: 0.4,
            base_rough: 35.0,
            detail: 0.5,
            lwc: 0.6,
            droplet: 16.0,
            adiabatic: 0.6,
            absorption: 0.0,
            voxels: 512,
            evolution_phase: 0.0,
        }
    }
}

impl CloudLayer {
    /// Sensible values for the chosen type.
    pub fn of(kind: CloudKind) -> Self {
        let d = CloudLayer { kind, ..Default::default() };
        match kind {
            CloudKind::Cumulus => d,
            CloudKind::CumulusField => CloudLayer {
                height: 1000.0, width: 1500.0, coverage: 0.35, domain_km: 14.0, billow_size: 240.0,
                turrets: 6, voxels: 1024, ..d
            },
            CloudKind::Cumulonimbus => CloudLayer {
                base_alt: 900.0, height: 10000.0, width: 10000.0, turrets: 18, billow_size: 1100.0,
                billow_strength: 0.8, edge: 60.0, shear: 1200.0, lwc: 1.0, droplet: 22.0, base_rough: 120.0,
                voxels: 640, ..d
            },
            CloudKind::Stratocumulus => CloudLayer {
                base_alt: 1100.0, height: 420.0, width: 1100.0, coverage: 0.75, domain_km: 14.0,
                billow_size: 230.0, billow_strength: 0.5, edge: 30.0, wisp: 0.5, lwc: 0.35, droplet: 14.0,
                shear: 0.0, voxels: 1024, ..d
            },
            CloudKind::Altocumulus => CloudLayer {
                base_alt: 4200.0, height: 260.0, width: 420.0, coverage: 0.6, domain_km: 14.0,
                billow_size: 130.0, billow_strength: 0.5, edge: 45.0, wisp: 0.7, lwc: 0.12, droplet: 14.0,
                shear: 60.0, voxels: 1024, ..d
            },
            CloudKind::Stratus => CloudLayer {
                base_alt: 150.0, height: 350.0, width: 2500.0, coverage: 0.85, domain_km: 14.0,
                billow_size: 350.0, billow_strength: 0.5, edge: 110.0, wisp: 0.6, lwc: 0.15, droplet: 11.0,
                shear: 0.0, voxels: 768, ..d
            },
            CloudKind::Cirrus => CloudLayer {
                base_alt: 8500.0, height: 900.0, width: 5000.0, coverage: 0.45, domain_km: 36.0,
                shear: 1800.0, detail: 0.3, lwc: 0.018, droplet: 45.0, adiabatic: 0.0, voxels: 1024, ..d
            },
        }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SunCfg {
    pub elevation: f32,
    pub azimuth: f32,
    pub angular_diameter: f32,
    pub intensity: f32,
    pub color: [f32; 3],
    pub show_disk: bool,
}
impl Default for SunCfg {
    fn default() -> Self {
        SunCfg { elevation: 38.0, azimuth: 75.0, angular_diameter: 0.533, intensity: 1.0, color: [1.0, 0.97, 0.94], show_disk: true }
    }
}

/// Date, time and place for the astronomical sky. Longitude is east-positive,
/// `utc_offset` includes daylight saving time, and `hour` is local decimal time.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SkyCfg {
    /// Calculate the Sun, Moon, stars and eclipses instead of using the manual Sun sliders.
    /// Video keyframes and `sun_move` are applied after this astronomical baseline.
    pub automatic: bool,
    pub year: u32,
    pub month: u32,
    pub day: u32,
    /// Local time in decimal hours, for example 18.5 is 18:30.
    pub hour: f32,
    /// UTC offset in hours; negative west of Greenwich.
    pub utc_offset: f32,
    /// Geodetic latitude, degrees north.
    pub latitude: f32,
    /// Geodetic longitude, degrees east.
    pub longitude: f32,
    /// Observer altitude above the selected reference surface, m.
    pub observer_alt: f32,
    /// Reference shape used by astronomy, atmosphere and the curved scene.
    pub earth_model: EarthModel,
    /// Show the lunar disk, moonlight and occultation. Hiding it disables all three.
    pub show_moon: bool,
    pub show_stars: bool,
    /// Apply solar eclipses while the Moon is visible.
    pub eclipses: bool,
    /// Hours of astronomical time elapsed over a video; 0 keeps it fixed.
    pub time_lapse_hours: f32,
}
impl Default for SkyCfg {
    fn default() -> Self {
        SkyCfg {
            automatic: false,
            year: 2026,
            month: 12,
            day: 23,
            hour: 12.0,
            utc_offset: 3.0,
            latitude: 55.7864,
            longitude: 49.1065,
            observer_alt: 0.0,
            earth_model: EarthModel::Ellipsoid,
            show_moon: true,
            show_stars: true,
            eclipses: true,
            time_lapse_hours: 0.0,
        }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Atmosphere {
    pub rayleigh: f32,
    pub haze: f32,
    pub haze_height: f32,
    pub haze_g: f32,
    pub ozone: f32,
    pub multi_scatter: f32,
    pub ground_albedo: [f32; 3],
    /// Cloud shadows in the haze (god rays).
    pub god_rays: bool,
    pub steps: u32,
}
impl Default for Atmosphere {
    fn default() -> Self {
        Atmosphere {
            rayleigh: 1.0, haze: 1.0, haze_height: 1.2, haze_g: 0.8, ozone: 1.0, multi_scatter: 1.0,
            ground_albedo: [0.105, 0.11, 0.08], god_rays: true, steps: 24,
        }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Ground {
    pub kind: GroundKind,
    pub variation: f32,
    /// Wind speed, m/s: water roughness.
    pub wind: f32,
    pub waves: f32,
    pub water_color: [f32; 3],
    /// Real SRTM15 terrain: mountains, seas, lakes and rivers at their
    /// real locations (0.1 degree grid). Off = smooth reference surface.
    pub terrain: bool,
}
impl Default for Ground {
    fn default() -> Self {
        Ground { kind: GroundKind::Land, variation: 0.6, wind: 5.0, waves: 1.0, water_color: [0.006, 0.026, 0.042], terrain: true }
    }
}

/// A planet-scale camera and analytical Earth view. Distances in this section
/// are kilometres, unlike the local cloud camera whose `alt` is in metres.
/// Keeping these values separate means old local projects keep their meaning.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanetCfg {
    pub enabled: bool,
    /// Geocentric latitude, degrees north.
    pub latitude: f32,
    /// Geocentric longitude, degrees east. Navigation wraps this value.
    pub longitude: f32,
    /// Height above the spherical reference surface, km.
    pub altitude_km: f32,
    /// Point the camera at Earth's centre. Dragging the picture selects free look.
    pub look_at_earth: bool,
    /// Procedural global cloud shell; local voxel layers are not baked in this mode.
    pub clouds: bool,
    pub cloud_coverage: f32,
}
impl Default for PlanetCfg {
    fn default() -> Self {
        PlanetCfg {
            enabled: false,
            latitude: 55.7864,
            longitude: 49.1065,
            altitude_km: 35_786.0,
            look_at_earth: true,
            clouds: true,
            cloud_coverage: 0.55,
        }
    }
}

/// An equirectangular HDR environment. The image is loaded when a scene is
/// built, so project files stay small and can refer to an external HDRI.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Environment {
    pub enabled: bool,
    /// Path to a Radiance HDR, OpenEXR, or an LDR equirectangular image.
    pub path: String,
    /// Linear radiance multiplier.
    pub strength: f32,
    /// Rotation around the vertical axis, degrees.
    pub rotation: f32,
    /// Replace the procedural sky visible to primary camera rays.
    pub background: bool,
    /// Use the image for secondary-ray and realtime environment lighting.
    pub lighting: bool,
}
impl Default for Environment {
    fn default() -> Self {
        Environment { enabled: false, path: String::new(), strength: 1.0, rotation: 0.0, background: true, lighting: true }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Camera {
    pub x: f32,
    pub alt: f32,
    pub z: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub fov: f32,
    pub projection: Projection,
    /// Thin-lens depth of field, currently for perspective projection.
    pub dof: bool,
    /// Distance to the sharp plane, metres.
    pub focus_distance: f32,
    /// Relative aperture opening. The lens radius is scaled to the focus
    /// distance so the effect remains useful at cloud-scale distances.
    pub aperture: f32,
    /// 0 is a circular aperture; 3..16 gives a polygonal bokeh shape.
    pub bokeh_blades: u32,
}
impl Default for Camera {
    fn default() -> Self {
        Camera {
            x: 0.0, alt: 300.0, z: -4300.0, yaw: 0.0, pitch: 18.0, roll: 0.0, fov: 45.0,
            projection: Projection::Perspective, dof: false, focus_distance: 4300.0, aperture: 0.1, bokeh_blades: 0,
        }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Quality {
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub max_bounces: u32,
    /// This many first scattering events use the exact Mie phase function.
    pub exact_orders: u32,
    /// From this order on, scattering is treated as diffuse (0 = never).
    pub diffuse_order: u32,
    /// Relative noise threshold for adaptive sampling, % (0 = off).
    pub noise_threshold: f32,
    /// Brightness limit for indirect contributions (0 = off).
    pub clamp: f32,
    pub max_distance_km: f32,
    pub threads: u32,
    pub device: Device,
    /// Part of the GPU name; empty picks the fastest one.
    pub gpu: String,
    pub time_limit_min: f32,
    pub seed: u32,
    /// Voxel density multiplier.
    pub voxel_scale: f32,
    pub transparent: bool,
}
impl Default for Quality {
    fn default() -> Self {
        Quality {
            width: 1920, height: 1080, spp: 512, max_bounces: 400, exact_orders: 4, diffuse_order: 24, noise_threshold: 1.0,
            clamp: 40.0, max_distance_km: 120.0, threads: 0, device: Device::Both, gpu: String::new(), time_limit_min: 0.0, seed: 1, voxel_scale: 1.0,
            transparent: false,
        }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Post {
    pub auto_exposure: bool,
    pub ev: f32,
    pub tonemap: ToneMap,
    pub temperature: f32,
    pub tint: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub bloom: f32,
    pub bloom_radius: f32,
    pub vignette: f32,
    pub grain: f32,
    pub denoise: f32,
}
impl Default for Post {
    fn default() -> Self {
        Post {
            auto_exposure: true, ev: 0.0, tonemap: ToneMap::AgX, temperature: 0.0, tint: 0.0, contrast: 1.12,
            saturation: 1.15, bloom: 0.03, bloom_radius: 2.0, vignette: 0.0, grain: 0.0, denoise: 0.0,
        }
    }
}

/// A point of the camera path in a video.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Key {
    pub camera: Camera,
    pub sun_elevation: f32,
    pub sun_azimuth: f32,
}

/// How the picture moves in a video.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Animation {
    pub seconds: f32,
    pub fps: u32,
    /// The camera and the Sun pass through these views at equal intervals. Fewer than two: they stand still.
    /// With automatic astronomy, these Sun values override the calculated baseline.
    pub keys: Vec<Key>,
    /// Flight around the cloud during the video, degrees.
    pub orbit: f32,
    /// Change of the height of the Sun during the video, degrees. In automatic
    /// mode this is added to the calculated or keyframed elevation.
    pub sun_move: f32,
    /// Speed of the clouds, m per second of the video, and the direction they move in.
    pub drift: f32,
    pub drift_dir: f32,
    /// Procedural shape evolution, phase units per second of the video.
    /// Zero keeps the cloud geometry fixed; phase-keyed voxel rebuilds are used.
    pub evolution: f32,
    /// Ray marching instead of path tracing.
    pub fast: bool,
    /// Passes per frame of the fast render.
    pub passes: u32,
    pub keep_frames: bool,
}
impl Default for Animation {
    fn default() -> Self {
        Animation {
            seconds: 10.0, fps: 24, keys: vec![], orbit: 0.0, sun_move: 0.0, drift: 0.0, drift_dir: 90.0,
            evolution: 0.0, fast: true, passes: 8, keep_frames: false,
        }
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub layers: Vec<CloudLayer>,
    pub sun: SunCfg,
    pub sky: SkyCfg,
    pub atmosphere: Atmosphere,
    pub ground: Ground,
    pub environment: Environment,
    pub camera: Camera,
    pub planet: PlanetCfg,
    pub quality: Quality,
    pub post: Post,
    pub animation: Animation,
}
impl Default for Settings {
    fn default() -> Self {
        Settings {
            layers: vec![CloudLayer::default()],
            sun: Default::default(),
            sky: Default::default(),
            atmosphere: Default::default(),
            ground: Default::default(),
            environment: Default::default(),
            camera: Default::default(),
            planet: Default::default(),
            quality: Default::default(),
            post: Default::default(),
            animation: Default::default(),
        }
    }
}

pub const QUALITY_PRESETS: &[(&str, u32, u32, f32)] = &[
    // name, samples, bounces, voxel multiplier
    ("Draft", 32, 100, 0.5),
    ("Medium", 128, 250, 0.75),
    ("High", 512, 400, 1.0),
    ("Ultra", 2048, 800, 1.5),
    ("Maximum", 8192, 2000, 2.0),
];

impl Settings {
    /// Number of frames in the video.
    pub fn frames(&self) -> u32 {
        ((self.animation.seconds * self.animation.fps as f32).round() as u32).max(1)
    }

    /// The scene at a moment of the video, 0..1, and how far the clouds have moved (X, Z), m.
    pub fn at(&self, u: f32) -> (Settings, [f32; 2]) {
        let mut s = self.clone();
        let a = &self.animation;
        // Automatic astronomy supplies the baseline first. Video keyframes are
        // absolute Sun overrides, and `sun_move` is applied afterwards, so the
        // existing video controls remain useful in automatic mode too.
        if s.sky.automatic {
            let hours = s.sky.time_lapse_hours * u;
            if hours != 0.0 {
                crate::astronomy::advance_sky(&mut s.sky, hours);
            }
            crate::astronomy::resolve_settings(&mut s);
        }
        let n = a.keys.len();
        if n == 1 {
            let key = &a.keys[0];
            s.camera = key.camera.clone();
            s.sun.elevation = key.sun_elevation;
            s.sun.azimuth = key.sun_azimuth;
        }
        if n > 1 {
            let x = u.clamp(0.0, 1.0) * (n - 1) as f32;
            let i = (x as usize).min(n - 2);
            let f = x - i as f32;
            // A smooth curve through the points (Catmull-Rom); at the ends the camera starts and stops gently.
            let k = [i.saturating_sub(1), i, i + 1, (i + 2).min(n - 1)];
            let mix = |g: &dyn Fn(&Key) -> f32, turn: bool| {
                let mut v = k.map(|j| g(&a.keys[j]));
                if turn {
                    // The shorter way around.
                    for j in 1..4 {
                        v[j] = v[j - 1] + (v[j] - v[j - 1] + 180.0).rem_euclid(360.0) - 180.0;
                    }
                }
                let (m0, m1) = (0.5 * (v[2] - v[0]), 0.5 * (v[3] - v[1]));
                let (f2, f3) = (f * f, f * f * f);
                (2.0 * f3 - 3.0 * f2 + 1.0) * v[1] + (f3 - 2.0 * f2 + f) * m0 + (3.0 * f2 - 2.0 * f3) * v[2] + (f3 - f2) * m1
            };
            s.camera = Camera {
                x: mix(&|k| k.camera.x, false),
                alt: mix(&|k| k.camera.alt, false),
                z: mix(&|k| k.camera.z, false),
                yaw: mix(&|k| k.camera.yaw, true),
                pitch: mix(&|k| k.camera.pitch, false),
                roll: mix(&|k| k.camera.roll, true),
                fov: mix(&|k| k.camera.fov, false),
                projection: a.keys[0].camera.projection,
                dof: a.keys[0].camera.dof,
                focus_distance: mix(&|k| k.camera.focus_distance, false),
                aperture: mix(&|k| k.camera.aperture, false),
                bokeh_blades: a.keys[0].camera.bokeh_blades,
            };
            s.sun.elevation = mix(&|k| k.sun_elevation, false);
            s.sun.azimuth = mix(&|k| k.sun_azimuth, true);
        }
        s.sun.elevation += a.sun_move * u;
        if a.orbit != 0.0 {
            let c = &mut s.camera;
            let hero = self.layers.iter().find(|l| l.enabled && matches!(l.kind, CloudKind::Cumulus | CloudKind::Cumulonimbus));
            let (yc, ys) = (c.yaw.to_radians().cos(), c.yaw.to_radians().sin());
            // Around the cloud, or around a point ahead where there is no single one.
            let (px, pz) = hero.map_or((c.x + ys * 4000.0, c.z + yc * 4000.0), |l| (l.pos_x, l.pos_z));
            let (sn, cs) = (a.orbit * u).to_radians().sin_cos();
            let (x, z) = (c.x - px, c.z - pz);
            (c.x, c.z) = (px + x * cs + z * sn, pz - x * sn + z * cs);
            c.yaw += a.orbit * u;
        }
        if a.evolution != 0.0 {
            let phase = a.evolution * a.seconds * u;
            for layer in &mut s.layers {
                layer.evolution_phase += phase;
            }
        }
        s.sanitize();
        let way = a.drift * a.seconds * u;
        let (dx, dz) = a.drift_dir.to_radians().sin_cos();
        (s, [way * dx, way * dz])
    }

    /// Reads JSON written by the program or by hand. Missing fields get their defaults, impossible values are
    /// brought into range.
    pub fn parse(text: &str) -> Result<Settings, String> {
        // Notepad likes to add a byte order mark.
        let mut s: Settings = serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
        s.sanitize();
        Ok(s)
    }

    /// Limits values that would break the math (division by zero, infinities) or exhaust the memory.
    /// Everything the window can set passes unchanged.
    pub fn sanitize(&mut self) {
        fn lim(v: &mut f32, lo: f32, hi: f32) {
            *v = if v.is_nan() { lo } else { v.clamp(lo, hi) };
        }
        fn rgb(c: &mut [f32; 3], hi: f32) {
            c.iter_mut().for_each(|v| lim(v, 0.0, hi));
        }
        fn trunc_str(s: &mut String, max_bytes: usize) {
            if s.len() > max_bytes {
                let mut n = max_bytes;
                while n > 0 && !s.is_char_boundary(n) {
                    n -= 1;
                }
                s.truncate(n);
            }
        }
        // Bound the number of layers: each layer bakes its own voxel volume,
        // so an unbounded list from a hand-edited JSON can exhaust memory.
        // 16 is twice the realtime limit (8) and four times the GUI limit (4).
        self.layers.truncate(16);
        for l in &mut self.layers {
            lim(&mut l.base_alt, 0.0, 50_000.0);
            lim(&mut l.height, 20.0, 50_000.0);
            lim(&mut l.width, 20.0, 200_000.0);
            lim(&mut l.pos_x, -1e6, 1e6);
            lim(&mut l.pos_z, -1e6, 1e6);
            lim(&mut l.domain_km, 1.0, 500.0);
            lim(&mut l.coverage, 0.0, 1.0);
            l.turrets = l.turrets.clamp(1, 500);
            lim(&mut l.shear, -50_000.0, 50_000.0);
            lim(&mut l.wind_dir, -3600.0, 3600.0);
            lim(&mut l.billow_size, 5.0, 50_000.0);
            lim(&mut l.billow_strength, 0.0, 5.0);
            l.octaves = l.octaves.clamp(1, 9);
            lim(&mut l.gain, 0.01, 1.0);
            lim(&mut l.warp, 0.0, 5.0);
            lim(&mut l.edge, 0.5, 5000.0);
            lim(&mut l.wisp, 0.0, 1.0);
            lim(&mut l.base_rough, 0.0, 5000.0);
            lim(&mut l.detail, 0.0, 1.0);
            lim(&mut l.lwc, 0.0, 100.0);
            lim(&mut l.droplet, 1.0, 1000.0);
            lim(&mut l.adiabatic, 0.0, 1.0);
            lim(&mut l.absorption, 0.0, 1.0);
            l.voxels = l.voxels.clamp(32, 8192);
            lim(&mut l.evolution_phase, -1_000_000.0, 1_000_000.0);
        }
        let a = &mut self.sun;
        lim(&mut a.elevation, -90.0, 90.0);
        lim(&mut a.azimuth, -3600.0, 3600.0);
        lim(&mut a.angular_diameter, 0.04, 30.0);
        lim(&mut a.intensity, 0.0, 1e4);
        rgb(&mut a.color, 100.0);
        let k = &mut self.sky;
        k.year = k.year.clamp(1, 9999);
        k.month = k.month.clamp(1, 12);
        lim(&mut k.hour, 0.0, 24.0);
        lim(&mut k.utc_offset, -14.0, 14.0);
        lim(&mut k.latitude, -90.0, 90.0);
        lim(&mut k.longitude, -180.0, 180.0);
        lim(&mut k.observer_alt, -500.0, 90_000.0);
        lim(&mut k.time_lapse_hours, -720.0, 720.0);
        crate::astronomy::normalize_sky(k);
        let a = &mut self.atmosphere;
        lim(&mut a.rayleigh, 0.0, 100.0);
        lim(&mut a.haze, 0.0, 1000.0);
        lim(&mut a.haze_height, 0.05, 50.0);
        lim(&mut a.haze_g, 0.0, 0.98);
        lim(&mut a.ozone, 0.0, 100.0);
        lim(&mut a.multi_scatter, 0.0, 10.0);
        rgb(&mut a.ground_albedo, 1.0);
        a.steps = a.steps.clamp(4, 256);
        let g = &mut self.ground;
        lim(&mut g.variation, 0.0, 1.0);
        lim(&mut g.wind, 0.0, 100.0);
        lim(&mut g.waves, 0.0, 1.2);
        rgb(&mut g.water_color, 1.0);
        let e = &mut self.environment;
        lim(&mut e.strength, 0.0, 1e6);
        lim(&mut e.rotation, -3600.0, 3600.0);
        trunc_str(&mut e.path, 4096);
        let c = &mut self.camera;
        lim(&mut c.x, -1e6, 1e6);
        lim(&mut c.alt, 1.0, 90_000.0);
        lim(&mut c.z, -1e6, 1e6);
        for v in [&mut c.yaw, &mut c.pitch, &mut c.roll] {
            lim(v, -3600.0, 3600.0);
        }
        lim(&mut c.fov, 1.0, 170.0);
        lim(&mut c.focus_distance, 1.0, 10_000_000.0);
        lim(&mut c.aperture, 0.0, 1.0);
        c.bokeh_blades = c.bokeh_blades.clamp(0, 16);
        let p = &mut self.planet;
        lim(&mut p.latitude, -90.0, 90.0);
        lim(&mut p.longitude, -3600.0, 3600.0);
        lim(&mut p.altitude_km, 0.001, 1_000_000.0);
        lim(&mut p.cloud_coverage, 0.0, 1.0);
        let q = &mut self.quality;
        q.width = q.width.clamp(1, 32768);
        q.height = q.height.clamp(1, 32768);
        q.spp = q.spp.clamp(1, 1 << 24);
        q.max_bounces = q.max_bounces.clamp(1, 1_000_000);
        q.exact_orders = q.exact_orders.clamp(0, 1000);
        q.diffuse_order = q.diffuse_order.clamp(0, 1000);
        trunc_str(&mut q.gpu, 256);
        lim(&mut q.noise_threshold, 0.0, 100.0);
        lim(&mut q.clamp, 0.0, 1e6);
        lim(&mut q.max_distance_km, 1.0, 2000.0);
        q.threads = q.threads.min(1024);
        lim(&mut q.time_limit_min, 0.0, 1e6);
        lim(&mut q.voxel_scale, 0.01, 16.0);
        let p = &mut self.post;
        lim(&mut p.ev, -30.0, 30.0);
        lim(&mut p.temperature, -4.0, 4.0);
        lim(&mut p.tint, -4.0, 4.0);
        lim(&mut p.contrast, 0.0, 10.0);
        lim(&mut p.saturation, 0.0, 10.0);
        lim(&mut p.bloom, 0.0, 1.0);
        lim(&mut p.bloom_radius, 0.0, 50.0);
        lim(&mut p.vignette, 0.0, 1.0);
        lim(&mut p.grain, 0.0, 10.0);
        lim(&mut p.denoise, 0.0, 10.0);
        let a = &mut self.animation;
        lim(&mut a.seconds, 0.04, 36_000.0);
        a.fps = a.fps.clamp(1, 240);
        a.keys.truncate(1000);
        for k in &mut a.keys {
            let mut s = Settings { camera: k.camera.clone(), ..Default::default() };
            (s.sun.elevation, s.sun.azimuth) = (k.sun_elevation, k.sun_azimuth);
            s.sanitize();
            *k = Key { camera: s.camera, sun_elevation: s.sun.elevation, sun_azimuth: s.sun.azimuth };
        }
        let a = &mut self.animation;
        lim(&mut a.orbit, -36_000.0, 36_000.0);
        lim(&mut a.sun_move, -180.0, 180.0);
        lim(&mut a.drift, 0.0, 1e5);
        lim(&mut a.drift_dir, -3600.0, 3600.0);
        lim(&mut a.evolution, 0.0, 1000.0);
        a.passes = a.passes.clamp(1, 1024);
    }
}

/// Ready-made scenes: (CLI name, title, settings).
pub fn presets() -> Vec<(&'static str, &'static str, Settings)> {
    let ocean = Ground { kind: GroundKind::Ocean, ..Default::default() };
    let sea = Atmosphere { ground_albedo: [0.03, 0.05, 0.07], ..Default::default() };
    vec![
        ("cumulus", "Summer cumulus", Settings::default()),
        (
            "field",
            "Cumulus field",
            Settings {
                layers: vec![CloudLayer::of(CloudKind::CumulusField)],
                camera: Camera { alt: 300.0, z: 0.0, pitch: 9.0, fov: 60.0, ..Default::default() },
                sun: SunCfg { elevation: 32.0, azimuth: 80.0, ..Default::default() },
                ..Default::default()
            },
        ),
        (
            "storm",
            "Thunderstorm anvil at sunset",
            Settings {
                layers: vec![CloudLayer::of(CloudKind::Cumulonimbus)],
                camera: Camera { alt: 500.0, z: -34000.0, pitch: 9.5, fov: 50.0, ..Default::default() },
                sun: SunCfg { elevation: 5.0, azimuth: 105.0, ..Default::default() },
                ..Default::default()
            },
        ),
        (
            "above",
            "Above the clouds at sunrise",
            Settings {
                layers: vec![CloudLayer::of(CloudKind::Stratocumulus)],
                camera: Camera { alt: 2300.0, z: 0.0, pitch: -7.0, fov: 58.0, ..Default::default() },
                sun: SunCfg { elevation: 7.0, azimuth: 38.0, ..Default::default() },
                ground: ocean.clone(),
                atmosphere: sea.clone(),
                ..Default::default()
            },
        ),
        (
            "altocumulus",
            "Altocumulus at sunset",
            Settings {
                layers: vec![CloudLayer::of(CloudKind::Altocumulus)],
                camera: Camera { alt: 50.0, z: 0.0, pitch: 20.0, fov: 62.0, ..Default::default() },
                sun: SunCfg { elevation: 3.5, azimuth: 12.0, ..Default::default() },
                ..Default::default()
            },
        ),
        (
            "ocean",
            "Clouds over the ocean",
            Settings {
                layers: vec![
                    CloudLayer { base_alt: 700.0, seed: 21, ..CloudLayer::of(CloudKind::CumulusField) },
                    CloudLayer::of(CloudKind::Cirrus),
                ],
                camera: Camera { alt: 40.0, z: 0.0, pitch: 7.0, fov: 62.0, ..Default::default() },
                sun: SunCfg { elevation: 14.0, azimuth: 35.0, ..Default::default() },
                ground: ocean,
                atmosphere: sea,
                ..Default::default()
            },
        ),
        (
            "silver",
            "Backlight (silver lining)",
            Settings {
                layers: vec![CloudLayer { seed: 12, ..Default::default() }],
                camera: Camera { pitch: 22.0, ..Default::default() },
                sun: SunCfg { elevation: 24.0, azimuth: 4.0, ..Default::default() },
                atmosphere: Atmosphere { haze: 1.6, ..Default::default() },
                ..Default::default()
            },
        ),
        (
            "cirrus",
            "Cirrus clouds",
            Settings {
                layers: vec![CloudLayer::of(CloudKind::Cirrus)],
                camera: Camera { alt: 100.0, z: 0.0, pitch: 28.0, fov: 70.0, ..Default::default() },
                sun: SunCfg { elevation: 30.0, azimuth: 60.0, ..Default::default() },
                ..Default::default()
            },
        ),
        (
            "fog",
            "Sea of fog",
            Settings {
                layers: vec![CloudLayer::of(CloudKind::Stratus)],
                camera: Camera { alt: 900.0, z: 0.0, pitch: -8.0, fov: 55.0, ..Default::default() },
                sun: SunCfg { elevation: 9.0, azimuth: 50.0, ..Default::default() },
                ..Default::default()
            },
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_round_trip() {
        for (name, _, mut s) in presets() {
            s.quality.gpu = "Radeon \"RX\" 580 / ゲーム".into();
            assert_eq!(Settings::parse(&serde_json::to_string_pretty(&s).unwrap()).unwrap(), s, "{name}");
        }
    }

    #[test]
    fn evolution_advances_the_layer_phase() {
        let mut s = Settings::default();
        s.animation.seconds = 10.0;
        s.animation.evolution = 2.0;
        let (start, _) = s.at(0.0);
        let (middle, _) = s.at(0.25);
        let (end, _) = s.at(1.0);
        assert_eq!(start.layers[0].evolution_phase, 0.0);
        assert!((middle.layers[0].evolution_phase - 5.0).abs() < 1e-5);
        assert!((end.layers[0].evolution_phase - 20.0).abs() < 1e-5);
        s.animation.evolution = 0.0;
        assert_eq!(s.at(0.75).0.layers[0].evolution_phase, 0.0);
    }

    #[test]
    fn missing_fields_get_defaults() {
        assert_eq!(Settings::parse("{}").unwrap(), Settings::default());
        let s = Settings::parse(r#"{"sun":{"elevation":3},"layers":[{"kind":"Cirrus"},{}]}"#).unwrap();
        assert_eq!((s.sun.elevation, s.sun.azimuth), (3.0, SunCfg::default().azimuth));
        assert_eq!((s.layers.len(), s.layers[0].kind, s.layers[1].kind), (2, CloudKind::Cirrus, CloudKind::Cumulus));
        // Fields of other versions are ignored; Notepad's byte order mark too.
        assert_eq!(Settings::parse("\u{feff}{\"future\": 1}").unwrap(), Settings::default());
    }

    #[test]
    fn broken_json_is_an_error() {
        for t in ["", "{", "[1]", r#"{"sun": 5}"#, r#"{"layers":[{"kind":"Tornado"}]}"#, r#"{"quality":{"spp":-1}}"#] {
            assert!(Settings::parse(t).is_err(), "{t}");
        }
    }

    #[test]
    fn valid_settings_are_not_changed() {
        let all = presets().into_iter().map(|p| p.2).chain(CloudKind::ALL.iter().map(|k| Settings {
            layers: vec![CloudLayer::of(*k)],
            ..Default::default()
        }));
        for s in all {
            let mut t = s.clone();
            t.sanitize();
            assert_eq!(s, t);
        }
    }

    #[test]
    fn impossible_values_are_limited() {
        let t = r#"{
            "layers": [{"height": 0, "width": -5, "billow_size": 0, "domain_km": 1e39, "gain": 0, "octaves": 99,
                        "voxels": 4000000000, "droplet": 0, "lwc": -1, "edge": 0}],
            "sun": {"elevation": 1e39, "angular_diameter": 0, "color": [-1, 1e39, 1]},
            "atmosphere": {"haze_height": 0, "haze_g": 1, "steps": 0},
            "camera": {"alt": -50, "fov": 0},
            "quality": {"width": 0, "height": 4000000000, "spp": 0, "max_bounces": 0, "threads": 4000000000, "voxel_scale": -1}
        }"#;
        let s = Settings::parse(t).unwrap();
        let l = &s.layers[0];
        assert!(l.height > 0.0 && l.width > 0.0 && l.billow_size > 0.0 && l.domain_km <= 500.0 && l.gain > 0.0);
        assert!(l.octaves == 9 && l.voxels == 8192 && l.droplet > 0.0 && l.lwc == 0.0 && l.edge > 0.0);
        assert!(s.sun.elevation == 90.0 && s.sun.color == [0.0, 100.0, 1.0] && s.sun.angular_diameter > 0.0);
        assert!(s.atmosphere.haze_g < 1.0 && s.atmosphere.haze_height > 0.0 && s.atmosphere.steps == 4);
        assert!(s.camera.alt == 1.0 && s.camera.fov == 1.0);
        let q = &s.quality;
        assert_eq!((q.width, q.height, q.spp, q.max_bounces, q.threads), (1, 32768, 1, 1, 1024));
        let mut n = Settings::default();
        n.camera.yaw = f32::NAN;
        n.post.ev = f32::INFINITY;
        n.sanitize();
        assert!(n.camera.yaw.is_finite() && n.post.ev == 30.0 && n == n.clone());
    }

    #[test]
    fn astronomy_settings_round_trip_and_time_lapse() {
        let mut s = Settings::default();
        s.sky = SkyCfg {
            automatic: true,
            year: 2024,
            month: 12,
            day: 31,
            hour: 23.5,
            utc_offset: 3.0,
            latitude: 55.7864,
            longitude: 49.1065,
            time_lapse_hours: 2.0,
            ..Default::default()
        };
        let parsed = Settings::parse(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(parsed.sky, s.sky);
        let (start, _) = s.at(0.0);
        let (end, _) = s.at(1.0);
        assert_eq!((start.sky.year, start.sky.month, start.sky.day, start.sky.hour), (2024, 12, 31, 23.5));
        assert_eq!((end.sky.year, end.sky.month, end.sky.day, end.sky.hour), (2025, 1, 1, 1.5));
        let expected = crate::astronomy::calculate(&end.sky).unwrap();
        assert!((end.sun.elevation - expected.sun.altitude).abs() < 1e-5);
        assert!((end.sun.azimuth - expected.sun.azimuth).abs() < 1e-5);
    }

    #[test]
    fn single_key_applies_camera_and_sun() {
        let mut s = Settings::default();
        s.animation.keys = vec![Key {
            camera: Camera { x: 12.0, yaw: 34.0, ..Default::default() },
            sun_elevation: 20.0,
            sun_azimuth: 40.0,
        }];
        s.animation.sun_move = 5.0;
        let (start, _) = s.at(0.0);
        assert_eq!((start.camera.x, start.camera.yaw), (12.0, 34.0));
        assert_eq!((start.sun.elevation, start.sun.azimuth), (20.0, 40.0));
        let (end, _) = s.at(1.0);
        assert!((end.sun.elevation - 25.0).abs() < 1e-5);
        assert_eq!(end.sun.azimuth, 40.0);
    }

    #[test]
    fn automatic_astronomy_allows_keyframe_sun_overrides() {
        let mut s = Settings::default();
        s.sky = SkyCfg {
            automatic: true,
            year: 2026,
            month: 6,
            day: 21,
            hour: 12.0,
            utc_offset: 3.0,
            latitude: 55.7864,
            longitude: 49.1065,
            time_lapse_hours: 2.0,
            ..Default::default()
        };
        s.animation.sun_move = 5.0;
        s.animation.keys = vec![
            Key { camera: Camera::default(), sun_elevation: 20.0, sun_azimuth: 30.0 },
            Key { camera: Camera::default(), sun_elevation: 40.0, sun_azimuth: 50.0 },
        ];
        let (start, _) = s.at(0.0);
        assert!((start.sun.elevation - 20.0).abs() < 1e-5);
        assert!((start.sun.azimuth - 30.0).abs() < 1e-5);
        let (end, _) = s.at(1.0);
        assert!((end.sun.elevation - 45.0).abs() < 1e-5);
        assert!((end.sun.azimuth - 50.0).abs() < 1e-5);
    }

    #[test]
    fn automatic_astronomy_applies_sun_move_to_calculated_sun() {
        let mut s = Settings::default();
        s.sky = SkyCfg {
            automatic: true,
            year: 2026,
            month: 6,
            day: 21,
            hour: 12.0,
            utc_offset: 3.0,
            latitude: 55.7864,
            longitude: 49.1065,
            time_lapse_hours: 2.0,
            ..Default::default()
        };
        s.animation.sun_move = 10.0;
        let (start, _) = s.at(0.0);
        let expected_start = crate::astronomy::calculate(&s.sky).unwrap();
        assert!((start.sun.elevation - expected_start.sun.altitude).abs() < 1e-5);
        assert!((start.sun.azimuth - expected_start.sun.azimuth).abs() < 1e-5);
        let (end, _) = s.at(1.0);
        let mut end_sky = s.sky.clone();
        crate::astronomy::advance_sky(&mut end_sky, 2.0);
        let expected_end = crate::astronomy::calculate(&end_sky).unwrap();
        assert!((end.sun.elevation - (expected_end.sun.altitude + 10.0)).abs() < 1e-4);
        assert!((end.sun.azimuth - expected_end.sun.azimuth).abs() < 1e-5);
    }

    #[test]
    fn camera_path() {
        let mut s = Settings::default();
        assert_eq!(s.at(0.7), (s.clone(), [0.0, 0.0]));
        assert_eq!(s.frames(), 240);
        let key = |x: f32, yaw: f32, sun: f32| Key { camera: Camera { x, yaw, ..Default::default() }, sun_elevation: sun, sun_azimuth: 0.0 };
        s.animation.keys = vec![key(0.0, 170.0, 10.0), key(100.0, -170.0, 20.0), key(500.0, -150.0, 5.0)];
        let at = |u: f32| s.at(u).0;
        assert!((at(0.0).camera.x, at(0.0).camera.yaw, at(0.0).sun.elevation) == (0.0, 170.0, 10.0));
        assert!((at(0.5).camera.x - 100.0).abs() < 1e-3 && (at(1.0).camera.x - 500.0).abs() < 1e-3);
        // Through 180 degrees, not all the way back.
        assert!((0..=50).all(|i| (165.0..195.0).contains(&at(i as f32 / 100.0).camera.yaw)));
        // No jumps.
        assert!((0..200).all(|i| (at((i + 1) as f32 / 200.0).camera.x - at(i as f32 / 200.0).camera.x).abs() < 8.0));
    }

    #[test]
    fn orbit_and_wind() {
        let mut s = Settings::default();
        (s.animation.orbit, s.animation.drift, s.animation.drift_dir) = (90.0, 20.0, 90.0);
        let (c, d) = (s.at(1.0).0.camera, s.at(0.5).1);
        // A quarter of a circle; the cloud stays in the middle of the picture.
        assert!((c.x + 4300.0).abs() < 1.0 && c.z.abs() < 1.0 && (c.yaw - 90.0).abs() < 1e-3, "{c:?}");
        assert!((d[0] - 100.0).abs() < 1e-3 && d[1].abs() < 1e-3);
    }

    #[test]
    fn scene_names_are_unique() {
        let mut v: Vec<_> = presets().iter().flat_map(|p| [p.0, p.1]).collect();
        let n = v.len();
        v.sort_unstable();
        v.dedup();
        assert_eq!(v.len(), n);
    }

    #[test]
    fn quality_presets_go_up() {
        assert!(QUALITY_PRESETS.windows(2).all(|w| w[0].1 < w[1].1 && w[0].2 < w[1].2 && w[0].3 < w[1].3));
    }

    #[test]
    fn sanitize_bounds_layers_orders_and_gpu_name() {
        let mut s = Settings::default();
        s.layers = (0..40).map(|_| CloudLayer::default()).collect();
        s.quality.exact_orders = u32::MAX;
        s.quality.diffuse_order = u32::MAX;
        // Multibyte name longer than the byte limit: truncation must back
        // off to a char boundary instead of panicking like String::truncate.
        s.quality.gpu = "€".repeat(200);
        s.sanitize();
        assert_eq!(s.layers.len(), 16);
        assert_eq!(s.quality.exact_orders, 1000);
        assert_eq!(s.quality.diffuse_order, 1000);
        assert!(s.quality.gpu.len() <= 256);
        assert!(s.quality.gpu.is_char_boundary(s.quality.gpu.len()));
    }
}
