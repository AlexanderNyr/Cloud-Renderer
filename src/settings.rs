use serde::{Deserialize, Serialize};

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
}
impl Default for Ground {
    fn default() -> Self {
        Ground { kind: GroundKind::Land, variation: 0.6, wind: 5.0, waves: 1.0, water_color: [0.006, 0.026, 0.042] }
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
}
impl Default for Camera {
    fn default() -> Self {
        Camera { x: 0.0, alt: 300.0, z: -4300.0, yaw: 0.0, pitch: 18.0, roll: 0.0, fov: 45.0, projection: Projection::Perspective }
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

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub layers: Vec<CloudLayer>,
    pub sun: SunCfg,
    pub atmosphere: Atmosphere,
    pub ground: Ground,
    pub camera: Camera,
    pub quality: Quality,
    pub post: Post,
}
impl Default for Settings {
    fn default() -> Self {
        Settings {
            layers: vec![CloudLayer::default()],
            sun: Default::default(),
            atmosphere: Default::default(),
            ground: Default::default(),
            camera: Default::default(),
            quality: Default::default(),
            post: Default::default(),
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
