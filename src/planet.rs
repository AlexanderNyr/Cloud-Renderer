//! Planet-scale analytical renderer.
//!
//! The local cloud renderer deliberately uses a tangent frame and bounded
//! voxel domains.  This module instead uses an Earth-centred ECEF frame in
//! kilometres.  It is intentionally a separate path: a whole planet must not
//! be squeezed into the local 500 km cloud domain.
use crate::earth::EarthFrame;
use crate::terrain;
use crate::render::{Film, Progress, Scene};
use crate::settings::{Projection, Settings};
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Mean spherical Earth radius and the analytical atmosphere thickness, km.
pub const EARTH_RADIUS_KM: f32 = 6371.0;
pub const ATMOSPHERE_TOP_KM: f32 = 100.0;
const CLOUD_RADIUS_KM: f32 = EARTH_RADIUS_KM + 8.0;
const ATM_STEPS: usize = 20;

#[derive(Clone, Copy)]
pub struct Moon {
    pub direction: Vec3,
    pub angular_radius: f32,
}

/// The camera and light in one Earth-centred frame.  All vectors are unit
/// vectors except `origin`, which is in km.
#[derive(Clone, Copy)]
pub struct View {
    pub origin: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    pub sun: Vec3,
    pub sun_color: Vec3,
    pub moon: Option<Moon>,
    pub show_stars: bool,
    pub clouds: bool,
    pub coverage: f32,
    pub rayleigh: f32,
    pub haze: f32,
    pub haze_g: f32,
    pub ozone: f32,
    pub ground_albedo: Vec3,
    pub water_color: Vec3,
    pub terrain: bool,
    pub seed: u32,
}

fn position(latitude: f32, longitude: f32, altitude_km: f32) -> Vec3 {
    let (sl, cl) = longitude.to_radians().sin_cos();
    let (sp, cp) = latitude.to_radians().sin_cos();
    let r = EARTH_RADIUS_KM + altitude_km.max(0.001);
    Vec3::new(r * cp * cl, r * cp * sl, r * sp)
}

fn local_to_ecef(frame: &EarthFrame, d: Vec3) -> Vec3 {
    let east = frame.east.as_vec3();
    let north = frame.north.as_vec3();
    let up = frame.up.as_vec3();
    (east * d.x + up * d.y + north * d.z).normalize()
}

impl View {
    pub fn new(sc: &Scene) -> View {
        let s = &sc.s;
        let p = &s.planet;
        let origin = position(p.latitude, p.longitude, p.altitude_km);
        let up = origin.normalize();
        let (sl, cl) = p.longitude.to_radians().sin_cos();
        let east = Vec3::new(-sl, cl, 0.0).normalize();
        let north = up.cross(east).normalize();
        let (mut right, mut up_cam, mut forward) = if p.look_at_earth {
            // At the centre of the picture the ray goes through Earth's centre.
            (east, north, -up)
        } else {
            let (sy, cy) = s.camera.yaw.to_radians().sin_cos();
            let (sp, cp) = s.camera.pitch.to_radians().sin_cos();
            let f = (north * cy + east * sy) * cp + up * sp;
            let r = east * cy - north * sy;
            (r, r.cross(f).normalize(), f.normalize())
        };
        // Roll is useful for orbital photography even while tracking Earth.
        let (sr, cr) = s.camera.roll.to_radians().sin_cos();
        let r0 = right;
        right = (r0 * cr + up_cam * sr).normalize();
        up_cam = (up_cam * cr - r0 * sr).normalize();
        forward = forward.normalize();

        // Astronomy returns directions in the local east/up/north frame at the
        // configured reference place.  Rotate them once into ECEF; thereafter
        // the Sun is independent of the camera's latitude and longitude.
        let reference = EarthFrame::new(s.sky.latitude, s.sky.longitude, s.sky.earth_model);
        let local_sun = if sc.sky.enabled() {
            sc.sky.sun.direction
        } else {
            let (se, ce) = s.sun.elevation.to_radians().sin_cos();
            let (sa, ca) = s.sun.azimuth.to_radians().sin_cos();
            Vec3::new(ce * sa, se, ce * ca)
        };
        let sun = local_to_ecef(&reference, local_sun);
        let moon = (sc.sky.enabled() && s.sky.show_moon).then(|| Moon {
            direction: local_to_ecef(&reference, sc.sky.moon.direction),
            angular_radius: sc.sky.moon.angular_radius.max(0.0001),
        });
        View {
            origin,
            right,
            up: up_cam,
            forward,
            sun,
            sun_color: Vec3::from(s.sun.color) * s.sun.intensity.max(0.0),
            moon,
            show_stars: s.sky.show_stars,
            clouds: p.clouds,
            coverage: p.cloud_coverage.clamp(0.0, 1.0),
            rayleigh: s.atmosphere.rayleigh,
            haze: s.atmosphere.haze,
            haze_g: s.atmosphere.haze_g.clamp(0.0, 0.98),
            ozone: s.atmosphere.ozone,
            ground_albedo: Vec3::from(s.atmosphere.ground_albedo),
            water_color: Vec3::from(s.ground.water_color),
            terrain: s.ground.terrain,
            seed: s.quality.seed,
        }
    }
}

/// A pinhole/fisheye/panorama ray in the planetary frame.  The projection
/// conventions are the same as in the local renderer.
pub fn ray(view: &View, s: &Settings, x: f32, y: f32) -> Option<Vec3> {
    let (w, h) = (s.quality.width as f32, s.quality.height as f32);
    let d = match s.camera.projection {
        Projection::Perspective => {
            let k = (s.camera.fov.clamp(1.0, 170.0).to_radians() * 0.5).tan();
            Vec3::new((2.0 * x / w - 1.0) * k, (1.0 - 2.0 * y / h) * k * h / w, 1.0).normalize()
        }
        Projection::Fisheye => {
            let m = w.min(h);
            let (a, b) = ((2.0 * x - w) / m, (h - 2.0 * y) / m);
            let r = (a * a + b * b).sqrt();
            if r > 1.0 {
                return None;
            }
            let t = r * PI * 0.5;
            let k = if r > 1e-6 { t.sin() / r } else { 1.0 };
            Vec3::new(a * k, b * k, t.cos())
        }
        Projection::Panorama => {
            let (a, e) = ((x / w - 0.5) * TAU, (0.5 - y / h) * PI);
            Vec3::new(e.cos() * a.sin(), e.sin(), e.cos() * a.cos())
        }
    };
    Some((view.right * d.x + view.up * d.y + view.forward * d.z).normalize())
}

/// Intersection interval with a sphere.  The near end is clamped to zero when
/// the origin is inside; the far end is always the exit.
fn sphere_interval(o: Vec3, d: Vec3, radius: f32) -> Option<(f32, f32)> {
    let b = o.dot(d);
    let c = o.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let a = -b - root;
    let z = -b + root;
    if z < 0.0 {
        None
    } else {
        Some((a.max(0.0), z))
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Integer lattice hash shared bit-for-bit with `planet.wgsl`.
///
/// The previous `sin(dot(...)) * 43758.5453` hash depended on each
/// implementation's `sin` argument reduction for large inputs, so the CPU
/// and GPU planet renders used different noise and star fields. Integer
/// wrapping arithmetic is identical on both sides (see `noise.rs`).
fn hash3_u(x: u32, y: u32, z: u32) -> f32 {
    let mut h = x
        .wrapping_mul(0x8DA6_B343)
        ^ y.wrapping_mul(0xD816_3841)
        ^ z.wrapping_mul(0xCB1A_B31F);
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB_352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    ((h >> 8) as f32) * (1.0 / 16777216.0)
}

fn hash3(p: Vec3) -> f32 {
    hash3_u(p.x as i32 as u32, p.y as i32 as u32, p.z as i32 as u32)
}

fn hash2(p: Vec2) -> f32 {
    hash3_u(p.x as i32 as u32, p.y as i32 as u32, 19)
}

fn value_noise(p: Vec3) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let h = |x: f32, y: f32, z: f32| hash3(i + Vec3::new(x, y, z));
    let a = h(0.0, 0.0, 0.0) * (1.0 - u.x) + h(1.0, 0.0, 0.0) * u.x;
    let b = h(0.0, 1.0, 0.0) * (1.0 - u.x) + h(1.0, 1.0, 0.0) * u.x;
    let c = h(0.0, 0.0, 1.0) * (1.0 - u.x) + h(1.0, 0.0, 1.0) * u.x;
    let d = h(0.0, 1.0, 1.0) * (1.0 - u.x) + h(1.0, 1.0, 1.0) * u.x;
    let e = a * (1.0 - u.y) + b * u.y;
    let g = c * (1.0 - u.y) + d * u.y;
    e * (1.0 - u.z) + g * u.z
}

fn fbm(p: Vec3) -> f32 {
    let mut q = p;
    let mut sum = 0.0;
    let mut amp = 0.5;
    for _ in 0..5 {
        sum += value_noise(q) * amp;
        q = q * 2.03 + Vec3::new(7.1, 3.7, 5.3);
        amp *= 0.5;
    }
    sum
}

fn cloud_density(view: &View, normal: Vec3) -> f32 {
    if !view.clouds || view.coverage <= 0.0001 {
        return 0.0;
    }
    let n = fbm(normal * 7.0 + Vec3::new(11.0, 3.0, 17.0));
    let detail = fbm(normal * 29.0 + Vec3::new(2.0, 9.0, 4.0));
    let threshold = 0.78 - view.coverage * 0.48;
    smoothstep(threshold, threshold + 0.16, n + (detail - 0.5) * 0.18) * (0.35 + view.coverage * 0.65)
}

fn surface_color(view: &View, p: Vec3) -> Vec3 {
    let n = p.normalize();
    let detail = fbm(n * 17.0 + Vec3::new(1.0, 7.0, 2.0));
    let (albedo, land_factor) = if view.terrain {
        // Real SRTM15 terrain: continents, oceans, seas, lakes and rivers
        // at their real locations (see `terrain.rs`). ECEF here uses
        // x = cos(lat)cos(lon), y = cos(lat)sin(lon), z = sin(lat).
        let lat = n.z.clamp(-1.0, 1.0).asin().to_degrees() as f64;
        let lon = n.y.atan2(n.x).to_degrees() as f64;
        let elev = terrain::elevation_m(lat, lon);
        let water = elev < 0.0 || terrain::is_lake(lat, lon);
        let river = !water && terrain::is_river(lat, lon);
        // Hillshade from the real elevation gradient (0.5 degree samples).
        let d = 0.5f64;
        let e_e = terrain::elevation_m(lat, lon + d) - terrain::elevation_m(lat, lon - d);
        let e_n = terrain::elevation_m(lat + d, lon) - terrain::elevation_m(lat - d, lon);
        let (sl, cl) = lat.to_radians().sin_cos();
        let (so, co) = lon.to_radians().sin_cos();
        let east = Vec3::new(-so as f32, co as f32, 0.0);
        let north = Vec3::new((-sl * co) as f32, (-sl * so) as f32, cl as f32);
        let sun_e = view.sun.dot(east);
        let sun_n = view.sun.dot(north);
        let shade = (1.0 - (e_e * sun_e as f64 + e_n * sun_n as f64) * 0.00015).clamp(0.55, 1.35) as f32;
        let slope = ((e_e * e_e + e_n * e_n).sqrt() / 111000.0) as f32;
        let ocean = Vec3::new(0.008, 0.055, 0.18) * (0.55 + detail * 0.9) + view.water_color * 0.15;
        let snowline = (2800.0 - 25.0 * lat.abs() as f32).max(600.0);
        let snow = smoothstep(snowline, snowline + 400.0, elev as f32);
        let rock = smoothstep(0.008, 0.025, slope);
        let sand = smoothstep(20.0, 2.0, elev as f32);
        let desert = smoothstep(0.52, 0.68, fbm(n * 5.0 + Vec3::new(8.0, 2.0, 1.0)));
        let mut land_col = Vec3::new(0.12, 0.22, 0.055) * (0.5 + detail);
        land_col = land_col.lerp(Vec3::new(0.42, 0.30, 0.14), desert * 0.65);
        land_col = land_col.lerp(Vec3::new(0.55, 0.48, 0.32), sand);
        land_col = land_col.lerp(Vec3::new(0.32, 0.30, 0.28), rock);
        land_col = land_col.lerp(view.ground_albedo.max(Vec3::new(0.025, 0.035, 0.018)) * (0.45 + detail), 0.18);
        land_col = land_col.lerp(Vec3::new(0.62, 0.72, 0.80), snow);
        let mut albedo = if water { ocean } else { land_col };
        if river {
            albedo = albedo.lerp(Vec3::new(0.02, 0.12, 0.35), 0.65);
        }
        (albedo * shade, if water { 0.0 } else { 1.0 })
    } else {
        // Procedural fallback (terrain disabled): invented continents.
        let broad = fbm(n * 3.4 + Vec3::new(4.2, 1.3, 8.1));
        let land = smoothstep(0.43, 0.54, broad + (detail - 0.5) * 0.16);
        let ocean = Vec3::new(0.008, 0.055, 0.18) * (0.55 + detail * 0.9) + view.water_color * 0.15;
        let desert = smoothstep(0.52, 0.68, fbm(n * 5.0 + Vec3::new(8.0, 2.0, 1.0)));
        let terrain = (Vec3::new(0.12, 0.22, 0.055) * (0.5 + detail))
            .lerp(Vec3::new(0.42, 0.30, 0.14), desert * 0.65);
        let terrain = terrain.lerp(view.ground_albedo.max(Vec3::new(0.025, 0.035, 0.018)) * (0.45 + detail), 0.18);
        let ice = smoothstep(0.91, 0.985, n.z.abs() + (detail - 0.5) * 0.08);
        let mut albedo = ocean.lerp(terrain, land);
        albedo = albedo.lerp(Vec3::new(0.62, 0.72, 0.80), ice);
        (albedo, land)
    };
    let ndl = n.dot(view.sun);
    let day = smoothstep(-0.16, 0.22, ndl);
    let direct = view.sun_color * ndl.max(0.0) * 2.2;
    let ambient = Vec3::new(0.012, 0.022, 0.045);
    let mut color = albedo * (direct * day + ambient);
    // A few faint lights make the night side readable without pretending to
    // be a city-light dataset.
    let lights = land_factor * (1.0 - day) * smoothstep(0.62, 0.82, detail) * 0.12;
    color += Vec3::new(1.0, 0.55, 0.18) * lights;
    if view.clouds {
        let cloud = cloud_density(view, n);
        let cloud_light = view.sun_color * (ndl.max(0.0) * 1.5 + 0.05) + Vec3::splat(0.02);
        color = color * (1.0 - cloud * 0.92) + cloud_light * cloud * 0.92;
    }
    color
}

fn star_field(d: Vec3) -> Vec3 {
    // A spherical grid avoids the pole singularity of a 3D noise lookup and
    // gives repeatable stars in both the CPU and WGSL implementations.
    let lon = d.y.atan2(d.x);
    let lat = d.z.clamp(-1.0, 1.0).asin();
    let uv = Vec2::new((lon / TAU + 0.5) * 360.0, (lat / PI + 0.5) * 180.0);
    let cell = uv.floor();
    let f = uv - cell;
    let rnd = hash2(cell + Vec2::new(13.0, 7.0));
    if rnd < 0.992 {
        return Vec3::ZERO;
    }
    let center = Vec2::new(hash2(cell + Vec2::new(1.0, 2.0)), hash2(cell + Vec2::new(5.0, 9.0)));
    let delta = f - center;
    let core = (-delta.length_squared() * 400.0).exp();
    let brightness = (rnd - 0.992) / 0.008;
    let tint = hash2(cell + Vec2::new(21.0, 4.0));
    Vec3::new(0.72 + tint * 0.28, 0.80 + tint * 0.20, 1.0) * core * brightness * 0.8
}

fn disk(d: Vec3, direction: Vec3, radius: f32, color: Vec3) -> Vec3 {
    let angle = d.dot(direction).clamp(-1.0, 1.0).acos();
    let edge = 1.0 - smoothstep(radius * 0.82, radius, angle);
    color * edge
}

fn space_color(view: &View, d: Vec3) -> Vec3 {
    let mut c = Vec3::new(0.00015, 0.00025, 0.0006);
    if view.show_stars {
        c += star_field(d);
    }
    if let Some(moon) = view.moon {
        let phase = (moon.direction.dot(view.sun) * 0.5 + 0.5).clamp(0.15, 1.0);
        c += disk(d, moon.direction, moon.angular_radius, Vec3::new(0.72, 0.76, 0.82) * phase);
    }
    c
}

fn hg_phase(mu: f32, g: f32) -> f32 {
    let g2 = g * g;
    (1.0 - g2) / (4.0 * PI * (1.0 + g2 - 2.0 * g * mu).max(0.001).powf(1.5))
}

/// Integrate a compact analytical atmosphere.  The coefficients are in km^-1;
/// the result is linear radiance and transmittance, not a display-referred color.
fn atmosphere(view: &View, o: Vec3, d: Vec3, from: f32, to: f32) -> (Vec3, Vec3) {
    if to <= from {
        return (Vec3::ZERO, Vec3::ONE);
    }
    let steps = ATM_STEPS;
    let ds = (to - from) / steps as f32;
    let mut sum = Vec3::ZERO;
    let mut trans = Vec3::ONE;
    let mu = d.dot(view.sun);
    let rayleigh_phase = 0.10 * (1.0 + mu * mu);
    let mie_phase = hg_phase(mu, view.haze_g).clamp(0.0, 8.0);
    for i in 0..steps {
        let t = from + (i as f32 + 0.5) * ds;
        let p = o + d * t;
        let h = (p.length() - EARTH_RADIUS_KM).max(0.0);
        let rho = (-h / 8.0).exp();
        let aerosol = (-h / 1.8).exp();
        // A ray towards the Sun which intersects the planet is in shadow.
        let sunlight = if sphere_interval(p, view.sun, EARTH_RADIUS_KM).is_some() { 0.015 } else { 1.0 };
        let beta = Vec3::new(0.003, 0.009, 0.040) * (rho * view.rayleigh)
            + Vec3::splat(0.0012 * aerosol * view.haze);
        let ozone = Vec3::new(0.0003, 0.001, 0.0002) * ((-h / 22.0).exp() * view.ozone);
        let source = (beta * rayleigh_phase + Vec3::splat(0.0012 * aerosol * view.haze * mie_phase) + ozone)
            * view.sun_color
            * sunlight
            * 0.55;
        sum += source * (ds * trans);
        trans *= (-beta * ds).exp();
    }
    (sum, trans)
}

fn limb_glow(view: &View, o: Vec3, d: Vec3) -> Vec3 {
    let b = o.dot(d);
    let impact = (o.length_squared() - b * b).max(0.0).sqrt();
    let x = (impact - (EARTH_RADIUS_KM + 45.0)) / 55.0;
    let ring = (-x * x).exp();
    let closest = o + d * b;
    let light = (closest.normalize().dot(view.sun) * 0.5 + 0.5).clamp(0.05, 1.0);
    Vec3::new(0.01, 0.04, 0.8) * ring * light * 3.0
}

/// Trace one primary ray.  Clouds are a thin analytical shell; the surface and
/// atmosphere are analytic spheres, so there is no local distance cutoff.
pub fn trace(view: &View, d: Vec3) -> (Vec3, f32) {
    let o = view.origin;
    let ground = sphere_interval(o, d, EARTH_RADIUS_KM).map(|v| v.0).filter(|t| *t > 0.0001);
    let air = sphere_interval(o, d, EARTH_RADIUS_KM + ATMOSPHERE_TOP_KM);
    let Some((air0, air1)) = air else {
        let c = space_color(view, d);
        // Alpha is coverage for exposure even when the output is opaque.
        return (c, 0.0);
    };
    let ground_t = ground.filter(|t| *t <= air1 + 0.001);
    let mut covered = ground_t.is_some();
    let mut end = ground_t.unwrap_or(air1);
    let mut base = if let Some(t) = ground_t {
        surface_color(view, o + d * t)
    } else {
        space_color(view, d)
    };
    // The cloud shell is closer than the ground for the near-side view from
    // space.  Keep a little of the underlying color for thin cloud edges.
    if view.clouds {
        if let Some((ca, cz)) = sphere_interval(o, d, CLOUD_RADIUS_KM) {
            let t = if o.length() < CLOUD_RADIUS_KM { cz } else { ca };
            if t > 0.001 && t < end {
                let p = o + d * t;
                let density = cloud_density(view, p.normalize());
                if density > 0.001 {
                    let n = p.normalize();
                    let ndl = n.dot(view.sun);
                    let light = view.sun_color * (ndl.max(0.0) * 1.4 + 0.04) + Vec3::splat(0.015);
                    base = base * (1.0 - density * 0.9) + light * density * 0.9;
                    covered = true;
                    end = t;
                }
            }
        }
    }
    let (scatter, trans) = atmosphere(view, o, d, air0, end);
    let mut color = base * trans + scatter;
    // A tiny amount of ozone absorption is already represented in the source;
    // this term keeps the limb blue rather than uniformly white.
    color += Vec3::new(0.0, 0.002, 0.008) * (1.0 - trans.z) * view.ozone;
    if ground_t.is_none() {
        color += limb_glow(view, o, d);
    }
    let alpha = if covered {
        1.0
    } else {
        (1.0 - (trans.x + trans.y + trans.z) / 3.0).clamp(0.0, 1.0)
    };
    (color, alpha)
}

/// One CPU frame.  `pass` supplies sub-pixel jitter for accumulation.
/// The jitter uses the same integer hash as `planet.wgsl`, so CPU and GPU
/// passes sample identical sub-pixel positions.
pub fn cpu_frame(sc: &Scene, pass: u32) -> Vec<Vec4> {
    let view = View::new(sc);
    let (w, h) = (sc.s.quality.width as usize, sc.s.quality.height as usize);
    let seed = sc.s.quality.seed;
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let x = i % w;
            let y = i / w;
            let gid = i as u32;
            let (jx, jy) = if pass == 0 {
                (0.5, 0.5)
            } else {
                (
                    hash3_u(gid, seed, pass),
                    hash3_u(gid.wrapping_add(17), seed, pass.wrapping_add(9)),
                )
            };
            let Some(d) = ray(&view, &sc.s, x as f32 + jx, y as f32 + jy) else {
                return Vec4::ZERO;
            };
            let (c, a) = trace(&view, d);
            Vec4::new(c.x, c.y, c.z, a)
        })
        .collect()
}

/// Final offline render entry point.  The normal local renderer remains the
/// default; this function is called only when `planet.enabled` is true.
pub fn render(sc: &Scene, film: &Film, p: &Progress, target: u32) {
    let start = Instant::now();
    let q = &sc.s.quality;
    p.target.store(target, Ordering::Relaxed);
    p.active.store(0, Ordering::Relaxed);
    p.baking.store(false, Ordering::Relaxed);
    let mut pass = p.pass.load(Ordering::Relaxed);
    while pass < target && !p.cancel.load(Ordering::Relaxed) {
        if q.time_limit_min > 0.0 && start.elapsed().as_secs_f32() > q.time_limit_min * 60.0 {
            break;
        }
        let mut cpu_used = q.device == crate::settings::Device::Cpu;
        let frame = if cpu_used {
            cpu_frame(sc, pass)
        } else {
            let result = if q.device == crate::settings::Device::Gpu {
                crate::gpu::planet_frame_offline(sc, pass, &|| p.cancel.load(Ordering::Relaxed) || p.discard.load(Ordering::Relaxed))
            } else {
                crate::gpu::planet_frame(sc, pass)
            };
            match result {
                Ok(frame) => {
                    *p.gpu_name.lock().unwrap() = crate::gpu::planet_card_name(sc);
                    // A transient "starting" fallback must not stay as a
                    // permanent error once the GPU actually contributes.
                    *p.gpu_error.lock().unwrap() = None;
                    let compiled = crate::gpu::planet_compiled_in(sc);
                    if compiled > 0.0 {
                        *p.gpu_compiled.lock().unwrap() = compiled;
                    }
                    {
                        let mut joined = p.gpu_joined.lock().unwrap();
                        if joined.0 == 0.0 {
                            joined.0 = start.elapsed().as_secs_f32().max(1e-3);
                        }
                        joined.1 = (start.elapsed().as_secs_f32() - joined.0).max(0.0);
                    }
                    p.gpu_samples.fetch_add((film.w * film.h) as u64, Ordering::Relaxed);
                    frame
                }
                Err(e) => {
                    if p.cancel.load(Ordering::Relaxed) || p.discard.load(Ordering::Relaxed) {
                        break;
                    }
                    // In Both mode a not-yet-ready driver is not a failure:
                    // the CPU simply renders this pass.
                    let transient =
                        q.device == crate::settings::Device::Both && e == "the graphics driver is starting";
                    if !transient {
                        *p.gpu_error.lock().unwrap() = Some(e);
                    }
                    cpu_used = true;
                    cpu_frame(sc, pass)
                }
            }
        };
        film.add_planet_frame(&frame);
        if cpu_used {
            p.cpu_samples.fetch_add((film.w * film.h) as u64, Ordering::Relaxed);
        }
        pass += 1;
        p.pass.store(pass, Ordering::Relaxed);
        p.rows.store(film.h, Ordering::Relaxed);
        if p.discard.load(Ordering::Relaxed) {
            break;
        }
    }
}

/// Free manual flight in the planetary frame. `way_km` is distance in km;
/// horizontal motion follows a great circle and preserves altitude, while the
/// vertical component changes altitude directly. Longitude is wrapped, not
/// clamped at the date line.
pub fn fly(s: &mut Settings, k: [f32; 3], way_km: f32) {
    let yaw = s.camera.yaw;
    let p = &mut s.planet;
    let (sl, cl) = p.longitude.to_radians().sin_cos();
    let (sp, cp) = p.latitude.to_radians().sin_cos();
    let up = Vec3::new(cp * cl, cp * sl, sp);
    let east = Vec3::new(-sl, cl, 0.0).normalize();
    let north = up.cross(east).normalize();
    let (sy, cy) = yaw.to_radians().sin_cos();
    let forward = north * cy + east * sy;
    let right = east * cy - north * sy;
    let tangent = forward * k[2] + right * k[0];
    p.altitude_km = (p.altitude_km + k[1] * way_km).clamp(0.001, 1_000_000.0);
    if tangent.length_squared() > 1e-12 && way_km != 0.0 {
        let r = EARTH_RADIUS_KM + p.altitude_km;
        let angle = way_km * tangent.length() / r;
        let axis = tangent.normalize();
        let old = position(p.latitude, p.longitude, p.altitude_km);
        let next = old * angle.cos() + axis * (r * angle.sin());
        p.latitude = next.z.clamp(-1.0, 1.0).asin().to_degrees();
        p.longitude = next.y.atan2(next.x).to_degrees();
    }
    p.longitude = (p.longitude + 180.0).rem_euclid(360.0) - 180.0;
    p.latitude = p.latitude.clamp(-90.0, 90.0);
}

/// Uniform layout shared with `planet.wgsl`.  Every field is a vec4 so the
/// WGSL and Rust offsets stay explicit and easy to check.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuParams {
    pub origin: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub forward: [f32; 4],
    pub sun: [f32; 4],
    pub sun_color: [f32; 4],
    pub atmosphere: [f32; 4],
    pub shape: [f32; 4],
    pub view: [u32; 4],
    pub flags: [u32; 4],
    pub camera: [f32; 4],
    pub ground: [f32; 4],
    pub water: [f32; 4],
    pub moon: [f32; 4],
    /// x: real terrain on (1.0), rest unused (grid is a separate buffer).
    pub terrain: [f32; 4],
}

fn af(v: Vec3) -> [f32; 4] {
    [v.x, v.y, v.z, 0.0]
}

pub(crate) fn gpu_params(sc: &Scene, pass: u32, first_row: u32) -> GpuParams {
    let v = View::new(sc);
    let s = &sc.s;
    let moon = v.moon.unwrap_or(Moon { direction: Vec3::ZERO, angular_radius: 0.0 });
    GpuParams {
        origin: af(v.origin),
        right: af(v.right),
        up: af(v.up),
        forward: af(v.forward),
        sun: af(v.sun),
        sun_color: af(v.sun_color),
        atmosphere: [v.rayleigh, v.haze, v.haze_g, v.ozone],
        shape: [EARTH_RADIUS_KM, EARTH_RADIUS_KM + ATMOSPHERE_TOP_KM, CLOUD_RADIUS_KM, v.coverage],
        view: [s.quality.width, s.quality.height, s.quality.seed, pass],
        flags: [v.clouds as u32, v.show_stars as u32, s.quality.transparent as u32, v.moon.is_some() as u32],
        camera: [s.camera.fov, s.quality.width as f32 / s.quality.height.max(1) as f32, s.camera.projection as u32 as f32, first_row as f32],
        ground: [v.ground_albedo.x, v.ground_albedo.y, v.ground_albedo.z, 1.0],
        water: [v.water_color.x, v.water_color.y, v.water_color.z, 1.0],
        moon: [moon.direction.x, moon.direction.y, moon.direction.z, moon.angular_radius],
        terrain: [s.ground.terrain as u32 as f32, 0.0, 0.0, 0.0],
    }
}

/// Realtime entry point.  A starting GPU simply falls back to CPU for this
/// frame; the next realtime frame can use it once initialization finishes.
pub fn realtime(sc: &Scene, pass: u32) -> Vec<Vec4> {
    if sc.s.quality.device == crate::settings::Device::Cpu {
        return cpu_frame(sc, pass);
    }
    match crate::gpu::planet_frame(sc, pass) {
        Ok(frame) => frame,
        Err(_) => cpu_frame(sc, pass),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astronomy::SkyState;
    use crate::settings::PlanetCfg;

    #[test]
    fn spherical_position_and_central_ray_hit_earth() {
        let mut s = Settings::default();
        s.planet.enabled = true;
        s.planet.look_at_earth = true;
        s.planet.latitude = 0.0;
        s.planet.longitude = 0.0;
        s.planet.altitude_km = 400.0;
        let frame = EarthFrame::new(0.0, 0.0, s.sky.earth_model);
        let atm = std::sync::Arc::new(crate::atmosphere::Atmosphere::new(&s.atmosphere, &s.sun, 0.0));
        let sc = Scene {
            s: s.clone(), sky: SkyState::default(), earth: frame, vols: vec![], atm,
            environment: None, drift: Vec3::ZERO, basis: glam::Mat3::IDENTITY,
            pos: Vec3::ZERO, noise: crate::noise::Field { dom: (1.0, 1.0), seed: 1 }, max_dist: 1.0,
        };
        let v = View::new(&sc);
        assert!((v.origin.length() - 6771.0).abs() < 0.01);
        let d = ray(&v, &s, 960.0, 540.0).unwrap();
        assert!(d.dot(-v.origin.normalize()) > 0.9999);
        assert!(sphere_interval(v.origin, d, EARTH_RADIUS_KM).is_some());
    }

    #[test]
    fn sphere_interval_handles_miss_and_inside() {
        let o = Vec3::new(0.0, 0.0, 2.0 * EARTH_RADIUS_KM);
        assert!(sphere_interval(o, Vec3::Z, EARTH_RADIUS_KM).is_none());
        let (a, b) = sphere_interval(Vec3::ZERO, Vec3::Z, EARTH_RADIUS_KM).unwrap();
        assert_eq!(a, 0.0);
        assert!((b - EARTH_RADIUS_KM).abs() < 0.001);
    }

    #[test]
    fn planet_scene_is_analytical_cached_and_finite() {
        let mut s = Settings::default();
        s.planet.enabled = true;
        s.quality.width = 32;
        s.quality.height = 16;
        s.quality.device = crate::settings::Device::Cpu;
        let mut cache = crate::render::Cache::default();
        let p = Progress::default();
        let sc = Scene::build(&s, &mut cache, &p).unwrap();
        assert!(sc.vols.is_empty());
        let frame = cpu_frame(&sc, 0);
        assert_eq!(frame.len(), 32 * 16);
        assert!(frame.iter().all(|c| c.is_finite()));
        assert!(frame.iter().any(|c| c.truncate().length_squared() > 1e-8));
        assert!(frame.iter().any(|c| c.w == 0.0) && frame.iter().any(|c| c.w == 1.0));
        let again = Scene::build(&s, &mut cache, &p).unwrap();
        assert!(std::sync::Arc::ptr_eq(&sc.atm, &again.atm));
    }

    #[test]
    fn planetary_flight_wraps_and_preserves_altitude() {
        let mut s = Settings::default();
        s.planet.latitude = 0.0;
        s.planet.longitude = 179.0;
        s.planet.altitude_km = 1000.0;
        s.camera.yaw = 90.0;
        fly(&mut s, [0.0, 0.0, 1.0], 1000.0);
        assert!((s.planet.altitude_km - 1000.0).abs() < 0.001);
        assert!(s.planet.longitude <= 180.0 && s.planet.longitude >= -180.0);
        assert!(s.planet.longitude < -170.0);
        fly(&mut s, [0.0, 1.0, 0.0], 250.0);
        assert!((s.planet.altitude_km - 1250.0).abs() < 0.001);
        // A long manual flight remains finite, including over a pole.
        fly(&mut s, [1.0, 0.0, 1.0], 100_000.0);
        assert!(s.planet.latitude.is_finite() && s.planet.longitude.is_finite());
        assert!(s.planet.altitude_km >= 0.001);
    }

    #[test]
    fn planet_settings_round_trip() {
        let mut s = Settings::default();
        s.planet = PlanetCfg { enabled: true, latitude: -33.0, longitude: 151.0, altitude_km: 35786.0, ..Default::default() };
        let text = serde_json::to_string(&s).unwrap();
        let t = Settings::parse(&text).unwrap();
        assert_eq!(t.planet, s.planet);
    }

    #[test]
    fn real_surface_is_water_in_pacific_and_land_in_sahara() {
        let mut s = Settings::default();
        s.planet.enabled = true;
        s.quality.device = crate::settings::Device::Cpu;
        let mut cache = crate::render::Cache::default();
        let p = Progress::default();
        let sc = Scene::build(&s, &mut cache, &p).unwrap();
        let mut v = View::new(&sc);
        assert!(v.terrain, "default settings must enable real terrain");
        // Aim the sun at each point in turn so lighting does not hide
        // the surface colour (night-side ambient light is blue).
        let at = |v: &mut View, lat: f32, lon: f32| {
            let p = position(lat, lon, 1000.0);
            v.sun = p.normalize();
            surface_color(v, p)
        };
        // Open Pacific (0, -150): deep blue water.
        let pacific = at(&mut v, 0.0, -150.0);
        assert!(pacific.z > pacific.x * 2.0, "{pacific}");
        // Sahara (23, 12): sandy land, red channel above blue.
        let sahara = at(&mut v, 23.0, 12.0);
        assert!(sahara.x > sahara.z, "{sahara}");
        // Great Lakes (47, -88): lake water, blue dominant.
        let lakes = at(&mut v, 47.0, -88.0);
        assert!(lakes.z > lakes.x, "{lakes}");
    }

    #[test]
    fn integer_hash_is_deterministic_and_in_range() {
        for (x, y, z) in [(0, 0, 0), (1, 2, 3), (-5, 10, -7), (123456, 789, 42)] {
            let a = hash3_u(x as u32, y as u32, z as u32);
            let b = hash3_u(x as u32, y as u32, z as u32);
            assert_eq!(a, b);
            assert!((0.0..1.0).contains(&a), "{a}");
        }
        for i in 0..50 {
            let p = Vec3::new(i as f32 * 0.37 - 5.0, i as f32 * 0.11, i as f32 * 0.53 - 3.0);
            let v = value_noise(p);
            assert!((0.0..=1.0).contains(&v), "{v}");
        }
    }
}
