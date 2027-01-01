//! Spherical atmosphere: Rayleigh + aerosol + ozone, multiple scattering (after Hillaire 2020).
//! Inside this module the unit of length is the kilometer.
use crate::earth::EarthFrame;
use crate::noise::{lerp, smoothstep};
use crate::rng::Rng;
use crate::settings::{Atmosphere as Cfg, SunCfg};
use glam::Vec3;
use rayon::prelude::*;
use std::f32::consts::PI;

pub const RG: f64 = 6360.0;
const TOP: f64 = 100.0;
/// Points of `column`.
pub(crate) const AIR: usize = 32;
/// Its far end: farther than the edge of the atmosphere in any direction, km.
const AIR_KM: f32 = 1200.0;
const TW: usize = 256;
const TH: usize = 64;
const MS: usize = 32;
const EW: usize = 512;
const EH: usize = 256;

/// A directional source used by the atmosphere. `irradiance` is above the
/// atmosphere in the renderer's light units and `angular_radius` is in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    pub direction: Vec3,
    pub irradiance: Vec3,
    pub angular_radius: f32,
}

#[derive(Clone)]
pub struct Atmosphere {
    pub(crate) ray: Vec3,
    pub(crate) mie_s: f32,
    pub(crate) mie_e: f32,
    pub(crate) ozone: Vec3,
    pub(crate) mie_h: f32,
    pub(crate) mie_g: f32,
    pub sun_dir: Vec3,
    pub sun_e: Vec3,
    pub sun_cos: f32,
    /// Fraction of direct sunlight remaining during an eclipse. The disk and
    /// the Moon keep the unattenuated reference irradiance in `sun_e`.
    pub(crate) sun_visibility: f32,
    pub(crate) sun_r: f32,
    pub(crate) ground: Vec3,
    pub(crate) ms_gain: f32,
    pub(crate) trans: Vec<Vec3>,
    pub(crate) ms: Vec<Vec3>,
    /// Multiple scattering for the Moon, normalized to unit irradiance.
    pub(crate) moon_ms: Vec<Vec3>,
    /// Angular radius used to build `moon_ms`; zero when the Moon is disabled.
    pub(crate) moon_r: f32,
    pub(crate) env: Vec<Vec3>,
    /// Geocentric radius of the selected local reference surface, km.
    pub(crate) radius_km: f64,
    /// Selected height field used for direct ray integration when a renderer
    /// origin and direction are supplied.
    earth: Option<EarthFrame>,
}

struct Local {
    ray: Vec3,
    mie: f32,
    ext: Vec3,
}

/// Altitude after travelling `t` along a ray with zenith cosine `mu` (f64, otherwise meters are lost).
#[inline(always)]
fn advance_at(h0: f64, mu: f64, t: f64, radius: f64) -> f64 {
    let r0 = radius + h0;
    let q = t * t + 2.0 * r0 * t * mu;
    let r = (r0 * r0 + q).max(0.0).sqrt();
    h0 + q / (r + r0)
}

#[cfg(test)]
#[inline(always)]
fn advance(h0: f64, mu: f64, t: f64) -> f64 {
    advance_at(h0, mu, t, RG)
}

/// Distances to the ground and to the top of the atmosphere for a given radius.
fn limits_at(h: f64, mu: f64, radius: f64) -> (Option<f64>, f64) {
    let r = radius + h;
    let b = r * mu;
    let cg = h * (radius + r);
    let dg = b * b - cg;
    let g = if mu < 0.0 && dg >= 0.0 {
        // Numerically stable form of the smaller root.
        Some(cg / (-b + dg.sqrt()))
    } else {
        None
    };
    let ct = (h - TOP) * (r + radius + TOP);
    (g, -b + (b * b - ct).max(0.0).sqrt())
}

/// Distances to the ground and to the top of the atmosphere.
pub fn limits(h: f64, mu: f64) -> (Option<f64>, f64) {
    limits_at(h, mu, RG)
}

fn horizon_at(h: f64, radius: f64) -> f64 {
    let r = radius / (radius + h);
    -(1.0 - r * r).max(0.0).sqrt()
}

impl Atmosphere {
    pub fn new(c: &Cfg, s: &SunCfg, cloud_alt_km: f32) -> Self {
        Self::with_steps(c, s, cloud_alt_km, 64, None)
    }

    /// Build an atmosphere on the selected local Earth surface.
    pub fn new_with_earth(c: &Cfg, s: &SunCfg, cloud_alt_km: f32, earth: &EarthFrame) -> Self {
        Self::with_steps_impl(c, s, cloud_alt_km, 64, None, None, 1.0, Some(earth))
    }

    /// Lightweight atmosphere for the analytical planet renderer, which does
    /// not sample the local LUTs at all (see `planet.rs`). Building the full
    /// tables here would waste seconds per scene (and per video frame when
    /// automatic astronomy advances the sky). Lookups on empty tables return
    /// zero instead of panicking, so accidental use stays safe.
    pub(crate) fn empty_for_planet(c: &Cfg, s: &SunCfg) -> Self {
        let el = s.elevation.to_radians();
        let az = s.azimuth.to_radians();
        let sun_dir = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos());
        let sun_r = (s.angular_diameter * 0.5).max(0.02).to_radians();
        Atmosphere {
            ray: Vec3::new(5.802e-3, 13.558e-3, 33.1e-3) * c.rayleigh,
            mie_s: 3.996e-3 * c.haze,
            mie_e: 4.44e-3 * c.haze,
            ozone: Vec3::new(0.650e-3, 1.881e-3, 0.085e-3) * c.ozone,
            mie_h: c.haze_height.max(0.05),
            mie_g: c.haze_g.clamp(0.0, 0.98),
            sun_dir,
            sun_e: Vec3::from(s.color) * s.intensity * 10.0,
            sun_cos: sun_r.cos(),
            sun_visibility: 1.0,
            sun_r,
            ground: Vec3::from(c.ground_albedo),
            ms_gain: c.multi_scatter,
            trans: vec![],
            ms: vec![],
            moon_ms: vec![],
            moon_r: 0.0,
            env: vec![],
            radius_km: RG,
            earth: None,
        }
    }

    /// `steps` sets the accuracy of the sky. An atmosphere with the same settings and another sun saves time.
    fn with_steps(
        c: &Cfg,
        s: &SunCfg,
        cloud_alt_km: f32,
        steps: usize,
        old: Option<&Atmosphere>,
    ) -> Self {
        Self::with_steps_impl(c, s, cloud_alt_km, steps, old, None, 1.0, None)
    }

    fn with_steps_impl(
        c: &Cfg,
        s: &SunCfg,
        cloud_alt_km: f32,
        steps: usize,
        old: Option<&Atmosphere>,
        moon: Option<DirectionalLight>,
        sun_visibility: f32,
        earth: Option<&EarthFrame>,
    ) -> Self {
        let radius_km = earth.map_or(RG, |e| e.atmosphere_radius_km());
        let el = s.elevation.to_radians();
        let az = s.azimuth.to_radians();
        let sun_dir = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos());
        let sun_r = (s.angular_diameter * 0.5).max(0.02).to_radians();
        let mut a = Atmosphere {
            ray: Vec3::new(5.802e-3, 13.558e-3, 33.1e-3) * c.rayleigh,
            mie_s: 3.996e-3 * c.haze,
            mie_e: 4.44e-3 * c.haze,
            ozone: Vec3::new(0.650e-3, 1.881e-3, 0.085e-3) * c.ozone,
            mie_h: c.haze_height.max(0.05),
            mie_g: c.haze_g.clamp(0.0, 0.98),
            sun_dir,
            sun_e: Vec3::from(s.color) * s.intensity * 10.0,
            sun_cos: sun_r.cos(),
            sun_visibility: sun_visibility.clamp(0.0, 1.0),
            sun_r,
            ground: Vec3::from(c.ground_albedo),
            ms_gain: c.multi_scatter,
            trans: vec![],
            ms: vec![],
            moon_ms: vec![],
            moon_r: 0.0,
            env: vec![],
            radius_km,
            earth: earth.cloned(),
        };
        if let Some(o) = old.filter(|o| (o.radius_km - radius_km).abs() < 1e-6) {
            (a.trans, a.ms) = (o.trans.clone(), o.ms.clone());
            a.moon_r = moon.map_or(0.0, |light| light.angular_radius);
            if moon.is_some() && (o.moon_r - a.moon_r).abs() < 1e-7 {
                a.moon_ms = o.moon_ms.clone();
            }
        } else {
        a.trans = (0..TW * TH)
            .into_par_iter()
            .map(|i| {
                let h = ((i / TW) as f64 / (TH - 1) as f64).powi(2) * TOP;
                let mh = horizon_at(h, radius_km);
                let v = (i % TW) as f64 / (TW - 1) as f64;
                let mu = mh + (1.0 - mh) * v * v;
                let end = limits_at(h, mu, radius_km).1;
                let n = 200;
                let mut od = Vec3::ZERO;
                for k in 0..n {
                    let (x0, x1) = (k as f64 / n as f64, (k + 1) as f64 / n as f64);
                    let (t0, t1) = (end * x0 * x0, end * x1 * x1);
                    od += a.local(advance_at(h, mu, 0.5 * (t0 + t1), radius_km).max(0.0) as f32).ext * (t1 - t0) as f32;
                }
                (-od).exp()
            })
            .collect();
        a.ms = (0..MS * MS)
            .into_par_iter()
            .map(|i| {
                let h = ((i / MS) as f64 + 0.5) / MS as f64 * TOP;
                let ms = (i % MS) as f32 / (MS - 1) as f32 * 2.0 - 1.0;
                a.compute_ms(h.max(0.01), ms)
            })
            .collect();
        }
        if let Some(light) = moon {
            a.moon_r = light.angular_radius;
            if a.moon_ms.is_empty() {
                a.moon_ms = (0..MS * MS)
                    .into_par_iter()
                    .map(|i| {
                        let h = ((i / MS) as f64 + 0.5) / MS as f64 * TOP;
                        let mu = (i % MS) as f32 / (MS - 1) as f32 * 2.0 - 1.0;
                        a.compute_ms_for(h.max(0.01), mu, light.angular_radius)
                    })
                    .collect();
            }
        }
        a.env = (0..EW * EH)
            .into_par_iter()
            .map(|i| {
                let d = Self::env_dir((i % EW) as f32 + 0.5, (i / EW) as f32);
                let mut rng = Rng::new(i as u64, 77);
                a.sky_with_light(cloud_alt_km, d, &mut rng, steps, moon)
            })
            .collect();
        a
    }

    /// Build the sky with an additional directional source, such as the Moon.
    /// The transmittance table is source-independent; the environment and the
    /// source-dependent multiple-scattering term are built for this light.
    pub(crate) fn with_sky(
        c: &Cfg,
        s: &SunCfg,
        cloud_alt_km: f32,
        steps: usize,
        old: Option<&Atmosphere>,
        moon: Option<DirectionalLight>,
        sun_visibility: f32,
        earth: &EarthFrame,
    ) -> Self {
        Self::with_steps_impl(c, s, cloud_alt_km, steps, old, moon, sun_visibility, Some(earth))
    }

    #[inline(always)]
    fn local(&self, h: f32) -> Local {
        let ray = self.ray * (-h / 8.0).exp();
        let m = (-h / self.mie_h).exp();
        let oz = (1.0 - (h - 25.0).abs() / 15.0).max(0.0);
        Local { ray, mie: self.mie_s * m, ext: ray + Vec3::splat(self.mie_e * m) + self.ozone * oz }
    }

    /// Ray limits in the atmosphere's selected Earth model.
    pub(crate) fn ray_limits(&self, h: f64, mu: f64) -> (Option<f64>, f64) {
        limits_at(h, mu, self.radius_km)
    }

    /// Transmittance from a point to a directional source, including the
    /// planet's shadow. The table is indexed by the source's zenith cosine.
    pub(crate) fn light_t(&self, h: f32, mu: f32, angular_radius: f32) -> Vec3 {
        if self.trans.is_empty() {
            return Vec3::ZERO;
        }
        let h = (h as f64).clamp(0.0, TOP);
        let mh = horizon_at(h, self.radius_km);
        let r = angular_radius.max(0.0001) as f64;
        let vis = smoothstep(-1.0, 1.0, ((mu as f64 - mh) / r) as f32);
        if vis <= 0.0 {
            return Vec3::ZERO;
        }
        let v = ((mu as f64 - mh) / (1.0 - mh)).clamp(0.0, 1.0).sqrt() as f32;
        let y = (h / TOP).sqrt() as f32;
        bilinear(&self.trans, TW, TH, v * (TW - 1) as f32, y * (TH - 1) as f32) * vis
    }
    /// Transmittance from a point to the Sun, including the planet's shadow.
    pub fn sun_t(&self, h: f32, mu: f32) -> Vec3 {
        self.light_t(h, mu, self.sun_r)
    }
    /// Irradiance from direct sunlight at altitude `alt` (m).
    pub fn sun_at(&self, alt: f32) -> Vec3 {
        self.sun_e * self.sun_visibility * self.sun_t(alt * 1e-3, self.sun_dir.y)
    }
    /// Irradiance from another directional source at altitude `alt` (m).
    pub fn light_at(&self, alt: f32, light: &DirectionalLight) -> Vec3 {
        light.irradiance * self.light_t(alt * 1e-3, light.direction.y, light.angular_radius)
    }
    fn ms_at(&self, h: f32, mu: f32) -> Vec3 {
        if self.ms.is_empty() {
            return Vec3::ZERO;
        }
        bilinear(&self.ms, MS, MS, (mu * 0.5 + 0.5) * (MS - 1) as f32, h / TOP as f32 * MS as f32 - 0.5)
            * self.ms_gain
    }
    fn moon_ms_at(&self, h: f32, mu: f32) -> Vec3 {
        if self.moon_ms.is_empty() {
            return Vec3::ZERO;
        }
        bilinear(&self.moon_ms, MS, MS, (mu * 0.5 + 0.5) * (MS - 1) as f32, h / TOP as f32 * MS as f32 - 0.5)
            * self.ms_gain
    }

    fn compute_ms(&self, h0: f64, mus: f32) -> Vec3 {
        self.compute_ms_for(h0, mus, self.sun_r)
    }

    fn compute_ms_for(&self, h0: f64, mus: f32, angular_radius: f32) -> Vec3 {
        let sun = Vec3::new((1.0 - mus * mus).max(0.0).sqrt(), mus, 0.0);
        let (mut l2, mut f) = (Vec3::ZERO, Vec3::ZERO);
        let n = 16;
        for i in 0..n * n {
            let mu = 1.0 - 2.0 * ((i / n) as f32 + 0.5) / n as f32;
            let ph = 2.0 * PI * ((i % n) as f32 + 0.5) / n as f32;
            let s = (1.0 - mu * mu).sqrt();
            let d = Vec3::new(s * ph.cos(), mu, s * ph.sin());
            let (g, top) = limits_at(h0, mu as f64, self.radius_km);
            let end = g.unwrap_or(top);
            let mut t = Vec3::ONE;
            let steps = 30;
            let ds = end / steps as f64;
            for k in 0..steps {
                let x = (k as f64 + 0.5) * ds;
                let h = advance_at(h0, mu as f64, x, self.radius_km).max(0.0);
                let l = self.local(h as f32);
                let ms = ((self.radius_km + h0) as f32 * mus + x as f32 * d.dot(sun)) / (self.radius_km + h) as f32;
                let st = (-l.ext * ds as f32).exp();
                let int = (Vec3::ONE - st) / l.ext.max(Vec3::splat(1e-9)) * t;
                let sc = l.ray + Vec3::splat(l.mie);
                l2 += int * sc * self.light_t(h as f32, ms, angular_radius) / (4.0 * PI);
                f += int * sc;
                t *= st;
            }
            if g.is_some() {
                let ms = ((self.radius_km + h0) as f32 * mus + end as f32 * d.dot(sun)) / self.radius_km as f32;
                l2 += t * self.ground / PI * ms.max(0.0) * self.light_t(0.0, ms, angular_radius);
            }
        }
        let k = 1.0 / (n * n) as f32;
        l2 * k / (Vec3::ONE - f * k)
    }

    /// Distance of point `k` of a column, km.
    pub(crate) fn air_km(k: usize) -> f32 {
        AIR_KM * (k as f32 / AIR as f32).powi(3)
    }
    /// The inverse: position in a column, 0..AIR.
    pub(crate) fn air_at(km: f32) -> f32 {
        (km / AIR_KM).max(0.0).cbrt().min(0.9999) * AIR as f32
    }
    /// Transmittance and in-scattered light from the camera to every `air_km`. Rays below the horizon go on
    /// through the ground as if it were air of zero altitude, so that columns can be interpolated.
    /// `lit` tells how much sunlight the clouds let through to a point of the ray.
    #[allow(dead_code)]
    pub(crate) fn column_with_lights(
        &self,
        alt_km: f32,
        d: Vec3,
        lit: impl Fn(f32) -> f32,
        moon: Option<DirectionalLight>,
        moon_lit: impl Fn(f32) -> f32,
    ) -> [(Vec3, Vec3); AIR + 1] {
        self.column_with_lights_dirs(alt_km, d, self.sun_dir, None, lit, moon, moon_lit)
    }

    /// Column integration with directions already expressed in the local
    /// vertical frame.  Cloud-shadow callbacks still use renderer directions.
    pub(crate) fn column_with_lights_dirs(
        &self,
        alt_km: f32,
        d: Vec3,
        sun_dir: Vec3,
        // Original renderer origin and direction, used to evaluate the
        // selected height field at each integration sample.
        renderer: Option<(Vec3, Vec3)>,
        lit: impl Fn(f32) -> f32,
        moon: Option<DirectionalLight>,
        moon_lit: impl Fn(f32) -> f32,
    ) -> [(Vec3, Vec3); AIR + 1] {
        let (h0, mu0) = (alt_km as f64, d.y as f64);
        let r0 = self.radius_km + h0;
        let c = d.dot(sun_dir);
        let pr = 3.0 / (16.0 * PI) * (1.0 + c * c);
        let g = self.mie_g;
        let k = 1.0 + g * g - 2.0 * g * c;
        let pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c) / ((2.0 + g * g) * k * k.sqrt());
        let mut out = [(Vec3::ONE, Vec3::ZERO); AIR + 1];
        let (mut t, mut sum) = (Vec3::ONE, Vec3::ZERO);
        for i in 0..AIR {
            let (t0, t1) = (Self::air_km(i), Self::air_km(i + 1));
            let tm = 0.5 * (t0 + t1) as f64;
            let h = if let (Some(earth), Some((origin, renderer_d))) = (&self.earth, renderer) {
                let p = origin + renderer_d * (tm * 1000.0) as f32;
                earth.height_m_xyz(p.x as f64, p.y as f64, p.z as f64) * 1e-3
            } else {
                advance_at(h0, mu0, tm, self.radius_km)
            };
            if h < TOP {
                let h = h.max(0.0);
                let l = self.local(h as f32);
                let st = (-l.ext * (t1 - t0)).exp();
                let int = (Vec3::ONE - st) / l.ext.max(Vec3::splat(1e-9)) * t;
                let ms = ((r0 * sun_dir.y as f64 + tm * c as f64) / (self.radius_km + h)) as f32;
                let mut scattered = self.sun_e * self.sun_visibility
                    * ((l.ray * pr + Vec3::splat(l.mie * pm)) * self.sun_t(h as f32, ms) * lit(tm as f32)
                        + (l.ray + Vec3::splat(l.mie)) * self.ms_at(h as f32, ms));
                if let Some(light) = moon {
                    let cm = d.dot(light.direction);
                    let prm = 3.0 / (16.0 * PI) * (1.0 + cm * cm);
                    let km = 1.0 + self.mie_g * self.mie_g - 2.0 * self.mie_g * cm;
                    let pmm = 3.0 / (8.0 * PI) * (1.0 - self.mie_g * self.mie_g) * (1.0 + cm * cm)
                        / ((2.0 + self.mie_g * self.mie_g) * km * km.sqrt());
                    let mm = ((r0 * light.direction.y as f64 + tm * cm as f64) / (self.radius_km + h)) as f32;
                    scattered += light.irradiance
                        * ((l.ray * prm + Vec3::splat(l.mie * pmm))
                            * self.light_t(h as f32, mm, light.angular_radius) * moon_lit(tm as f32)
                            + (l.ray + Vec3::splat(l.mie)) * self.moon_ms_at(h as f32, mm));
                }
                sum += int * scattered;
                t *= st;
            }
            out[i + 1] = (t, sum);
        }
        out
    }

    /// In-scattered light and transmittance over the segment [0, dist] km.
    /// `shadow(t_km)` is the visibility of the Sun through clouds from a point on the ray; it is called once
    /// at a random point picked in proportion to its contribution.
    pub fn segment(
        &self,
        alt_km: f32,
        d: Vec3,
        dist: f64,
        steps: usize,
        rng: &mut Rng,
        shadow: Option<&mut dyn FnMut(f32, &mut Rng) -> f32>,
    ) -> (Vec3, Vec3) {
        self.segment_with_lights(alt_km, d, dist, steps, rng, shadow, None, None)
    }

    pub(crate) fn segment_with_light(
        &self,
        alt_km: f32,
        d: Vec3,
        dist: f64,
        steps: usize,
        rng: &mut Rng,
        shadow: Option<&mut dyn FnMut(f32, &mut Rng) -> f32>,
        moon: Option<DirectionalLight>,
    ) -> (Vec3, Vec3) {
        self.segment_with_lights(alt_km, d, dist, steps, rng, shadow, moon, None)
    }

    /// The same integration with independent cloud shadows for the Sun and the Moon.
    /// `moon_shadow` is needed only when cloud shadows are requested; the precomputed
    /// environment uses no shadow callbacks for either source.
    pub(crate) fn segment_with_lights(
        &self,
        alt_km: f32,
        d: Vec3,
        dist: f64,
        steps: usize,
        rng: &mut Rng,
        shadow: Option<&mut dyn FnMut(f32, &mut Rng) -> f32>,
        moon: Option<DirectionalLight>,
        moon_shadow: Option<&mut dyn FnMut(f32, &mut Rng) -> f32>,
    ) -> (Vec3, Vec3) {
        self.segment_with_lights_dirs(alt_km, d, self.sun_dir, None, dist, steps, rng, shadow, moon, moon_shadow)
    }

    /// Segment integration with directions already expressed in the local
    /// vertical frame.  The shadow callbacks remain in renderer coordinates.
    pub(crate) fn segment_with_lights_dirs(
        &self,
        alt_km: f32,
        d: Vec3,
        sun_dir: Vec3,
        // Original renderer origin and direction for height-field sampling.
        renderer: Option<(Vec3, Vec3)>,
        dist: f64,
        steps: usize,
        rng: &mut Rng,
        shadow: Option<&mut dyn FnMut(f32, &mut Rng) -> f32>,
        moon: Option<DirectionalLight>,
        moon_shadow: Option<&mut dyn FnMut(f32, &mut Rng) -> f32>,
    ) -> (Vec3, Vec3) {
        let h0 = alt_km as f64;
        let mu0 = d.y as f64;
        let r0 = self.radius_km + h0;
        let c = d.dot(sun_dir);
        let pr = 3.0 / (16.0 * PI) * (1.0 + c * c);
        let g = self.mie_g;
        let k = 1.0 + g * g - 2.0 * g * c;
        let pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c) / ((2.0 + g * g) * k * k.sqrt());
        let (mut t, mut sun_single, mut moon_single, mut multi) =
            (Vec3::ONE, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
        let (mut sun_cum, mut moon_cum) = (0.0f32, 0.0f32);
        let (mut sun_pick, mut moon_pick) = (None, None);
        let jit = rng.f() as f64;
        for i in 0..steps {
            let (x0, x1) = (i as f64 / steps as f64, (i + 1) as f64 / steps as f64);
            let (t0, t1) = (dist * x0 * x0, dist * x1 * x1);
            let tm = lerp(t0 as f32, t1 as f32, 0.25 + 0.5 * jit as f32) as f64;
            let h = if let (Some(earth), Some((origin, renderer_d))) = (&self.earth, renderer) {
                let p = origin + renderer_d * (tm * 1000.0) as f32;
                (earth.height_m_xyz(p.x as f64, p.y as f64, p.z as f64) * 1e-3).clamp(0.0, TOP)
            } else {
                advance_at(h0, mu0, tm, self.radius_km).clamp(0.0, TOP)
            };
            let l = self.local(h as f32);
            let dt = (t1 - t0) as f32;
            let st = (-l.ext * dt).exp();
            let int = (Vec3::ONE - st) / l.ext.max(Vec3::splat(1e-9)) * t;
            let ms = ((r0 * sun_dir.y as f64 + tm * c as f64) / (self.radius_km + h)) as f32;
            let s = int * (l.ray * pr + Vec3::splat(l.mie * pm)) * self.sun_t(h as f32, ms) * self.sun_e * self.sun_visibility;
            multi += int * (l.ray + Vec3::splat(l.mie)) * self.ms_at(h as f32, ms) * self.sun_e * self.sun_visibility;
            sun_single += s;
            let mut sm = Vec3::ZERO;
            if let Some(light) = moon {
                let cm = d.dot(light.direction);
                let prm = 3.0 / (16.0 * PI) * (1.0 + cm * cm);
                let km = 1.0 + self.mie_g * self.mie_g - 2.0 * self.mie_g * cm;
                let pmm = 3.0 / (8.0 * PI) * (1.0 - self.mie_g * self.mie_g) * (1.0 + cm * cm)
                    / ((2.0 + self.mie_g * self.mie_g) * km * km.sqrt());
                let mm = ((r0 * light.direction.y as f64 + tm * cm as f64) / (self.radius_km + h)) as f32;
                sm = int * (l.ray * prm + Vec3::splat(l.mie * pmm))
                    * self.light_t(h as f32, mm, light.angular_radius) * light.irradiance;
                moon_single += sm;
                multi += int * (l.ray + Vec3::splat(l.mie)) * self.moon_ms_at(h as f32, mm) * light.irradiance;
            }
            if shadow.is_some() {
                let w = s.element_sum();
                sun_cum += w;
                if w > 0.0 && rng.f() * sun_cum < w {
                    sun_pick = Some(lerp(t0 as f32, t1 as f32, rng.f()));
                }
            }
            if moon.is_some() && moon_shadow.is_some() {
                let w = sm.element_sum();
                moon_cum += w;
                if w > 0.0 && rng.f() * moon_cum < w {
                    moon_pick = Some(lerp(t0 as f32, t1 as f32, rng.f()));
                }
            }
            t *= st;
        }
        if let (Some(f), Some(tp)) = (shadow, sun_pick) {
            sun_single *= f(tp, rng);
        }
        if let (Some(f), Some(tp)) = (moon_shadow, moon_pick) {
            moon_single *= f(tp, rng);
        }
        (t, sun_single + moon_single + multi)
    }

    /// Full sky radiance (without the solar disk); below the horizon, the lit ground seen through haze.
    pub fn sky(&self, alt_km: f32, d: Vec3, rng: &mut Rng, steps: usize) -> Vec3 {
        self.sky_with_light(alt_km, d, rng, steps, None)
    }

    pub(crate) fn sky_with_light(
        &self,
        alt_km: f32,
        d: Vec3,
        rng: &mut Rng,
        steps: usize,
        moon: Option<DirectionalLight>,
    ) -> Vec3 {
        let (g, top) = limits_at(alt_km as f64, d.y as f64, self.radius_km);
        let end = g.unwrap_or(top);
        let (t, mut l) = self.segment_with_light(alt_km, d, end, steps, rng, None, moon);
        if g.is_some() {
            let mus = self.sun_dir.y;
            let e = self.sun_e * self.sun_visibility * (self.sun_t(0.0, mus) * mus.max(0.0) + self.ms_at(0.0, mus) * PI);
            l += t * self.ground / PI * e;
            if let Some(light) = moon {
                let mm = light.direction.y;
                let em = light.irradiance * (self.light_t(0.0, mm, light.angular_radius) * mm.max(0.0)
                    + self.moon_ms_at(0.0, mm) * PI);
                l += t * self.ground / PI * em;
            }
        }
        l
    }

    fn env_dir(x: f32, y: f32) -> Vec3 {
        let v = y / (EH - 1) as f32 * 2.0 - 1.0;
        let el = v * v.abs() * PI * 0.5;
        let az = x / EW as f32 * 2.0 * PI;
        Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos())
    }
    /// Precomputed sky at cloud altitude, used to light secondary rays.
    pub fn env(&self, d: Vec3) -> Vec3 {
        if self.env.is_empty() {
            return Vec3::ZERO;
        }
        let v = d.y.clamp(-1.0, 1.0).asin() / (PI * 0.5);
        let y = (v.signum() * v.abs().sqrt() * 0.5 + 0.5) * (EH - 1) as f32;
        let x = d.x.atan2(d.z) / (2.0 * PI) * EW as f32 - 0.5;
        let x = x.rem_euclid(EW as f32);
        let (xi, yi) = (x as usize % EW, (y as usize).min(EH - 2));
        let (fx, fy) = (x.fract(), y - yi as f32);
        let g = |a: usize, b: usize| self.env[b * EW + a % EW];
        g(xi, yi).lerp(g(xi + 1, yi), fx).lerp(g(xi, yi + 1).lerp(g(xi + 1, yi + 1), fx), fy)
    }
    /// Radiance of the solar disk with limb darkening (without the atmosphere).
    pub fn disk(&self, d: Vec3) -> Vec3 {
        let ang = d.cross(self.sun_dir).length().min(1.0).asin();
        if d.dot(self.sun_dir) <= 0.0 || ang > self.sun_r {
            return Vec3::ZERO;
        }
        let m = (1.0 - (ang / self.sun_r).powi(2)).max(0.0).sqrt();
        let dark = Vec3::new(0.40, 0.50, 0.65);
        let l = Vec3::ONE - dark * (1.0 - m);
        let norm = Vec3::ONE - dark / 3.0;
        // 1-cos written through the half angle keeps its digits in f32.
        self.sun_e / (4.0 * PI * (self.sun_r * 0.5).sin().powi(2)) * l / norm
    }
    pub fn sample_sun(&self, rng: &mut Rng) -> Vec3 {
        // sin² instead of 1-cos: the disk is small and f32 loses digits in cos.
        let s = self.sun_r * rng.f().sqrt();
        let phi = 2.0 * PI * rng.f();
        let (a, b) = self.sun_dir.any_orthonormal_pair();
        (self.sun_dir + (a * phi.cos() + b * phi.sin()) * s).normalize()
    }
}

fn bilinear(v: &[Vec3], w: usize, h: usize, x: f32, y: f32) -> Vec3 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (xi, yi) = ((x as usize).min(w - 2), (y as usize).min(h - 2));
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let i = yi * w + xi;
    v[i].lerp(v[i + 1], fx).lerp(v[i + w].lerp(v[i + w + 1], fx), fy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::lum;

    fn at(elevation: f32) -> Atmosphere {
        Atmosphere::new(&Cfg::default(), &SunCfg { elevation, azimuth: 30.0, ..Default::default() }, 1.0)
    }

    #[test]
    fn distances_to_ground_and_space() {
        let (g, top) = limits(2.0, -1.0);
        assert!((g.unwrap() - 2.0).abs() < 1e-6 && top > 2.0);
        let (g, top) = limits(2.0, 1.0);
        assert!(g.is_none() && (top - 98.0).abs() < 1e-6);
        // From 2 km the horizon is about 160 km away and 1.4 degrees down.
        assert!(limits(2.0, -0.02).0.is_none());
        let g = limits(2.0, -0.0252).0.unwrap();
        assert!((130.0..165.0).contains(&g), "{g}");
        // From the ground a grazing ray leaves the atmosphere after about 1130 km.
        assert!((limits(0.0, 0.0).1 - 1132.0).abs() < 5.0);
        assert!((advance(1.0, 1.0, 5.0) - 6.0).abs() < 1e-9 && advance(1.0, 0.0, 100.0) > 1.7);
    }

    #[test]
    fn low_sun_is_dimmer_and_redder() {
        let mut last = f32::MAX;
        for e in [90.0, 40.0, 10.0, 3.0] {
            let c = at(e).sun_at(0.0);
            assert!(lum(c) < last && c.min_element() > 0.0, "{e}: {c}");
            last = lum(c);
        }
        let ratio = |e: f32| { let c = at(e).sun_at(0.0) / Vec3::from(SunCfg::default().color); c.x / c.z };
        assert!(ratio(3.0) > 3.0 * ratio(60.0));
        // Below the horizon the ground is dark, while high clouds are still lit.
        let a = at(-1.0);
        assert_eq!(a.sun_at(0.0), Vec3::ZERO);
        assert!(a.sun_at(9000.0).x > 0.0);
        // The higher, the less air above.
        assert!(lum(at(20.0).sun_at(8000.0)) > lum(at(20.0).sun_at(0.0)));
    }

    #[test]
    fn day_sky_is_blue_and_sunset_is_red_near_the_sun() {
        let mut r = Rng::new(1, 1);
        let day = at(50.0).sky(0.1, Vec3::new(0.3, 0.8, -0.5).normalize(), &mut r, 64);
        assert!(day.z > 1.5 * day.x, "{day}");
        let a = at(1.0);
        let d = Vec3::new(a.sun_dir.x, 0.05, a.sun_dir.z).normalize();
        let glow = a.sky(0.1, d, &mut r, 64);
        assert!(glow.x > 1.5 * glow.z, "{glow}");
        assert!(lum(at(-15.0).sky(0.1, Vec3::Y, &mut r, 64)) < 0.01 * lum(day));
    }

    #[test]
    fn everything_is_finite_and_not_negative() {
        for e in [-90.0, -5.0, 0.0, 0.3, 45.0, 90.0] {
            let a = at(e);
            for t in [&a.trans, &a.ms, &a.env] {
                assert!(t.iter().all(|c| c.is_finite() && c.min_element() >= 0.0), "sun at {e}");
            }
            assert!(a.trans.iter().all(|c| c.max_element() <= 1.0));
            for d in [Vec3::Y, -Vec3::Y, Vec3::X, Vec3::Z, a.sun_dir, Vec3::new(1.0, -1e-6, 0.0)] {
                assert!(a.env(d).is_finite());
            }
        }
    }

    /// The precomputed table must repeat what the integration gives.
    #[test]
    fn table_matches_direct_integration() {
        let a = at(25.0);
        let mut r = Rng::new(2, 2);
        for d in [Vec3::new(0.2, 0.9, 0.1), Vec3::new(-0.7, 0.3, 0.6), Vec3::new(0.5, 0.05, -0.8), Vec3::new(0.1, -0.6, 0.4)] {
            let d = d.normalize();
            let (t, e) = (lum(a.env(d)), lum(a.sky(1.0, d, &mut r, 256)));
            assert!((t / e - 1.0).abs() < 0.03, "{d}: {t} vs {e}");
        }
    }

    /// The visible disk carries exactly the energy that lights the scene.
    #[test]
    fn disk_and_sun_light_agree() {
        for size in [0.533, 5.0] {
            let a = Atmosphere::new(&Cfg::default(), &SunCfg { angular_diameter: size, ..Default::default() }, 1.0);
            let mut r = Rng::new(3, 3);
            let n = 100_000;
            let mut sum = Vec3::ZERO;
            for _ in 0..n {
                let d = a.sample_sun(&mut r);
                assert!(d.cross(a.sun_dir).length() <= a.sun_r * 1.001);
                sum += a.disk(d);
            }
            let e = sum / n as f32 * (4.0 * PI * (a.sun_r * 0.5).sin().powi(2));
            assert!((e / a.sun_e - 1.0).abs().max_element() < 0.02, "{e} vs {}", a.sun_e);
            assert_eq!(a.disk(-a.sun_dir), Vec3::ZERO);
        }
    }

    /// Splitting a segment in two must not change the light along it.
    #[test]
    fn segments_add_up() {
        let a = at(30.0);
        let d = Vec3::new(0.3, 0.1, 0.9).normalize();
        let avg = |alt: f32, dist: f64| {
            let mut r = Rng::new(4, 4);
            let (mut t, mut l) = (Vec3::ZERO, Vec3::ZERO);
            for _ in 0..200 {
                let s = a.segment(alt, d, dist, 64, &mut r, None);
                (t, l) = (t + s.0 / 200.0, l + s.1 / 200.0);
            }
            (t, l)
        };
        let (t, l) = avg(0.5, 40.0);
        let (t1, l1) = avg(0.5, 15.0);
        let (t2, l2) = avg(advance(0.5, d.y as f64, 15.0) as f32, 25.0);
        assert!((t1 * t2 - t).abs().max_element() < 0.01, "{} vs {t}", t1 * t2);
        assert!(((l1 + t1 * l2) / l - 1.0).abs().max_element() < 0.02, "{} vs {l}", l1 + t1 * l2);
        // A full shadow removes only the single scattering.
        let mut r = Rng::new(4, 4);
        let s = a.segment(0.5, d, 40.0, 64, &mut r, Some(&mut |_, _| 0.0));
        assert!(s.1.max_element() > 0.0 && s.1.cmplt(l).all());
    }
}
