//! Spherical atmosphere: Rayleigh + aerosol + ozone, multiple scattering (after Hillaire 2020).
//! Inside this module the unit of length is the kilometer.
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
    pub(crate) sun_r: f32,
    pub(crate) ground: Vec3,
    pub(crate) ms_gain: f32,
    pub(crate) trans: Vec<Vec3>,
    pub(crate) ms: Vec<Vec3>,
    pub(crate) env: Vec<Vec3>,
}

struct Local {
    ray: Vec3,
    mie: f32,
    ext: Vec3,
}

/// Altitude after travelling `t` along a ray with zenith cosine `mu` (f64, otherwise meters are lost).
#[inline(always)]
fn advance(h0: f64, mu: f64, t: f64) -> f64 {
    let r0 = RG + h0;
    let q = t * t + 2.0 * r0 * t * mu;
    let r = (r0 * r0 + q).max(0.0).sqrt();
    h0 + q / (r + r0)
}

/// Distances to the ground and to the top of the atmosphere.
pub fn limits(h: f64, mu: f64) -> (Option<f64>, f64) {
    let r = RG + h;
    let b = r * mu;
    let cg = h * (RG + r);
    let dg = b * b - cg;
    let g = if mu < 0.0 && dg >= 0.0 {
        // Numerically stable form of the smaller root.
        Some(cg / (-b + dg.sqrt()))
    } else {
        None
    };
    let ct = (h - TOP) * (r + RG + TOP);
    (g, -b + (b * b - ct).max(0.0).sqrt())
}

impl Atmosphere {
    pub fn new(c: &Cfg, s: &SunCfg, cloud_alt_km: f32) -> Self {
        Self::with_steps(c, s, cloud_alt_km, 64, None)
    }

    /// `steps` sets the accuracy of the sky. An atmosphere with the same settings and another sun saves time.
    pub(crate) fn with_steps(c: &Cfg, s: &SunCfg, cloud_alt_km: f32, steps: usize, old: Option<&Atmosphere>) -> Self {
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
            sun_r,
            ground: Vec3::from(c.ground_albedo),
            ms_gain: c.multi_scatter,
            trans: vec![],
            ms: vec![],
            env: vec![],
        };
        if let Some(o) = old {
            (a.trans, a.ms) = (o.trans.clone(), o.ms.clone());
        } else {
        a.trans = (0..TW * TH)
            .into_par_iter()
            .map(|i| {
                let h = ((i / TW) as f64 / (TH - 1) as f64).powi(2) * TOP;
                let mh = Self::horizon(h);
                let v = (i % TW) as f64 / (TW - 1) as f64;
                let mu = mh + (1.0 - mh) * v * v;
                let end = limits(h, mu).1;
                let n = 200;
                let mut od = Vec3::ZERO;
                for k in 0..n {
                    let (x0, x1) = (k as f64 / n as f64, (k + 1) as f64 / n as f64);
                    let (t0, t1) = (end * x0 * x0, end * x1 * x1);
                    od += a.local(advance(h, mu, 0.5 * (t0 + t1)).max(0.0) as f32).ext * (t1 - t0) as f32;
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
        a.env = (0..EW * EH)
            .into_par_iter()
            .map(|i| {
                let d = Self::env_dir((i % EW) as f32 + 0.5, (i / EW) as f32);
                let mut rng = Rng::new(i as u64, 77);
                a.sky(cloud_alt_km, d, &mut rng, steps)
            })
            .collect();
        a
    }

    fn horizon(h: f64) -> f64 {
        let r = RG / (RG + h);
        -(1.0 - r * r).max(0.0).sqrt()
    }

    #[inline(always)]
    fn local(&self, h: f32) -> Local {
        let ray = self.ray * (-h / 8.0).exp();
        let m = (-h / self.mie_h).exp();
        let oz = (1.0 - (h - 25.0).abs() / 15.0).max(0.0);
        Local { ray, mie: self.mie_s * m, ext: ray + Vec3::splat(self.mie_e * m) + self.ozone * oz }
    }

    /// Transmittance from a point to the Sun, including the planet's shadow.
    pub fn sun_t(&self, h: f32, mu: f32) -> Vec3 {
        let h = (h as f64).clamp(0.0, TOP);
        let mh = Self::horizon(h);
        let r = self.sun_r as f64;
        let vis = smoothstep(-1.0, 1.0, ((mu as f64 - mh) / r) as f32);
        if vis <= 0.0 {
            return Vec3::ZERO;
        }
        let v = ((mu as f64 - mh) / (1.0 - mh)).clamp(0.0, 1.0).sqrt() as f32;
        let y = (h / TOP).sqrt() as f32;
        bilinear(&self.trans, TW, TH, v * (TW - 1) as f32, y * (TH - 1) as f32) * vis
    }
    /// Irradiance from direct sunlight at altitude `alt` (m).
    pub fn sun_at(&self, alt: f32) -> Vec3 {
        self.sun_e * self.sun_t(alt * 1e-3, self.sun_dir.y)
    }
    fn ms_at(&self, h: f32, mu: f32) -> Vec3 {
        bilinear(&self.ms, MS, MS, (mu * 0.5 + 0.5) * (MS - 1) as f32, h / TOP as f32 * MS as f32 - 0.5)
            * self.ms_gain
    }

    fn compute_ms(&self, h0: f64, mus: f32) -> Vec3 {
        let sun = Vec3::new((1.0 - mus * mus).max(0.0).sqrt(), mus, 0.0);
        let (mut l2, mut f) = (Vec3::ZERO, Vec3::ZERO);
        let n = 16;
        for i in 0..n * n {
            let mu = 1.0 - 2.0 * ((i / n) as f32 + 0.5) / n as f32;
            let ph = 2.0 * PI * ((i % n) as f32 + 0.5) / n as f32;
            let s = (1.0 - mu * mu).sqrt();
            let d = Vec3::new(s * ph.cos(), mu, s * ph.sin());
            let (g, top) = limits(h0, mu as f64);
            let end = g.unwrap_or(top);
            let mut t = Vec3::ONE;
            let steps = 30;
            let ds = end / steps as f64;
            for k in 0..steps {
                let x = (k as f64 + 0.5) * ds;
                let h = advance(h0, mu as f64, x).max(0.0);
                let l = self.local(h as f32);
                let ms = ((RG + h0) as f32 * mus + x as f32 * d.dot(sun)) / (RG + h) as f32;
                let st = (-l.ext * ds as f32).exp();
                let int = (Vec3::ONE - st) / l.ext.max(Vec3::splat(1e-9)) * t;
                let sc = l.ray + Vec3::splat(l.mie);
                l2 += int * sc * self.sun_t(h as f32, ms) / (4.0 * PI);
                f += int * sc;
                t *= st;
            }
            if g.is_some() {
                let ms = ((RG + h0) as f32 * mus + end as f32 * d.dot(sun)) / RG as f32;
                l2 += t * self.ground / PI * ms.max(0.0) * self.sun_t(0.0, ms);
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
    pub(crate) fn column(&self, alt_km: f32, d: Vec3, lit: impl Fn(f32) -> f32) -> [(Vec3, Vec3); AIR + 1] {
        let (h0, mu0) = (alt_km as f64, d.y as f64);
        let r0 = RG + h0;
        let c = d.dot(self.sun_dir);
        let pr = 3.0 / (16.0 * PI) * (1.0 + c * c);
        let g = self.mie_g;
        let k = 1.0 + g * g - 2.0 * g * c;
        let pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c) / ((2.0 + g * g) * k * k.sqrt());
        let mut out = [(Vec3::ONE, Vec3::ZERO); AIR + 1];
        let (mut t, mut sum) = (Vec3::ONE, Vec3::ZERO);
        for i in 0..AIR {
            let (t0, t1) = (Self::air_km(i), Self::air_km(i + 1));
            let tm = 0.5 * (t0 + t1) as f64;
            let h = advance(h0, mu0, tm);
            if h < TOP {
                let h = h.max(0.0);
                let l = self.local(h as f32);
                let st = (-l.ext * (t1 - t0)).exp();
                let int = (Vec3::ONE - st) / l.ext.max(Vec3::splat(1e-9)) * t;
                let ms = ((r0 * self.sun_dir.y as f64 + tm * c as f64) / (RG + h)) as f32;
                sum += int
                    * self.sun_e
                    * ((l.ray * pr + Vec3::splat(l.mie * pm)) * self.sun_t(h as f32, ms) * lit(tm as f32)
                        + (l.ray + Vec3::splat(l.mie)) * self.ms_at(h as f32, ms));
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
        let h0 = alt_km as f64;
        let mu0 = d.y as f64;
        let r0 = RG + h0;
        let c = d.dot(self.sun_dir);
        let pr = 3.0 / (16.0 * PI) * (1.0 + c * c);
        let g = self.mie_g;
        let k = 1.0 + g * g - 2.0 * g * c;
        let pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c) / ((2.0 + g * g) * k * k.sqrt());
        let (mut t, mut single, mut multi) = (Vec3::ONE, Vec3::ZERO, Vec3::ZERO);
        let mut cum = 0.0f32;
        let mut pick: Option<(f32, f32)> = None;
        let jit = rng.f() as f64;
        for i in 0..steps {
            let (x0, x1) = (i as f64 / steps as f64, (i + 1) as f64 / steps as f64);
            let (t0, t1) = (dist * x0 * x0, dist * x1 * x1);
            let tm = lerp(t0 as f32, t1 as f32, 0.25 + 0.5 * jit as f32) as f64;
            let h = advance(h0, mu0, tm).clamp(0.0, TOP);
            let l = self.local(h as f32);
            let dt = (t1 - t0) as f32;
            let st = (-l.ext * dt).exp();
            let int = (Vec3::ONE - st) / l.ext.max(Vec3::splat(1e-9)) * t;
            let ms = ((r0 * self.sun_dir.y as f64 + tm * c as f64) / (RG + h)) as f32;
            let s = int * (l.ray * pr + Vec3::splat(l.mie * pm)) * self.sun_t(h as f32, ms) * self.sun_e;
            multi += int * (l.ray + Vec3::splat(l.mie)) * self.ms_at(h as f32, ms) * self.sun_e;
            single += s;
            let w = s.element_sum();
            cum += w;
            if shadow.is_some() && w > 0.0 && rng.f() * cum < w {
                pick = Some((lerp(t0 as f32, t1 as f32, rng.f()), w));
            }
            t *= st;
        }
        if let (Some(f), Some((tp, _))) = (shadow, pick) {
            single *= f(tp, rng);
        }
        (t, single + multi)
    }

    /// Full sky radiance (without the solar disk); below the horizon, the lit ground seen through haze.
    pub fn sky(&self, alt_km: f32, d: Vec3, rng: &mut Rng, steps: usize) -> Vec3 {
        let (g, top) = limits(alt_km as f64, d.y as f64);
        let end = g.unwrap_or(top);
        let (t, mut l) = self.segment(alt_km, d, end, steps, rng, None);
        if g.is_some() {
            let mus = self.sun_dir.y;
            let e = self.sun_e * (self.sun_t(0.0, mus) * mus.max(0.0) + self.ms_at(0.0, mus) * PI);
            l += t * self.ground / PI * e;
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
