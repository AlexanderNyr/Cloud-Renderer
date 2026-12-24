//! Droplet phase function: an approximation of Mie theory (Jendersie & d'Eon, SIGGRAPH 2023),
//! a mix of Henyey-Greenstein (diffraction peak) and Draine.
use crate::rng::Rng;
use glam::Vec3;
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug)]
pub struct Phase {
    g_hg: f32,
    g_d: f32,
    alpha: f32,
    w_d: f32,
    /// Extinction multiplier (below 1 only for the reduced functions).
    pub sigma_scale: f32,
}

#[inline(always)]
fn hg(g: f32, u: f32) -> f32 {
    // 1+g²-2gu in a stable form: near the forward peak the usual expression loses precision.
    let k = (1.0 - g) * (1.0 - g) + 2.0 * g * (1.0 - u);
    (1.0 - g * g) / (4.0 * PI * k * k.sqrt())
}
#[inline(always)]
fn sample_hg(g: f32, rng: &mut Rng) -> f32 {
    if g.abs() < 1e-3 {
        return 1.0 - 2.0 * rng.f();
    }
    let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * rng.f());
    ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
}

impl Phase {
    /// For the shader: g_hg, g_d, alpha, w_d.
    pub(crate) fn params(&self) -> [f32; 4] {
        [self.g_hg, self.g_d, self.alpha, self.w_d]
    }
    /// `d` is the droplet diameter in µm (the fit is valid for 5-50).
    pub fn mie(d: f32) -> Self {
        let d = d.clamp(5.0, 50.0);
        Phase {
            g_hg: (-0.0990567 / (d - 1.67154)).exp(),
            g_d: (-2.20679 / (d + 3.91029) - 0.428934).exp(),
            alpha: (3.62489 - 8.29288 / (d + 5.52825)).exp(),
            w_d: (-0.599085 / (d - 0.641583) - 0.665888).exp(),
            sigma_scale: 1.0,
        }
    }
    /// Equivalent for high orders: the near-delta forward peak becomes a g=0.8 lobe
    /// with reduced extinction (similarity relation).
    pub fn reduced(&self) -> Self {
        let gr = 0.8;
        let peak = (1.0 - self.w_d) * (1.0 - self.g_hg) / (1.0 - gr);
        let s = self.w_d + peak;
        Phase { g_hg: gr, w_d: self.w_d / s, sigma_scale: s, ..*self }
    }
    /// Nearly isotropic equivalent for diffuse light: σ(1-g) is preserved.
    pub fn diffuse(&self) -> Self {
        // Mean cosine of the Draine lobe, computed numerically.
        let n = 4000;
        let (mut a, mut b) = (0.0, 0.0);
        let only = Phase { w_d: 1.0, ..*self };
        for i in 0..n {
            let u = (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let v = only.eval(u);
            a += v;
            b += v * u;
        }
        let g = self.w_d * b / a + (1.0 - self.w_d) * self.g_hg;
        let gr = 0.3;
        Phase { g_hg: gr, w_d: 0.0, sigma_scale: (1.0 - g) / (1.0 - gr), ..*self }
    }
    #[inline]
    pub fn eval(&self, u: f32) -> f32 {
        let a = self.alpha;
        let g = self.g_d;
        let dr = hg(g, u) * (1.0 + a * u * u) / (1.0 + a * (1.0 + 2.0 * g * g) / 3.0);
        (1.0 - self.w_d) * hg(self.g_hg, u) + self.w_d * dr
    }
    pub fn sample(&self, d: Vec3, rng: &mut Rng) -> Vec3 {
        let u = if rng.f() < self.w_d {
            // Draine is HG times (1+αu²): exact sampling by rejection.
            loop {
                let u = sample_hg(self.g_d, rng);
                if rng.f() * (1.0 + self.alpha) <= 1.0 + self.alpha * u * u {
                    break u;
                }
            }
        } else {
            sample_hg(self.g_hg, rng)
        };
        around(d, u, TAU * rng.f())
    }
}

/// Direction at angle acos(u) to `d`.
#[inline]
pub fn around(d: Vec3, u: f32, phi: f32) -> Vec3 {
    let s = (1.0 - u * u).max(0.0).sqrt();
    let (a, b) = d.any_orthonormal_pair();
    (a * (s * phi.cos()) + b * (s * phi.sin()) + d * u).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalized_and_sampling_matches() {
        for p in [Phase::mie(8.0), Phase::mie(20.0), Phase::mie(50.0), Phase::mie(20.0).reduced()] {
            // integrate over t=ln(1-u) to resolve the peak
            let (n, mut sum, mut mean) = (200_000, 0.0f64, 0.0f64);
            let (lo, hi) = ((1e-9f64).ln(), (2.0f64).ln());
            for i in 0..n {
                let m = (lo + (hi - lo) * (i as f64 + 0.5) / n as f64).exp();
                let k = |g: f64| {
                    let k = (1.0 - g) * (1.0 - g) + 2.0 * g * m;
                    (1.0 - g * g) / (4.0 * std::f64::consts::PI * k * k.sqrt())
                };
                let u = 1.0 - m;
                let (g, a, w) = (p.g_d as f64, p.alpha as f64, p.w_d as f64);
                let v = (1.0 - w) * k(p.g_hg as f64)
                    + w * k(g) * (1.0 + a * u * u) / (1.0 + a * (1.0 + 2.0 * g * g) / 3.0);
                let dw = v * m * (hi - lo) / n as f64 * std::f64::consts::TAU;
                sum += dw;
                mean += dw * u;
            }
            assert!((sum - 1.0).abs() < 2e-3, "norm {sum}");
            let mut rng = Rng::new(1, 2);
            let c = 400_000;
            let s: f64 = (0..c).map(|_| p.sample(Vec3::Y, &mut rng).y as f64).sum::<f64>() / c as f64;
            assert!((s - mean).abs() < 5e-3, "mean {s} vs {mean}");
        }
    }

    /// Replacing the phase function at high orders must keep the diffusion of light: σ(1-g) is the same.
    #[test]
    fn similarity_relation_holds() {
        for d in [5.0, 12.0, 20.0, 50.0] {
            let p = Phase::mie(d);
            let g = |p: &Phase| {
                let mut r = Rng::new(5, 5);
                (0..600_000).map(|_| p.sample(Vec3::Y, &mut r).y as f64).sum::<f64>() / 6e5
            };
            let exact = 1.0 - g(&p);
            for q in [p.reduced(), p.diffuse()] {
                let e = q.sigma_scale as f64 * (1.0 - g(&q));
                assert!(q.sigma_scale > 0.0 && q.sigma_scale < 1.0);
                assert!((e / exact - 1.0).abs() < 0.03, "{d} µm: {e} vs {exact}");
            }
        }
    }

    #[test]
    fn around_keeps_the_angle() {
        let mut r = Rng::new(1, 1);
        for i in 0..2000 {
            let d = match i {
                0 => Vec3::Z,
                1 => -Vec3::Z,
                2 => Vec3::Y,
                _ => Vec3::new(r.gauss(), r.gauss(), r.gauss()).normalize(),
            };
            let u = r.range(-1.0, 1.0);
            let v = around(d, u, r.range(0.0, TAU));
            assert!((v.length() - 1.0).abs() < 1e-5 && (v.dot(d) - u).abs() < 1e-3, "{d} {u}");
        }
    }

    #[test]
    fn larger_droplets_scatter_more_forward() {
        let f = [5.0, 10.0, 20.0, 50.0].map(|d| Phase::mie(d).eval(1.0));
        assert!(f.windows(2).all(|w| w[0] < w[1]), "{f:?}");
        // Outside of the fitted range the nearest valid diameter is used.
        assert_eq!(Phase::mie(0.0).eval(0.3), Phase::mie(5.0).eval(0.3));
        assert_eq!(Phase::mie(1e6).eval(0.3), Phase::mie(50.0).eval(0.3));
    }
}
