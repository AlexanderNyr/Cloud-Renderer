//! Integrator: path tracing with no time budget, converging to the exact solution.
use crate::atmosphere::{limits, Atmosphere, RG};
use crate::noise::{lerp, smoothstep, Field};
use crate::phase::around;
use crate::rng::Rng;
use crate::settings::*;
use crate::volume::Volume;
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const TILE: usize = 16;

pub struct Scene {
    pub s: Settings,
    pub vols: Vec<Arc<Volume>>,
    pub atm: Atmosphere,
    basis: Mat3,
    pos: Vec3,
    noise: Field,
    max_dist: f32,
}

/// Cache of baked layers: the camera, the sun and so on change without rebuilding voxels.
#[derive(Default)]
pub struct Cache(Vec<(CloudLayer, f32, Arc<Volume>)>);

/// Render state visible from outside.
#[derive(Default)]
pub struct Progress {
    pub cancel: AtomicBool,
    /// Voxelization progress, ‰.
    pub bake: AtomicUsize,
    pub baking: AtomicBool,
    pub rows: AtomicUsize,
    pub pass: AtomicU32,
    pub target: AtomicU32,
    /// Share of tiles that have not converged yet, ‰.
    pub active: AtomicUsize,
    pub finished: AtomicBool,
}

#[derive(Clone, Copy, Default)]
pub struct Px {
    pub sum: [f32; 3],
    pub alpha: f32,
    pub lum: f32,
    pub lum2: f32,
    pub n: u32,
}

pub struct Film {
    pub w: usize,
    pub h: usize,
    rows: Vec<Mutex<Vec<Px>>>,
}

/// Linear HDR image with the variance of the mean.
#[derive(Clone, Default)]
pub struct Hdr {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<Vec3>,
    pub alpha: Vec<f32>,
    pub var: Vec<f32>,
}

impl Film {
    pub fn new(w: usize, h: usize) -> Self {
        Film { w, h, rows: (0..h).map(|_| Mutex::new(vec![Px::default(); w])).collect() }
    }
    pub fn snapshot(&self) -> Hdr {
        let mut o = Hdr { w: self.w, h: self.h, ..Default::default() };
        for r in &self.rows {
            for p in r.lock().unwrap().iter() {
                let k = 1.0 / p.n.max(1) as f32;
                o.rgb.push(Vec3::from(p.sum) * k);
                o.alpha.push(p.alpha * k);
                let m = p.lum * k;
                o.var.push(if p.n > 1 { (p.lum2 * k - m * m).max(0.0) / (p.n - 1) as f32 } else { m * m });
            }
        }
        o
    }
}

pub fn lum(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

impl Scene {
    pub fn build(s: &Settings, cache: &mut Cache, p: &Progress) -> Option<Scene> {
        p.baking.store(true, Ordering::Relaxed);
        let mut vols = vec![];
        let mut keep = vec![];
        for l in s.layers.iter().filter(|l| l.enabled) {
            let vs = s.quality.voxel_scale;
            let v = match cache.0.iter().find(|(a, b, _)| a == l && *b == vs) {
                Some(x) => x.2.clone(),
                None => Arc::new(Volume::bake(l, vs, &p.cancel, &p.bake)?),
            };
            keep.push((l.clone(), vs, v.clone()));
            vols.push(v);
        }
        cache.0 = keep;
        p.baking.store(false, Ordering::Relaxed);
        let mid = vols.first().map_or(1000.0, |v| v.mid_alt);
        let c = &s.camera;
        let basis = Mat3::from_rotation_y(c.yaw.to_radians())
            * Mat3::from_rotation_x(-c.pitch.to_radians())
            * Mat3::from_rotation_z(-c.roll.to_radians());
        Some(Scene {
            atm: Atmosphere::new(&s.atmosphere, &s.sun, mid.max(0.0) * 1e-3),
            basis,
            pos: Vec3::new(c.x, c.alt.max(1.0), c.z),
            noise: Field { dom: (4.0e6, 4.0e6), seed: 99 },
            max_dist: s.quality.max_distance_km.max(1.0) * 1000.0,
            vols,
            s: s.clone(),
        })
    }

    fn camera_ray(&self, x: f32, y: f32) -> Option<Vec3> {
        let (w, h) = (self.s.quality.width as f32, self.s.quality.height as f32);
        let d = match self.s.camera.projection {
            Projection::Perspective => {
                let k = (self.s.camera.fov.clamp(1.0, 170.0).to_radians() * 0.5).tan();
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
        Some(self.basis * d)
    }

    /// Nearest collision among all layers (independent samples; taking the minimum is exact).
    fn collide(&self, o: Vec3, d: Vec3, t1: f32, k: usize, rng: &mut Rng) -> Option<(f32, usize)> {
        let mut best = None;
        let mut end = t1;
        for (i, v) in self.vols.iter().enumerate() {
            if let Some(t) = v.sample(o, d, end, v.phase[k].sigma_scale, rng) {
                end = t;
                best = Some((t, i));
            }
        }
        best
    }

    fn shadow(&self, o: Vec3, d: Vec3, k: usize, rng: &mut Rng) -> f32 {
        let mut t = 1.0;
        for v in &self.vols {
            t *= v.transmittance(o, d, self.max_dist, v.phase[k].sigma_scale, rng);
            if t <= 0.0 {
                break;
            }
        }
        t
    }

    fn ground_albedo(&self, p: Vec3, dist: f32) -> Vec3 {
        let g = &self.s.ground;
        let base = Vec3::from(self.s.atmosphere.ground_albedo);
        if g.variation <= 0.0 {
            return base;
        }
        // Fields and woods; small octaves fade with distance.
        let q = Vec3::new(p.x, 0.0, p.z);
        let far = |s: f32| 1.0 / (1.0 + (dist / (s * 900.0)).powi(2));
        let a = self.noise.fbm(q, 2600.0, 3, 1);
        let b = self.noise.fbm(q, 420.0, 3, 2) * far(420.0);
        let c = self.noise.fbm(q, 45.0, 3, 3) * far(45.0);
        let woods = smoothstep(0.05, 0.2, a * 0.7 + b * 0.8 + c * 0.25);
        let dry = smoothstep(-0.3, 0.6, self.noise.fbm(q, 900.0, 2, 4) + 0.3 * b);
        let v = g.variation;
        let tint = Vec3::new(0.85, 1.0, 0.8).lerp(Vec3::new(1.55, 1.25, 0.95), dry);
        base * Vec3::ONE.lerp(tint * lerp(1.15, 0.42, woods) * (1.0 + 0.6 * c), v)
    }

    /// Ground lighting at a point; returns the direct contribution and the path continuation (direction, weight).
    fn shade_ground(&self, p: Vec3, d: Vec3, dist: f32, k: usize, rng: &mut Rng) -> (Vec3, Vec3, Vec3) {
        let sun = self.atm.sample_sun(rng);
        let e = if sun.y > 0.0 { self.atm.sun_at(0.0) } else { Vec3::ZERO };
        let lit = |rng: &mut Rng| if e.max_element() > 0.0 { self.shadow(p, sun, k, rng) } else { 0.0 };
        let g = &self.s.ground;
        let cosine = |rng: &mut Rng| around(Vec3::Y, rng.f().sqrt(), TAU * rng.f());
        if g.kind == GroundKind::Land {
            let a = self.ground_albedo(p, dist);
            return (a / PI * e * sun.y.max(0.0) * lit(rng), cosine(rng), a);
        }
        // Water: Cox-Munk slope statistics; large waves use an explicit normal.
        let mut s2 = (0.003 + 0.00512 * g.wind) * 0.5;
        let (mut sx, mut sz) = (0.0, 0.0);
        let foot = dist * 0.0012 / (-d.y).max(0.02);
        for (i, (size, share)) in [(70.0f32, 0.16f32), (24.0, 0.18), (8.0, 0.2), (2.6, 0.2), (0.9, 0.16)].iter().enumerate() {
            let vis = 1.0 - smoothstep(size * 0.15, size * 0.6, foot);
            if vis <= 0.0 {
                continue;
            }
            let share = share * g.waves.min(1.2);
            // Per-axis RMS gradient of Perlin noise is about 0.75/size: normalize to the slope variance.
            let a = (s2 * share).sqrt() * vis * 2.0;
            sx += self.noise.perlin(p, *size, 50 + i as u32) * a * 1.8;
            sz += self.noise.perlin(p, *size, 70 + i as u32) * a * 1.8;
            s2 *= 1.0 - share * vis * vis * 0.8;
        }
        let s = s2.sqrt();
        let n = Vec3::new(-(sx + s * rng.gauss()), 1.0, -(sz + s * rng.gauss())).normalize();
        let c = (-d.dot(n)).max(0.02);
        let fresnel = |c: f32| {
            let gg = (1.333f32 * 1.333 - 1.0 + c * c).sqrt();
            let a = (gg - c) / (gg + c);
            let b = (c * (gg + c) - 1.0) / (c * (gg - c) + 1.0);
            0.5 * a * a * (1.0 + b * b)
        };
        let f = fresnel(c);
        let water = Vec3::from(g.water_color);
        let vis = lit(rng);
        let mut direct = water / PI * e * sun.y.max(0.0) * vis;
        // Sun glitter: Beckmann slope density for the half vector.
        let hv = (sun - d).normalize();
        if hv.y > 0.05 && vis > 0.0 {
            let (hx, hz) = (-hv.x / hv.y - sx, -hv.z / hv.y - sz);
            let pd = (-(hx * hx + hz * hz) / (2.0 * s2)).exp() / (TAU * s2);
            let c4 = hv.y.powi(4);
            direct += e * (vis * fresnel(hv.dot(sun).max(0.0)) * pd / (4.0 * c4 * (-d.y).max(0.03)));
        }
        if rng.f() < f {
            let mut r = d - n * 2.0 * d.dot(n);
            r.y = r.y.abs().max(1e-3);
            (direct, r.normalize(), Vec3::ONE)
        } else {
            (direct, cosine(rng), water)
        }
    }

    /// One path: (radiance, alpha).
    pub fn trace(&self, x: f32, y: f32, rng: &mut Rng) -> (Vec3, f32) {
        let q = &self.s.quality;
        let Some(mut d) = self.camera_ray(x, y) else { return (Vec3::ZERO, 0.0) };
        let mut o = self.pos;
        let alt_km = o.y * 1e-3;
        let (g, top) = limits(alt_km as f64, d.y as f64);
        let end = g.unwrap_or(top);
        let hit = self.collide(o, d, ((end * 1000.0) as f32).min(self.max_dist), 0, rng);

        // First segment: aerial perspective with cloud shadows.
        let seg = hit.map_or(end, |h| h.0 as f64 * 1e-3);
        let god = self.s.atmosphere.god_rays && !self.vols.is_empty();
        let sun_dir = self.atm.sun_dir;
        let mut sh = |t: f32, rng: &mut Rng| {
            let t = t * 1000.0;
            if t > self.max_dist { 1.0 } else { self.shadow(o + d * t, sun_dir, 0, rng) }
        };
        let steps = q_steps(self.s.atmosphere.steps, seg);
        let (mut beta, mut l) = if q.transparent && hit.is_none() {
            return (Vec3::ZERO, 0.0);
        } else {
            self.atm.segment(alt_km, d, seg, steps, rng, if god { Some(&mut sh) } else { None })
        };

        let mut cur = match (hit, g) {
            (Some(h), _) => Some(h),
            (None, Some(t)) => {
                let dist = (t * 1000.0) as f32;
                // Round Earth: in the flat scene coordinates the point lies at y=0.
                let mut p = o + d * dist;
                p.y = 0.5;
                let (dir, nd, w) = self.shade_ground(p, d, dist, 0, rng);
                l += beta * dir;
                beta *= w;
                (o, d) = (p, nd);
                let c = self.collide(o, d, self.max_dist, 0, rng);
                if c.is_none() {
                    return (l + beta * self.atm.env(d), 1.0);
                }
                c
            }
            _ => {
                if self.s.sun.show_disk {
                    l += beta * self.atm.disk(d);
                }
                return (l, 1.0);
            }
        };

        let stage = |n: u32| {
            if q.diffuse_order > 0 && n >= q.diffuse_order.max(q.exact_orders) {
                2
            } else {
                (n >= q.exact_orders) as usize
            }
        };
        let mut n = 0u32;
        while let Some((t, vi)) = cur {
            let v = &self.vols[vi];
            // Scattering order n: the forward peak is explicit only for the first orders.
            let k = stage(n);
            o += d * t;
            beta *= v.albedo;
            let e = self.atm.sun_at(o.y);
            if e.max_element() > 0.0 {
                let sd = self.atm.sample_sun(rng);
                let ph = v.phase[k].eval(d.dot(sd));
                let mut c = beta * e * ph * self.shadow(o, sd, k, rng);
                if q.clamp > 0.0 && n > 0 {
                    let m = c.max_element();
                    if m > q.clamp {
                        c *= q.clamp / m;
                    }
                }
                l += c;
            }
            n += 1;
            if n >= q.max_bounces.max(1) {
                break;
            }
            let m = beta.max_element();
            if m < 0.05 {
                if rng.f() > m * 10.0 {
                    break;
                }
                beta /= m * 10.0;
            }
            d = v.phase[k].sample(d, rng);
            let kn = stage(n);
            let g = ground_hit(o, d);
            cur = self.collide(o, d, g.unwrap_or(f32::MAX).min(self.max_dist), kn, rng);
            if cur.is_none() {
                match g {
                    // Nearby ground: reflected light including cloud shadows.
                    Some(t) if t < 25000.0 => {
                        let mut p = o + d * t;
                        p.y = 0.5;
                        let (dir, nd, w) = self.shade_ground(p, d, t, 1, rng);
                        l += beta * dir;
                        beta *= w;
                        (o, d) = (p, nd);
                        cur = self.collide(o, d, self.max_dist, kn, rng);
                        if cur.is_none() {
                            l += beta * self.atm.env(d);
                        }
                    }
                    _ => l += beta * self.atm.env(d),
                }
            }
        }
        (l, 1.0)
    }
}

fn q_steps(n: u32, km: f64) -> usize {
    // A short segment does not need the full number of steps.
    let n = n.clamp(4, 256) as f64;
    (n * (km / 40.0).sqrt().clamp(0.25, 1.0)).ceil() as usize
}

fn ground_hit(o: Vec3, d: Vec3) -> Option<f32> {
    if d.y >= 0.0 {
        return None;
    }
    let h = o.y.max(0.1) as f64;
    let r = RG * 1000.0;
    let b = (r + h) * d.y as f64;
    let c = h * (2.0 * r + h);
    let q = b * b - c;
    (q >= 0.0).then(|| (c / (-b + q.sqrt())) as f32)
}

/// Accumulates samples up to `target` passes, cancellation, the time limit or the noise threshold.
/// Calling again with a larger `target` continues the render.
pub fn render(sc: &Scene, film: &Film, p: &Progress, target: u32) {
    let q = &sc.s.quality;
    let start = Instant::now();
    let (w, h) = (film.w, film.h);
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut active = vec![true; tw * th];
    p.target.store(target, Ordering::Relaxed);
    p.active.store(1000, Ordering::Relaxed);
    let first = p.pass.load(Ordering::Relaxed);
    for pass in first..target {
        p.rows.store(0, Ordering::Relaxed);
        let act = &active;
        (0..h).into_par_iter().with_max_len(1).for_each(|y| {
            if p.cancel.load(Ordering::Relaxed) {
                return;
            }
            let mut buf: Vec<Option<(Vec3, f32)>> = vec![None; w];
            for (x, b) in buf.iter_mut().enumerate() {
                if !act[y / TILE * tw + x / TILE] {
                    continue;
                }
                if x % 32 == 0 && p.cancel.load(Ordering::Relaxed) {
                    return;
                }
                let mut rng = Rng::new((y * w + x) as u64 + 1, ((q.seed as u64) << 32) | pass as u64);
                // Tent filter with a 1-pixel radius: antialiasing without stair steps.
                let tent = |u: f32| if u < 0.5 { (2.0 * u).sqrt() - 1.0 } else { 1.0 - (2.0 - 2.0 * u).sqrt() };
                let (jx, jy) = (0.5 + tent(rng.f()) * 0.75, 0.5 + tent(rng.f()) * 0.75);
                let (c, a) = sc.trace(x as f32 + jx, y as f32 + jy, &mut rng);
                if c.is_finite() {
                    *b = Some((c, a));
                }
            }
            let mut row = film.rows[y].lock().unwrap();
            for (px, b) in row.iter_mut().zip(buf) {
                if let Some((c, a)) = b {
                    for i in 0..3 {
                        px.sum[i] += c[i];
                    }
                    let m = lum(c);
                    px.alpha += a;
                    px.lum += m;
                    px.lum2 += m * m;
                    px.n += 1;
                }
            }
            p.rows.fetch_add(1, Ordering::Relaxed);
        });
        if p.cancel.load(Ordering::Relaxed) {
            break;
        }
        p.pass.store(pass + 1, Ordering::Relaxed);
        if q.time_limit_min > 0.0 && start.elapsed().as_secs_f32() > q.time_limit_min * 60.0 {
            break;
        }
        // Adaptive sampling: a tile is switched off once its relative error drops below the threshold.
        if q.noise_threshold > 0.0 && pass + 1 >= 32 && (pass + 1) % 8 == 0 {
            let s = film.snapshot();
            let mean = s.rgb.iter().map(|c| lum(*c)).sum::<f32>() / s.rgb.len() as f32;
            let err = |t: usize| {
                let (x0, y0) = (t % tw * TILE, t / tw * TILE);
                let (mut e, mut n) = (0.0, 0);
                for y in y0..(y0 + TILE).min(h) {
                    for x in x0..(x0 + TILE).min(w) {
                        let i = y * w + x;
                        e += s.var[i].sqrt() / (lum(s.rgb[i]) + 0.1 * mean + 1e-6);
                        n += 1;
                    }
                }
                e / n as f32
            };
            let raw: Vec<bool> = (0..tw * th).into_par_iter().map(|t| err(t) > q.noise_threshold * 0.01).collect();
            // Neighbors of noisy tiles are sampled too, otherwise tile borders become visible.
            for t in 0..tw * th {
                let (x, y) = ((t % tw) as i32, (t / tw) as i32);
                active[t] = (-1..=1).any(|j| {
                    (-1..=1).any(|i| {
                        let (a, b) = (x + i, y + j);
                        a >= 0 && b >= 0 && a < tw as i32 && b < th as i32 && raw[b as usize * tw + a as usize]
                    })
                });
            }
            let n = active.iter().filter(|a| **a).count();
            p.active.store(n * 1000 / active.len(), Ordering::Relaxed);
            if n == 0 {
                break;
            }
        }
    }
    p.finished.store(true, Ordering::Relaxed);
}
