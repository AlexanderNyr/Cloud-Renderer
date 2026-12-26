//! Integrator: path tracing with no time budget, converging to the exact solution.
use crate::atmosphere::{limits, Atmosphere, RG};
use crate::gpu::{self, Session};
use crate::noise::{lerp, smoothstep, Field};
use crate::phase::around;
use crate::rng::Rng;
use crate::settings::*;
use crate::volume::Volume;
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const TILE: usize = 16;
/// Pixels in the unit of work: a row of a tile.
pub(crate) const SEG: usize = TILE;

pub struct Scene {
    pub s: Settings,
    pub vols: Vec<Arc<Volume>>,
    pub atm: Arc<Atmosphere>,
    /// How far the wind has carried the clouds, m.
    pub drift: Vec3,
    pub(crate) basis: Mat3,
    pub(crate) pos: Vec3,
    pub(crate) noise: Field,
    pub(crate) max_dist: f32,
}

/// Cache of baked layers: the camera, the sun and so on change without rebuilding voxels.
#[derive(Default)]
pub struct Cache {
    layers: Vec<(CloudLayer, f32, Arc<Volume>)>,
    air: Option<(crate::settings::Atmosphere, SunCfg, f32, Arc<Atmosphere>)>,
    /// A less accurate sky, for realtime.
    pub quick: bool,
}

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
    /// The result will not be needed: do not finish the paths in flight.
    pub discard: AtomicBool,
    pub cpu_samples: AtomicU64,
    pub gpu_samples: AtomicU64,
    pub gpu_name: Mutex<String>,
    /// When the GPU began to work, s from the start of the render (0: not yet), and how long it was busy since.
    pub gpu_joined: Mutex<(f32, f32)>,
    /// How long the driver compiled the shader, s.
    pub gpu_compiled: Mutex<f32>,
    /// Why the GPU does not take part.
    pub gpu_error: Mutex<Option<String>>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Px {
    pub sum: [f32; 3],
    pub alpha: f32,
    pub lum: f32,
    pub lum2: f32,
    pub n: u32,
}

impl Px {
    fn add(&mut self, o: &Px) {
        for i in 0..3 {
            self.sum[i] += o.sum[i];
        }
        self.alpha += o.alpha;
        self.lum += o.lum;
        self.lum2 += o.lum2;
        self.n += o.n;
    }
}

pub struct Film {
    pub w: usize,
    pub h: usize,
    rows: Vec<Mutex<Vec<Px>>>,
    /// What the GPU has accumulated in the current render; empty without a GPU.
    pub(crate) gpu: Mutex<Vec<Px>>,
    /// Number of `render` calls so far.
    runs: AtomicU32,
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
        Film { w, h, rows: (0..h).map(|_| Mutex::new(vec![Px::default(); w])).collect(), gpu: Default::default(), runs: Default::default() }
    }
    fn merge_gpu(&self) {
        let mut g = self.gpu.lock().unwrap();
        for (r, a) in self.rows.iter().zip(g.chunks(self.w)) {
            r.lock().unwrap().iter_mut().zip(a).for_each(|(p, a)| p.add(a));
        }
        *g = vec![];
    }
    pub fn snapshot(&self) -> Hdr {
        let mut o = Hdr { w: self.w, h: self.h, ..Default::default() };
        // Locked for the whole snapshot, so that a merge cannot count samples twice.
        let g = self.gpu.lock().unwrap();
        for (y, r) in self.rows.iter().enumerate() {
            for (x, p) in r.lock().unwrap().iter().enumerate() {
                let mut p = *p;
                if let Some(a) = g.get(y * self.w + x) {
                    p.add(a);
                }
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
        if s.quality.device != Device::Cpu {
            // The driver compiles the shader while the clouds are built.
            gpu::get(&s.quality.gpu);
        }
        p.baking.store(true, Ordering::Relaxed);
        let mut vols = vec![];
        let mut keep = vec![];
        for l in s.layers.iter().filter(|l| l.enabled) {
            let vs = s.quality.voxel_scale;
            let v = match cache.layers.iter().find(|(a, b, _)| a == l && *b == vs) {
                Some(x) => x.2.clone(),
                None => Arc::new(Volume::bake(l, vs, &p.cancel, &p.bake)?),
            };
            keep.push((l.clone(), vs, v.clone()));
            vols.push(v);
        }
        cache.layers = keep;
        p.baking.store(false, Ordering::Relaxed);
        let mid = vols.first().map_or(1000.0, |v| v.mid_alt).max(0.0) * 1e-3;
        let atm = match &cache.air {
            Some((a, b, m, air)) if (a, b, *m) == (&s.atmosphere, &s.sun, mid) => air.clone(),
            old => {
                let old = old.as_ref().filter(|o| o.0 == s.atmosphere && o.1.angular_diameter == s.sun.angular_diameter);
                let steps = if cache.quick { 16 } else { 64 };
                Arc::new(Atmosphere::with_steps(&s.atmosphere, &s.sun, mid, steps, old.map(|o| &*o.3)))
            }
        };
        cache.air = Some((s.atmosphere.clone(), s.sun.clone(), mid, atm.clone()));
        let c = &s.camera;
        let basis = Mat3::from_rotation_y(c.yaw.to_radians())
            * Mat3::from_rotation_x(-c.pitch.to_radians())
            * Mat3::from_rotation_z(-c.roll.to_radians());
        Some(Scene {
            atm,
            drift: Vec3::ZERO,
            basis,
            pos: Vec3::new(c.x, c.alt.max(1.0), c.z),
            noise: Field { dom: (4.0e6, 4.0e6), seed: 99 },
            max_dist: s.quality.max_distance_km.max(1.0) * 1000.0,
            vols,
            s: s.clone(),
        })
    }

    pub(crate) fn camera_ray(&self, x: f32, y: f32) -> Option<Vec3> {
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
        let o = o - self.drift;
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
        let o = o - self.drift;
        for v in &self.vols {
            t *= v.transmittance(o, d, self.max_dist, v.phase[k].sigma_scale, rng);
            if t <= 0.0 {
                break;
            }
        }
        t
    }

    pub(crate) fn ground_albedo(&self, p: Vec3, dist: f32) -> Vec3 {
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

pub(crate) fn ground_hit(o: Vec3, d: Vec3) -> Option<f32> {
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

/// Samples left in the current round, in segments of `SEG` pixels: an endless list of passes over the
/// active part of the frame. CPU threads and the GPU take from it as fast as they can.
struct Queue {
    first_pass: u32,
    per_pass: u64,
    /// Not taken yet, as [start, end).
    left: Mutex<Vec<(u64, u64)>>,
}

impl Queue {
    fn take(&self, n: u64, share: bool) -> Option<(u64, u64)> {
        let mut v = self.left.lock().unwrap();
        let r = v.last_mut()?;
        let have = r.1 - r.0;
        // Near the end leave half to the others, so that everybody finishes together.
        let n = if share { n.min(have.div_ceil(2)) } else { n.min(have) };
        let out = (r.0, r.0 + n);
        r.0 += n;
        if r.0 == r.1 {
            v.pop();
        }
        Some(out)
    }
    fn is_empty(&self) -> bool {
        self.left.lock().unwrap().is_empty()
    }
    fn pass(&self, i: u64) -> (u32, u32) {
        (self.first_pass + (i / self.per_pass) as u32, (i % self.per_pass) as u32)
    }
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
    // Every call has its own random numbers: an interrupted pass must not repeat the samples it already has.
    let run = film.runs.fetch_add(1, Ordering::Relaxed);
    let stop = || {
        p.cancel.load(Ordering::Relaxed)
            || q.time_limit_min > 0.0 && start.elapsed().as_secs_f32() > q.time_limit_min * 60.0
    };
    let mut session: Option<Session> = None;
    let mut use_gpu = q.device != Device::Cpu;
    let joined = || p.gpu_joined.lock().unwrap().0 = start.elapsed().as_secs_f32().max(1e-3);

    let mut pass = p.pass.load(Ordering::Relaxed);
    while pass < target && !stop() {
        let segs: Vec<u32> =
            (0..(h * tw) as u32).filter(|i| active[*i as usize / tw / TILE * tw + *i as usize % tw]).collect();
        // The noise is checked between rounds. A GPU makes a pass in no time, so its rounds grow.
        let end = match (q.noise_threshold > 0.0, session.is_some()) {
            (false, _) => target,
            (_, true) => pass + (pass / 32 * 8).max(8),
            _ if pass < 32 => 32,
            _ => (pass / 8 + 1) * 8,
        }
        .min(target);
        let per_pass = segs.len() as u64;
        let total = per_pass * (end - pass) as u64;
        let queue = Queue { first_pass: pass, per_pass, left: Mutex::new(vec![(0, total)]) };
        let done = AtomicU64::new(0);
        let advance = |samples: u64| {
            let d = done.fetch_add(samples, Ordering::Relaxed) + samples;
            let per = per_pass * SEG as u64;
            p.pass.store((pass + (d / per) as u32).min(end), Ordering::Relaxed);
            p.rows.store((d % per * h as u64 / per) as usize, Ordering::Relaxed);
        };
        let on_cpu = || cpu_loop(sc, film, &queue, &segs, run, &stop, &|n| {
            p.cpu_samples.fetch_add(n, Ordering::Relaxed);
            advance(n)
        });
        std::thread::scope(|scope| {
            let worker = use_gpu.then(|| {
                let on_gpu = || gpu_loop(sc, film, &mut session, &queue, &segs, run, p, &stop, &joined, &|n| {
                    p.gpu_samples.fetch_add(n as u64, Ordering::Relaxed);
                    advance(n as u64)
                });
                scope.spawn(on_gpu)
            });
            if q.device != Device::Gpu || worker.is_none() {
                on_cpu();
            }
            if let Some(t) = worker {
                let r = t.join().unwrap_or(Err("the graphics driver failed".into()));
                if let Err(e) = r {
                    // The CPU continues alone.
                    *p.gpu_error.lock().unwrap() = Some(e);
                    use_gpu = false;
                }
            }
        });
        if !use_gpu {
            session = None;
            if !queue.is_empty() {
                on_cpu();
            }
        }
        if stop() {
            break;
        }
        pass = end;
        p.rows.store(0, Ordering::Relaxed);
        p.pass.store(pass, Ordering::Relaxed);

        // Adaptive sampling: a tile is switched off once its relative error drops below the threshold.
        if q.noise_threshold > 0.0 && pass >= 32 && pass < target {
            if let Some(s) = &mut session {
                if let Err(e) = s.read_film(film) {
                    *p.gpu_error.lock().unwrap() = Some(e);
                    (session, use_gpu) = (None, false);
                }
            }
            let n = update_active(&film.snapshot(), q.noise_threshold * 0.01, &mut active);
            p.active.store(n * 1000 / active.len(), Ordering::Relaxed);
            if n == 0 {
                break;
            }
        }
    }
    if let Some(mut s) = session {
        let abort = || p.discard.load(Ordering::Relaxed);
        if !abort() {
            if let Err(e) = s.drain(&abort).and_then(|_| s.read_film(film)) {
                *p.gpu_error.lock().unwrap() = Some(e);
            }
        }
    }
    film.merge_gpu();
}

fn cpu_loop(sc: &Scene, film: &Film, queue: &Queue, segs: &[u32], run: u32, stop: &(dyn Fn() -> bool + Sync), done: &(dyn Fn(u64) + Sync)) {
    let seed = sc.s.quality.seed as u64;
    let (w, tw) = (film.w, film.w.div_ceil(SEG));
    rayon::broadcast(|_| {
        while let Some((a, b)) = queue.take(4, false) {
            for i in a..b {
                if stop() {
                    return;
                }
                let (pass, s) = queue.pass(i);
                let s = segs[s as usize] as usize;
                let (x0, y) = (s % tw * SEG, s / tw);
                let mut buf = [None; SEG];
                for (x, b) in (x0..w).zip(buf.iter_mut()) {
                    let salt = (run as u64).wrapping_mul(0xA24B_AED4_963E_E407);
                    let mut rng = Rng::new((y * w + x) as u64 + 1, (seed << 32 | pass as u64) ^ salt);
                    // Tent filter with a 1-pixel radius: antialiasing without stair steps.
                    let tent = |u: f32| if u < 0.5 { (2.0 * u).sqrt() - 1.0 } else { 1.0 - (2.0 - 2.0 * u).sqrt() };
                    let (jx, jy) = (0.5 + tent(rng.f()) * 0.75, 0.5 + tent(rng.f()) * 0.75);
                    let (c, a) = sc.trace(x as f32 + jx, y as f32 + jy, &mut rng);
                    if c.is_finite() {
                        *b = Some((c, a));
                    }
                }
                let mut row = film.rows[y].lock().unwrap();
                for (px, b) in row[x0..].iter_mut().zip(buf) {
                    if let Some((c, a)) = b {
                        let m = lum(c);
                        px.add(&Px { sum: c.into(), alpha: a, lum: m, lum2: m * m, n: 1 });
                    }
                }
                drop(row);
                done(SEG as u64);
            }
        }
    });
}

/// Works on the queue with the GPU. On failure everything it took in this round goes back to the queue.
#[allow(clippy::too_many_arguments)]
fn gpu_loop(
    sc: &Scene,
    film: &Film,
    session: &mut Option<Session>,
    queue: &Queue,
    segs: &[u32],
    run: u32,
    p: &Progress,
    stop: &dyn Fn() -> bool,
    joined: &dyn Fn(),
    done: &dyn Fn(u32),
) -> Result<(), String> {
    let q = &sc.s.quality;
    if session.is_none() {
        // The driver may still be compiling the shader; meanwhile the CPU works.
        let g = loop {
            match gpu::get(&q.gpu) {
                gpu::State::Ready(g) => break g,
                gpu::State::Failed(e) => return Err(e),
                gpu::State::Starting if stop() || queue.is_empty() => return Ok(()),
                gpu::State::Starting => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        };
        *p.gpu_name.lock().unwrap() = g.name.clone();
        *p.gpu_compiled.lock().unwrap() = g.compiled_in;
        *session = Some(Session::new(g, sc, film, run)?);
        joined();
    }
    let mut taken = vec![];
    let share = q.device == Device::Both;
    let r = session.as_mut().unwrap().run(
        segs,
        film,
        |n| {
            let r = queue.take(n, share)?;
            taken.push(r);
            let (pass, at) = queue.pass(r.0);
            Some((pass, at, (r.1 - r.0) as u32))
        },
        stop,
        done,
    );
    p.gpu_joined.lock().unwrap().1 = session.as_ref().unwrap().busy;
    if r.is_err() {
        gpu::forget(&q.gpu);
        queue.left.lock().unwrap().extend(taken);
    }
    r
}

/// Marks the tiles that are still noisier than `limit`; returns their number.
fn update_active(s: &Hdr, limit: f32, active: &mut [bool]) -> usize {
    let (w, h) = (s.w, s.h);
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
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
    let raw: Vec<bool> = (0..tw * th).into_par_iter().map(|t| err(t) > limit).collect();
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
    active.iter().filter(|a| **a).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(s: &Settings, passes: u32) -> (Film, Progress) {
        let p = Progress::default();
        let sc = Scene::build(s, &mut Cache::default(), &p).unwrap();
        let film = Film::new(s.quality.width as usize, s.quality.height as usize);
        render(&sc, &film, &p, passes);
        (film, p)
    }
    fn small(mut s: Settings, device: Device) -> Settings {
        let q = &mut s.quality;
        (q.width, q.height, q.voxel_scale, q.noise_threshold, q.clamp) = (40, 24, 0.12, 0.0, 3.0);
        q.device = device;
        s
    }

    /// Stopping in the middle and continuing must give every pixel all its samples, with fresh random numbers.
    #[test]
    fn stop_and_continue() {
        let s = small(Settings::default(), Device::Cpu);
        let p = Progress::default();
        let sc = Scene::build(&s, &mut Cache::default(), &p).unwrap();
        let film = Film::new(40, 24);
        std::thread::scope(|t| {
            t.spawn(|| render(&sc, &film, &p, 100_000));
            while p.pass.load(Ordering::Relaxed) < 2 {
                std::thread::yield_now();
            }
            p.cancel.store(true, Ordering::Relaxed);
        });
        let before: Vec<u32> = film.rows.iter().flat_map(|r| r.lock().unwrap().iter().map(|p| p.n).collect::<Vec<_>>()).collect();
        let p2 = Progress::default();
        p2.pass.store(p.pass.load(Ordering::Relaxed), Ordering::Relaxed);
        let target = p.pass.load(Ordering::Relaxed) + 3;
        render(&sc, &film, &p2, target);
        let after: Vec<u32> = film.rows.iter().flat_map(|r| r.lock().unwrap().iter().map(|p| p.n).collect::<Vec<_>>()).collect();
        assert!(before.iter().zip(&after).all(|(a, b)| a + 3 == *b));
        assert_eq!(film.runs.load(Ordering::Relaxed), 2);
    }

    /// The shader and the CPU code must converge to the same picture. Needs Vulkan; a software driver will do.
    #[test]
    fn gpu_matches_cpu() {
        // Set before any GPU call of this process.
        std::env::set_var("CLOUD_RENDER_SOFTWARE_GPU", "1");
        if gpu::names().is_empty() {
            assert!(std::env::var_os("CLOUD_RENDER_REQUIRE_GPU").is_none(), "no Vulkan device");
            eprintln!("skipped: no Vulkan device");
            return;
        }
        // The solar disk covers a fraction of a pixel in ordinary scenes, so it gets its own close-up.
        let mut sun = Settings { layers: vec![], ..Default::default() };
        (sun.camera.yaw, sun.camera.pitch, sun.camera.fov) = (sun.sun.azimuth, sun.sun.elevation, 1.5);
        let scenes = presets().into_iter().map(|(n, _, s)| (n, s)).chain([("sun", sun)]);
        for (name, mut s) in scenes {
            if name != "sun" {
                s.sun.show_disk = false;
                // The ground is part of the check: look at the horizon.
                s.camera.pitch = s.camera.pitch.min(4.0);
            }
            if name == "cirrus" {
                s.camera.projection = Projection::Panorama;
            }
            if name == "fog" {
                s.camera.projection = Projection::Fisheye;
            }
            // More samples for a closer look: CLOUD_RENDER_TEST_SPP=4096.
            let n = std::env::var("CLOUD_RENDER_TEST_SPP").map_or(128, |v| v.parse().unwrap());
            let (a, _) = frame(&small(s.clone(), Device::Cpu), n);
            let (b, p) = frame(&small(s, Device::Gpu), n);
            assert_eq!(*p.gpu_error.lock().unwrap(), None);
            assert_eq!(p.cpu_samples.load(Ordering::Relaxed), 0);
            assert!(b.rows.iter().all(|r| r.lock().unwrap().iter().all(|p| p.n == n)), "{name}: lost samples");
            let (a, b) = (a.snapshot(), b.snapshot());
            // Blocks of 8x8 pixels: the difference in units of its standard error, and relative.
            let (mut worst, mut chi, mut blocks) = (0.0f32, 0.0, 0.0);
            for by in 0..3 {
                for bx in 0..5 {
                    let sum = |h: &Hdr| {
                        let (mut m, mut v) = (0.0, 0.0);
                        for i in 0..64 {
                            let k = (by * 8 + i / 8) * 40 + bx * 8 + i % 8;
                            m += lum(h.rgb[k]) / 64.0;
                            v += h.var[k] / 4096.0;
                        }
                        (m, v)
                    };
                    let ((ma, va), (mb, vb)) = (sum(&a), sum(&b));
                    // 0.3% covers the different rounding of the two implementations.
                    let z = (ma - mb).abs() / (va + vb + (0.003 * ma).powi(2) + 1e-12).sqrt();
                    worst = worst.max(z);
                    chi += z * z;
                    blocks += 1.0;
                }
            }
            let mean = |h: &Hdr| h.rgb.iter().map(|c| lum(*c)).sum::<f32>() / h.rgb.len() as f32;
            eprintln!("{name:12} CPU {:.5} GPU {:.5} worst z {worst:.2} chi2 {:.2}", mean(&a), mean(&b), chi / blocks);
            assert!(worst < 5.0 && chi / blocks < 2.5, "{name}: worst {worst}, chi2 {}", chi / blocks);
            let d = a.alpha.iter().zip(&b.alpha).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.alpha.len() as f32;
            assert!(d < 0.02, "{name}: alpha {d}");
        }
        stop_with_gpu();
        lose_gpu();
    }

    fn counts(f: &Film) -> Vec<u32> {
        f.rows.iter().flat_map(|r| r.lock().unwrap().iter().map(|p| p.n).collect::<Vec<_>>()).collect()
    }

    /// After a stop every sample that was started has reached the film.
    fn stop_with_gpu() {
        let mut s = small(Settings::default(), Device::Both);
        s.quality.width = 48;
        let p = Progress::default();
        let sc = Scene::build(&s, &mut Cache::default(), &p).unwrap();
        let film = Film::new(48, 24);
        std::thread::scope(|t| {
            t.spawn(|| render(&sc, &film, &p, 100_000));
            while p.gpu_samples.load(Ordering::Relaxed) < 20_000 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            p.cancel.store(true, Ordering::Relaxed);
        });
        let (c, g) = (p.cpu_samples.load(Ordering::Relaxed), p.gpu_samples.load(Ordering::Relaxed));
        assert!(c > 0 && g > 0);
        assert_eq!(counts(&film).iter().map(|n| *n as u64).sum::<u64>(), c + g);
    }

    /// The GPU disappears in the middle: the CPU must finish the frame.
    fn lose_gpu() {
        for device in [Device::Both, Device::Gpu] {
            let s = small(Settings::default(), device);
            let p = Progress::default();
            let sc = Scene::build(&s, &mut Cache::default(), &p).unwrap();
            let film = Film::new(40, 24);
            std::thread::scope(|t| {
                t.spawn(|| render(&sc, &film, &p, 400));
                while p.gpu_samples.load(Ordering::Relaxed) < 20_000 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if let gpu::State::Ready(g) = gpu::get("") {
                    g.kill();
                }
            });
            assert!(p.gpu_error.lock().unwrap().is_some(), "the loss went unnoticed");
            assert!(counts(&film).iter().all(|n| *n >= 400), "{device:?}: holes in the frame");
        }
    }

    fn pixels(f: &Film) -> Vec<Px> {
        f.rows.iter().flat_map(|r| r.lock().unwrap().clone()).collect()
    }
    fn mean(h: &Hdr) -> f32 {
        h.rgb.iter().map(|c| lum(*c)).sum::<f32>() / h.rgb.len() as f32
    }

    /// Whoever takes the work, every segment is handed out exactly once.
    #[test]
    fn queue_gives_out_everything_once() {
        let n = 100_003u64;
        let q = Queue { first_pass: 5, per_pass: 97, left: Mutex::new(vec![(60_000, n), (0, 60_000)]) };
        let seen: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        std::thread::scope(|t| {
            for k in 0..4 {
                let (q, seen) = (&q, &seen);
                t.spawn(move || {
                    while let Some((a, b)) = q.take([1, 4, 1000, 7][k], k == 2) {
                        assert!(a < b);
                        (a..b).for_each(|i| {
                            seen[i as usize].fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            }
        });
        assert!(q.is_empty() && seen.iter().all(|s| s.load(Ordering::Relaxed) == 1));
        assert_eq!((q.pass(0), q.pass(96), q.pass(97), q.pass(200)), ((5, 0), (5, 96), (6, 0), (7, 6)));
    }

    /// The same picture for any number of threads. Sums may differ in the last digit: the order of addition varies.
    #[test]
    fn threads_do_not_change_the_result() {
        let s = small(Settings::default(), Device::Cpu);
        let on = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| pixels(&frame(&s, 12).0));
        let (a, b) = (on(1), on(5));
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.n, b.n);
            assert!((a.lum - b.lum).abs() <= 1e-5 * a.lum, "{} {}", a.lum, b.lum);
        }
        let mut t = s.clone();
        t.quality.seed = 2;
        assert!(pixels(&frame(&t, 12).0).iter().zip(&a).any(|(x, y)| x.lum != y.lum), "the seed has no effect");
    }

    #[test]
    fn odd_sizes() {
        for (w, h) in [(1, 1), (1, 40), (17, 3), (16, 16), (33, 17)] {
            for projection in Projection::ALL {
                let mut s = small(Settings::default(), Device::Cpu);
                (s.quality.width, s.quality.height, s.quality.noise_threshold) = (w, h, 5.0);
                s.camera.projection = *projection;
                let (f, p) = frame(&s, 40);
                assert!(counts(&f).iter().all(|n| (32..=40).contains(n)), "{w}x{h}");
                assert!(p.pass.load(Ordering::Relaxed) >= 32);
                assert!(f.snapshot().rgb.iter().all(|c| c.is_finite() && c.min_element() >= 0.0));
            }
        }
    }

    /// Settings from the edges of the sliders and beyond must give a finite picture, not a crash.
    #[test]
    fn extreme_settings() {
        let edit: &[(&str, fn(&mut Settings))] = &[
            ("no layers", |s| s.layers.clear()),
            ("disabled layer", |s| s.layers[0].enabled = false),
            ("four layers", |s| s.layers = [CloudKind::Cumulus, CloudKind::Cirrus, CloudKind::Stratus, CloudKind::Altocumulus].map(CloudLayer::of).to_vec()),
            ("camera inside the cloud", |s| (s.camera.alt, s.camera.z) = (1900.0, 0.0)),
            ("camera in space", |s| (s.camera.alt, s.camera.pitch) = (1e9, -90.0)),
            ("straight up", |s| (s.camera.pitch, s.camera.z) = (90.0, 0.0)),
            ("night", |s| s.sun.elevation = -90.0),
            ("sun at the zenith", |s| s.sun.elevation = 90.0),
            ("no sun", |s| s.sun.intensity = 0.0),
            ("no air", |s| (s.atmosphere.rayleigh, s.atmosphere.haze, s.atmosphere.ozone) = (0.0, 0.0, 0.0)),
            ("murk", |s| (s.atmosphere.haze, s.atmosphere.haze_g) = (1e9, 1.0)),
            ("soot", |s| s.layers[0].absorption = 1.0),
            ("dense", |s| (s.layers[0].lwc, s.layers[0].droplet) = (1e9, 0.0)),
            ("no water", |s| s.layers[0].lwc = 0.0),
            ("one bounce", |s| s.quality.max_bounces = 0),
            ("exact only", |s| (s.quality.diffuse_order, s.quality.exact_orders) = (0, 1000)),
            ("diffuse only", |s| (s.quality.diffuse_order, s.quality.exact_orders) = (1, 0)),
            ("storm at sea", |s| { s.ground.kind = GroundKind::Ocean; s.ground.wind = 1e9; s.camera.pitch = -20.0 }),
            ("still water", |s| { s.ground.kind = GroundKind::Ocean; s.ground.wind = 0.0; s.ground.waves = 0.0; s.camera.pitch = -20.0 }),
            ("tiny cloud", |s| (s.layers[0].height, s.layers[0].width, s.layers[0].billow_size) = (0.0, 0.0, 0.0)),
            ("tall narrow tile", |s| { s.layers[0] = CloudLayer { domain_km: 0.0, height: 1e9, ..CloudLayer::of(CloudKind::Stratus) } }),
            ("full coverage", |s| { s.layers[0] = CloudLayer { coverage: 1.0, ..CloudLayer::of(CloudKind::CumulusField) } }),
        ];
        for (name, f) in edit {
            let mut s = small(Settings::default(), Device::Cpu);
            f(&mut s);
            s.quality.clamp = 0.0;
            s.quality.voxel_scale = 0.07;
            s.sanitize();
            let (film, _) = frame(&s, 4);
            assert!(counts(&film).iter().all(|n| *n == 4), "{name}: lost samples");
            let h = film.snapshot();
            assert!(h.rgb.iter().all(|c| c.is_finite() && c.min_element() >= 0.0), "{name}");
            assert!(crate::post::develop(&h, &s.post).iter().all(|c| c.is_finite()), "{name}");
        }
    }

    /// Directions of the three projections: the center, the edges, right and up.
    #[test]
    fn projections() {
        let ray = |projection, x: f32, y: f32| {
            let mut s = small(Settings { layers: vec![], ..Default::default() }, Device::Cpu);
            s.camera = Camera { projection, fov: 90.0, pitch: 0.0, ..Default::default() };
            (s.quality.width, s.quality.height) = (200, 100);
            Scene::build(&s, &mut Cache::default(), &Progress::default()).unwrap().camera_ray(x, y)
        };
        let near = |a: Option<Vec3>, b: Vec3| assert!((a.unwrap() - b.normalize()).length() < 1e-4, "{a:?} {b}");
        for p in Projection::ALL {
            near(ray(*p, 100.0, 50.0), Vec3::Z);
        }
        near(ray(Projection::Perspective, 200.0, 50.0), Vec3::new(1.0, 0.0, 1.0));
        near(ray(Projection::Perspective, 100.0, 0.0), Vec3::new(0.0, 0.5, 1.0));
        near(ray(Projection::Fisheye, 150.0, 50.0), Vec3::X);
        near(ray(Projection::Fisheye, 100.0, 0.0), Vec3::Y);
        assert!(ray(Projection::Fisheye, 1.0, 1.0).is_none());
        near(ray(Projection::Panorama, 150.0, 50.0), Vec3::X);
        near(ray(Projection::Panorama, 100.0, 0.0), Vec3::Y);
        near(ray(Projection::Panorama, 0.0, 50.0), -Vec3::Z);
    }

    #[test]
    fn camera_angles() {
        let dir = |f: fn(&mut Camera)| {
            let mut s = small(Settings { layers: vec![], ..Default::default() }, Device::Cpu);
            s.camera = Camera { pitch: 0.0, ..Default::default() };
            f(&mut s.camera);
            Scene::build(&s, &mut Cache::default(), &Progress::default()).unwrap().basis
        };
        assert!((dir(|c| c.yaw = 90.0) * Vec3::Z - Vec3::X).length() < 1e-5, "yaw turns right");
        assert!((dir(|c| c.pitch = 90.0) * Vec3::Z - Vec3::Y).length() < 1e-5, "pitch looks up");
        assert!((dir(|c| c.roll = 90.0) * Vec3::Z - Vec3::Z).length() < 1e-5, "roll keeps the direction");
    }

    #[test]
    fn transparent_background() {
        let mut s = small(Settings::default(), Device::Cpu);
        s.quality.transparent = true;
        let h = frame(&s, 16).0.snapshot();
        assert!(h.alpha.iter().all(|a| (0.0..=1.0).contains(a)));
        assert!(h.alpha.iter().any(|a| *a == 0.0) && h.alpha.iter().any(|a| *a > 0.95));
        assert!(h.alpha.iter().zip(&h.rgb).all(|(a, c)| *a > 0.0 || *c == Vec3::ZERO));
        s.quality.transparent = false;
        assert!(frame(&s, 2).0.snapshot().alpha.iter().all(|a| *a == 1.0));
        // Outside of the fisheye circle there is no picture.
        s.camera.projection = Projection::Fisheye;
        assert_eq!(frame(&s, 2).0.snapshot().alpha[0], 0.0);
    }

    /// Physical sanity of the light: soot darkens a cloud, the shadow side is darker than the lit one,
    /// a brighter sun scales everything.
    #[test]
    fn light_behaves() {
        let mut s = small(Settings::default(), Device::Cpu);
        s.quality.transparent = true;
        s.quality.clamp = 0.0;
        let m = mean(&frame(&s, 48).0.snapshot());
        let mut t = s.clone();
        t.sun.intensity = 3.0;
        assert!((mean(&frame(&t, 48).0.snapshot()) / m - 3.0).abs() < 1e-3, "light is not linear");
        t = s.clone();
        t.layers[0].absorption = 0.05;
        assert!(mean(&frame(&t, 48).0.snapshot()) < 0.7 * m, "soot does not darken");
        t = s.clone();
        t.sun.azimuth = 180.0;
        let front = mean(&frame(&t, 48).0.snapshot());
        t.sun.azimuth = 0.0;
        assert!(front > 1.3 * mean(&frame(&t, 48).0.snapshot()), "the shadow side is too bright");
    }

    #[test]
    fn noise_estimate_is_honest() {
        // The reported variance of the mean against the scatter of independent renders.
        let mut s = small(Settings::default(), Device::Cpu);
        let runs: Vec<Hdr> = (0..12)
            .map(|i| {
                s.quality.seed = i + 1;
                frame(&s, 32).0.snapshot()
            })
            .collect();
        let (mut told, mut real) = (0.0f64, 0.0f64);
        for i in 0..runs[0].rgb.len() {
            let v: Vec<f64> = runs.iter().map(|h| lum(h.rgb[i]) as f64).collect();
            let m = v.iter().sum::<f64>() / 12.0;
            real += v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 11.0;
            told += runs.iter().map(|h| h.var[i] as f64).sum::<f64>() / 12.0;
        }
        assert!((0.6..1.7).contains(&(told / real)), "reported {told}, measured {real}");
    }

    #[test]
    fn adaptive_sampling_stops_early_and_spares_clean_areas() {
        let mut s = small(Settings::default(), Device::Cpu);
        (s.quality.width, s.quality.height, s.quality.noise_threshold) = (96, 64, 6.0);
        let (f, p) = frame(&s, 4000);
        let n = counts(&f);
        assert!(p.pass.load(Ordering::Relaxed) < 4000);
        assert!(n.iter().all(|n| *n >= 32) && n.iter().max() > n.iter().min(), "{:?}", n.iter().max());
        // Every sample that was reported is in the film.
        assert_eq!(n.iter().map(|n| *n as u64).sum::<u64>(), p.cpu_samples.load(Ordering::Relaxed));
    }

    #[test]
    fn limits_end_the_render() {
        let mut s = small(Settings::default(), Device::Cpu);
        s.quality.time_limit_min = 0.5 / 60.0;
        let t = Instant::now();
        let (f, _) = frame(&s, u32::MAX / 2);
        assert!((0.5..30.0).contains(&t.elapsed().as_secs_f32()) && counts(&f).iter().any(|n| *n > 0));
        // Cancelled before the start.
        let p = Progress::default();
        let sc = Scene::build(&s, &mut Cache::default(), &p).unwrap();
        let film = Film::new(40, 24);
        p.cancel.store(true, Ordering::Relaxed);
        render(&sc, &film, &p, 100);
        assert!(counts(&film).iter().all(|n| *n == 0));
        assert!(film.snapshot().rgb.iter().all(|c| *c == Vec3::ZERO));
        assert!(Scene::build(&s, &mut Cache::default(), &p).is_none());
    }

    /// Moving the camera must not rebuild the clouds; changing a layer must.
    #[test]
    fn voxels_are_cached() {
        let mut s = small(Settings::default(), Device::Cpu);
        s.layers.push(CloudLayer { voxels: 256, ..CloudLayer::of(CloudKind::Cirrus) });
        let (mut c, p) = (Cache::default(), Progress::default());
        let a = Scene::build(&s, &mut c, &p).unwrap().vols;
        s.camera.yaw = 50.0;
        s.sun.elevation = 5.0;
        let b = Scene::build(&s, &mut c, &p).unwrap().vols;
        assert!(a.iter().zip(&b).all(|(a, b)| Arc::ptr_eq(a, b)));
        s.layers[1].seed += 1;
        let b = Scene::build(&s, &mut c, &p).unwrap().vols;
        assert!(Arc::ptr_eq(&a[0], &b[0]) && !Arc::ptr_eq(&a[1], &b[1]));
        s.quality.voxel_scale *= 2.0;
        assert!(!Arc::ptr_eq(&a[0], &Scene::build(&s, &mut c, &p).unwrap().vols[0]));
    }

    /// A card that does not exist is not an error: the CPU renders the whole frame and says why.
    #[test]
    fn missing_gpu_falls_back_to_the_cpu() {
        for device in [Device::Both, Device::Gpu] {
            let mut s = small(Settings::default(), device);
            s.quality.gpu = "no such card".into();
            let (f, p) = frame(&s, 300);
            assert!(counts(&f).iter().all(|n| *n == 300));
            assert_eq!(p.gpu_samples.load(Ordering::Relaxed), 0);
            let e = p.gpu_error.lock().unwrap().clone();
            // With both devices a short render may end before the driver answers.
            assert!(e.is_some() || device == Device::Both);
        }
    }
}
