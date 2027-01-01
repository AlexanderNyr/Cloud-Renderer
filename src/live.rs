//! Fast approximate renderer for the realtime mode and quick videos: ray marching instead of path tracing.
//! Sunlight and skylight inside the clouds come from a coarse grid of optical depths, and multiple scattering
//! from a formula fitted to the path tracer. Runs on the CPU or on the GPU (`live.wgsl`) with the same result.
use crate::atmosphere::{Atmosphere, DirectionalLight, AIR};
use crate::environment::EnvironmentMap;
use crate::gpu::{self, scene_data, Gpu};
use crate::noise::lerp;
use crate::render::{Hdr, Scene};
use crate::rng::Rng;
use crate::settings::{Device, Environment, GroundKind, Projection, Quality};
use crate::volume::Volume;
use glam::{IVec3, Vec2, Vec3, Vec4};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;
use std::time::Instant;

/// Farther clouds are left out, m.
const FAR: f32 = 80_000.0;
/// Pixels per column of precomputed air.
const COL: usize = 12;
/// Below this transmittance a cloud is opaque.
const DARK: f32 = 0.02;

/// Optical depths around a volume: towards the Sun, up and down, and the mean density.
struct Grid {
    vol: Arc<Volume>,
    dims: IVec3,
    cell: f32,
    /// Extinction with the forward peak left out, 1/m.
    sigma: f32,
    data: Vec<Vec4>,
    moon: Option<Vec3>,
    /// Optical depth towards the Moon for every cell.
    moon_tau: Vec<f32>,
}

impl Grid {
    fn new(vol: &Arc<Volume>, sun: Vec3, moon: Option<Vec3>) -> Grid {
        let v = vol.clone();
        let dims = v.dims * 2;
        let (nx, ny, nz) = (dims.x as usize, dims.y as usize, dims.z as usize);
        let mut g = Grid {
            dims,
            cell: v.brick * 0.5,
            sigma: v.sigma * v.phase[1].sigma_scale,
            data: vec![Vec4::ZERO; nx * ny * nz],
            moon: None,
            moon_tau: vec![0.0; nx * ny * nz],
            vol: v,
        };
        let v = &g.vol;
        g.data.par_chunks_mut(nx * nz * 2).enumerate().for_each(|(by, slab)| {
            for bz in 0..nz / 2 {
                for bx in 0..nx / 2 {
                    for (k, d) in v.halves((by * (nz / 2) + bz) * (nx / 2) + bx).into_iter().enumerate() {
                        slab[((k >> 1 & 1) * nz + bz * 2 + (k >> 2)) * nx + bx * 2 + (k & 1)].w = d;
                    }
                }
            }
        });
        let k = g.sigma * g.cell;
        for i in 0..nx * nz {
            let mut sum = 0.0;
            for y in (0..ny).rev() {
                let c = &mut g.data[y * nx * nz + i];
                c.y = sum + 0.5 * c.w * k;
                sum += c.w * k;
            }
            for y in 0..ny {
                let c = &mut g.data[y * nx * nz + i];
                c.z = sum - c.y;
            }
        }
        g.light(sun);
        if let Some(direction) = moon {
            g.moon = Some(direction);
            g.light_moon(direction);
        }
        g
    }

    /// Optical depth towards a directional source for every cell.
    fn tau(&self, sun: Vec3) -> Vec<f32> {
        let (nx, nz) = (self.dims.x as usize, self.dims.z as usize);
        let top = self.dims.y as f32;
        let tau: Vec<f32> = (0..self.data.len())
            .into_par_iter()
            .map(|i| {
                let p = Vec3::new((i % nx) as f32, (i / nx / nz) as f32, (i / nx % nz) as f32) + 0.5;
                let (mut t, mut ds, mut sum) = (0.0, 1.0f32, 0.0);
                for _ in 0..64 {
                    let q = p + sun * (t + 0.5 * ds);
                    let out = !self.vol.repeat && (q.x < 0.0 || q.z < 0.0 || q.x > nx as f32 || q.z > nz as f32);
                    if q.y < 0.0 || q.y > top || out {
                        break;
                    }
                    // The first half cell from the middle of the own cell is counted as well.
                    sum += self.cell_at(q).w * ds;
                    t += ds;
                    ds *= 1.04;
                }
                sum * self.sigma * self.cell
            })
            .collect();
        tau
    }

    /// Optical depth towards the Sun for every cell.
    fn light(&mut self, sun: Vec3) {
        let tau = self.tau(sun);
        self.data.iter_mut().zip(tau).for_each(|(d, t)| d.x = t);
    }

    fn light_moon(&mut self, moon: Vec3) {
        self.moon_tau = self.tau(moon);
    }

    /// Interpolated value at a point in cells.
    #[inline(always)]
    fn cell_at(&self, q: Vec3) -> Vec4 {
        self.interpolate(q, false)
    }

    #[inline(always)]
    fn moon_cell_at(&self, q: Vec3) -> f32 {
        self.interpolate(q, true).x
    }

    fn interpolate(&self, q: Vec3, moon: bool) -> Vec4 {
        let q = q - 0.5;
        let i = q.floor();
        let f = q - i;
        let i = i.as_ivec3();
        let ax = |a: i32, n: i32| if self.vol.repeat { a.rem_euclid(n) } else { a.clamp(0, n - 1) } as usize;
        let (x0, x1) = (ax(i.x, self.dims.x), ax(i.x + 1, self.dims.x));
        let (z0, z1) = (ax(i.z, self.dims.z), ax(i.z + 1, self.dims.z));
        let y = |a: i32| a.clamp(0, self.dims.y - 1) as usize;
        let (nx, nz) = (self.dims.x as usize, self.dims.z as usize);
        let g = |x: usize, y: usize, z: usize| {
            let i = (y * nz + z) * nx + x;
            if moon { Vec4::new(self.moon_tau[i], 0.0, 0.0, 0.0) } else { self.data[i] }
        };
        let s = |y: usize| g(x0, y, z0).lerp(g(x1, y, z0), f.x).lerp(g(x0, y, z1).lerp(g(x1, y, z1), f.x), f.z);
        s(y(i.y)).lerp(s(y(i.y + 1)), f.y)
    }

    /// Optical depths from any point: to the Sun, up, down.
    fn depths(&self, p: Vec3, sun: Vec3) -> Vec3 {
        let q = (p - self.vol.origin) / self.cell;
        let hi = self.dims.as_vec3();
        let side = |q: Vec3| self.vol.repeat || q.x >= 0.0 && q.z >= 0.0 && q.x <= hi.x && q.z <= hi.z;
        if q.y >= 0.0 && q.y <= hi.y && side(q) {
            return self.cell_at(q).truncate();
        }
        // Outside the box: from the point where a ray enters it.
        let mut out = Vec3::ZERO;
        if let Some((t, _)) = self.cross(q, sun) {
            out.x = self.cell_at(q + sun * t).x;
        }
        if side(q) {
            if q.y < 0.0 {
                out.y = self.cell_at(Vec3::new(q.x, 0.0, q.z)).y;
            } else if q.y > hi.y {
                out.z = self.cell_at(Vec3::new(q.x, hi.y, q.z)).z;
            }
        }
        out
    }

    /// Optical depth towards the Moon, using the same grid interpolation as sunlight.
    fn moon_depth(&self, p: Vec3) -> f32 {
        let Some(sun) = self.moon else { return 0.0 };
        let q = (p - self.vol.origin) / self.cell;
        let hi = self.dims.as_vec3();
        let side = self.vol.repeat || q.x >= 0.0 && q.z >= 0.0 && q.x <= hi.x && q.z <= hi.z;
        if q.y >= 0.0 && q.y <= hi.y && side {
            return self.moon_cell_at(q);
        }
        self.cross(q, sun).map_or(0.0, |(t, _)| self.moon_cell_at(q + sun * t))
    }

    /// Where a ray enters and leaves the box, in cells.
    fn cross(&self, q: Vec3, d: Vec3) -> Option<(f32, f32)> {
        let hi = self.dims.as_vec3();
        let (mut a, mut b) = (0.0f32, 1e9f32);
        for i in 0..3 {
            if self.vol.repeat && i != 1 {
                continue;
            }
            let k = 1.0 / if d[i].abs() < 1e-6 { 1e-6 } else { d[i] };
            let (x, y) = (-q[i] * k, (hi[i] - q[i]) * k);
            a = a.max(x.min(y));
            b = b.min(x.max(y));
        }
        (a < b).then_some((a, b))
    }
}

/// What a frame needs besides the scene.
struct View {
    w: usize,
    h: usize,
    columns: (usize, usize),
    /// Transmittance and light of the air: `AIR + 1` points for every column.
    air: Vec<[Vec4; 2]>,
    jitter: Vec2,
    index: u32,
    /// Mean radiance of the upper and the lower half of the sky.
    up: Vec3,
    down: Vec3,
    /// Angle between neighboring pixels.
    spread: f32,
}

/// Light scattered towards the camera per unit of extinction; `t` holds the optical depths to the Sun, up and down.
#[inline(always)]
fn source(t: Vec3, phase: f32, sun: Vec3, up: Vec3, down: Vec3) -> Vec3 {
    // The constants are fitted to the path tracer, see the test `looks_like_the_path_tracer`.
    let thick = 1.0 - (-THICK * (t.x + t.y + t.z)).exp();
    let many = MANY.0 * thick / (4.0 * PI * (1.0 + MANY.1 * t.x));
    sun * (phase * (-t.x).exp() + many) + up * SKY.0 / (1.0 + SKY.1 * t.y) + down * SKY.0 / (1.0 + SKY.1 * t.z)
}
const MANY: (f32, f32) = (3.08, 0.36);
const SKY: (f32, f32) = (0.28, 0.0026);
const THICK: f32 = 0.24;

/// Approximate renderer's two-source version of `source`. The multiple
/// scattering fit is the same as for sunlight, with the Moon's own optical depth.
#[inline(always)]
fn source_with_moon(
    t: Vec3,
    moon_t: f32,
    phase: f32,
    moon_phase: f32,
    sun: Vec3,
    moon: Vec3,
    up: Vec3,
    down: Vec3,
) -> Vec3 {
    let mut out = source(t, phase, sun, up, down);
    let thick = 1.0 - (-THICK * (moon_t + t.y + t.z)).exp();
    let many = MANY.0 * thick / (4.0 * PI * (1.0 + MANY.1 * moon_t));
    out += moon * (moon_phase * (-moon_t).exp() + many);
    out
}

fn noise(x: u32, y: u32, i: u32) -> f32 {
    let mut h = x.wrapping_mul(0x8DA6_B343) ^ y.wrapping_mul(0xD816_3841) ^ i.wrapping_mul(0xCB1A_B31F);
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB_352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846C_A68B);
    ((h ^ (h >> 16)) >> 8) as f32 / 16777216.0
}

struct Card {
    gpu: Arc<Gpu>,
    vols: Vec<Arc<Volume>>,
    sun: Vec3,
    moon: Option<Vec3>,
    air: Option<Arc<Atmosphere>>,
    environment: (Environment, Option<Arc<EnvironmentMap>>),
    heap: Option<wgpu::Buffer>,
    light: Option<wgpu::Buffer>,
}

/// Keeps what does not change between frames.
#[derive(Default)]
pub struct Live {
    grids: Vec<Grid>,
    sun: Vec3,
    moon: Option<Vec3>,
    sky: Option<(Arc<Atmosphere>, Vec3, Vec3)>,
    /// Configuration and identity of the loaded map, used to invalidate the
    /// precomputed realtime sky when an HDRI changes.
    environment: (Environment, Option<Arc<EnvironmentMap>>),
    card: Option<Card>,
    /// Share of the rows given to the CPU when both work.
    share: Option<f32>,
    last: f32,
    /// Why the GPU was given up.
    pub error: Option<String>,
}

impl Live {
    fn prepare(&mut self, sc: &Scene, index: u32) -> View {
        let env_same = self.environment.0 == sc.s.environment
            && match (&self.environment.1, &sc.environment) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
        self.environment = (sc.s.environment.clone(), sc.environment.clone());
        if !env_same {
            self.sky = None;
        }
        let sun = sc.atm.sun_dir;
        let moon = sc.moon_light().map(|light| light.direction);
        let same = self.grids.len() == sc.vols.len() && self.grids.iter().zip(&sc.vols).all(|(g, v)| Arc::ptr_eq(&g.vol, v));
        if !same {
            self.grids = sc.vols.iter().map(|v| Grid::new(v, sun, moon)).collect();
        } else if self.sun != sun || self.moon != moon {
            self.grids.iter_mut().for_each(|g| {
                g.light(sun);
                g.moon = moon;
                if let Some(direction) = moon {
                    g.light_moon(direction);
                } else {
                    g.moon_tau.fill(0.0);
                }
            });
        }
        self.sun = sun;
        self.moon = moon;
        if !self.sky.as_ref().is_some_and(|s| Arc::ptr_eq(&s.0, &sc.atm)) {
            let mean = |s: f32| {
                let n = 256;
                (0..n)
                    .map(|i| {
                        let y = (i as f32 + 0.5) / n as f32;
                        let (r, a) = ((1.0 - y * y).sqrt(), i as f32 * 2.399_963);
                        sc.environment_mean(Vec3::new(r * a.cos(), y * s, r * a.sin()))
                    })
                    .sum::<Vec3>()
                    / n as f32
            };
            self.sky = Some((sc.atm.clone(), mean(1.0), mean(-1.0)));
        }
        let (_, up, down) = self.sky.as_ref().unwrap();
        let (w, h) = (sc.s.quality.width as usize, sc.s.quality.height as usize);
        let columns = (w.div_ceil(COL) + 1, h.div_ceil(COL) + 1);
        let air = (0..columns.0 * columns.1)
            .into_par_iter()
            .flat_map_iter(|i| {
                let (x, y) = ((i % columns.0 * COL) as f32, (i / columns.0 * COL) as f32);
                let d = sc.camera_ray(x, y).unwrap_or(sc.basis.z_axis);
                let atmosphere_d = sc.atmosphere_direction(sc.pos, d);
                let atmosphere_sun = sc.atmosphere_direction(sc.pos, sc.atm.sun_dir);
                let atmosphere_moon = sc.moon_light().map(|mut light| {
                    light.direction = sc.atmosphere_direction(sc.pos, light.direction);
                    light
                });
                let o = sc.pos - sc.drift_vector();
                let god = sc.s.atmosphere.god_rays;
                let lit = |km: f32| {
                    if god && km * 1000.0 < FAR {
                        (-self.depths(o + d * (km * 1000.0)).x).exp()
                    } else {
                        1.0
                    }
                };
                let moon_lit = |km: f32| {
                    if god && km * 1000.0 < FAR {
                        (-self.moon_depth(o + d * (km * 1000.0))).exp()
                    } else {
                        1.0
                    }
                };
                sc.atm
                    .column_with_lights_dirs(
                        sc.height_km(sc.pos),
                        atmosphere_d,
                        atmosphere_sun,
                        Some((sc.pos, d)),
                        lit,
                        atmosphere_moon,
                        moon_lit,
                    )
                    .map(|(t, l)| [t.extend(0.0), l.extend(0.0)])
            })
            .collect();
        let angle = match sc.s.camera.projection {
            Projection::Perspective => sc.s.camera.fov.to_radians(),
            Projection::Fisheye => PI,
            Projection::Panorama => TAU,
        };
        // The first frame looks through the pixel centers, the following ones around them.
        let k = index as f32;
        let jitter = if index == 0 { Vec2::splat(0.5) } else { Vec2::new((0.5 + k * 0.754_877_7).fract(), (0.5 + k * 0.569_840_3).fract()) };
        View { w, h, columns, air, jitter, index, up: *up, down: *down, spread: angle / w as f32 }
    }

    /// One frame of the scene. Frames of a still view with a growing `index` differ slightly: their average is
    /// smooth. With a GPU, it takes the lower part of the frame, and the CPU the upper one if `both`.
    /// A failure of the GPU is remembered in `error`; from then on the CPU works alone.
    pub fn frame(&mut self, sc: &Scene, index: u32, gpu: Option<&Arc<Gpu>>, both: bool) -> Vec<Vec4> {
        let v = self.prepare(sc, index);
        let gpu = gpu.filter(|_| self.error.is_none());
        let share = match gpu {
            None => 1.0,
            Some(_) if both => *self.share.get_or_insert(0.5),
            Some(_) => 0.0,
        };
        let cut = (v.h as f32 * share).round() as usize;
        self.last = share;
        let mut card = self.card.take();
        let (mut out, low, tc, tg) = std::thread::scope(|scope| {
            let low = (cut < v.h).then(|| {
                let (this, v, card, g) = (&*self, &v, &mut card, gpu.unwrap());
                scope.spawn(move || {
                    crate::gpu::raise_priority();
                    let t = Instant::now();
                    (this.on_gpu(sc, v, g, card, cut), t.elapsed().as_secs_f32())
                })
            });
            let t = Instant::now();
            let up = self.on_cpu(sc, &v, 0..cut);
            let tc = t.elapsed().as_secs_f32();
            let (low, tg) = low.map_or((Ok(vec![]), 0.0), |j| j.join().unwrap_or((Err("the graphics driver failed".into()), 0.0)));
            (up, low, tc, tg)
        });
        match low {
            Ok(l) => {
                out.extend(l);
                self.card = card;
                if both && cut > 0 && cut < v.h {
                    // Both should finish together. A device that would do next to nothing only gets in the way.
                    let (rc, rg) = (cut as f32 / tc.max(1e-5), (v.h - cut) as f32 / tg.max(1e-5));
                    let k = lerp(share, rc / (rc + rg), 0.3);
                    self.share = Some(if k < 0.05 { 0.0 } else if k > 0.95 { 1.0 } else { k });
                }
            }
            Err(e) => {
                self.error = Some(e);
                self.last = 1.0;
                out.extend(self.on_cpu(sc, &v, cut..v.h));
            }
        }
        out
    }

    /// Part of the work done by the CPU in the last frame, 0..1.
    pub fn cpu_share(&self) -> f32 {
        self.last
    }

    fn on_cpu(&self, sc: &Scene, v: &View, rows: std::ops::Range<usize>) -> Vec<Vec4> {
        let mut out = vec![Vec4::ZERO; v.w * rows.len()];
        out.par_chunks_mut(v.w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = self.pixel(sc, v, x, y + rows.start);
            }
        });
        out
    }

    fn air(&self, v: &View, x: f32, y: f32, km: f32) -> (Vec3, Vec3) {
        let (cx, cy) = ((x / COL as f32).min(v.columns.0 as f32 - 1.001), (y / COL as f32).min(v.columns.1 as f32 - 1.001));
        let (xi, yi) = (cx as usize, cy as usize);
        let (fx, fy) = (cx - xi as f32, cy - yi as f32);
        let k = Atmosphere::air_at(km);
        let (ki, fk) = (k as usize, k.fract());
        let mut r = [Vec4::ZERO; 2];
        for (i, w) in [(0, (1.0 - fx) * (1.0 - fy)), (1, fx * (1.0 - fy)), (v.columns.0, (1.0 - fx) * fy), (v.columns.0 + 1, fx * fy)] {
            let at = (yi * v.columns.0 + xi + i) * (AIR + 1) + ki;
            for (j, r) in r.iter_mut().enumerate() {
                *r += v.air[at][j].lerp(v.air[at + 1][j], fk) * w;
            }
        }
        (r[0].truncate(), r[1].truncate())
    }

    fn depths(&self, p: Vec3) -> Vec3 {
        // Only the first 8 grids are marched (see `pixel` and `live.wgsl`
        // `F.count`), so their shadows must come from the same 8 grids.
        self.grids.iter().take(8).map(|g| g.depths(p, self.sun)).sum()
    }

    fn moon_depth(&self, p: Vec3) -> f32 {
        self.grids.iter().take(8).map(|g| g.moon_depth(p)).sum()
    }

    fn pixel(&self, sc: &Scene, v: &View, x: usize, y: usize) -> Vec4 {
        let (px, py) = (x as f32 + v.jitter.x, y as f32 + v.jitter.y);
        let mut rng = Rng::new((y * v.w + x) as u64 + 1, (v.index as u64) ^ 0xD06F);
        let Some((camera_o, d)) = sc.camera_ray_lens(px, py, &mut rng) else { return Vec4::ZERO };
        let far = sc.max_dist.min(FAR);
        // `ground_hit` and `end` are both in meters.  Kilometers are used
        // only at the atmospheric lookup boundary below.
        let land = sc.earth.ground_hit(camera_o, d);
        let end = land.unwrap_or(far).min(far);
        let o = camera_o - sc.drift_vector();
        let jit = noise(x as u32, y as u32, v.index);

        // Clouds: light, transmittance and the mean distance of every volume.
        let mut parts = [(f32::MAX, Vec3::ZERO, 1.0f32); 8];
        let count = self.grids.len().min(8);
        for (g, part) in self.grids.iter().zip(&mut parts) {
            let vol = &g.vol;
            let phase = vol.phase[1].eval(d.dot(self.sun));
            let moon_light = sc.moon_light();
            let moon_dir = moon_light.map(|light| light.direction);
            let moon_phase = moon_dir.map(|direction| vol.phase[1].eval(d.dot(direction)));
            let (mut tr, mut l, mut at, mut sun) = (1.0f32, Vec3::ZERO, 0.0f32, None);
            let mut steps = 0;
            vol.walk(o, d, 0.0, end, |b, c, ta, tb| {
                let ds = vol.voxel.max(ta * v.spread * 1.5);
                let mut k = (ta / ds - jit).ceil();
                loop {
                    let t = (k + jit) * ds;
                    if t >= tb {
                        return false;
                    }
                    k += 1.0;
                    let p = o + d * t;
                    let den = vol.density(b, c, p);
                    if den < 0.004 {
                        continue;
                    }
                    steps += 1;
                    let e = *sun.get_or_insert_with(|| sc.sun_at(p));
                    let moon_e = moon_light.map_or(Vec3::ZERO, |light| sc.light_at(p, &light));
                    // Small details near the point, the rest from the grid.
                    let near = g.cell * 0.9;
                    let fine: f32 = [0.12, 0.42, 0.8].iter().map(|k| vol.at(p + self.sun * (near * k))).zip([0.25, 0.35, 0.4]).map(|(a, b)| a * b).sum();
                    let mut dep = self.depths(p);
                    let far = self.depths(p + self.sun * near).x;
                    dep.x = far + fine * g.sigma * near;
                    let moon_dep = moon_dir.map_or(0.0, |direction| {
                        let fine: f32 = [0.12, 0.42, 0.8].iter().map(|k| vol.at(p + direction * (near * k))).zip([0.25, 0.35, 0.4]).map(|(a, b)| a * b).sum();
                        self.moon_depth(p + direction * near) + fine * g.sigma * near
                    });
                    let s = if let (Some(_), Some(mp)) = (moon_light, moon_phase) {
                        source_with_moon(dep, moon_dep, phase, mp, e, moon_e, v.up, v.down)
                    } else {
                        source(dep, phase, e, v.up, v.down)
                    } * vol.albedo;
                    let q = 1.0 - (-g.sigma * den * ds).exp();
                    l += s * (tr * q);
                    at += t * (tr * q);
                    tr *= 1.0 - q;
                    if tr < DARK || steps > 400 {
                        return true;
                    }
                }
            });
            if tr < DARK {
                // The rest of the ray would add about as much.
                let k = 1.0 / (1.0 - tr);
                (l, at, tr) = (l * k, at * k, 0.0);
            }
            if tr < 1.0 {
                *part = (at / (1.0 - tr), l, tr);
            }
        }
        let parts = &mut parts[..count];
        parts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let (mut l, mut tr) = (Vec3::ZERO, 1.0);
        for (t, c, k) in parts.iter().filter(|p| p.0 < f32::MAX) {
            let (ta, la) = self.air(v, px, py, t * 1e-3);
            l += (*c * ta + la * (1.0 - k)) * tr;
            tr *= k;
        }
        if sc.s.quality.transparent {
            return l.extend(1.0 - tr);
        }
        if tr > 0.0 {
            let (ta, la) = self.air(v, px, py, land.map_or(1200.0, |t| t * 1e-3));
            match land {
                Some(t) => {
                    let back = ta * self.ground(sc, v, camera_o, d, t);
                    l += (back + la) * tr;
                }
                None if sc.hdri_background() => {
                    l += (ta * sc.hdri_sample(d) + la) * tr;
                }
                None => {
                    let back = ta * sc.celestial(d);
                    l += (back + la) * tr;
                }
            }
        }
        l.extend(1.0)
    }

    /// Clouds in the water: a rough march through the grids. Returns light and transmittance.
    fn mirror(&self, v: &View, p: Vec3, d: Vec3, e: Vec3, moon_light: Option<DirectionalLight>, moon_e: Vec3) -> (Vec3, f32) {
        let (mut l, mut tr) = (Vec3::ZERO, 1.0f32);
        for g in &self.grids {
            let q = (p - g.vol.origin) / g.cell;
            let Some((a, b)) = g.cross(q, d) else { continue };
            let ds = ((b - a) / 12.0).clamp(1.0, 6.0);
            let phase = g.vol.phase[1].eval(d.dot(self.sun));
            let moon_phase = moon_light.map(|light| g.vol.phase[1].eval(d.dot(light.direction)));
            for k in 0..12 {
                let t = a + (k as f32 + 0.5) * ds;
                if t > b {
                    break;
                }
                let c = g.cell_at(q + d * t);
                let k = 1.0 - (-c.w * g.sigma * g.cell * ds).exp();
                let src = if let (Some(_), Some(mp)) = (moon_light, moon_phase) {
                    source_with_moon(c.truncate(), g.moon_depth(p + d * (t * g.cell)), phase, mp, e, moon_e, v.up, v.down)
                } else {
                    source(c.truncate(), phase, e, v.up, v.down)
                };
                l += src * (tr * k);
                tr *= 1.0 - k;
            }
        }
        (l, tr)
    }

    fn ground(&self, sc: &Scene, v: &View, origin: Vec3, d: Vec3, dist: f32) -> Vec3 {
        let mut p = origin + d * dist;
        p.y = sc.earth.terrain_surface_y(p.x as f64, p.z as f64) as f32 + 0.5;
        let dep = self.depths(p - sc.drift_vector());
        let sun = self.sun;
        let normal = if sc.earth.terrain {
            sc.earth.normal_terrain(p)
        } else {
            sc.earth.normal(p)
        };
        let sun_cos = sc.earth.zenith_cos(p, sun);
        let e = if sun_cos > 0.0 { sc.sun_at(p) } else { Vec3::ZERO };
        let lit = (-dep.x).exp();
        // In the shadow of a cloud there is still the light that came through it and from its neighbors.
        let mut day = e * (sun_cos.max(0.0) / PI * (lit + 0.25 * (1.0 - lit) / (1.0 + 0.05 * dep.x)));
        let moon_light = sc.moon_light();
        let moon_dir = moon_light.map_or(Vec3::ZERO, |light| light.direction);
        let moon_cos = sc.earth.zenith_cos(p, moon_dir);
        let moon_e = moon_light.map_or(Vec3::ZERO, |light| sc.light_at(p, &light));
        let moon_lit = (-self.moon_depth(p - sc.drift_vector())).exp();
        let moon_t = self.moon_depth(p - sc.drift_vector());
        day += moon_e * (moon_cos.max(0.0) / PI * (moon_lit + 0.25 * (1.0 - moon_lit) / (1.0 + 0.05 * moon_t)));
        let sky = v.up / (1.0 + 0.02 * dep.y);
        let g = &sc.s.ground;
        // With real terrain, seas, lakes and rivers are water where they
        // actually are, even in Land mode (same rule as render.rs).
        let water = g.kind == GroundKind::Ocean
            || (sc.earth.terrain
                && {
                    let (lat, lon) = sc.earth.lat_lon(p.x as f64, p.z as f64);
                    crate::terrain::is_water(lat, lon) || crate::terrain::is_river(lat, lon)
                });
        if !water {
            return sc.ground_albedo(p, dist) * (day + sky);
        }
        let mut s2 = (0.003 + 0.00512 * g.wind) * 0.5;
        let (mut sx, mut sz) = (0.0, 0.0);
        let foot = dist * v.spread / (-d.dot(normal)).max(0.02);
        for (i, (size, share)) in WAVES.iter().enumerate() {
            let seen = 1.0 - crate::noise::smoothstep(size * 0.15, size * 0.6, foot);
            if seen <= 0.0 {
                continue;
            }
            let share = share * g.waves.min(1.2);
            let a = (s2 * share).sqrt() * seen * 3.6;
            sx += sc.noise.perlin(p, *size, 50 + i as u32) * a;
            sz += sc.noise.perlin(p, *size, 70 + i as u32) * a;
            s2 *= 1.0 - share * seen * seen * 0.8;
        }
        let (tx, tz) = sc.earth.surface_tangents(p);
        let n = (normal - tx * sx - tz * sz).normalize();
        let fresnel = |c: f32| 0.02 + 0.98 * (1.0 - c).powi(5);
        let c = (-d.dot(n)).max(0.02);
        let mut r = d + n * (2.0 * c);
        // Waves too small to see still turn the reflection upwards, relative
        // to the curved surface normal rather than a flat tangent basis.
        if r.dot(normal) < 0.0 {
            r -= normal * (2.0 * r.dot(normal));
        }
        r += normal * (s2.sqrt() * 0.7);
        let f = fresnel(c) / (1.0 + 6.0 * s2.sqrt());
        let water = Vec3::from(g.water_color);
        let r = r.normalize();
        let (cloud, through) = self.mirror(v, p - sc.drift_vector(), r, e, moon_light, moon_e);
        let mut l = (sc.env_at(p, r) * through + cloud) * f + water * (sky + day) * (1.0 - f);
        let hv = (sun - d).normalize();
        if hv.dot(normal) > 0.05 {
            let hv_up = hv.dot(normal);
            let (hx, hz) = (-hv.dot(tx) / hv_up - sx, -hv.dot(tz) / hv_up - sz);
            let pd = (-(hx * hx + hz * hz) / (2.0 * s2)).exp() / (TAU * s2);
            l += e * (lit * fresnel(hv.dot(sun).max(0.0)) * pd / (4.0 * hv_up.powi(4) * (-d.dot(normal)).max(0.03)));
        }
        if let Some(light) = moon_light {
            let hv = (light.direction - d).normalize();
            if hv.dot(normal) > 0.05 && moon_lit > 0.0 {
                let hv_up = hv.dot(normal);
                let (hx, hz) = (-hv.dot(tx) / hv_up - sx, -hv.dot(tz) / hv_up - sz);
                let pd = (-(hx * hx + hz * hz) / (2.0 * s2)).exp() / (TAU * s2);
                l += moon_e * (moon_lit * fresnel(hv.dot(light.direction).max(0.0)) * pd / (4.0 * hv_up.powi(4) * (-d.dot(normal)).max(0.03)));
            }
        }
        l
    }

    fn on_gpu(&self, sc: &Scene, v: &View, gpu: &Arc<Gpu>, card: &mut Option<Card>, first: usize) -> Result<Vec<Vec4>, String> {
        use wgpu::BufferUsages as U;
        let pipe = gpu.live()?;
        let (dev, queue) = gpu.device();
        if !card.as_ref().is_some_and(|c| Arc::ptr_eq(&c.gpu, gpu)) {
            *card = Some(Card { gpu: gpu.clone(), vols: vec![], sun: Vec3::ZERO, moon: None, air: None, environment: Default::default(), heap: None, light: None });
        }
        let card = card.as_mut().unwrap();
        let (params, heap) = scene_data(sc);
        let same = card.vols.len() == sc.vols.len() && card.vols.iter().zip(&sc.vols).all(|(a, b)| Arc::ptr_eq(a, b));
        if !same || card.light.is_none() || card.sun != self.sun || card.moon != self.moon {
            let mut all = Vec::new();
            for g in &self.grids {
                all.extend(g.data.iter().copied());
                all.extend(g.moon_tau.iter().map(|t| Vec4::new(*t, 0.0, 0.0, 0.0)));
            }
            let bytes: Vec<f32> = all.iter().flat_map(|c| c.to_array()).chain([0.0; 4]).collect();
            card.light = Some(gpu.storage("light", bytemuck::cast_slice(&bytes))?);
            card.sun = self.sun;
            card.moon = self.moon;
        }
        let env_same = card.environment.0 == sc.s.environment
            && match (&card.environment.1, &sc.environment) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            };
        if !same || !card.air.as_ref().is_some_and(|a| Arc::ptr_eq(a, &sc.atm)) || !env_same {
            card.heap = Some(gpu.storage("tables", bytemuck::cast_slice(&heap))?);
            card.air = Some(sc.atm.clone());
            card.environment = (sc.s.environment.clone(), sc.environment.clone());
        }
        card.vols = sc.vols.clone();
        let vox = gpu.voxels(&sc.vols)?;

        // See `Frame` in the shader.
        let mut f: Vec<f32> = vec![v.w as f32, v.h as f32, v.jitter.x, v.jitter.y];
        f.extend([v.columns.0 as f32, v.columns.1 as f32, v.spread, sc.max_dist.min(FAR)]);
        f.extend(v.up.extend(f32::from_bits(v.index)).to_array());
        f.extend(v.down.extend(self.grids.len().min(8) as f32).to_array());
        let mut at = 0;
        for i in 0..8 {
            let g = self.grids.get(i);
            let count = g.map_or(0, |g| g.data.len() as u32);
            f.extend(g.map_or([0.0; 4], |g| [g.dims.x as f32, g.dims.y as f32, g.dims.z as f32, g.cell]));
            f.extend([f32::from_bits(at), g.map_or(0.0, |g| g.sigma), f32::from_bits(at + count), 0.0]);
            at += count * 2;
        }
        f.extend(v.air.iter().flatten().flat_map(|c| c.to_array()));
        let frame = gpu.storage("frame", bytemuck::cast_slice(&f))?;
        let params = gpu.storage("parameters", &params)?;
        let sky = gpu.storage("sky", &crate::gpu::sky_data(sc))?;
        // Only the size is used here, for `camera_ray`.
        let mut job = [0u32; 24];
        (job[20], job[21]) = (v.w as u32, v.h as u32);
        let job = gpu.storage("job", bytemuck::cast_slice(&job))?;
        let (whole, size) = ((v.w * v.h * 16) as u64, (v.w * (v.h - first) * 16) as u64);
        let out = gpu.buffer("picture", whole, U::STORAGE | U::COPY_SRC)?;
        let back = gpu.buffer("picture back", size, U::MAP_READ | U::COPY_DST)?;
        let (heap, light) = (card.heap.as_ref().unwrap(), card.light.as_ref().unwrap());
        let all = [(0, &params), (1, heap), (2, &vox), (3, &job), (8, &frame), (9, light), (10, &out), (11, &sky)];
        let entries: Vec<_> =
            all.iter().map(|(i, b)| wgpu::BindGroupEntry { binding: *i, resource: b.as_entire_binding() }).collect();
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        // In strips, so that a slow card does not hold up the desktop or upset the watchdog of the driver.
        let strips = (v.w * (v.h - first)).div_ceil(1 << 17) as u32;
        let rows = ((v.h - first) as u32).div_ceil(8);
        for s in 0..strips {
            let (a, b) = (rows * s / strips, rows * (s + 1) / strips);
            queue.write_buffer(&job, 88, bytemuck::bytes_of(&(a * 8 + first as u32)));
            let mut e = dev.create_command_encoder(&Default::default());
            {
                let mut c = e.begin_compute_pass(&Default::default());
                c.set_pipeline(pipe);
                c.set_bind_group(0, &bind, &[]);
                c.dispatch_workgroups((v.w as u32).div_ceil(8), b - a, 1);
            }
            if s + 1 == strips {
                e.copy_buffer_to_buffer(&out, whole - size, &back, 0, size);
            }
            queue.submit([e.finish()]);
        }
        gpu.check()?;
        gpu.read(&back, size, |b| bytemuck::pod_collect_to_vec::<u8, f32>(b).chunks_exact(4).map(Vec4::from_slice).collect())
    }
}

/// Wave sizes, m, and their shares of the slope variance, as in the path tracer.
const WAVES: [(f32, f32); 5] = [(70.0, 0.16), (24.0, 0.18), (8.0, 0.2), (2.6, 0.2), (0.9, 0.16)];

/// Average of several frames.
#[derive(Default)]
pub struct Sum {
    pub w: usize,
    pub h: usize,
    pub n: u32,
    sum: Vec<Vec4>,
}
impl Sum {
    pub fn add(&mut self, w: usize, h: usize, f: Vec<Vec4>) {
        if (self.w, self.h, self.n > 0) == (w, h, true) {
            self.sum.iter_mut().zip(f).for_each(|(a, b)| *a += b);
            self.n += 1;
        } else {
            *self = Sum { w, h, n: 1, sum: f };
        }
    }
    pub fn picture(&self) -> Hdr {
        let k = 1.0 / self.n.max(1) as f32;
        Hdr {
            w: self.w,
            h: self.h,
            rgb: self.sum.iter().map(|c| c.truncate() * k).collect(),
            alpha: self.sum.iter().map(|c| c.w * k).collect(),
            var: vec![0.0; self.sum.len()],
        }
    }
}

/// The GPU for `Live`: `None` while the driver compiles the shader, or if the CPU was asked for.
pub fn card(q: &Quality) -> Result<Option<Arc<Gpu>>, String> {
    if q.device == Device::Cpu {
        return Ok(None);
    }
    match gpu::get(&q.gpu) {
        gpu::State::Ready(g) => match Gpu::live_ready(&g) {
            Some(Ok(())) => Ok(Some(g)),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        },
        gpu::State::Failed(e) => Err(e),
        gpu::State::Starting => Ok(None),
    }
}

/// Brightness for the next frame of a moving picture: follows the wanted one slowly, as an eye does.
pub fn adapt(old: Option<f32>, want: f32, seconds: f32) -> f32 {
    match old {
        Some(o) if o > 0.0 && want > 0.0 => lerp(o.ln(), want.ln(), 1.0 - (-seconds / 0.7).exp()).exp(),
        _ => want,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{lum, render, Cache, Film, Progress};
    use crate::settings::*;

    fn small(mut s: Settings, w: u32, h: u32) -> Settings {
        let q = &mut s.quality;
        (q.width, q.height, q.voxel_scale, q.noise_threshold, q.device) = (w, h, 0.15, 0.0, Device::Cpu);
        s.sun.show_disk = false;
        s
    }
    fn average(sc: &Scene, n: u32) -> Hdr {
        let (mut l, mut sum) = (Live::default(), Sum::default());
        for i in 0..n {
            sum.add(sc.s.quality.width as usize, sc.s.quality.height as usize, l.frame(sc, i, None, false));
        }
        sum.picture()
    }

    /// The fast picture is an approximation, but it must stay close to the exact one in every scene.
    #[test]
    fn looks_like_the_path_tracer() {
        for (name, _, s) in presets() {
            let mut s = small(s, 40, 24);
            s.quality.voxel_scale = std::env::var("VS").map_or(0.35, |v| v.parse().unwrap());
            let sc = Scene::build(&s, &mut Cache::default(), &Progress::default()).unwrap();
            let film = Film::new(40, 24);
            render(&sc, &film, &Progress::default(), 128);
            let (a, b) = (film.snapshot(), average(&sc, 16));
            let (mut e, mut n) = (0.0, 0.0);
            let mean = |h: &Hdr| h.rgb.iter().map(|c| lum(*c)).sum::<f32>() / 960.0;
            // Blocks of 4x4, in units of the mean brightness.
            for i in 0..60 {
                let m = |h: &Hdr| (0..16).map(|k| lum(h.rgb[(i / 10 * 4 + k / 4) * 40 + i % 10 * 4 + k % 4])).sum::<f32>() / 16.0;
                e += (m(&a) - m(&b)).abs();
                n += m(&a);
            }
            eprintln!("{name:12} exact {:.4} fast {:.4} ratio {:.2} difference {:.0}%", mean(&a), mean(&b), mean(&b) / mean(&a), 100.0 * e / n);
            let r = mean(&b) / mean(&a);
            if std::env::var_os("VS").is_some() { continue; }
            assert!((0.65..1.4).contains(&r) && e / n < 0.45, "{name}: ratio {r}, difference {}", e / n);
        }
    }

    /// The shader is a port: the same picture to the last visible digit, also when both devices share a frame.
    #[test]
    fn gpu_gives_the_same_picture() {
        std::env::set_var("CLOUD_RENDER_SOFTWARE_GPU", "1");
        if gpu::names().is_empty() {
            assert!(std::env::var_os("CLOUD_RENDER_REQUIRE_GPU").is_none(), "no Vulkan device");
            return;
        }
        let g = loop {
            match card(&Quality { device: Device::Gpu, ..Default::default() }).unwrap() {
                Some(g) => break g,
                None => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        };
        for (name, _, s) in presets() {
            let mut s = small(s, 90, 50);
            match name {
                "cirrus" => s.camera.projection = Projection::Panorama,
                "fog" => s.camera.projection = Projection::Fisheye,
                "silver" => s.quality.transparent = true,
                _ => {}
            }
            let mut sc = Scene::build(&s, &mut Cache::default(), &Progress::default()).unwrap();
            sc.drift = Vec3::new(130.0, 0.0, -70.0);
            let a = Live::default().frame(&sc, 3, None, false);
            for both in [false, true] {
                let mut l = Live::default();
                let b = l.frame(&sc, 3, Some(&g), both);
                assert_eq!((l.error.clone(), b.len()), (None, a.len()));
                let mean = a.iter().map(|c| c.length()).sum::<f32>() / a.len() as f32;
                // Rounding may move a step of the march across the edge of a brick, so single pixels may differ.
                let off = a.iter().zip(&b).filter(|(a, b)| !((**a - **b).abs().max_element() < 0.03 * mean + 0.02 * a.max_element())).count();
                let diff = a.iter().zip(&b).map(|(a, b)| (*a - *b).length()).sum::<f32>() / a.len() as f32 / mean;
                eprintln!("{name:12} both {both}: {off} pixels differ, mean difference {:.5}%, identical {}", 100.0 * diff, a.iter().zip(&b).filter(|(a, b)| a == b).count());
                assert!(off < a.len() / 50 && diff < 0.01, "{name}");
            }
        }
    }

    #[test]
    #[ignore]
    fn speed() {
        for (name, _, s) in presets() {
            let mut s = small(s, 480, 270);
            s.quality.voxel_scale = 0.35;
            let mut c = Cache::default();
            c.quick = true;
            let mut l = Live::default();
            let sc = Scene::build(&s, &mut c, &Progress::default()).unwrap();
            let t = Instant::now();
            l.prepare(&sc, 0);
            let a = t.elapsed();
            s.camera.yaw += 1.0;
            let t = Instant::now();
            let sc = Scene::build(&s, &mut c, &Progress::default()).unwrap();
            let b = t.elapsed();
            let t = Instant::now();
            let v = l.prepare(&sc, 0);
            let p = t.elapsed();
            let t = Instant::now();
            l.on_cpu(&sc, &v, 0..270);
            let d = t.elapsed();
            let t = Instant::now();
            s.sun.elevation += 1.0;
            let sc = Scene::build(&s, &mut c, &Progress::default()).unwrap();
            let e = t.elapsed();
            let t = Instant::now();
            l.prepare(&sc, 0);
            eprintln!("{name:12} first {a:.1?} scene {b:.1?} prepare {p:.1?} pixels {d:.1?} | sun: scene {e:.1?} prepare {:.1?}", t.elapsed());
            let mut h = Sum::default();
            h.add(480, 270, l.frame(&sc, 0, None, false));
            let t = Instant::now();
            let h = h.picture();
            let c = crate::post::develop(&h, &s.post);
            crate::video::bytes(&c);
            eprintln!("  develop {:.1?}", t.elapsed());
        }
    }

    /// Moving the clouds with the wind is the same as moving the camera against it.
    #[test]
    fn drift_moves_the_clouds() {
        let mut s = small(Settings::default(), 32, 20);
        // With real terrain the ground is anchored to the Earth, so
        // drifting clouds and moving the camera are no longer equivalent.
        // This test checks cloud drift only, on the smooth reference surface.
        s.ground.terrain = false;
        let mut c = Cache::default();
        let mut sc = Scene::build(&s, &mut c, &Progress::default()).unwrap();
        sc.drift = Vec3::new(400.0, 0.0, 250.0);
        let a = Live::default().frame(&sc, 0, None, false);
        (s.camera.x, s.camera.z) = (s.camera.x - 400.0, s.camera.z - 250.0);
        let sc = Scene::build(&s, &mut c, &Progress::default()).unwrap();
        let b = Live::default().frame(&sc, 0, None, false);
        assert!(a.iter().zip(&b).all(|(a, b)| (*a - *b).abs().max_element() < 0.02 * a.max_element().max(0.1)));
    }

    #[test]
    fn brightness_follows_smoothly() {
        assert_eq!(adapt(None, 2.0, 0.1), 2.0);
        let mut e = 1.0;
        for _ in 0..100 {
            let n = adapt(Some(e), 4.0, 0.04);
            assert!(n > e && n < 4.0);
            e = n;
        }
        assert!(e > 3.9);
    }
}
