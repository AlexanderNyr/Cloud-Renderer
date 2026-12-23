//! Sparse voxel grid: bricks of 8³ cells (9³ nodes), each with its own majorant.
use crate::noise::Field;
use crate::phase::Phase;
use crate::rng::Rng;
use crate::settings::CloudLayer;
use crate::shapes::{Prim, Shape};
use glam::{IVec3, Vec3};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const B: usize = 8;
const N: usize = B + 1;
const N3: usize = N * N * N;
const EMPTY: u32 = u32::MAX;
pub(crate) const DT: usize = 64;

pub struct Volume {
    pub(crate) origin: Vec3,
    pub(crate) dims: IVec3,
    pub(crate) voxel: f32,
    pub(crate) brick: f32,
    pub(crate) repeat: bool,
    pub(crate) index: Vec<u32>,
    pub(crate) maxd: Vec<f32>,
    pub(crate) data: Vec<u8>,
    pub(crate) detail: Vec<u8>,
    pub(crate) detail_scale: f32,
    pub(crate) detail_k: f32,
    pub sigma: f32,
    pub albedo: f32,
    /// [exact, without the forward peak, diffuse]
    pub phase: [Phase; 3],
    pub mid_alt: f32,
}

impl Volume {
    /// `None` if the render was cancelled.
    pub fn bake(l: &CloudLayer, voxel_scale: f32, cancel: &AtomicBool, progress: &AtomicUsize) -> Option<Volume> {
        let shape = Shape::new(l);
        let vox = ((l.voxels as f32 * voxel_scale) as usize).clamp(32, 8192);
        let longest = if shape.repeat { shape.size.x } else { shape.size.max_element() };
        let bricks = vox.div_ceil(B);
        // When repeating, the X/Z domain must divide evenly into bricks.
        let brick = longest / bricks as f32;
        let dims = (shape.size / brick - 1e-3).ceil().as_ivec3().max(IVec3::ONE);
        let voxel = brick / B as f32;
        let total = (dims.x * dims.y * dims.z) as usize;

        let mut bins: Vec<Vec<u32>> = vec![];
        if shape.uses_prims() {
            bins = vec![vec![]; total];
            for (i, p) in shape.prims.iter().enumerate() {
                let m = Vec3::splat(shape.margin + voxel);
                let lo = ((p.c - p.r - m - shape.origin) / brick).floor().as_ivec3();
                let hi = ((p.c + p.r + m - shape.origin) / brick).floor().as_ivec3();
                for y in lo.y.max(0)..=hi.y.min(dims.y - 1) {
                    for z in lo.z..=hi.z {
                        for x in lo.x..=hi.x {
                            let mut c = IVec3::new(x, y, z);
                            if shape.repeat {
                                c.x = x.rem_euclid(dims.x);
                                c.z = z.rem_euclid(dims.z);
                            } else if x < 0 || z < 0 || x >= dims.x || z >= dims.z {
                                continue;
                            }
                            let a = shape.origin + IVec3::new(x, y, z).as_vec3() * brick;
                            let near = p.c.clamp(a, a + brick);
                            let v = ((near - p.c).abs() - m).max(Vec3::ZERO) / p.r;
                            if v.length_squared() <= 1.0 {
                                bins[((c.y * dims.z + c.z) * dims.x + c.x) as usize].push(i as u32);
                            }
                        }
                    }
                }
            }
        }

        let done = AtomicUsize::new(0);
        // In batches: bricks go straight into a shared buffer, avoiding thousands of small allocations.
        let mut index = vec![EMPTY; total];
        let mut maxd = vec![];
        let mut data: Vec<u8> = vec![];
        for start in (0..total).step_by(4096) {
            let end = (start + 4096).min(total);
            let part: Vec<(usize, f32, Vec<u8>)> = (start..end)
                .into_par_iter()
                .filter_map(|i| {
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    let k = done.fetch_add(1, Ordering::Relaxed);
                    progress.store((k + 1) * 1000 / total, Ordering::Relaxed);
                    let i3 = IVec3::new(i as i32 % dims.x, i as i32 / dims.x / dims.z, i as i32 / dims.x % dims.z);
                    let base = shape.origin + i3.as_vec3() * brick;
                    let mut cand: Vec<Prim> = vec![];
                    if shape.uses_prims() {
                        if bins[i].is_empty() {
                            return None;
                        }
                        let mid = base + brick * 0.5;
                        for &b in &bins[i] {
                            let mut p = shape.prims[b as usize];
                            if shape.repeat {
                                // Nearest periodic copy.
                                p.c.x -= ((p.c.x - mid.x) / shape.size.x).round() * shape.size.x;
                                p.c.z -= ((p.c.z - mid.z) / shape.size.z).round() * shape.size.z;
                            }
                            cand.push(p);
                        }
                        if !shape.cull(mid, brick * 0.8661, &mut cand) {
                            return None;
                        }
                    }
                    let mut v = vec![0u8; N3];
                    let mut m = 0u8;
                    // Sub-blocks of 3×3×3 nodes, each with its own short list of spheres.
                    let mut near: Vec<Prim> = vec![];
                    for g in 0..27usize {
                        let g0 = [g % 3 * 3, g / 9 * 3, g / 3 % 3 * 3];
                        if shape.uses_prims() {
                            near.clone_from(&cand);
                            let c = Vec3::new(g0[0] as f32, g0[1] as f32, g0[2] as f32) + 1.0;
                            if !shape.cull(base + c * voxel, voxel * 1.7321, &mut near) {
                                continue;
                            }
                        }
                        for i in 0..27usize {
                            let (x, y, z) = (g0[0] + i % 3, g0[1] + i / 9, g0[2] + i / 3 % 3);
                            let p = base + Vec3::new(x as f32, y as f32, z as f32) * voxel;
                            let d = (shape.density(p, &near) * 255.0 + 0.5) as u8;
                            v[(y * N + z) * N + x] = d;
                            m = m.max(d);
                        }
                    }
                    (m > 0).then_some((i, m as f32 / 255.0, v))
                })
                .collect();
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            for (i, m, v) in part {
                index[i] = maxd.len() as u32;
                maxd.push(m);
                data.extend_from_slice(&v);
            }
        }

        // Edge erosion finer than a voxel: a periodic tile.
        let f = Field { dom: (DT as f32, DT as f32), seed: l.seed ^ 0x55 };
        let detail = (0..DT * DT * DT)
            .into_par_iter()
            .map(|i| {
                let p = Vec3::new((i % DT) as f32, (i / DT / DT) as f32, (i / DT % DT) as f32);
                // The noise is not periodic in Y: close the tile by blending two copies.
                let g = |p: Vec3| 0.6 * f.billow(p, 12.8, 1) + 0.3 * f.billow(p, 6.4, 2) + 0.2 * f.billow(p, 3.2, 3);
                let t = p.y / DT as f32;
                let v = g(p) * (1.0 - t) + g(p - Vec3::Y * DT as f32) * t;
                ((1.0 - v).clamp(0.0, 1.0) * 255.0) as u8
            })
            .collect();

        // σ = 3·LWC / (2·ρ·r): LWC in g/m³, r in µm → 1/m.
        let sigma = 1.5 * l.lwc.max(0.0) / (l.droplet * 0.5).max(0.5);
        let ph = Phase::mie(l.droplet);
        Some(Volume {
            origin: shape.origin,
            dims,
            voxel,
            brick,
            repeat: shape.repeat,
            index,
            maxd,
            data,
            detail,
            detail_scale: 2.5 / voxel,
            detail_k: l.detail.clamp(0.0, 1.0) * 0.8,
            sigma,
            albedo: 1.0 - l.absorption.clamp(0.0, 1.0),
            phase: [ph, ph.reduced(), ph.diffuse()],
            mid_alt: shape.origin.y + shape.size.y * 0.5,
        })
    }

    pub fn memory_mb(&self) -> f32 {
        (self.data.len() + self.index.len() * 4) as f32 / 1048576.0
    }

    #[inline(always)]
    fn density(&self, b: u32, cell: IVec3, p: Vec3) -> f32 {
        let q = ((p - self.origin) / self.voxel - cell.as_vec3() * B as f32).clamp(Vec3::ZERO, Vec3::splat(7.9999));
        let i = q.as_uvec3();
        let f = q - i.as_vec3();
        let o = b as usize * N3 + ((i.y as usize * N) + i.z as usize) * N + i.x as usize;
        let v = &self.data[o..o + N * N + N + 2];
        let g = |k: usize| v[k] as f32;
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let a = l(l(g(0), g(1), f.x), l(g(N), g(N + 1), f.x), f.z);
        let c = l(l(g(N * N), g(N * N + 1), f.x), l(g(N * N + N), g(N * N + N + 1), f.x), f.z);
        let d = l(a, c, f.y) * (1.0 / 255.0);
        if self.detail_k == 0.0 || d >= 0.95 {
            return d;
        }
        let w = (p * self.detail_scale).floor().as_ivec3() & IVec3::splat(DT as i32 - 1);
        let n = self.detail[(w.y as usize * DT + w.z as usize) * DT + w.x as usize] as f32 * (1.0 / 255.0);
        // It only lowers the density, so the brick majorant stays valid.
        let e = n * self.detail_k * (1.0 - d);
        ((d - e) / (1.0 - e)).max(0.0)
    }

    /// Walks non-empty bricks along a ray: f(brick, cell, t0, t1) → true to stop.
    #[inline(always)]
    fn walk(&self, o: Vec3, d: Vec3, t0: f32, t1: f32, mut f: impl FnMut(u32, IVec3, f32, f32) -> bool) {
        let hi = self.origin + self.dims.as_vec3() * self.brick;
        let (mut ta, mut te) = (t0, t1);
        for a in 0..3 {
            if self.repeat && a != 1 {
                continue;
            }
            if d[a].abs() < 1e-9 {
                if o[a] < self.origin[a] || o[a] > hi[a] {
                    return;
                }
                continue;
            }
            let i = 1.0 / d[a];
            let (x, y) = ((self.origin[a] - o[a]) * i, (hi[a] - o[a]) * i);
            ta = ta.max(x.min(y));
            te = te.min(x.max(y));
        }
        if ta >= te {
            return;
        }
        let mut c = ((o + d * ta - self.origin) / self.brick).floor().as_ivec3();
        let last = self.dims - 1;
        c.y = c.y.clamp(0, last.y);
        if !self.repeat {
            c = c.clamp(IVec3::ZERO, last);
        }
        let mut step = IVec3::ONE;
        let mut next = Vec3::splat(f32::INFINITY);
        let mut dt = Vec3::splat(f32::INFINITY);
        for a in 0..3 {
            if d[a].abs() >= 1e-9 {
                step[a] = if d[a] > 0.0 { 1 } else { -1 };
                let e = (c[a] + (d[a] > 0.0) as i32) as f32 * self.brick + self.origin[a];
                next[a] = (e - o[a]) / d[a];
                dt[a] = self.brick / d[a].abs();
            }
        }
        loop {
            let a = if next.x < next.y {
                if next.x < next.z { 0 } else { 2 }
            } else if next.y < next.z {
                1
            } else {
                2
            };
            let tb = next[a].min(te);
            if tb > ta {
                let (x, z) = if self.repeat {
                    (c.x.rem_euclid(self.dims.x), c.z.rem_euclid(self.dims.z))
                } else {
                    (c.x, c.z)
                };
                let b = self.index[((c.y * self.dims.z + z) * self.dims.x + x) as usize];
                if b != EMPTY && f(b, c, ta, tb) {
                    return;
                }
                ta = tb;
            }
            if next[a] >= te {
                return;
            }
            c[a] += step[a];
            if (a == 1 || !self.repeat) && (c[a] < 0 || c[a] > last[a]) {
                return;
            }
            next[a] += dt[a];
        }
    }

    /// Delta tracking: distance to the next scattering event.
    pub fn sample(&self, o: Vec3, d: Vec3, t1: f32, scale: f32, rng: &mut Rng) -> Option<f32> {
        let s = self.sigma * scale;
        if s <= 0.0 {
            return None;
        }
        let mut tau = rng.exp();
        let mut hit = None;
        self.walk(o, d, 0.0, t1, |b, c, ta, tb| {
            let m = self.maxd[b as usize];
            let sm = s * m;
            let mut t = ta;
            loop {
                let dt = tau / sm;
                if t + dt >= tb {
                    tau -= (tb - t) * sm;
                    return false;
                }
                t += dt;
                if rng.f() * m < self.density(b, c, o + d * t) {
                    hit = Some(t);
                    return true;
                }
                tau = rng.exp();
            }
        });
        hit
    }

    /// Unbiased transmittance estimate (ratio tracking + Russian roulette).
    pub fn transmittance(&self, o: Vec3, d: Vec3, t1: f32, scale: f32, rng: &mut Rng) -> f32 {
        let s = self.sigma * scale;
        if s <= 0.0 {
            return 1.0;
        }
        let mut tr = 1.0f32;
        let mut tau = rng.exp();
        self.walk(o, d, 0.0, t1, |b, c, ta, tb| {
            let m = self.maxd[b as usize];
            let sm = s * m;
            let mut t = ta;
            loop {
                let dt = tau / sm;
                if t + dt >= tb {
                    tau -= (tb - t) * sm;
                    return false;
                }
                t += dt;
                tr *= 1.0 - (self.density(b, c, o + d * t) / m).min(1.0);
                if tr < 0.15 {
                    if tr <= 0.0 || rng.f() > tr * 4.0 {
                        tr = 0.0;
                        return true;
                    }
                    tr = 0.25;
                }
                tau = rng.exp();
            }
        });
        tr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::CloudKind;

    /// Two independent transmittance estimates must converge to the exact integral.
    #[test]
    fn trackers_agree_with_quadrature() {
        for kind in [CloudKind::Cumulus, CloudKind::Stratocumulus] {
            let l = CloudLayer { voxels: 128, lwc: 0.02, ..CloudLayer::of(kind) };
            let v = Volume::bake(&l, 1.0, &AtomicBool::new(false), &AtomicUsize::new(0)).unwrap();
            let mut rng = Rng::new(3, 4);
            for (o, d) in [
                (Vec3::new(-6000.0, 1700.0, 90.0), Vec3::new(1.0, -0.02, 0.013).normalize()),
                (Vec3::new(120.0, 0.0, 60.0), Vec3::new(0.1, 1.0, -0.05).normalize()),
            ] {
                let mut od = 0.0f64;
                v.walk(o, d, 0.0, 9000.0, |b, c, ta, tb| {
                    let n = 400;
                    for i in 0..n {
                        let t = ta + (tb - ta) * (i as f32 + 0.5) / n as f32;
                        od += (v.density(b, c, o + d * t) * v.sigma * (tb - ta)) as f64 / n as f64;
                    }
                    false
                });
                assert!(od > 0.05, "the ray misses the cloud");
                let n = 60000;
                let a: f64 = (0..n).map(|_| v.transmittance(o, d, 9000.0, 1.0, &mut rng) as f64).sum::<f64>() / n as f64;
                let b = (0..n).filter(|_| v.sample(o, d, 9000.0, 1.0, &mut rng).is_none()).count() as f64 / n as f64;
                let e = (-od).exp();
                assert!((a - e).abs() < 0.01 && (b - e).abs() < 0.01, "{e} {a} {b}");
            }
        }
    }
}
