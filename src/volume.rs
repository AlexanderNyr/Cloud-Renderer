//! Sparse voxel grid: bricks of 8³ cells (9³ nodes), each with its own majorant.
use crate::earth::EarthFrame;
use crate::noise::Field;
use crate::phase::Phase;
use crate::rng::Rng;
use crate::settings::CloudLayer;
use crate::shapes::{Prim, Shape};
use glam::{IVec3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const B: usize = 8;
const N: usize = B + 1;
const N3: usize = N * N * N;
const EMPTY: u32 = u32::MAX;
pub(crate) const DT: usize = 64;

/// A repeating primitive can reach the same brick through several periodic copies.
/// Keep one candidate per primitive; evaluating it twice would double its density.
fn push_bin(bin: &mut Vec<u32>, primitive: u32) {
    if !bin.contains(&primitive) {
        bin.push(primitive);
    }
}
/// The table of bricks alone takes gigabytes beyond this.
const MAX_BRICKS: f64 = (1u64 << 26) as f64;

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

/// Brick size and grid dimensions: `bricks` along the longest side, fewer if the grid would be too large.
fn grid(size: Vec3, longest: f32, mut bricks: usize) -> (f32, IVec3) {
    loop {
        // When repeating, the X/Z domain must divide evenly into bricks.
        let brick = longest / bricks as f32;
        let n = (size / brick - 1e-3).ceil().max(Vec3::ONE);
        if n.x as f64 * n.y as f64 * n.z as f64 <= MAX_BRICKS || bricks == 1 {
            return (brick, n.as_ivec3());
        }
        bricks = (bricks * 9 / 10).max(1);
    }
}

impl Volume {
    /// `None` if the render was cancelled.
    pub fn bake(l: &CloudLayer, voxel_scale: f32, cancel: &AtomicBool, progress: &AtomicUsize) -> Option<Volume> {
        Self::bake_with_earth(l, voxel_scale, cancel, progress, None)
    }

    /// Bake a non-repeating layer on the selected curved reference surface.
    /// Periodic layers retain their original tangent frame; see
    /// `Shape::with_earth`.  `None` keeps the original local/flat-grid behavior
    /// for low-level tests.
    pub fn bake_with_earth(
        l: &CloudLayer,
        voxel_scale: f32,
        cancel: &AtomicBool,
        progress: &AtomicUsize,
        earth: Option<&EarthFrame>,
    ) -> Option<Volume> {
        let shape = earth.map_or_else(|| Shape::new(l), |e| Shape::with_earth(l, e));
        let vox = ((l.voxels as f32 * voxel_scale) as usize).clamp(32, 8192);
        let longest = if shape.repeat { shape.size.x } else { shape.size.max_element() };
        let (brick, dims) = grid(shape.size, longest, vox.div_ceil(B));
        let voxel = brick / B as f32;
        let total = dims.x as usize * dims.y as usize * dims.z as usize;

        // Sparse candidate lists: only bricks touched by a primitive get an
        // entry. A dense Vec<Vec<u32>> would cost 24 bytes per brick even
        // for empty bricks (over a gigabyte at the MAX_BRICKS limit).
        let mut bins: HashMap<u32, Vec<u32>> = HashMap::new();
        if shape.uses_prims() {
            for (i, p) in shape.prims.iter().enumerate() {
                let (center, radius) = shape.bin_prim(*p);
                // Binning uses the warped primitive, while the candidate list
                // remains in shape coordinates for density evaluation.
                let mut world_p = *p;
                world_p.c = center;
                world_p.r = if shape.earth.is_some() { Vec3::splat(radius.max_element()) } else { radius };
                let m = Vec3::splat(shape.margin + voxel);
                let lo = ((center - radius - m - shape.origin) / brick).floor().as_ivec3();
                let hi = ((center + radius + m - shape.origin) / brick).floor().as_ivec3();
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
                            let near = world_p.c.clamp(a, a + brick);
                            let v = ((near - world_p.c).abs() - m).max(Vec3::ZERO) / world_p.r;
                            if v.length_squared() <= 1.0 {
                                let idx = ((c.y * dims.z + c.z) * dims.x + c.x) as u32;
                                push_bin(bins.entry(idx).or_default(), i as u32);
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
                        let Some(bin) = bins.get(&(i as u32)) else {
                            return None;
                        };
                        let mid = base + brick * 0.5;
                        let shape_mid = shape.to_shape(mid);
                        for &b in bin {
                            let mut p = shape.prims[b as usize];
                            if shape.repeat {
                                // Nearest periodic copy in the original shape frame.
                                p.c.x -= ((p.c.x - shape_mid.x) / shape.size.x).round() * shape.size.x;
                                p.c.z -= ((p.c.z - shape_mid.z) / shape.size.z).round() * shape.size.z;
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
            // Growing by hand: a failed allocation must end this render, not the whole program.
            let need = part.len() * N3;
            if data.try_reserve(need).is_err() && data.try_reserve_exact(need).is_err() {
                panic!("not enough memory for the voxels");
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
            mid_alt: shape.mid_alt,
        })
    }

    pub fn memory_mb(&self) -> f32 {
        (self.data.len() + self.index.len() * 4) as f32 / 1048576.0
    }

    /// Density of the voxels at any point, without the edge detail.
    #[inline(always)]
    pub(crate) fn at(&self, p: Vec3) -> f32 {
        let mut c = ((p - self.origin) / self.brick).floor().as_ivec3();
        let cell = c;
        if self.repeat {
            c.x = c.x.rem_euclid(self.dims.x);
            c.z = c.z.rem_euclid(self.dims.z);
        }
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(self.dims).any() {
            return 0.0;
        }
        match self.index[((c.y * self.dims.z + c.z) * self.dims.x + c.x) as usize] {
            EMPTY => 0.0,
            b => self.smooth(b, cell, p),
        }
    }

    /// Mean density of the eight halves of a brick.
    pub(crate) fn halves(&self, brick: usize) -> [f32; 8] {
        let b = self.index[brick];
        if b == EMPTY {
            return [0.0; 8];
        }
        let v = &self.data[b as usize * N3..][..N3];
        std::array::from_fn(|k| {
            let (x0, y0, z0) = ((k & 1) * 4, (k >> 1 & 1) * 4, (k >> 2) * 4);
            let mut s = 0.0;
            for i in 0..125 {
                let d = v[((y0 + i / 25) * N + z0 + i / 5 % 5) * N + x0 + i % 5] as f32 / 255.0;
                // With the average edge erosion, see `density`.
                let e = 0.5 * self.detail_k * (1.0 - d);
                s += ((d - e) / (1.0 - e)).max(0.0);
            }
            s / 125.0
        })
    }

    #[inline(always)]
    pub(crate) fn density(&self, b: u32, cell: IVec3, p: Vec3) -> f32 {
        let d = self.smooth(b, cell, p);
        if self.detail_k == 0.0 || d >= 0.95 {
            return d;
        }
        let w = ((p - self.origin) * self.detail_scale).floor().as_ivec3() & IVec3::splat(DT as i32 - 1);
        let n = self.detail[(w.y as usize * DT + w.z as usize) * DT + w.x as usize] as f32 * (1.0 / 255.0);
        // It only lowers the density, so the brick majorant stays valid.
        let e = n * self.detail_k * (1.0 - d);
        ((d - e) / (1.0 - e)).max(0.0)
    }

    #[inline(always)]
    fn smooth(&self, b: u32, cell: IVec3, p: Vec3) -> f32 {
        let q = ((p - self.origin) / self.voxel - cell.as_vec3() * B as f32).clamp(Vec3::ZERO, Vec3::splat(7.9999));
        let i = q.as_uvec3();
        let f = q - i.as_vec3();
        let o = b as usize * N3 + ((i.y as usize * N) + i.z as usize) * N + i.x as usize;
        let v = &self.data[o..o + N * N + N + 2];
        let g = |k: usize| v[k] as f32;
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let a = l(l(g(0), g(1), f.x), l(g(N), g(N + 1), f.x), f.z);
        let c = l(l(g(N * N), g(N * N + 1), f.x), l(g(N * N + N), g(N * N + N + 1), f.x), f.z);
        l(a, c, f.y) * (1.0 / 255.0)
    }

    /// Walks non-empty bricks along a ray: f(brick, cell, t0, t1) → true to stop.
    #[inline(always)]
    pub(crate) fn walk(&self, o: Vec3, d: Vec3, t0: f32, t1: f32, mut f: impl FnMut(u32, IVec3, f32, f32) -> bool) {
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

    fn bake(l: &CloudLayer, k: f32) -> Volume {
        Volume::bake(l, k, &AtomicBool::new(false), &AtomicUsize::new(0)).unwrap()
    }

    #[test]
    fn periodic_bin_candidates_are_unique() {
        let mut bin = vec![];
        push_bin(&mut bin, 4);
        push_bin(&mut bin, 4);
        push_bin(&mut bin, 4);
        push_bin(&mut bin, 5);
        assert_eq!(bin, [4, 5]);
    }

    #[test]
    fn grid_covers_the_cloud_and_stays_reasonable() {
        for (size, longest, n) in [
            (Vec3::new(3000.0, 1500.0, 2800.0), 3000.0, 64),
            (Vec3::new(14000.0, 500.0, 14000.0), 14000.0, 1024),
            // A tall narrow tile and a huge cube would need far too many bricks.
            (Vec3::new(1000.0, 60000.0, 1000.0), 1000.0, 1024),
            (Vec3::splat(9000.0), 9000.0, 1024),
        ] {
            let (brick, dims) = grid(size, longest, n);
            assert!((dims.as_vec3() * brick * 1.001).cmpge(size).all(), "{size} {brick} {dims}");
            assert!(dims.x as f64 * dims.y as f64 * dims.z as f64 <= MAX_BRICKS);
            assert!(brick >= longest / n as f32);
            // The period of a repeating tile is exact.
            let x = longest / brick;
            assert!((x - x.round()).abs() < 1e-2);
        }
        assert_eq!(grid(Vec3::splat(100.0), 100.0, 7).1, IVec3::splat(7));
    }

    /// Delta tracking is exact only if no density exceeds the majorant of its brick.
    #[test]
    fn density_never_exceeds_the_majorant() {
        for &kind in CloudKind::ALL {
            let v = bake(&CloudLayer { voxels: 128, ..CloudLayer::of(kind) }, 1.0);
            let mut r = Rng::new(9, 1);
            let mut some = 0;
            for _ in 0..20_000 {
                let u = Vec3::new(r.f(), r.f(), r.f()) * v.dims.as_vec3();
                let c = u.floor().as_ivec3().min(v.dims - 1);
                let b = v.index[((c.y * v.dims.z + c.z) * v.dims.x + c.x) as usize];
                if b != EMPTY {
                    let d = v.density(b, c, v.origin + u * v.brick);
                    assert!((0.0..=v.maxd[b as usize] + 1e-6).contains(&d), "{kind:?}: {d} > {}", v.maxd[b as usize]);
                    some += (d > 0.0) as u32;
                }
            }
            assert!(some > 50, "{kind:?}: only {some} points inside");
        }
    }

    #[test]
    fn baking_does_not_depend_on_threads() {
        let l = CloudLayer { voxels: 96, ..CloudLayer::of(CloudKind::CumulusField) };
        let on = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| bake(&l, 1.0));
        let (a, b) = (on(1), on(4));
        assert!(a.index == b.index && a.data == b.data && a.maxd == b.maxd && a.detail == b.detail);
    }

    #[test]
    fn repeating_layer_is_seamless() {
        let l = CloudLayer { voxels: 128, detail: 0.0, lwc: 0.01, ..CloudLayer::of(CloudKind::Stratocumulus) };
        let v = bake(&l, 1.0);
        let size = v.dims.x as f32 * v.brick;
        let od = |o: Vec3, d: Vec3| {
            let mut s = 0.0;
            v.walk(o, d, 0.0, 3000.0, |b, c, ta, tb| {
                s += (0..50).map(|i| v.density(b, c, o + d * (ta + (tb - ta) * (i as f32 + 0.5) / 50.0))).sum::<f32>() * (tb - ta) / 50.0;
                false
            });
            s
        };
        let mut hits = 0;
        for i in 0..200 {
            // Rays that cross the edges of the tile, and the same rays some tiles away.
            let o = Vec3::new(size * 0.5 - 700.0, 1000.0, i as f32 * 60.0 - 6000.0);
            let d = Vec3::new(1.0, 0.25, 0.1).normalize();
            let (a, b) = (od(o, d), od(o + Vec3::new(size * 2.0, 0.0, -size), d));
            assert!((a - b).abs() < 1.0 + 0.02 * a, "{a} {b}");
            hits += (a > 10.0) as u32;
        }
        assert!(hits > 50);
        let one = bake(&CloudLayer { repeat: false, ..l }, 1.0);
        let mut r = Rng::new(1, 1);
        let far = Vec3::new(size * 2.0, 1300.0, 0.0);
        assert_eq!(one.transmittance(far, Vec3::X, 9000.0, 1.0, &mut r), 1.0);
    }

    #[test]
    fn cancelled_and_empty() {
        let l = CloudLayer { voxels: 64, ..Default::default() };
        assert!(Volume::bake(&l, 1.0, &AtomicBool::new(true), &AtomicUsize::new(0)).is_none());
        // No water: nothing to hit.
        let v = bake(&CloudLayer { lwc: 0.0, ..l.clone() }, 1.0);
        let mut r = Rng::new(1, 1);
        let (o, d) = (Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
        assert_eq!(v.transmittance(o, d, 1e5, 1.0, &mut r), 1.0);
        assert!(v.sample(o, d, 1e5, 1.0, &mut r).is_none());
        // Progress reaches the end.
        let p = AtomicUsize::new(0);
        Volume::bake(&l, 1.0, &AtomicBool::new(false), &p).unwrap();
        assert!(p.load(Ordering::Relaxed) > 900);
    }

    #[test]
    fn thick_cloud_blocks_light_and_rays_can_start_inside() {
        let v = bake(&CloudLayer { voxels: 128, ..Default::default() }, 1.0);
        let mut r = Rng::new(1, 1);
        let mid = v.origin + v.dims.as_vec3() * v.brick * 0.5;
        for d in [Vec3::X, -Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1.0, 1.0, 1.0).normalize()] {
            assert!(v.transmittance(mid - d * 9000.0, d, 20000.0, 1.0, &mut r) < 0.01);
            assert!(v.sample(mid, d, 20000.0, 1.0, &mut r).is_some_and(|t| t < 1500.0));
        }
        // A hit is never farther than the end of the ray.
        assert!((0..200).all(|_| v.sample(mid, Vec3::X, 5.0, 1.0, &mut r).is_none_or(|t| t <= 5.0)));
    }
}
