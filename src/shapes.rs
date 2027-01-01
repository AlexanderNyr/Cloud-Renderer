//! Procedural cloud shapes. The macro shape is a pseudo-SDF in meters; on top of it come fractal
//! billows (inverted Worley noise), softened edges and wisps.
use crate::earth::EarthFrame;
use crate::noise::{lerp, smoothstep, Field};
use crate::rng::Rng;
use crate::settings::{CloudKind, CloudLayer};
use glam::Vec3;
use std::f32::consts::TAU;

#[derive(Clone, Copy)]
pub struct Prim {
    pub c: Vec3,
    pub r: Vec3,
}

pub struct Shape {
    pub origin: Vec3,
    pub size: Vec3,
    pub repeat: bool,
    pub prims: Vec<Prim>,
    /// How many meters away from a primitive there can still be cloud.
    pub margin: f32,
    l: CloudLayer,
    f: Field,
    smooth: f32,
    wind: Vec3,
    pub(crate) earth: Option<EarthFrame>,
    /// Conservative vertical expansion needed by the curved reference surface.
    curvature_margin: f32,
    /// Mid-height in the original height-above-surface coordinates.
    pub(crate) mid_alt: f32,
}

/// One convective cloud: towers of spheres with smaller spheres growing on their surface.
fn cumulus(out: &mut Vec<Prim>, rng: &mut Rng, c: Vec3, w: f32, h: f32, turrets: u32, lean: Vec3) {
    let n = turrets.max(1);
    let rad = w * 0.5;
    let mut roots = vec![];
    for i in 0..n {
        // The tallest tower is in the center, lower ones towards the edges.
        let q = if i == 0 { 0.12 * rng.f() } else { (i as f32 / n as f32).sqrt() * rng.range(0.75, 1.0) };
        let a = i as f32 * 2.399963 + rng.range(-0.5, 0.5);
        let pos = Vec3::new(a.cos(), 0.0, a.sin()) * rad * q * 0.78;
        let top = h * (1.0 - 0.72 * q.powf(1.25)) * rng.range(0.78, 1.0);
        let r0 = (rad * lerp(0.42, 0.24, q) * rng.range(0.8, 1.15)).min(top * 0.62);
        let mut y = r0 * 0.35;
        let mut r = r0;
        let mut p = pos;
        loop {
            let at = p + Vec3::Y * y + lean * (y / h).powi(2);
            roots.push(Prim { c: c + at, r: Vec3::splat(r) });
            if y + r >= top {
                break;
            }
            y += r * rng.range(0.5, 0.8);
            r = (r * rng.range(0.84, 0.98)).max(r0 * 0.42);
            p += Vec3::new(rng.range(-1.0, 1.0), 0.0, rng.range(-1.0, 1.0)) * r * 0.28;
            if y + r > top {
                y = (top - r).max(y - r * 0.4);
                roots.push(Prim { c: c + p + Vec3::Y * y + lean * (y / h).powi(2), r: Vec3::splat(r) });
                break;
            }
        }
    }
    let mut level = roots.clone();
    out.extend(roots);
    for (count, lo, hi) in [(9, 0.32, 0.58), (6, 0.30, 0.5)] {
        let mut next = vec![];
        for s in &level {
            for _ in 0..count {
                let y = rng.range(-0.35, 1.0);
                let a = TAU * rng.f();
                let q = (1.0f32 - y * y).max(0.0).sqrt();
                let r = s.r.x * rng.range(lo, hi);
                let p = s.c + Vec3::new(q * a.cos(), y, q * a.sin()) * (s.r.x - r * 0.35);
                if p.y - c.y > -r * 0.2 {
                    next.push(Prim { c: p, r: Vec3::splat(r) });
                }
            }
        }
        out.extend(&next);
        level = next;
    }
}

impl Shape {
    pub fn new(l: &CloudLayer) -> Self {
        let mut rng = Rng::new(l.seed as u64, 0xC10D);
        let a = l.wind_dir.to_radians();
        let wind = Vec3::new(a.sin(), 0.0, a.cos());
        let lean = wind * l.shear;
        let dom = l.domain_km.max(1.0) * 1000.0;
        let mut prims = vec![];
        let (h, w) = (l.height.max(20.0), l.width.max(20.0));
        let center = Vec3::new(l.pos_x, l.base_alt, l.pos_z);
        let mut margin = l.billow_size * l.billow_strength * 1.3 + l.edge * 2.0 + l.billow_size * l.warp * 0.8;
        let mut repeat = l.repeat;
        let hero = matches!(l.kind, CloudKind::Cumulus | CloudKind::Cumulonimbus);
        match l.kind {
            CloudKind::Cumulus => cumulus(&mut prims, &mut rng, center, w, h, l.turrets, lean),
            CloudKind::Cumulonimbus => {
                cumulus(&mut prims, &mut rng, center, w, h * 0.93, l.turrets, lean);
                // Anvil: flattened ellipsoids below the tropopause, stretched downwind.
                for i in 0..60 {
                    let t = i as f32 / 60.0;
                    let a = i as f32 * 2.399963;
                    let q = t.sqrt() * w * 0.8;
                    let p = Vec3::new(a.cos(), 0.0, a.sin()) * q + wind * (w * 0.55 * t + l.shear);
                    let thick = h * lerp(0.11, 0.045, t) * rng.range(0.75, 1.2);
                    let r = w * lerp(0.36, 0.24, t) * rng.range(0.8, 1.25);
                    prims.push(Prim {
                        c: center + p + Vec3::Y * (h * lerp(0.90, 0.95, t) + rng.range(-0.012, 0.012) * h),
                        r: Vec3::new(r, thick, r),
                    });
                }
            }
            CloudKind::CumulusField => {
                let target = l.coverage.clamp(0.02, 0.95) * dom * dom;
                let mut area = 0.0;
                let mut placed: Vec<(f32, f32, f32)> = vec![];
                for _ in 0..6000 {
                    if area >= target {
                        break;
                    }
                    // Power-law size distribution: many small clouds, few large ones.
                    let s = 0.28 + 0.95 * rng.f().powf(2.2);
                    let cw = w * s;
                    let (x, z) = (rng.f() * dom, rng.f() * dom);
                    let hit = placed.iter().any(|&(px, pz, pw)| {
                        let dx = (px - x).abs();
                        let dz = (pz - z).abs();
                        let (dx, dz) = (dx.min(dom - dx), dz.min(dom - dz));
                        (dx * dx + dz * dz).sqrt() < 0.42 * (pw + cw)
                    });
                    if hit {
                        continue;
                    }
                    placed.push((x, z, cw));
                    area += 0.6 * cw * cw;
                    let ch = h * s.powf(1.15) * rng.range(0.65, 1.1);
                    let n = ((l.turrets as f32 * s.powf(0.7)).round() as u32).max(2);
                    let p = Vec3::new(x - dom * 0.5 + l.pos_x, l.base_alt, z - dom * 0.5 + l.pos_z);
                    cumulus(&mut prims, &mut rng, p, cw, ch, n, lean * s);
                }
            }
            _ => margin = 0.0,
        }
        // A small, smooth breathing/morphing of the primitive envelopes makes
        // convective clouds evolve as well as the procedural edge texture.
        // The envelope is exactly unchanged at phase zero.
        if l.evolution_phase != 0.0 {
            for (i, p) in prims.iter_mut().enumerate() {
                let envelope = l.evolution_phase.clamp(-1.0, 1.0);
                let k = 1.0 + 0.05 * envelope * (l.evolution_phase + i as f32 * 0.37).sin();
                p.r *= k.clamp(0.85, 1.15);
            }
        }
        let (origin, size) = if hero {
            repeat = false;
            let (mut lo, mut hi) = (Vec3::splat(1e9), Vec3::splat(-1e9));
            for p in &prims {
                lo = lo.min(p.c - p.r);
                hi = hi.max(p.c + p.r);
            }
            let m = Vec3::splat(margin);
            lo -= m;
            hi += m;
            lo.y = l.base_alt - l.base_rough * 2.0 - l.edge;
            (lo, hi - lo)
        } else {
            let top = match l.kind {
                CloudKind::CumulusField => {
                    prims.iter().map(|p| p.c.y + p.r.y).fold(l.base_alt, f32::max) + margin
                }
                CloudKind::Cirrus => l.base_alt + h,
                // Room for the tallest cells (see `sdf_layer`) with their billows, wisps and warping on top.
                _ => {
                    let wisps = l.edge * lerp(1.0, 4.0, l.wisp) * 0.75;
                    let bumps = (l.billow_size * l.billow_strength * 0.65 + wisps) / 0.75;
                    l.base_alt + h * 1.4 + bumps + l.billow_size * l.warp * 0.7
                }
            };
            let y0 = l.base_alt - l.base_rough * 2.0 - l.edge;
            (
                Vec3::new(l.pos_x - dom * 0.5, y0, l.pos_z - dom * 0.5),
                Vec3::new(dom, top - y0, dom),
            )
        };
        Shape {
            origin,
            size,
            repeat,
            prims,
            margin,
            l: l.clone(),
            f: Field { dom: (size.x, size.z), seed: l.seed.wrapping_mul(0x9E3779B1) },
            smooth: l.billow_size * 0.28,
            wind,
            earth: None,
            curvature_margin: 0.0,
            mid_alt: origin.y + size.y * 0.5,
        }
    }

    /// Build the same procedural shape on the selected curved reference
    /// surface.  The density is evaluated in height-above-surface coordinates,
    /// while the voxel grid itself stores the resulting curved cloud.
    ///
    /// Repeating layers stay in their original periodic tangent frame.  A
    /// non-periodic Earth surface cannot be represented by one repeating
    /// tile: curving that tile would repeat a height patch instead of following
    /// the Earth.  Non-repeating shapes use the selected surface.
    pub fn with_earth(l: &CloudLayer, earth: &EarthFrame) -> Self {
        let mut s = Self::new(l);
        if s.repeat {
            return s;
        }
        let (x0, z0) = (s.origin.x, s.origin.z);
        let (dx, dz) = (s.size.x, s.size.z);
        let mut min_f = f32::INFINITY;
        let mut max_f = f32::NEG_INFINITY;
        // The surface is smooth and nearly quadratic.  A grid also covers
        // geoid undulations and real terrain whose extrema are not at
        // the corners. With terrain on, clouds follow the mountains
        // instead of being buried under them.
        for iy in 0..=8 {
            for ix in 0..=8 {
                let x = x0 + dx * ix as f32 / 8.0;
                let z = z0 + dz * iy as f32 / 8.0;
                let f = earth.terrain_surface_y(x as f64, z as f64) as f32;
                min_f = min_f.min(f);
                max_f = max_f.max(f);
            }
        }
        if !min_f.is_finite() || !max_f.is_finite() {
            min_f = 0.0;
            max_f = 0.0;
        }
        s.curvature_margin = (max_f - min_f).max(0.0);
        s.origin.y += min_f;
        s.size.y += s.curvature_margin;
        s.earth = Some(earth.clone());
        s
    }

    /// Convert a point in the curved voxel grid to the original
    /// height-above-surface shape coordinates.
    pub(crate) fn to_shape(&self, p: Vec3) -> Vec3 {
        if let Some(e) = &self.earth {
            p + Vec3::Y * (-e.terrain_surface_y(p.x as f64, p.z as f64)) as f32
        } else {
            p
        }
    }

    /// Convert an original shape point to the curved voxel grid.
    fn to_world(&self, p: Vec3) -> Vec3 {
        if let Some(e) = &self.earth {
            p + Vec3::Y * e.terrain_surface_y(p.x as f64, p.z as f64) as f32
        } else {
            p
        }
    }

    /// Conservative bounds of a primitive after curvature is applied.
    pub(crate) fn bin_prim(&self, p: Prim) -> (Vec3, Vec3) {
        if self.earth.is_some() {
            (self.to_world(p.c), p.r + Vec3::new(0.0, self.curvature_margin, 0.0))
        } else {
            (p.c, p.r)
        }
    }

    pub fn uses_prims(&self) -> bool {
        !self.prims.is_empty()
    }

    /// A continuous coordinate drift for the procedural texture. It is zero
    /// for an ordinary still scene and advances with `evolution_phase`.
    fn evolution_offset(&self, scale: f32) -> Vec3 {
        let t = self.l.evolution_phase;
        Vec3::new(t * scale * 0.37, t * scale * 0.19, -t * scale * 0.29)
    }

    /// Coordinate warping breaks up the regularity of the spheres.
    fn warp(&self, p: Vec3) -> Vec3 {
        let b = self.l.billow_size;
        let wa = b * self.l.warp;
        if wa <= 0.0 {
            return Vec3::ZERO;
        }
        let p = p + self.evolution_offset(b * 1.7);
        Vec3::new(
            self.f.fbm(p, b * 1.7, 2, 40),
            self.f.fbm(p, b * 1.7, 2, 50) * 0.7,
            self.f.fbm(p, b * 1.7, 2, 60),
        ) * wa
    }

    /// Keeps only the primitives that can affect the block; false means the block is certainly empty.
    pub fn cull(&self, mid: Vec3, half_diag: f32, cand: &mut Vec<Prim>) -> bool {
        // Warping is nearly constant within a block: shift the center and keep a margin for its gradient.
        // For a curved layer, culling is performed in the original shape frame.
        let mid = self.to_shape(mid) + self.warp(self.to_shape(mid));
        let reach = half_diag * (1.0 + 2.5 * self.l.warp);
        let dist = |q: &Prim| {
            // Lower and upper distance bounds (for an ellipsoid, from its extreme radii).
            let v = mid - q.c;
            let k = (v / q.r).length();
            let (lo, hi) = (q.r.min_element(), q.r.max_element());
            if k > 1.0 { ((k - 1.0) * lo, (k - 1.0) * hi) } else { ((k - 1.0) * hi, (k - 1.0) * lo) }
        };
        let best = cand.iter().map(|q| dist(q).1).fold(1e9, f32::min);
        cand.retain(|q| dist(q).0 <= best + 2.0 * reach + self.smooth);
        let near = cand.iter().map(|q| dist(q).0).fold(1e9, f32::min);
        near - reach - self.smooth <= self.l.billow_size * self.l.billow_strength * 0.65 + 1.0
    }

    fn sdf_prims(&self, p: Vec3, cand: &[Prim]) -> f32 {
        let mut d = 1e6f32;
        for q in cand {
            let v = p - q.c;
            let e = if q.r.x == q.r.y {
                v.length() - q.r.x
            } else {
                // Ellipsoid: k0(k0-1)/k1
                let k0 = (v / q.r).length();
                let k1 = (v / (q.r * q.r)).length().max(1e-9);
                k0 * (k0 - 1.0) / k1
            };
            let k = self.smooth.min(q.r.y * 0.35);
            let h = (k - (d - e).abs()).max(0.0) / k;
            d = d.min(e) - h * h * k * 0.25;
        }
        d
    }

    /// Pseudo-SDF of layered shapes.
    fn sdf_layer(&self, p: Vec3) -> f32 {
        let l = &self.l;
        let y = p.y - l.base_alt;
        let cov = l.coverage.clamp(0.0, 1.0);
        let q = Vec3::new(p.x, 0.0, p.z) - self.wind * (y / l.height * l.shear)
            + self.evolution_offset(l.width * 4.5);
        let big = self.f.fbm(q, l.width * 4.5, 3, 3);
        let h = match l.kind {
            CloudKind::Stratus => {
                let m = self.f.fbm(q + Vec3::Y * 9.0, l.width, 5, 5);
                l.height * (0.75 + 0.55 * m + 0.8 * big + (cov - 0.85) * 2.2)
            }
            CloudKind::Altocumulus => {
                // Rolls: cells slightly stretched across the wind and gathered into patches.
                let wx = self.f.fbm(q, l.width * 2.5, 2, 8) * l.width * 0.9;
                let c = self.f.worley2(q + Vec3::new(wx, 0.0, wx * 0.6), l.width * 1.45, l.width * 0.85, 11);
                let m = self.f.fbm(q, l.width * 1.6, 4, 6);
                l.height * (1.25 - 1.55 * c * lerp(1.25, 0.75, cov) + 0.55 * m + 1.7 * big + (cov - 0.6) * 1.8)
            }
            _ => {
                let wx = self.f.fbm(q, l.width * 1.7, 3, 8) * l.width * 0.7;
                let c = self.f.worley2(q + Vec3::new(wx, 0.0, -wx), l.width, l.width, 11);
                let m = self.f.fbm(q, l.width * 0.9, 4, 6);
                l.height * (1.05 - 0.95 * c * lerp(1.4, 0.7, cov) + 0.5 * m + 0.9 * big + (cov - 0.7) * 1.8)
            }
        };
        let h = h.min(l.height * 1.4);
        // The base is slightly raised where the cloud is thinner.
        let lo = (l.height - h).max(0.0) * 0.22;
        (y - h).max(lo - y) * 0.75
    }

    fn cirrus(&self, p: Vec3) -> f32 {
        let l = &self.l;
        let t = (p.y - l.base_alt) / l.height;
        if !(0.0..=1.0).contains(&t) {
            return 0.0;
        }
        // Fall streaks: ice crystals lag behind the cloud head and form hooks.
        let trail = -self.wind * l.shear * (1.0 - t).powi(2);
        let q = p + trail + self.evolution_offset(l.width * 1.6);
        let big = self.f.fbm(q, l.width * 1.6, 3, 1);
        let mask = smoothstep(0.62 - l.coverage, 1.15 - l.coverage, big * 0.8 + 0.5);
        if mask <= 0.0 {
            return 0.0;
        }
        let u = self.f.fbm(q, l.width * 0.55, 3, 2);
        let v = self.f.fbm(q + Vec3::Y * 777.0, l.width * 0.55, 3, 4);
        let q = q + Vec3::new(u, 0.15 * v, v) * l.width * 0.30;
        // Fibers along the axis closest to the wind (the noise lattice is periodic and cannot be rotated).
        // Blend the two axis-aligned variants around 45 degrees instead of
        // snapping by 90 degrees when the wind crosses the diagonal.
        let (ax, az) = (self.wind.x.abs(), self.wind.z.abs());
        let denom = ax + az;
        let tx = if denom > 1e-6 { ax / denom } else { 0.5 };
        let blend = smoothstep(0.3, 0.7, tx);
        let sx = |a: f32, b: f32| Vec3::new(a, b * 1.6, b) * l.width;
        let sz = |a: f32, b: f32| Vec3::new(b, b * 1.6, a) * l.width;
        let f1x = 1.0 - self.f.fbm_aniso(q, sx(0.9, 0.13), 5, 0.58, 20).abs() * 2.2;
        let f1z = 1.0 - self.f.fbm_aniso(q, sz(0.9, 0.13), 5, 0.58, 20).abs() * 2.2;
        let f1 = lerp(f1z, f1x, blend);
        let f2x = self.f.fbm_aniso(q, sx(0.35, 0.05), 4, 0.6, 21) * 0.5 + 0.5;
        let f2z = self.f.fbm_aniso(q, sz(0.35, 0.05), 4, 0.6, 21) * 0.5 + 0.5;
        let f2 = lerp(f2z, f2x, blend);
        let prof = smoothstep(0.0, 0.35, t) * smoothstep(1.0, 0.75, t);
        let fib = (f1.max(0.0).powi(3) * (0.35 + 0.9 * f2)).min(1.0);
        (mask * (fib * 0.85 + 0.12 * f2) * prof).clamp(0.0, 1.0)
    }

    /// Density 0..1 at a point (world meters).
    pub fn density(&self, p: Vec3, cand: &[Prim]) -> f32 {
        let p = self.to_shape(p);
        let l = &self.l;
        if l.kind == CloudKind::Cirrus {
            return self.cirrus(p);
        }
        let b = l.billow_size;
        let amp = b * l.billow_strength;
        let wv = self.warp(p);
        let q = p + wv;
        let layer = !self.uses_prims();
        let mut d = if layer { self.sdf_layer(q) } else { self.sdf_prims(q, cand) };
        let y = p.y - l.base_alt;
        let y01 = (y / l.height).clamp(0.0, 1.0);
        let lwc = lerp(1.0, lerp(0.3, 1.0, y01.sqrt()), l.adiabatic);
        // Deep inside, edge noise has no effect.
        let deep = l.edge.max(0.5) * lerp(1.0, 4.0, l.wisp) * 3.0;
        if d > amp * 0.65 + 1.0 {
            return 0.0;
        }
        if d < -(amp * 0.65 + deep * 2.0) && y > l.base_rough * 1.8 + deep * lerp(1.0, 2.5, l.wisp) {
            return lwc;
        }
        // Some edges are crisp (growing towers), others are evaporating.
        let soft = smoothstep(-0.25, 0.55, self.f.fbm(p + self.evolution_offset(b * 2.6), b * 2.6, 2, 70));
        let edge = l.edge.max(0.5) * lerp(1.0, 4.0, soft * l.wisp);
        // The anvil is ice: smooth and blurred, without cauliflower detail.
        let ice = if l.kind == CloudKind::Cumulonimbus { smoothstep(0.72, 0.9, y / l.height) } else { 0.0 };
        let edge = edge * (1.0 + 2.0 * ice);
        if d > -(amp * 0.65 + edge * 2.0) {
            // Billows are weaker near the base, which sits at the condensation level.
            let k = if layer { 1.0 } else { lerp(0.35, 1.0, smoothstep(0.0, 0.22, y01)) } * (1.0 - 0.6 * ice);
            let oct = l.octaves.clamp(1, 9);
            let norm: f32 = (0..oct).map(|o| l.gain.powi(o as i32)).sum();
            let (mut a, mut s, mut sum, mut left) = (1.0f32, b, 0.0f32, norm);
            let mut r = q;
            for o in 0..oct {
                // Even if all remaining octaves were at their maximum, the point would stay outside.
                if d - ((sum + left) / norm - 0.52) * 1.25 * amp * k > edge * 1.6 {
                    return 0.0;
                }
                sum += a * self.f.billow(r, s, 100 + o);
                left -= a;
                a *= l.gain;
                s *= 0.47;
                r += Vec3::new(0.37, 0.71, 0.13) * s;
            }
            d -= (sum / norm - 0.52) * 1.25 * amp * k;
            if l.wisp > 0.0 && d > -edge * 1.6 {
                let n = self.f.fbm(q - Vec3::Y * wv.x, b * 0.42, 4, 80);
                d += n * edge * 1.1 * (0.35 + soft) * l.wisp;
            }
        }
        // Flat base.
        let br = l.base_rough;
        let floor = -y + br * self.f.fbm(p + self.evolution_offset(b * 1.8), b * 1.8, 3, 90);
        let base = floor / lerp(1.0, 2.5, l.wisp);
        let d = d.max(base);
        let x = (-d / edge).clamp(0.0, 1.0);
        if x <= 0.0 {
            return 0.0;
        }
        let dens = x * x * (3.0 - 2.0 * x);
        // Water content grows with height almost adiabatically.
        dens * lwc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(s: &Shape, n: usize) -> Vec<f32> {
        let mut r = Rng::new(1, 1);
        (0..n).map(|_| s.density(s.origin + s.size * Vec3::new(r.f(), r.f(), r.f()), &s.prims)).collect()
    }

    #[test]
    fn every_kind_is_a_partly_filled_box() {
        for &kind in CloudKind::ALL {
            let s = Shape::new(&CloudLayer::of(kind));
            assert!(s.size.min_element() > 0.0 && s.origin.is_finite() && s.size.is_finite());
            let v = probe(&s, 3000);
            assert!(v.iter().all(|d| (0.0..=1.0).contains(d)), "{kind:?}");
            let full = v.iter().filter(|d| **d > 0.0).count();
            assert!(full > 15 && full < 2900, "{kind:?}: {full} of 3000");
        }
    }

    /// Clouds must not be cut off by the walls of their box.
    #[test]
    fn nothing_sticks_out_of_the_box() {
        for &kind in CloudKind::ALL {
            let s = Shape::new(&CloudLayer::of(kind));
            let mut r = Rng::new(2, 2);
            let hero = matches!(kind, CloudKind::Cumulus | CloudKind::Cumulonimbus);
            for _ in 0..3000 {
                let mut u = Vec3::new(r.f(), r.f(), r.f());
                // The sides of a repeating layer are not walls.
                let a = if hero { (r.f() * 3.0) as usize } else { 1 };
                u[a] = if r.f() < 0.5 { 0.0 } else { 1.0 };
                let d = s.density(s.origin + s.size * u, &s.prims);
                assert!(d < 0.02, "{kind:?}: {d} at {u}");
            }
        }
    }

    #[test]
    fn repeating_layers_keep_periodic_tangent_geometry() {
        let l = CloudLayer { repeat: true, ..CloudLayer::of(CloudKind::Stratocumulus) };
        let flat = Shape::new(&l);
        let earth = EarthFrame::new(55.8, 49.1, crate::earth::EarthModel::Geoid);
        let curved = Shape::with_earth(&l, &earth);
        assert!(curved.repeat);
        assert!(curved.earth.is_none());
        assert_eq!(curved.origin, flat.origin);
        assert_eq!(curved.size, flat.size);
    }

    #[test]
    fn evolution_phase_changes_the_shape() {
        for &kind in CloudKind::ALL {
            let still = Shape::new(&CloudLayer::of(kind));
            let evolved = Shape::new(&CloudLayer { evolution_phase: 1.3, ..CloudLayer::of(kind) });
            assert_ne!(probe(&still, 500), probe(&evolved, 500), "{kind:?}");
            assert_eq!(probe(&still, 100), probe(&Shape::new(&CloudLayer::of(kind)), 100));
        }
    }

    #[test]
    fn seed_changes_the_shape_and_repeats_it() {
        for &kind in CloudKind::ALL {
            let l = CloudLayer::of(kind);
            let v = probe(&Shape::new(&l), 800);
            assert_eq!(v, probe(&Shape::new(&l), 800));
            assert_ne!(v, probe(&Shape::new(&CloudLayer { seed: 8, ..l }), 800), "{kind:?}");
        }
    }

    #[test]
    fn coverage_controls_the_amount_of_cloud() {
        for kind in [CloudKind::CumulusField, CloudKind::Stratocumulus, CloudKind::Altocumulus, CloudKind::Stratus, CloudKind::Cirrus] {
            let v = [0.2, 0.5, 0.9].map(|coverage| {
                let s = Shape::new(&CloudLayer { coverage, ..CloudLayer::of(kind) });
                probe(&s, 4000).iter().filter(|d| **d > 0.05).count()
            });
            assert!(v[0] < v[1] && v[1] < v[2], "{kind:?}: {v:?}");
        }
    }

    /// Culling is only an optimization: the density stays the same.
    #[test]
    fn culling_does_not_change_the_density() {
        for kind in [CloudKind::Cumulus, CloudKind::Cumulonimbus, CloudKind::CumulusField] {
            let s = Shape::new(&CloudLayer::of(kind));
            let mut r = Rng::new(3, 3);
            let half = s.size.max_element() / 80.0;
            let (mut full, mut wrong) = (0, 0);
            for _ in 0..1500 {
                let mid = s.origin + s.size * Vec3::new(r.f(), r.f(), r.f());
                let mut near = s.prims.clone();
                let some = s.cull(mid, half * 1.7321, &mut near);
                let p = mid + Vec3::new(r.range(-half, half), r.range(-half, half), r.range(-half, half));
                let exact = s.density(p, &s.prims);
                let fast = if some { s.density(p, &near) } else { 0.0 };
                full += (exact > 0.0) as u32;
                wrong += ((exact - fast).abs() > 0.02) as u32;
            }
            assert!(full > 30 && wrong * 200 <= full, "{kind:?}: {wrong} of {full} differ");
        }
    }
}
