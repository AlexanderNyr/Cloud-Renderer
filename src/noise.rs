//! Noise periodic in X/Z, so a cloud layer repeats seamlessly to the horizon.
use glam::{IVec3, Vec3};

#[inline(always)]
fn hash(p: IVec3, seed: u32) -> u32 {
    let mut h = (p.x as u32).wrapping_mul(0x8DA6_B343)
        ^ (p.y as u32).wrapping_mul(0xD816_3841)
        ^ (p.z as u32).wrapping_mul(0xCB1A_B31F)
        ^ seed.wrapping_mul(0x9E37_79B9);
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB_352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

#[inline(always)]
fn wrap(p: IVec3, per: (i32, i32)) -> IVec3 {
    IVec3::new(p.x.rem_euclid(per.0), p.y, p.z.rem_euclid(per.1))
}

#[inline(always)]
fn grad(h: u32, d: Vec3) -> f32 {
    // Gradients towards the cube edges, as in Perlin noise.
    let h = h & 15;
    let u = if h < 8 { d.x } else { d.y };
    let v = if h < 4 { d.y } else if h == 12 || h == 14 { d.x } else { d.z };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

/// Gradient noise, roughly [-1, 1].
pub fn perlin(p: Vec3, per: (i32, i32), seed: u32) -> f32 {
    let f = p.floor();
    let i = f.as_ivec3();
    let d = p - f;
    let u = d * d * d * (d * (d * 6.0 - 15.0) + 10.0);
    let mut c = [0.0f32; 8];
    for (k, v) in c.iter_mut().enumerate() {
        let o = IVec3::new((k & 1) as i32, ((k >> 1) & 1) as i32, ((k >> 2) & 1) as i32);
        *v = grad(hash(wrap(i + o, per), seed), d - o.as_vec3());
    }
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x0 = l(c[0], c[1], u.x);
    let x1 = l(c[2], c[3], u.x);
    let x2 = l(c[4], c[5], u.x);
    let x3 = l(c[6], c[7], u.x);
    l(l(x0, x1, u.y), l(x2, x3, u.y), u.z)
}

/// The 27 cells around a point, the closest first: a near point found early saves looking into the far cells.
const AROUND: [IVec3; 27] = {
    let mut v = [IVec3::ZERO; 27];
    let (mut n, mut ring) = (0, 0);
    while ring <= 3 {
        let mut i = 0;
        while i < 27 {
            let (x, y, z) = (i % 3 - 1, i / 9 - 1, i / 3 % 3 - 1);
            if x * x + y * y + z * z == ring {
                v[n] = IVec3::new(x, y, z);
                n += 1;
            }
            i += 1;
        }
        ring += 1;
    }
    v
};

/// Squared distance to the nearest Worley point (in cells). `flat` selects the 2D variant.
pub fn worley(p: Vec3, per: (i32, i32), seed: u32, flat: bool) -> f32 {
    let f = p.floor();
    let i = f.as_ivec3();
    let d = p - f;
    let mut best = 9.0f32;
    for o in &AROUND {
        if flat && o.y != 0 {
            continue;
        }
        // Skip cells that are certainly farther than the point already found.
        let of = o.as_vec3();
        let near = (of - d).max(d - of - Vec3::ONE).max(Vec3::ZERO);
        if !flat && near.length_squared() >= best {
            continue;
        }
        let h = hash(wrap(i + *o, per), seed);
        let mut q = of
            + Vec3::new((h & 1023) as f32 / 1023.0, ((h >> 10) & 1023) as f32 / 1023.0, ((h >> 20) & 1023) as f32 / 1023.0)
            - d;
        if flat {
            q.y = 0.0;
        }
        best = best.min(q.length_squared());
    }
    best
}

/// Noise field bound to a periodic domain of size `dom` (m).
#[derive(Clone, Copy)]
pub struct Field {
    pub dom: (f32, f32),
    pub seed: u32,
}

impl Field {
    /// Scales a point so that the domain holds a whole number of cells of size ~`size`.
    #[inline(always)]
    fn scale(&self, p: Vec3, size: Vec3) -> (Vec3, (i32, i32)) {
        let nx = (self.dom.0 / size.x).round().max(1.0);
        let nz = (self.dom.1 / size.z).round().max(1.0);
        (
            Vec3::new(p.x * nx / self.dom.0, p.y / size.y, p.z * nz / self.dom.1),
            (nx as i32, nz as i32),
        )
    }
    pub fn perlin(&self, p: Vec3, size: f32, s: u32) -> f32 {
        self.perlin_aniso(p, Vec3::splat(size), s)
    }
    pub fn perlin_aniso(&self, p: Vec3, size: Vec3, s: u32) -> f32 {
        let (q, per) = self.scale(p, size);
        perlin(q, per, self.seed.wrapping_add(s.wrapping_mul(7919)))
    }
    pub fn fbm(&self, p: Vec3, size: f32, oct: u32, s: u32) -> f32 {
        self.fbm_aniso(p, Vec3::splat(size), oct, 0.5, s)
    }
    pub fn fbm_aniso(&self, p: Vec3, size: Vec3, oct: u32, gain: f32, s: u32) -> f32 {
        let (mut a, mut sum, mut f) = (1.0, 0.0, 1.0);
        for o in 0..oct {
            sum += a * self.perlin_aniso(p + Vec3::Y * (o as f32 * 13.7 * size.y), size / f, s + o * 31);
            a *= gain;
            f *= 2.03;
        }
        sum
    }
    /// Convex billows: 1 at the cell center, 0 along the seams.
    pub fn billow(&self, p: Vec3, size: f32, s: u32) -> f32 {
        let (q, per) = self.scale(p, Vec3::splat(size));
        1.0 - (worley(q, per, self.seed.wrapping_add(s.wrapping_mul(7919)), false) * 1.25).min(1.0)
    }
    pub fn worley2(&self, p: Vec3, sx: f32, sz: f32, s: u32) -> f32 {
        let (q, per) = self.scale(Vec3::new(p.x, 0.5, p.z), Vec3::new(sx, 1.0, sz));
        worley(q, per, self.seed.wrapping_add(s.wrapping_mul(7919)), true).sqrt()
    }
}

#[inline(always)]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn points(n: usize) -> impl Iterator<Item = Vec3> {
        let mut r = Rng::new(11, 3);
        (0..n).map(move |_| Vec3::new(r.range(-900.0, 900.0), r.range(-500.0, 500.0), r.range(-900.0, 900.0)))
    }

    /// Repeating layers must have no seams.
    #[test]
    fn periodic_in_x_and_z() {
        let f = Field { dom: (512.0, 768.0), seed: 5 };
        for p in points(500) {
            for d in [Vec3::X * 512.0, Vec3::Z * 768.0, Vec3::new(-1024.0, 0.0, 768.0)] {
                for g in [
                    |f: &Field, p| f.fbm(p, 70.0, 3, 1),
                    |f: &Field, p| f.billow(p, 45.0, 2),
                    |f: &Field, p| f.worley2(p, 90.0, 60.0, 3),
                ] {
                    assert!((g(&f, p) - g(&f, p + d)).abs() < 3e-3, "{p} + {d}");
                }
            }
        }
    }

    #[test]
    fn stays_in_range_and_is_continuous() {
        let f = Field { dom: (1000.0, 1000.0), seed: 1 };
        let mut spread = (f32::MAX, f32::MIN);
        for p in points(5000) {
            let v = f.perlin(p, 80.0, 1);
            spread = (spread.0.min(v), spread.1.max(v));
            assert!(v.abs() <= 1.1);
            assert!((0.0..=1.0).contains(&f.billow(p, 80.0, 1)));
            let e = Vec3::splat(0.01);
            assert!((v - f.perlin(p + e, 80.0, 1)).abs() < 2e-3);
            assert!((f.billow(p, 80.0, 1) - f.billow(p + e, 80.0, 1)).abs() < 2e-3);
        }
        assert!(spread.0 < -0.5 && spread.1 > 0.5, "flat noise {spread:?}");
    }

    #[test]
    fn cells_larger_than_the_domain_do_not_divide_by_zero() {
        let f = Field { dom: (10.0, 10.0), seed: 1 };
        assert!(points(100).all(|p| f.fbm(p, 1e5, 4, 1).is_finite() && f.billow(p, 1e5, 1).is_finite()));
    }

    #[test]
    fn smoothstep_and_lerp() {
        assert_eq!([smoothstep(1.0, 3.0, 0.0), smoothstep(1.0, 3.0, 2.0), smoothstep(1.0, 3.0, 9.0)], [0.0, 0.5, 1.0]);
        assert_eq!(smoothstep(1.0, 0.0, 0.25), 1.0 - smoothstep(0.0, 1.0, 0.25));
        assert_eq!(lerp(2.0, 6.0, 0.25), 3.0);
    }

    /// The order of cells and the skipping must not change the nearest distance.
    #[test]
    fn nearest_point_matches_a_full_search() {
        for p in points(3000) {
            let p = p * 0.05;
            let (i, d) = (p.floor().as_ivec3(), p - p.floor());
            let mut best = 9.0f32;
            for k in 0..27 {
                let o = IVec3::new(k % 3 - 1, k / 9 - 1, k / 3 % 3 - 1);
                let h = hash(wrap(i + o, (7, 9)), 3);
                let q = Vec3::new((h & 1023) as f32, ((h >> 10) & 1023) as f32, ((h >> 20) & 1023) as f32) / 1023.0;
                best = best.min((o.as_vec3() + q - d).length_squared());
            }
            assert!((worley(p, (7, 9), 3, false) - best).abs() < 1e-6);
        }
    }
}
