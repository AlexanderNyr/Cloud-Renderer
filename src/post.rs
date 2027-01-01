//! Post-processing in linear HDR, tone mapping and saving.
use crate::render::{lum, Hdr};
use crate::rng::Rng;
use crate::settings::{Post, ToneMap};
use glam::{Mat3, Vec3};
use image::{ImageBuffer, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use rayon::prelude::*;
use std::path::Path;

/// Non-local means driven by the measured variance: smooths noise, not detail.
pub fn denoise(h: &Hdr, strength: f32) -> Hdr {
    if strength <= 0.0 || h.w < 8 || h.h < 8 {
        return h.clone();
    }
    let clean = despike(h);
    let h = &clean;
    let mut out = h.clone();
    let (w, hh) = (h.w as i32, h.h as i32);
    // The variance itself is noisy, so average it over a 3×3 window.
    let var = blur_box(&h.var, h.w, h.h, 1);
    let y: Vec<f32> = h.rgb.iter().map(|c| lum(*c)).collect();
    let k2 = strength * strength;
    let r = 6i32;
    let mut acc = h.rgb.clone();
    let mut wsum = vec![1.0f32; y.len()];
    for dy in -r..=r {
        for dx in -r..=r {
            if dx == 0 && dy == 0 {
                continue;
            }
            let at = |i: usize| {
                let (x, yy) = (i as i32 % w + dx, i as i32 / w + dy);
                (x >= 0 && yy >= 0 && x < w && yy < hh).then(|| (yy * w + x) as usize)
            };
            let dist: Vec<f32> = (0..y.len())
                .into_par_iter()
                .map(|i| match at(i) {
                    Some(j) => {
                        let d = y[i] - y[j];
                        (d * d - (var[i] + var[j].min(var[i]))) / (1e-10 + k2 * (var[i] + var[j]))
                    }
                    None => 1e3,
                })
                .collect();
            let dist = blur_box(&dist, h.w, h.h, 2);
            acc.par_iter_mut().zip(wsum.par_iter_mut()).enumerate().for_each(|(i, (a, s))| {
                if let Some(j) = at(i) {
                    let k = (-dist[i].max(0.0)).exp();
                    if k > 1e-4 {
                        *a += h.rgb[j] * k;
                        *s += k;
                    }
                }
            });
        }
    }
    out.rgb = acc.iter().zip(&wsum).map(|(a, s)| *a / *s).collect();
    out
}

/// Isolated outliers (fireflies) are pulled down to the third brightest neighbor.
fn despike(h: &Hdr) -> Hdr {
    let mut o = h.clone();
    let (w, hh) = (h.w as i32, h.h as i32);
    o.rgb.par_iter_mut().zip(o.var.par_iter_mut()).enumerate().for_each(|(i, (c, v))| {
        let (x, y) = (i as i32 % w, i as i32 / w);
        let mut n = [0.0f32; 24];
        let mut k = 0;
        for dy in -2..=2 {
            for dx in -2..=2 {
                if dx != 0 || dy != 0 {
                    let j = (y + dy).clamp(0, hh - 1) * w + (x + dx).clamp(0, w - 1);
                    n[k] = lum(h.rgb[j as usize]);
                    k += 1;
                }
            }
        }
        n.sort_unstable_by(f32::total_cmp);
        let (cap, l) = (n[21], lum(*c));
        // A bright pixel with low variance is detail (such as the solar limb): leave it alone.
        if l > cap * 1.05 && *v > (0.15 * (l - cap)).powi(2) {
            *c *= cap / l;
            *v *= (cap / l).powi(2);
        }
    });
    o
}

fn blur_box(v: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut a = vec![0.0; v.len()];
    a.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let (l, e) = (x.saturating_sub(r), (x + r).min(w - 1));
            *o = v[y * w + l..=y * w + e].iter().sum::<f32>() / (e - l + 1) as f32;
        }
    });
    let mut b = vec![0.0; v.len()];
    b.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (l, e) = (y.saturating_sub(r), (y + r).min(h - 1));
        for (x, o) in row.iter_mut().enumerate() {
            *o = (l..=e).map(|j| a[j * w + x]).sum::<f32>() / (e - l + 1) as f32;
        }
    });
    b
}

/// Lens glow: a sum of Gaussians of different radii.
fn bloom(c: &mut [Vec3], w: usize, h: usize, k: f32, radius: f32) {
    if k <= 0.0 {
        return;
    }
    let mut sum = vec![Vec3::ZERO; c.len()];
    for (m, share) in [(0.25f32, 0.5f32), (1.0, 0.3), (4.0, 0.2)] {
        let s = (w.max(h) as f32 * radius * 0.01 * m).max(0.7);
        // Large radii are computed on a downscaled copy.
        let f = ((s / 3.0) as usize).max(1);
        let (sw, sh) = (w.div_ceil(f), h.div_ceil(f));
        let mut a = vec![Vec3::ZERO; sw * sh];
        let mut n = vec![0.0f32; sw * sh];
        for y in 0..h {
            for x in 0..w {
                let i = y / f * sw + x / f;
                a[i] += c[y * w + x].min(Vec3::splat(1e4));
                n[i] += 1.0;
            }
        }
        a.iter_mut().zip(&n).for_each(|(a, n)| *a /= *n);
        let sg = s / f as f32;
        let r = (sg * 3.0).ceil() as i32;
        let ker: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sg * sg)).exp()).collect();
        let ks: f32 = ker.iter().sum();
        for horizontal in [true, false] {
            let src = a.clone();
            a.par_iter_mut().enumerate().for_each(|(i, o)| {
                let (x, y) = ((i % sw) as i32, (i / sw) as i32);
                let mut t = Vec3::ZERO;
                for (j, kv) in ker.iter().enumerate() {
                    let j = j as i32 - r;
                    let (xx, yy) = if horizontal { (x + j, y) } else { (x, y + j) };
                    t += src[(yy.clamp(0, sh as i32 - 1) * sw as i32 + xx.clamp(0, sw as i32 - 1)) as usize] * *kv;
                }
                *o = t / ks;
            });
        }
        sum.par_iter_mut().enumerate().for_each(|(i, o)| {
            let g = |v: usize, n: usize| {
                let t = (((v as f32) + 0.5) / f as f32 - 0.5).clamp(0.0, (n - 1) as f32);
                let i = (t as usize).min(n.saturating_sub(2));
                (i, (i + 1).min(n - 1), t - i as f32)
            };
            let (x0, x1, fx) = g(i % w, sw);
            let (y0, y1, fy) = g(i / w, sh);
            let v = a[y0 * sw + x0].lerp(a[y0 * sw + x1], fx).lerp(a[y1 * sw + x0].lerp(a[y1 * sw + x1], fx), fy);
            *o += v * share;
        });
    }
    c.par_iter_mut().zip(&sum).for_each(|(a, b)| *a = a.lerp(*b, k.min(1.0)));
}

fn agx(c: Vec3) -> Vec3 {
    let m = Mat3::from_cols_array(&[
        0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772,
        0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104,
    ]);
    let v = m * c.max(Vec3::splat(1e-10));
    let v = Vec3::new(v.x.max(1e-10).log2(), v.y.max(1e-10).log2(), v.z.max(1e-10).log2());
    let x = ((v + 12.47393) / (4.026069 + 12.47393)).clamp(Vec3::ZERO, Vec3::ONE);
    let (x2, x4) = (x * x, x * x * x * x);
    let y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
    let inv = Mat3::from_cols_array(&[
        1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417,
        -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116,
    ]);
    // AgX outputs values already encoded with gamma 2.2: convert back to linear.
    (inv * y).max(Vec3::ZERO).powf(2.2)
}

fn aces(c: Vec3) -> Vec3 {
    let a = Mat3::from_cols_array(&[0.59719, 0.076, 0.0284, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777]);
    let b = Mat3::from_cols_array(&[1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602]);
    let v = a * c;
    b * ((v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.432951) + 0.238081))
}

fn hable(c: Vec3) -> Vec3 {
    let f = |x: Vec3| (x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.5) + 0.06) - 0.0666667;
    f(c * 2.6) / f(Vec3::splat(11.2))
}

/// Expose for the bright areas: clouds stay light but not blown out.
pub fn exposure(h: &Hdr, p: &Post) -> f32 {
    let mut k = 0.7;
    if p.auto_exposure {
        let mut v: Vec<f32> =
            h.rgb.iter().zip(&h.alpha).filter(|(_, a)| **a > 0.5).map(|(c, _)| lum(*c)).filter(|x| *x > 0.0).collect();
        if !v.is_empty() {
            v.sort_unstable_by(f32::total_cmp);
            let hi = v[v.len() * 94 / 100];
            let geo = (v.iter().map(|x| x.ln()).sum::<f32>() / v.len() as f32).exp();
            k = (1.35 / hi).min(0.42 / geo);
        }
    }
    k * p.ev.exp2()
}

/// Final image: sRGB gamma, 0..1.
pub fn develop(h: &Hdr, p: &Post) -> Vec<Vec3> {
    develop_at(h, p, exposure(h, p))
}

/// The same with a given exposure: neighboring frames of a video must not flicker.
pub fn develop_at(h: &Hdr, p: &Post, e: f32) -> Vec<Vec3> {
    let mut c = h.rgb.clone();
    bloom(&mut c, h.w, h.h, p.bloom, p.bloom_radius);
    let wb = Vec3::new(1.0 + 0.25 * p.temperature, 1.0 - 0.15 * p.tint, 1.0 - 0.25 * p.temperature);
    let (w, hh) = (h.w as f32, h.h as f32);
    c.par_iter_mut().enumerate().for_each(|(i, v)| {
        let (x, y) = ((i % h.w) as f32 / w - 0.5, (i / h.w) as f32 / hh - 0.5);
        let vig = 1.0 - p.vignette * ((x * x + y * y) * 2.0).powf(1.2);
        let l = *v * wb * e * vig;
        let t = match p.tonemap {
            ToneMap::AgX => agx(l),
            ToneMap::Aces => aces(l),
            ToneMap::Filmic => hable(l),
            ToneMap::Reinhard => l * (1.0 + lum(l) / 16.0) / (1.0 + lum(l)),
            ToneMap::Linear => l,
        }
        .clamp(Vec3::ZERO, Vec3::ONE);
        let t = Vec3::splat(lum(t)).lerp(t, p.saturation).max(Vec3::ZERO);
        // Contrast around middle gray in gamma space.
        let g = t.map(encode);
        let mut g = (g - 0.45) * p.contrast + 0.45;
        if p.grain > 0.0 {
            g += Rng::new(i as u64, 5).gauss() * p.grain * 0.06;
        }
        *v = g.clamp(Vec3::ZERO, Vec3::ONE);
    });
    c
}

fn encode(x: f32) -> f32 {
    if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

pub const FORMATS: &[(&str, &str)] =
    &[("png", "PNG 16-bit"), ("jpg", "JPEG"), ("tiff", "TIFF 16-bit"), ("exr", "Linear HDR OpenEXR"), ("hdr", "Radiance HDR")];

/// Color of a transparent frame without the 0 background it was accumulated over, so that edges do not darken.
pub fn straight(h: &Hdr) -> Hdr {
    Hdr { rgb: h.rgb.iter().zip(&h.alpha).map(|(c, a)| *c / a.max(1e-3)).collect(), ..h.clone() }
}

/// Whether `save` can write this file: a known extension and an existing folder. Asked before a long render.
pub fn check_path(path: &Path) -> Result<(), String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "tif" | "tiff" | "exr" | "hdr") {
        return Err(format!("unknown format \"{ext}\" (available: png, jpg, tiff, exr, hdr)"));
    }
    match path.parent() {
        Some(d) if !d.as_os_str().is_empty() && !d.is_dir() => Err(format!("no such folder: {}", d.display())),
        _ if path.is_dir() => Err(format!("{} is a folder", path.display())),
        _ => Ok(()),
    }
}

/// The format follows the extension; EXR/HDR hold the original linear radiance without grading.
pub fn save(h: &Hdr, p: &Post, transparent: bool, path: &Path) -> Result<(), String> {
    let (w, hh) = (h.w as u32, h.h as u32);
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let err = |e: image::ImageError| e.to_string();
    check_path(path)?;
    match ext.as_str() {
        "exr" => {
            let d = h.rgb.iter().zip(&h.alpha).flat_map(|(c, a)| [c.x, c.y, c.z, *a]).collect();
            let i: Rgba32FImage = ImageBuffer::from_raw(w, hh, d).unwrap();
            i.save(path).map_err(err)
        }
        "hdr" => {
            let d = h.rgb.iter().flat_map(|c| c.to_array()).collect();
            let i: Rgb32FImage = ImageBuffer::from_raw(w, hh, d).unwrap();
            i.save(path).map_err(err)
        }
        "png" | "tif" | "tiff" | "jpg" | "jpeg" => {
            if ext.starts_with('j') {
                // JPEG has no alpha channel. Unpremultiply first, then flatten onto
                // white instead of saving the black background used during accumulation.
                let c = if transparent { develop(&straight(h), p) } else { develop(h, p) };
                // Dithering against 8-bit banding in the sky.
                let mut rng = Rng::new(9, 9);
                let d = c
                    .iter()
                    .zip(&h.alpha)
                    .flat_map(|(c, a)| {
                        let a = if transparent { (*a).clamp(0.0, 1.0) } else { 1.0 };
                        let c = if transparent { *c * a + Vec3::ONE * (1.0 - a) } else { *c };
                        c.to_array()
                    })
                    .map(|v| (v * 255.0 + rng.f()).min(255.0) as u8)
                    .collect();
                let i: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, hh, d).unwrap();
                let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
                let e = image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(f), 96);
                return i.write_with_encoder(e).map_err(err);
            }
            let q = |v: f32| (v * 65535.0 + 0.5) as u16;
            if transparent {
                let c = develop(&straight(h), p);
                let d = c.iter().zip(&h.alpha).flat_map(|(c, a)| [q(c.x), q(c.y), q(c.z), q(a.min(1.0))]).collect();
                let i: ImageBuffer<Rgba<u16>, Vec<u16>> = ImageBuffer::from_raw(w, hh, d).unwrap();
                return i.save(path).map_err(err);
            }
            let d = develop(h, p).iter().flat_map(|c| [q(c.x), q(c.y), q(c.z)]).collect();
            let i: ImageBuffer<Rgb<u16>, Vec<u16>> = ImageBuffer::from_raw(w, hh, d).unwrap();
            i.save(path).map_err(err)
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> Vec3) -> Hdr {
        let rgb: Vec<Vec3> = (0..w * h).map(|i| f(i % w, i / w)).collect();
        Hdr { w, h, alpha: vec![1.0; w * h], var: vec![0.0; w * h], rgb }
    }
    fn plain() -> Post {
        Post { auto_exposure: false, bloom: 0.0, contrast: 1.0, saturation: 1.0, tonemap: ToneMap::Linear, ..Default::default() }
    }

    #[test]
    fn tone_curves_are_monotonic_and_bounded() {
        for &tonemap in ToneMap::ALL {
            let h = image(200, 1, |x, _| Vec3::splat(1e-4 * 1.08f32.powi(x as i32)));
            let v = develop(&h, &Post { tonemap, ..plain() });
            assert!(v.iter().all(|c| c.is_finite() && c.min_element() >= 0.0 && c.max_element() <= 1.0), "{tonemap:?}");
            assert!(v.windows(2).all(|w| w[1].y >= w[0].y - 1e-3), "{tonemap:?} is not monotonic");
            assert!(v[0].y < 0.1 && v[199].y > 0.9, "{tonemap:?}: {} {}", v[0], v[199]);
            // Gray stays gray.
            assert!(v.iter().all(|c| c.max_element() - c.min_element() < 0.02), "{tonemap:?} is tinted");
        }
    }

    #[test]
    fn extreme_radiance_does_not_break_the_picture() {
        let h = image(16, 16, |x, y| Vec3::splat(if (x + y) % 3 == 0 { 1e9 } else if x == 1 { 1e-30 } else { 0.0 }));
        for &tonemap in ToneMap::ALL {
            for auto_exposure in [false, true] {
                let p = Post { tonemap, auto_exposure, grain: 1.0, vignette: 1.0, denoise: 1.0, ..Default::default() };
                let v = develop(&denoise(&h, 1.0), &p);
                assert!(v.iter().all(|c| c.is_finite() && c.min_element() >= 0.0 && c.max_element() <= 1.0), "{tonemap:?}");
            }
        }
        assert!(develop(&image(9, 9, |_, _| Vec3::ZERO), &Post::default()).iter().all(|c| c.is_finite()));
    }

    #[test]
    fn exposure_follows_the_scene() {
        let p = Post { auto_exposure: true, ..plain() };
        let h = image(32, 32, |x, _| Vec3::splat(0.1 + x as f32 * 0.02));
        let bright = image(32, 32, |x, _| Vec3::splat(8.0 * (0.1 + x as f32 * 0.02)));
        assert!((exposure(&h, &p) / exposure(&bright, &p) - 8.0).abs() < 1e-3);
        assert!((exposure(&h, &Post { ev: 2.0, ..p.clone() }) / exposure(&h, &p) - 4.0).abs() < 1e-4);
        // A transparent background does not count.
        let mut t = h.clone();
        t.rgb.extend(vec![Vec3::splat(1e6); 32]);
        t.alpha.extend(vec![0.0; 32]);
        t.var.extend(vec![0.0; 32]);
        assert_eq!(exposure(&t, &p), exposure(&h, &p));
    }

    #[test]
    fn denoising_removes_noise_and_keeps_edges() {
        let mut r = Rng::new(1, 1);
        let noise: Vec<f32> = (0..64 * 48).map(|_| 0.1 * r.gauss()).collect();
        let clean = |x: usize| if x < 32 { 1.0 } else { 3.0 };
        let mut h = image(64, 48, |x, y| Vec3::splat(clean(x) + noise[y * 64 + x]));
        h.var = vec![0.01; h.rgb.len()];
        let err = |h: &Hdr| (h.rgb.iter().enumerate().map(|(i, c)| (c.y - clean(i % 64)).powi(2)).sum::<f32>() / h.rgb.len() as f32).sqrt();
        let d = denoise(&h, 1.0);
        assert!(err(&d) < 0.4 * err(&h), "{} -> {}", err(&h), err(&d));
        assert!(d.rgb[20 * 64 + 31].y < 1.3 && d.rgb[20 * 64 + 32].y > 2.7, "blurred edge");
        assert_eq!(denoise(&h, 0.0).rgb, h.rgb);
        // A frame without noise is not touched, and tiny frames are accepted.
        let flat = image(20, 20, |x, y| Vec3::new(1.0, 2.0, (x * y) as f32 * 0.01));
        assert!(denoise(&flat, 1.0).rgb.iter().zip(&flat.rgb).all(|(a, b)| (*a - *b).abs().max_element() < 1e-3));
        for (w, hh) in [(1, 1), (3, 40), (40, 1)] {
            assert_eq!(denoise(&image(w, hh, |_, _| Vec3::ONE), 1.0).rgb.len(), w * hh);
        }
    }

    #[test]
    fn single_firefly_is_removed() {
        let mut h = image(20, 20, |_, _| Vec3::ONE);
        h.rgb[210] = Vec3::splat(500.0);
        h.var = vec![1e-4; 400];
        h.var[210] = 250_000.0;
        assert!(denoise(&h, 0.5).rgb[210].y < 2.0);
    }

    #[test]
    fn bloom_spreads_light_without_creating_it() {
        let total = |c: &[Vec3]| c.iter().map(|c| c.y).sum::<f32>();
        for (w, h, radius) in [(65, 65, 2.0), (64, 48, 10.0), (200, 30, 6.0)] {
            let mut c = image(w, h, |x, y| if (x, y) == (w / 2, h / 2) { Vec3::splat(100.0) } else { Vec3::ZERO }).rgb;
            bloom(&mut c, w, h, 0.3, radius);
            assert!((total(&c) / 100.0 - 1.0).abs() < 0.15, "{}", total(&c));
            assert!(c[h / 2 * w + w / 2 + 3].y > 0.0 && c[h / 2 * w + w / 2].y < 100.0);
        }
        for (w, h) in [(1, 1), (1, 30), (7, 2)] {
            let mut c = vec![Vec3::ONE; w * h];
            bloom(&mut c, w, h, 0.5, 10.0);
            assert!(c.iter().all(|c| (c.y - 1.0).abs() < 1e-3), "a flat image must stay flat: {w}x{h}");
        }
    }

    #[test]
    fn color_controls() {
        let h = image(1, 1, |_, _| Vec3::splat(0.3));
        let v = |p: Post| develop(&h, &p)[0];
        let warm = v(Post { temperature: 0.5, ..plain() });
        assert!(warm.x > warm.z);
        let green = v(Post { tint: -0.5, ..plain() });
        assert!(green.y > green.x);
        let red = image(1, 1, |_, _| Vec3::new(0.5, 0.1, 0.1));
        let gray = develop(&red, &Post { saturation: 0.0, ..plain() })[0];
        assert!((gray.x - gray.z).abs() < 1e-5);
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("cloud_render_unit_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    #[test]
    fn every_format_can_be_read_back() {
        let h = image(23, 11, |x, y| Vec3::new(x as f32 * 0.04, y as f32 * 0.08, 0.2));
        let p = plain();
        let want = develop(&h, &p);
        for (ext, _) in FORMATS.iter().chain(&[("jpeg", ""), ("tif", ""), ("PNG", "")]) {
            let f = temp(&format!("a.{ext}"));
            save(&h, &p, false, &f).unwrap();
            let i = image::open(&f).unwrap();
            assert_eq!((i.width(), i.height()), (23, 11), "{ext}");
            let linear = matches!(*ext, "exr" | "hdr");
            for (k, px) in i.to_rgb32f().pixels().enumerate() {
                let (a, b) = (Vec3::from(px.0), if linear { h.rgb[k] } else { want[k] });
                let tol = match *ext { "exr" => 1e-6, "hdr" => 0.01, "jpg" | "jpeg" => 0.06, _ => 1e-4 };
                assert!((a - b).abs().max_element() < tol, "{ext}: {a} vs {b}");
            }
            std::fs::remove_file(f).unwrap();
        }
    }

    /// The edge of a cloud on a transparent background has the color of the cloud, not of the black behind it.
    #[test]
    fn transparent_edges_do_not_darken() {
        let mut h = image(10, 1, |x, _| Vec3::splat(0.5 * x as f32 / 9.0));
        h.alpha = (0..10).map(|x| x as f32 / 9.0).collect();
        let f = temp("alpha.png");
        save(&h, &plain(), true, &f).unwrap();
        let i = image::open(&f).unwrap().to_rgba32f();
        assert_eq!(i.get_pixel(0, 0).0[3], 0.0);
        for x in 1..10 {
            let (a, b) = (i.get_pixel(x, 0).0, i.get_pixel(9, 0).0);
            assert!((a[0] - b[0]).abs() < 1e-3, "{x}: {a:?} vs {b:?}");
            assert!((a[3] - x as f32 / 9.0).abs() < 1e-3);
        }
        std::fs::remove_file(f).unwrap();
    }

    #[test]
    fn jpeg_flattens_transparency_onto_white() {
        let mut h = image(16, 16, |_, _| Vec3::ZERO);
        h.alpha = vec![0.0; 16 * 16];
        let f = temp("alpha.jpg");
        save(&h, &plain(), true, &f).unwrap();
        let i = image::open(&f).unwrap().to_rgb8();
        assert!(i.pixels().all(|p| p.0.iter().all(|v| *v >= 250)), "transparent JPEG must not be black");
        std::fs::remove_file(f).unwrap();
    }

    #[test]
    fn bad_paths_are_reported() {
        let h = image(2, 2, |_, _| Vec3::ONE);
        for name in ["a.bmp", "a", "a.", "no/such/folder/a.png"] {
            assert!(check_path(&temp(name)).is_err(), "{name}");
            assert!(save(&h, &plain(), false, &temp(name)).is_err(), "{name}");
        }
        for name in ["a.png", "b.JPG", "c.tiff", "d.v2.exr"] {
            assert_eq!(check_path(&temp(name)), Ok(()));
        }
        assert_eq!(check_path(Path::new("cloud.png")), Ok(()));
    }
}
