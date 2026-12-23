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
    let mut c = h.rgb.clone();
    bloom(&mut c, h.w, h.h, p.bloom, p.bloom_radius);
    let e = exposure(h, p);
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

/// The format follows the extension; EXR/HDR hold the original linear radiance without grading.
pub fn save(h: &Hdr, p: &Post, transparent: bool, path: &Path) -> Result<(), String> {
    let (w, hh) = (h.w as u32, h.h as u32);
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let err = |e: image::ImageError| e.to_string();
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
            let c = develop(h, p);
            if ext.starts_with('j') {
                // Dithering against 8-bit banding in the sky.
                let mut rng = Rng::new(9, 9);
                let d = c.iter().flat_map(|c| c.to_array()).map(|v| (v * 255.0 + rng.f()).min(255.0) as u8).collect();
                let i: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_raw(w, hh, d).unwrap();
                let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
                let e = image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(f), 96);
                return i.write_with_encoder(e).map_err(err);
            }
            let q = |v: f32| (v * 65535.0 + 0.5) as u16;
            if transparent {
                // Color was accumulated over a 0 background: divide by alpha so that edges do not darken.
                let un = Hdr {
                    rgb: h.rgb.iter().zip(&h.alpha).map(|(c, a)| *c / a.max(1e-3)).collect(),
                    ..h.clone()
                };
                let c = develop(&un, p);
                let d = c.iter().zip(&h.alpha).flat_map(|(c, a)| [q(c.x), q(c.y), q(c.z), q(a.min(1.0))]).collect();
                let i: ImageBuffer<Rgba<u16>, Vec<u16>> = ImageBuffer::from_raw(w, hh, d).unwrap();
                return i.save(path).map_err(err);
            }
            let d = c.iter().flat_map(|c| [q(c.x), q(c.y), q(c.z)]).collect();
            let i: ImageBuffer<Rgb<u16>, Vec<u16>> = ImageBuffer::from_raw(w, hh, d).unwrap();
            i.save(path).map_err(err)
        }
        _ => Err(format!("unknown format \"{ext}\" (available: png, jpg, tiff, exr, hdr)")),
    }
}
