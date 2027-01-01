//! Equirectangular HDR environment maps.
//!
//! HDR and EXR files are already linear. Other image formats are interpreted
//! as sRGB and converted to linear radiance before they reach a renderer.
use glam::Vec3;
use std::f32::consts::{PI, TAU};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct EnvironmentMap {
    pub width: u32,
    pub height: u32,
    pixels: Vec<Vec3>,
}

impl EnvironmentMap {
    /// Load and, for very large panoramas, downsample an environment image.
    /// The cap keeps the GPU storage binding and project rendering predictable.
    pub fn load(path: &Path) -> Result<Self, String> {
        let image = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (width, height) = (image.width(), image.height());
        if width == 0 || height == 0 {
            return Err(format!("{}: empty image", path.display()));
        }
        let mut rgba = image.to_rgba32f();
        let scale = (1024.0 / width as f32).min(512.0 / height as f32).min(1.0);
        if scale < 1.0 {
            let w = (width as f32 * scale).round().max(1.0) as u32;
            let h = (height as f32 * scale).round().max(1.0) as u32;
            rgba = image::imageops::resize(&rgba, w, h, image::imageops::FilterType::Triangle);
        }
        let linear = !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("exr"));
        let pixels = rgba
            .pixels()
            .map(|p| {
                let mut c = Vec3::new(p[0], p[1], p[2]);
                c = c.max(Vec3::ZERO);
                if linear {
                    c = Vec3::new(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z));
                }
                if c.is_finite() { c } else { Vec3::ZERO }
            })
            .collect();
        Ok(Self { width: rgba.width(), height: rgba.height(), pixels })
    }

    /// Bilinear lookup in the same world frame as the panorama projection.
    /// `rotation` is in radians and turns the environment around world Y.
    pub fn sample(&self, direction: Vec3, rotation: f32) -> Vec3 {
        if self.width == 0 || self.height == 0 || direction.length_squared() < 1e-20 {
            return Vec3::ZERO;
        }
        let d = direction.normalize();
        let azimuth = d.x.atan2(d.z) + rotation;
        let elevation = d.y.clamp(-1.0, 1.0).asin();
        let u = (azimuth / TAU + 0.5).rem_euclid(1.0) * self.width as f32 - 0.5;
        let v = (0.5 - elevation / PI) * self.height as f32 - 0.5;
        let x = u.floor() as i32;
        let y = v.floor() as i32;
        let (fx, fy) = (u - x as f32, v - y as f32);
        let w = self.width as i32;
        let h = self.height as i32;
        let get = |x: i32, y: i32| {
            let x = x.rem_euclid(w) as u32;
            let y = y.clamp(0, h - 1) as u32;
            self.pixels[(y * self.width + x) as usize]
        };
        get(x, y).lerp(get(x + 1, y), fx).lerp(get(x, y + 1).lerp(get(x + 1, y + 1), fx), fy)
    }

    pub fn is_empty(&self) -> bool {
        self.pixels.is_empty()
    }

    pub(crate) fn pixels(&self) -> &[Vec3] {
        &self.pixels
    }

    #[cfg(test)]
    pub(crate) fn synthetic() -> Self {
        Self { width: 2, height: 1, pixels: vec![Vec3::new(1.0, 0.2, 0.1), Vec3::new(0.1, 0.4, 2.0)] }
    }

    #[cfg(test)]
    pub(crate) fn constant(value: Vec3) -> Self {
        Self { width: 1, height: 1, pixels: vec![value] }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_wraps_and_rotates() {
        let map = EnvironmentMap {
            width: 4,
            height: 1,
            pixels: vec![Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE],
        };
        let a = map.sample(Vec3::Z, 0.0);
        let b = map.sample(Vec3::Z, PI);
        assert!(a.is_finite() && b.is_finite());
        assert_ne!(a, b);
        assert_eq!(map.sample(Vec3::ZERO, 0.0), Vec3::ZERO);
    }

    #[test]
    fn missing_environment_is_an_error() {
        assert!(EnvironmentMap::load(Path::new("this-file-does-not-exist.hdr")).is_err());
    }

    #[test]
    fn srgb_conversion_is_linear_at_black_and_white() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert!(srgb_to_linear(0.5) < 0.5);
    }
}
