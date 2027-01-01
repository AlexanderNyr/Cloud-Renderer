//! Earth shape and height datums.
//!
//! The renderer uses a local east/up/north frame at the observer.  The
//! reference surface is either the WGS-84 ellipsoid or the EGM2008 geoid.  The
//! ellipsoid is represented by a full quadratic in the local tangent frame;
//! this is exact for the affine local frame and avoids subtracting large
//! Earth-centred coordinates in the shaders.  The geoid is represented by the
//! same height field plus a local quadratic fit of its undulation.

use crate::terrain;
use glam::{DVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub const WGS84_A_KM: f64 = 6_378.137;
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;
pub const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
pub const WGS84_B_KM: f64 = WGS84_A_KM * (1.0 - WGS84_F);
const EARTH_RADIUS_M: f64 = 6_371_008.8;
const GEOID_GRID_STEP_M: f64 = 100_000.0;
const GEOID_WIDTH: usize = 4320;
const GEOID_HEIGHT: usize = 2161;
const GEOID_OFFSET_M: f64 = -108.0;
const GEOID_SCALE_M: f64 = 0.003;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EarthModel {
    /// WGS-84 ellipsoid; altitudes are ellipsoidal heights.
    #[default]
    Ellipsoid,
    /// EGM2008 geoid; altitudes are orthometric heights above mean sea level.
    Geoid,
}

impl EarthModel {
    pub const ALL: &'static [Self] = &[Self::Ellipsoid, Self::Geoid];
    pub fn label(self) -> &'static str {
        match self {
            Self::Ellipsoid => "WGS-84 ellipsoid",
            Self::Geoid => "EGM2008 geoid",
        }
    }
}

/// A compact, local polynomial for geoid undulation N, in meters.
/// N(x,z) = n0 + gx*x + gz*z + qxx*x*x/2 + qxz*x*z + qzz*z*z/2.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GeoidPolynomial {
    pub n0: f64,
    pub gx: f64,
    pub gz: f64,
    pub qxx: f64,
    pub qxz: f64,
    pub qzz: f64,
}

impl GeoidPolynomial {
    pub fn at(self, x: f64, z: f64) -> f64 {
        self.n0 + self.gx * x + self.gz * z + 0.5 * self.qxx * x * x + self.qxz * x * z + 0.5 * self.qzz * z * z
    }
    pub fn gradient(self, x: f64, z: f64) -> (f64, f64) {
        (self.gx + self.qxx * x + self.qxz * z, self.gz + self.qxz * x + self.qzz * z)
    }
}

/// Local Earth frame.  Coordinates passed to the surface methods are meters
/// in the renderer's east/up/north convention (X=east, Y=up, Z=north).
///
/// The private ellipsoid coefficients use meters throughout:
/// `F(x,y,z) = qa*y² + qb*y + qxx*x² + qxz*x*z + qzz*z²
///             + qxy*x*y + qzy*z*y`.
/// There is no constant or linear x/z term because the origin is on the
/// ellipsoid and east/north are tangent to it.
#[derive(Clone, Debug, PartialEq)]
pub struct EarthFrame {
    pub model: EarthModel,
    pub latitude: f64,
    pub longitude: f64,
    /// Ellipsoid surface point at the reference latitude/longitude, km.
    pub origin: DVec3,
    pub east: DVec3,
    pub north: DVec3,
    pub up: DVec3,
    pub undulation: GeoidPolynomial,
    /// Use the real SRTM15 terrain (mountains, seas, lakes) instead of
    /// the smooth ellipsoid/geoid reference surface for ground hits.
    pub terrain: bool,
    cos_lat: f64,
    qa: f64,
    qb: f64,
    qxx: f64,
    qxz: f64,
    qzz: f64,
    qxy: f64,
    qzy: f64,
}

fn geoid_values() -> &'static [u16] {
    static VALUES: OnceLock<Vec<u16>> = OnceLock::new();
    VALUES.get_or_init(|| {
        let bytes = include_bytes!("../assets/geoid/egm2008-5.u16");
        bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
    })
}

/// Bilinear EGM2008 undulation in meters above the WGS-84 ellipsoid.
/// The embedded GeographicLib grid has five arc-minute postings.  Keeping the
/// original 16-bit samples avoids both a large float32 asset and the local
/// smoothing introduced by a one-degree grid.
pub fn geoid_height(latitude: f64, longitude: f64) -> f64 {
    let v = geoid_values();
    if v.len() != GEOID_WIDTH * GEOID_HEIGHT {
        return 0.0;
    }
    let lat = latitude.clamp(-90.0, 90.0);
    let lon = longitude.rem_euclid(360.0);
    let row = (90.0 - lat) * 12.0;
    let col = lon * 12.0;
    let r0 = (row.floor() as usize).min(GEOID_HEIGHT - 1);
    let c0 = (col.floor() as usize) % GEOID_WIDTH;
    let r1 = (r0 + 1).min(GEOID_HEIGHT - 1);
    let c1 = (c0 + 1) % GEOID_WIDTH;
    let fr = row - r0 as f64;
    let fc = col - c0 as f64;
    let at = |r: usize, c: usize| GEOID_OFFSET_M + GEOID_SCALE_M * v[r * GEOID_WIDTH + c] as f64;
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let a = mix(at(r0, c0), at(r0, c1), fc);
    let b = mix(at(r1, c0), at(r1, c1), fc);
    mix(a, b, fr)
}

/// Destination on a spherical approximation, used only to fit the smooth
/// large-scale geoid undulation around the observer.
fn offset_lat_lon(latitude: f64, longitude: f64, east_m: f64, north_m: f64) -> (f64, f64) {
    let lat = latitude.to_radians();
    let lon = longitude.to_radians();
    let distance = (east_m * east_m + north_m * north_m).sqrt() / EARTH_RADIUS_M;
    if distance < 1e-12 {
        return (latitude, longitude);
    }
    let bearing = east_m.atan2(north_m);
    let (sd, cd) = distance.sin_cos();
    let (sl, cl) = lat.sin_cos();
    let lat2 = (sl * cd + cl * sd * bearing.cos()).clamp(-1.0, 1.0).asin();
    let lon2 = lon + (bearing.sin() * sd * cl).atan2(cd - sl * lat2.sin());
    (lat2.to_degrees(), lon2.to_degrees().rem_euclid(360.0))
}

fn sample_geoid_offset(latitude: f64, longitude: f64, east: f64, north: f64) -> f64 {
    let (lat, lon) = offset_lat_lon(latitude, longitude, east, north);
    geoid_height(lat, lon)
}

/// Fit a quadratic to EGM2008 around the observer.  The fit is deliberately
/// local: it supplies both the height datum and the geoid's contribution to
/// surface curvature and plumb-line direction.
fn geoid_polynomial(latitude: f64, longitude: f64) -> GeoidPolynomial {
    let l = GEOID_GRID_STEP_M;
    let n0 = sample_geoid_offset(latitude, longitude, 0.0, 0.0);
    let xp = sample_geoid_offset(latitude, longitude, l, 0.0);
    let xm = sample_geoid_offset(latitude, longitude, -l, 0.0);
    let zp = sample_geoid_offset(latitude, longitude, 0.0, l);
    let zm = sample_geoid_offset(latitude, longitude, 0.0, -l);
    let xzp = sample_geoid_offset(latitude, longitude, l, l);
    let xzm = sample_geoid_offset(latitude, longitude, l, -l);
    let xmp = sample_geoid_offset(latitude, longitude, -l, l);
    let xmm = sample_geoid_offset(latitude, longitude, -l, -l);
    GeoidPolynomial {
        n0,
        gx: (xp - xm) / (2.0 * l),
        gz: (zp - zm) / (2.0 * l),
        qxx: (xp - 2.0 * n0 + xm) / (l * l),
        qzz: (zp - 2.0 * n0 + zm) / (l * l),
        qxz: (xzp - xzm - xmp + xmm) / (4.0 * l * l),
    }
}

impl EarthFrame {
    pub fn new(latitude_deg: f32, longitude_deg: f32, model: EarthModel) -> Self {
        let latitude = latitude_deg.clamp(-90.0, 90.0) as f64;
        let longitude = (longitude_deg as f64).rem_euclid(360.0);
        let phi = latitude.to_radians();
        let lambda = longitude.to_radians();
        let (sp, cp) = phi.sin_cos();
        let (sl, cl) = lambda.sin_cos();
        let n = WGS84_A_KM / (1.0 - WGS84_E2 * sp * sp).sqrt();
        let origin = DVec3::new(n * cp * cl, n * cp * sl, n * (1.0 - WGS84_E2) * sp);
        // ECEF -> local east/north/up.  `up` is the ellipsoid normal.
        let east = DVec3::new(-sl, cl, 0.0);
        let north = DVec3::new(-sp * cl, -sp * sl, cp);
        let up = DVec3::new(cp * cl, cp * sl, sp);
        let undulation = geoid_polynomial(latitude, longitude);

        let metric = |v: DVec3| {
            (v.x * v.x + v.y * v.y) / (WGS84_A_KM * WGS84_A_KM) + v.z * v.z / (WGS84_B_KM * WGS84_B_KM)
        };
        let dot_metric = |a: DVec3, b: DVec3| {
            (a.x * b.x + a.y * b.y) / (WGS84_A_KM * WGS84_A_KM) + a.z * b.z / (WGS84_B_KM * WGS84_B_KM)
        };
        // Convert the ECEF quadratic to the local meter-based polynomial.
        // In particular, retain the mixed horizontal/vertical terms: they
        // are what makes this the same ellipsoid as the ECEF intersection.
        let qa = metric(up) / 1.0e6;
        let qb = 2.0 * dot_metric(origin, up) / 1000.0;
        let qxx = metric(east) / 1.0e6;
        let qzz = metric(north) / 1.0e6;
        let qxz = 2.0 * dot_metric(east, north) / 1.0e6;
        let qxy = 2.0 * dot_metric(east, up) / 1.0e6;
        let qzy = 2.0 * dot_metric(north, up) / 1.0e6;
        Self { model, latitude, longitude, origin, east, north, up, undulation, terrain: false, cos_lat: phi.cos(), qa, qb, qxx, qxz, qzz, qxy, qzy }
    }

    /// Coefficients shared with the WGSL renderers.  Ellipsoid coefficients
    /// use meters throughout; the last vector contains the two mixed terms
    /// and the atmospheric radius.  The remaining vectors contain the local
    /// geoid quadratic and model flag.
    pub fn shader_coefficients(&self) -> [[f32; 4]; 4] {
        [
            [self.qa as f32, self.qb as f32, self.qxx as f32, self.qxz as f32],
            [self.qzz as f32, self.undulation.n0 as f32, self.undulation.gx as f32, self.undulation.gz as f32],
            [
                self.undulation.qxx as f32,
                self.undulation.qxz as f32,
                self.undulation.qzz as f32,
                if self.model == EarthModel::Geoid { 1.0 } else { 0.0 },
            ],
            [self.qxy as f32, self.qzy as f32, 0.0, 0.0],
        ]
    }

    /// East/north/up basis at an arbitrary local sidereal angle.  At
    /// `theta = longitude` this is exactly the stored ECEF basis.
    pub fn basis_at_theta(&self, theta: f64) -> (DVec3, DVec3, DVec3) {
        let phi = self.latitude.to_radians();
        let (sp, cp) = phi.sin_cos();
        let (st, ct) = theta.sin_cos();
        (
            DVec3::new(-st, ct, 0.0),
            DVec3::new(-sp * ct, -sp * st, cp),
            DVec3::new(cp * ct, cp * st, sp),
        )
    }

    /// Geocentric radius of the selected local reference surface, in km.
    /// The atmospheric LUTs remain spherical, but their planet radius and
    /// height datum now follow the selected Earth model instead of a fixed
    /// flat/spherical shortcut.
    pub fn atmosphere_radius_km(&self) -> f64 {
        let undulation = if self.model == EarthModel::Geoid { self.undulation.n0 / 1000.0 } else { 0.0 };
        self.origin.length() + undulation
    }

    /// WGS-84 observer position in Earth-centered equatorial coordinates.
    /// `height_m` is above the selected reference surface.  In geoid mode the
    /// orthometric height is converted to ellipsoidal height with h = H + N.
    pub fn observer_vector(&self, height_m: f32) -> DVec3 {
        self.observer_vector_at_theta(height_m, self.longitude.to_radians())
    }

    /// Observer vector in the true equator of date. `theta` is local sidereal
    /// time, as used by the ephemeris module.
    pub fn observer_vector_at_theta(&self, height_m: f32, theta: f64) -> DVec3 {
        let phi = self.latitude.to_radians();
        let (sp, cp) = phi.sin_cos();
        let n = WGS84_A_KM / (1.0 - WGS84_E2 * sp * sp).sqrt();
        let n_geoid = if self.model == EarthModel::Geoid { self.undulation.n0 } else { 0.0 };
        let h = height_m as f64 / 1000.0 + n_geoid / 1000.0;
        DVec3::new((n + h) * cp * theta.cos(), (n + h) * cp * theta.sin(), (n * (1.0 - WGS84_E2) + h) * sp)
    }

    /// Ellipsoid height in the local vertical line, without geoid undulation.
    fn ellipsoid_y(&self, x: f64, z: f64) -> f64 {
        let c = self.qxx * x * x + self.qxz * x * z + self.qzz * z * z;
        let b = self.qb + self.qxy * x + self.qzy * z;
        let disc = (b * b - 4.0 * self.qa * c).max(0.0).sqrt();
        if c.abs() < 1e-30 {
            0.0
        } else {
            // Stable near root of qa*y² + b*y + c = 0.
            2.0 * c / (-b - disc)
        }
    }

    /// Height of the selected reference surface above the local ellipsoid
    /// tangent point, in meters.  In geoid mode this includes the absolute
    /// undulation N, so the local origin and the ECEF observer vector agree.
    pub fn surface_y(&self, x: f64, z: f64) -> f64 {
        let ellipsoid = self.ellipsoid_y(x, z);
        if self.model == EarthModel::Geoid { ellipsoid + self.undulation.at(x, z) } else { ellipsoid }
    }

    /// Enable or disable real terrain (SRTM15) for ground intersections.
    /// Cloud baking, atmosphere heights and astronomy keep using the
    /// smooth reference surface either way.
    pub fn set_terrain(&mut self, on: bool) {
        self.terrain = on;
    }

    /// Geographic coordinates of a local east/north point (meters).
    /// Linear local approximation: accurate to well under one terrain
    /// cell (11 km) over the whole 500 km renderer domain.
    pub fn lat_lon(&self, x: f64, z: f64) -> (f64, f64) {
        const DEG_PER_M: f64 = 180.0 / (std::f64::consts::PI * EARTH_RADIUS_M);
        let lat = self.latitude + z * DEG_PER_M;
        let lon = self.longitude + x * DEG_PER_M / self.cos_lat.max(0.02);
        (lat, lon)
    }

    /// Height of the real terrain surface (land, lake surface or sea
    /// level) above the local ellipsoid tangent point, in meters.
    /// Oceans and seas sit at sea level (the geoid), land and lakes at
    /// their SRTM15 elevation above it. Equals `surface_y` when terrain
    /// is disabled.
    pub fn terrain_surface_y(&self, x: f64, z: f64) -> f64 {
        let base = self.surface_y(x, z);
        if !self.terrain {
            return base;
        }
        let (lat, lon) = self.lat_lon(x, z);
        let h = terrain::elevation_m(lat, lon);
        // Sea level is the geoid: in ellipsoid mode the reference
        // surface does not include the undulation yet.
        let extra = if self.model == EarthModel::Ellipsoid {
            self.undulation.at(x, z)
        } else {
            0.0
        };
        base + extra + h.max(0.0)
    }

    /// Height above the terrain surface at a local renderer point, meters.
    pub fn terrain_height_m(&self, p: Vec3) -> f64 {
        p.y as f64 - self.terrain_surface_y(p.x as f64, p.z as f64)
    }

    pub(crate) fn terrain_height_m_xyz(&self, x: f64, y: f64, z: f64) -> f64 {
        y - self.terrain_surface_y(x, z)
    }

    /// Gradient of the terrain surface (numeric, 1 km central difference).
    /// Falls back to the analytic reference gradient when terrain is off.
    pub fn surface_gradient_terrain(&self, x: f64, z: f64) -> (f64, f64) {
        if !self.terrain {
            return self.surface_gradient(x, z);
        }
        const D: f64 = 1000.0;
        let gx = (self.terrain_surface_y(x + D, z) - self.terrain_surface_y(x - D, z)) / (2.0 * D);
        let gz = (self.terrain_surface_y(x, z + D) - self.terrain_surface_y(x, z - D)) / (2.0 * D);
        (gx, gz)
    }

    /// Outward normal of the terrain surface in local coordinates.
    pub fn normal_terrain(&self, p: Vec3) -> Vec3 {
        let (fx, fz) = self.surface_gradient_terrain(p.x as f64, p.z as f64);
        Vec3::new(-fx as f32, 1.0, -fz as f32).normalize()
    }

    /// Gradient of `surface_y` with respect to local east/north coordinates.
    pub fn surface_gradient(&self, x: f64, z: f64) -> (f64, f64) {
        let y = self.ellipsoid_y(x, z);
        let fy = 2.0 * self.qa * y + self.qb + self.qxy * x + self.qzy * z;
        let fx = 2.0 * self.qxx * x + self.qxz * z + self.qxy * y;
        let fz = 2.0 * self.qzz * z + self.qxz * x + self.qzy * y;
        let (mut gx, mut gz) = if fy.abs() > 1e-20 { (-fx / fy, -fz / fy) } else { (0.0, 0.0) };
        if self.model == EarthModel::Geoid {
            let (nx, nz) = self.undulation.gradient(x, z);
            gx += nx;
            gz += nz;
        }
        (gx, gz)
    }

    /// Height above the selected surface at a local renderer point, meters.
    pub fn height_m(&self, p: Vec3) -> f64 {
        self.height_m_xyz(p.x as f64, p.y as f64, p.z as f64)
    }

    pub(crate) fn height_m_xyz(&self, x: f64, y: f64, z: f64) -> f64 {
        y - self.surface_y(x, z)
    }

    pub fn height_km(&self, p: Vec3) -> f64 {
        self.height_m(p) * 1e-3
    }

    /// Outward normal of the selected reference surface in local coordinates.
    pub fn normal(&self, p: Vec3) -> Vec3 {
        let (fx, fz) = self.surface_gradient(p.x as f64, p.z as f64);
        Vec3::new(-fx as f32, 1.0, -fz as f32).normalize()
    }

    /// Tangent vectors along the local east and north height-field axes.
    /// At a flat surface these are exactly X and Z; on a curved surface they
    /// include the surface gradient instead of assuming a flat `Y` basis.
    pub fn surface_tangents(&self, p: Vec3) -> (Vec3, Vec3) {
        let (fx, fz) = self.surface_gradient(p.x as f64, p.z as f64);
        (
            Vec3::new(1.0, fx as f32, 0.0).normalize(),
            Vec3::new(0.0, fz as f32, 1.0).normalize(),
        )
    }

    /// Convert direction components from the ellipsoid tangent frame to the
    /// selected surface's local vertical frame.  It is identity for WGS-84
    /// and accounts for the geoid's local plumb-line deflection.
    ///
    /// If `Q` rotates the ellipsoid basis into the geoid basis, components
    /// are converted with `Q⁻¹`, not with `Q`.
    pub fn surface_rotation(&self) -> Quat {
        let normal = self.normal(Vec3::ZERO);
        let axis = Vec3::Y.cross(normal);
        let sine = axis.length();
        if sine < 1e-7 {
            return Quat::IDENTITY;
        }
        let angle = sine.atan2(Vec3::Y.dot(normal).clamp(-1.0, 1.0));
        Quat::from_axis_angle(axis / sine, angle).conjugate()
    }

    /// Zenith cosine of a distant direction at a local point.
    pub fn zenith_cos(&self, p: Vec3, direction: Vec3) -> f32 {
        direction.dot(self.normal(p)).clamp(-1.0, 1.0)
    }

    /// Positive intersections of the local ellipsoid quadratic with a ray.
    /// The ray origin and direction are in meters and a unit direction.
    fn ellipsoid_roots(&self, o: Vec3, d: Vec3) -> [Option<f64>; 2] {
        const MAX_T: f64 = 2_000_000.0;
        let (ox, oy, oz) = (o.x as f64, o.y as f64, o.z as f64);
        let (dx, dy, dz) = (d.x as f64, d.y as f64, d.z as f64);
        let a = self.qa * dy * dy
            + self.qxx * dx * dx
            + self.qzz * dz * dz
            + self.qxz * dx * dz
            + self.qxy * dx * dy
            + self.qzy * dz * dy;
        let b = self.qb * dy
            + 2.0 * self.qa * oy * dy
            + 2.0 * self.qxx * ox * dx
            + 2.0 * self.qzz * oz * dz
            + self.qxz * (ox * dz + oz * dx)
            + self.qxy * (ox * dy + oy * dx)
            + self.qzy * (oz * dy + oy * dz);
        let c = self.qb * oy
            + self.qa * oy * oy
            + self.qxx * ox * ox
            + self.qzz * oz * oz
            + self.qxz * ox * oz
            + self.qxy * ox * oy
            + self.qzy * oz * oy;
        let mut roots = [None, None];
        let mut n = 0;
        let mut push = |t: f64| {
            if t.is_finite() && t > 1e-4 && t <= MAX_T && n < 2 {
                roots[n] = Some(t);
                n += 1;
            }
        };
        if a.abs() > 1e-30 {
            let disc = b * b - 4.0 * a * c;
            if disc >= 0.0 {
                let root = disc.sqrt();
                let q = -0.5 * (b + if b < 0.0 { -root } else { root });
                if q.abs() > 1e-30 {
                    push(q / a);
                    push(c / q);
                } else {
                    push((-b - root) / (2.0 * a));
                    push((-b + root) / (2.0 * a));
                }
            }
        } else if b.abs() > 1e-30 {
            push(-c / b);
        }
        roots
    }

    /// Refine an ellipsoid intersection on the geoid height field.
    fn refine_geoid(&self, o: Vec3, d: Vec3, mut t: f64) -> Option<f64> {
        const MAX_T: f64 = 2_000_000.0;
        for _ in 0..40 {
            let x = o.x as f64 + d.x as f64 * t;
            let y = o.y as f64 + d.y as f64 * t;
            let z = o.z as f64 + d.z as f64 * t;
            let h = self.height_m_xyz(x, y, z);
            if h.abs() < 0.05 {
                return (t > 0.0 && t <= MAX_T).then_some(t);
            }
            let (fx, fz) = self.surface_gradient(x, z);
            let dh = d.y as f64 - fx * d.x as f64 - fz * d.z as f64;
            if dh.abs() < 1e-12 {
                break;
            }
            let next = (t - h / dh).clamp(0.0, MAX_T);
            if (next - t).abs() < 0.005 {
                t = next;
                break;
            }
            t = next;
        }
        let x = o.x as f64 + d.x as f64 * t;
        let y = o.y as f64 + d.y as f64 * t;
        let z = o.z as f64 + d.z as f64 * t;
        (self.height_m_xyz(x, y, z).abs() < 2.0 && t > 0.0 && t <= MAX_T).then_some(t)
    }

    /// Refine an ellipsoid intersection on the real terrain height field.
    fn refine_terrain(&self, o: Vec3, d: Vec3, mut t: f64) -> Option<f64> {
        const MAX_T: f64 = 2_000_000.0;
        for _ in 0..40 {
            let x = o.x as f64 + d.x as f64 * t;
            let y = o.y as f64 + d.y as f64 * t;
            let z = o.z as f64 + d.z as f64 * t;
            let h = self.terrain_height_m_xyz(x, y, z);
            if h.abs() < 0.05 {
                return (t > 0.0 && t <= MAX_T).then_some(t);
            }
            let (fx, fz) = self.surface_gradient_terrain(x, z);
            let dh = d.y as f64 - fx * d.x as f64 - fz * d.z as f64;
            if dh.abs() < 1e-12 {
                break;
            }
            let next = (t - h / dh).clamp(0.0, MAX_T);
            if (next - t).abs() < 0.005 {
                t = next;
                break;
            }
            t = next;
        }
        let x = o.x as f64 + d.x as f64 * t;
        let y = o.y as f64 + d.y as f64 * t;
        let z = o.z as f64 + d.z as f64 * t;
        (self.terrain_height_m_xyz(x, y, z).abs() < 2.0 && t > 0.0 && t <= MAX_T).then_some(t)
    }

    /// Distance to the selected surface along a local ray, in meters.
    /// The ellipsoid uses the exact local quadratic intersection.  The geoid
    /// refines both possible ellipsoid roots on the undulating height field.
    /// With real terrain enabled, intersections are refined on the SRTM15
    /// height field instead (sea level where the terrain is below it).
    pub fn ground_hit(&self, o: Vec3, d: Vec3) -> Option<f32> {
        const MAX_T: f64 = 2_000_000.0;
        let h0 = self.height_m(o);
        if h0 <= 0.0 {
            return Some(0.0);
        }
        if d.length_squared() < 1e-20 {
            return None;
        }
        let d = d.normalize();
        let roots = self.ellipsoid_roots(o, d);
        if self.terrain {
            let h0t = self.terrain_height_m_xyz(o.x as f64, o.y as f64, o.z as f64);
            if h0t <= 0.0 {
                return Some(0.0);
            }
            let mut candidates = roots.into_iter().flatten().collect::<Vec<_>>();
            if d.y < 0.0 {
                let t = h0t / -(d.y as f64);
                if t.is_finite() && t > 1e-4 && t <= MAX_T {
                    candidates.push(t);
                }
            }
            let mut hits = candidates
                .into_iter()
                .filter_map(|t| self.refine_terrain(o, d, t))
                .collect::<Vec<_>>();
            if hits.is_empty() {
                // March to bracket the first crossing: an upward or
                // horizontal ray can still hit a mountain wall ahead even
                // though it never meets the smooth reference surface
                // (no ellipsoid root to start Newton from).
                let mut t = 0.0f64;
                let mut step = 250.0f64;
                let mut prev = 0.0f64;
                while t < MAX_T {
                    t += step;
                    let x = o.x as f64 + d.x as f64 * t;
                    let y = o.y as f64 + d.y as f64 * t;
                    let z = o.z as f64 + d.z as f64 * t;
                    // Stop once the ray is far above any possible terrain.
                    if y - self.surface_y(x, z) > 12000.0 {
                        break;
                    }
                    if self.terrain_height_m_xyz(x, y, z) <= 0.0 {
                        for cand in [prev, t, 0.5 * (prev + t)] {
                            if cand > 1e-4 {
                                if let Some(hit) = self.refine_terrain(o, d, cand) {
                                    hits.push(hit);
                                }
                            }
                        }
                        break;
                    }
                    prev = t;
                    step = (step * 1.5).min(5000.0);
                }
            }
            hits.sort_by(|a, b| a.total_cmp(b));
            return hits.first().map(|t| *t as f32);
        }
        if self.model == EarthModel::Ellipsoid {
            return roots.into_iter().flatten().min_by(|a, b| a.total_cmp(b)).map(|t| t as f32);
        }
        let mut candidates = roots.into_iter().flatten().collect::<Vec<_>>();
        // A geoid undulation can make a grazing ray hit even when the
        // ellipsoid quadratic misses.  A vertical-plane guess supplies a
        // Newton starting point for that case; it is accepted only after
        // convergence on the actual selected height field.
        if d.y < 0.0 {
            let t = h0 / -(d.y as f64);
            if t.is_finite() && t > 1e-4 && t <= MAX_T {
                candidates.push(t);
            }
        }
        let mut hits = candidates
            .into_iter()
            .filter_map(|t| self.refine_geoid(o, d, t))
            .collect::<Vec<_>>();
        hits.sort_by(|a, b| a.total_cmp(b));
        hits.first().map(|t| *t as f32)
    }

    /// Convert a local renderer direction to the same local frame at another
    /// horizontal position.  This is the small-angle form of the change of
    /// the local vertical caused by Earth curvature.
    pub fn rotate_direction(&self, from: Vec3, to: Vec3, direction: Vec3) -> Vec3 {
        let n0 = self.normal(from);
        let n1 = self.normal(to);
        let axis = n0.cross(n1);
        if axis.length_squared() < 1e-12 {
            return direction;
        }
        let angle = n0.dot(n1).clamp(-1.0, 1.0).acos();
        // The basis at `to` is rotated relative to the basis at `from`;
        // component conversion uses the inverse of that basis rotation.
        glam::Quat::from_axis_angle(axis.normalize(), angle).conjugate() * direction
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgs84_axes_and_geoid_are_present() {
        assert!((WGS84_A_KM - 6378.137).abs() < 1e-9);
        assert!((WGS84_B_KM - 6356.752_314_245).abs() < 1e-6);
        let k = EarthFrame::new(55.7864, 49.1065, EarthModel::Geoid);
        assert!((k.undulation.n0 - 3.25).abs() < 0.05, "{}", k.undulation.n0);
        assert!((k.surface_y(0.0, 0.0) - k.undulation.n0).abs() < 1e-8);
        assert!(k.surface_y(100_000.0, 0.0) < 0.0);
        assert!(k.height_m(Vec3::new(100_000.0, 1000.0, 0.0)) > 1000.0);
    }

    #[test]
    fn ellipsoid_surface_has_curvature_and_normal() {
        let e = EarthFrame::new(0.0, 0.0, EarthModel::Ellipsoid);
        assert!(e.surface_y(100_000.0, 0.0) < -700.0);
        let n = e.normal(Vec3::new(100_000.0, 0.0, 0.0));
        assert!(n.x > 0.0 && n.y > 0.99);
        let hit = e.ground_hit(Vec3::new(0.0, 1000.0, 0.0), -Vec3::Y).unwrap();
        assert!((hit - 1000.0).abs() < 0.1, "{hit}");
    }

    #[test]
    fn ground_hit_uses_the_same_surface_as_height_field() {
        for model in EarthModel::ALL {
            for lat in [0.0, 55.7864, -35.0] {
                let e = EarthFrame::new(lat, 49.1065, *model);
                let x = 100_000.0;
                let z = -50_000.0;
                let surface = e.surface_y(x as f64, z as f64) as f32;
                let o = Vec3::new(x, surface + 1000.0, z);
                let d = Vec3::new(0.03, -1.0, -0.02).normalize();
                let t = e.ground_hit(o, d).expect("downward ray must hit");
                let p = o + d * t;
                let h = e.height_m(p);
                assert!(h.abs() < 2.1, "{model:?} {lat}: {h} m at {t}");
            }
        }
    }

    #[test]
    fn local_frame_rotation_converts_components_in_the_inverse_direction() {
        let e = EarthFrame::new(0.0, 0.0, EarthModel::Ellipsoid);
        let to = Vec3::new(100_000.0, e.surface_y(100_000.0, 0.0) as f32, 0.0);
        let rotated = e.rotate_direction(Vec3::ZERO, to, Vec3::Y);
        // At the equator the local up tilts east.  A fixed upward vector has
        // a negative east component in the tilted frame, not a positive one.
        assert!(rotated.x < 0.0 && rotated.y > 0.0, "{rotated}");

        let g = EarthFrame::new(55.7864, 49.1065, EarthModel::Geoid);
        let normal = g.normal(Vec3::ZERO);
        let converted = g.surface_rotation() * normal;
        assert!((converted - Vec3::Y).length() < 1e-5, "{converted}");
    }

    #[test]
    fn sidereal_basis_matches_the_ecef_frame() {
        let e = EarthFrame::new(55.7864, 49.1065, EarthModel::Ellipsoid);
        let (east, north, up) = e.basis_at_theta(e.longitude.to_radians());
        assert!((east - e.east).length() < 1e-12);
        assert!((north - e.north).length() < 1e-12);
        assert!((up - e.up).length() < 1e-12);
        assert!(e.atmosphere_radius_km() > 6_300.0 && e.atmosphere_radius_km() < 6_400.0);
    }

    #[test]
    fn geoid_changes_the_height_datum() {
        let lat = 55.7864;
        let lon = 49.1065;
        let e = EarthFrame::new(lat, lon, EarthModel::Ellipsoid);
        let g = EarthFrame::new(lat, lon, EarthModel::Geoid);
        assert!((e.undulation.n0 - g.undulation.n0).abs() < 1e-9);
        assert!(g.surface_y(100_000.0, 0.0) != e.surface_y(100_000.0, 0.0));
        let h = 100.0;
        assert!((g.observer_vector(h).length() - e.observer_vector(h).length()).abs() > 0.001);
        assert!((g.atmosphere_radius_km() - e.atmosphere_radius_km()).abs() > 0.001);
    }

    #[test]
    fn terrain_surface_follows_real_elevation() {
        // Everest area: the terrain surface is thousands of metres above
        // the geoid reference surface.
        let mut e = EarthFrame::new(27.99, 86.93, EarthModel::Geoid);
        e.set_terrain(true);
        assert!(e.terrain_surface_y(0.0, 0.0) > 4000.0, "{}", e.terrain_surface_y(0.0, 0.0));
        // With terrain off, terrain_surface_y is exactly the reference surface.
        let off = EarthFrame::new(27.99, 86.93, EarthModel::Geoid);
        assert!((off.terrain_surface_y(0.0, 0.0) - off.surface_y(0.0, 0.0)).abs() < 1e-9);
        // A downward ray from 10 km above the terrain hits the terrain.
        let o = Vec3::new(0.0, e.terrain_surface_y(0.0, 0.0) as f32 + 10000.0, 0.0);
        let t = e.ground_hit(o, -Vec3::Y).unwrap();
        assert!((t - 10000.0).abs() < 1.0, "{t}");
        // In the open Pacific the terrain surface is sea level, not bathymetry.
        let mut p = EarthFrame::new(0.0, -150.0, EarthModel::Geoid);
        p.set_terrain(true);
        let sea = p.terrain_surface_y(0.0, 0.0);
        let plain = p.surface_y(0.0, 0.0);
        assert!((sea - plain).abs() < 2.0, "sea {sea} vs plain {plain}");
        // Ellipsoid and geoid models agree on the terrain surface datum.
        let mut pe = EarthFrame::new(0.0, -150.0, EarthModel::Ellipsoid);
        pe.set_terrain(true);
        assert!((pe.terrain_surface_y(0.0, 0.0) - sea).abs() < 2.0);
    }
}
