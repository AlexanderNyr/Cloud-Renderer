//! Astronomical sky model.
//!
//! The heavy ephemeris series are evaluated by the MIT-licensed `astro-rust`
//! crate: VSOP87 for the Sun and ELP-2000/82 for the Moon. This module keeps
//! the frame conversions and the observer geometry in one place. Directions
//! use the renderer's convention: X=east, Y=up, Z=north; azimuth is clockwise
//! from north. Angles in `Body::angular_radius` are radians, while altitude
//! and azimuth are degrees for direct use by `SunCfg`.

use crate::settings::{Settings, SkyCfg};
use astro::{aberr, coords::EqPoint, ecliptic, lunar as astro_lunar, nutation, precess, sun as astro_sun, time as astro_time};
use glam::{DVec3, Vec3};
use std::f64::consts::PI;
use std::sync::Arc;

pub const J2000: f64 = 2451545.0;
pub const AU_KM: f64 = 149_597_870.700;
const C_KM_S: f64 = 299_792.458;
const SUN_RADIUS_KM: f64 = 696_000.0;
const MOON_RADIUS_KM: f64 = 1_737.4;
const MEAN_MOON_DISTANCE_KM: f64 = 384_400.0;
// Full Moon / Sun irradiance at mean distances (about 14 magnitudes).
const FULL_MOON_RATIO: f64 = 2.5e-6;
const STAR_SIGMA: f32 = 0.00065;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// Unit direction from the observer to the body, in renderer coordinates.
    pub direction: Vec3,
    /// Topocentric angular radius, radians.
    pub angular_radius: f32,
    /// Topocentric distance, km.
    pub distance_km: f64,
    pub right_ascension: f64,
    pub declination: f64,
    /// Geometric altitude above the horizon, degrees (no refraction).
    pub altitude: f32,
    /// Compass azimuth, degrees clockwise from north.
    pub azimuth: f32,
}
impl Default for Body {
    fn default() -> Self {
        Self {
            direction: Vec3::Y,
            angular_radius: 0.0,
            distance_km: 0.0,
            right_ascension: 0.0,
            declination: 0.0,
            altitude: 90.0,
            azimuth: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EclipseKind {
    None,
    Partial,
    Total,
    Annular,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eclipse {
    pub kind: EclipseKind,
    /// Angular separation of the topocentric centres, radians.
    pub separation: f32,
    /// Fraction of the solar disk still visible, 0..1.
    pub visibility: f32,
    /// NASA eclipse magnitude: diameter ratio for a central eclipse, otherwise
    /// the fraction of the solar diameter covered by the Moon.
    pub magnitude: f32,
}
impl Default for Eclipse {
    fn default() -> Self {
        Self { kind: EclipseKind::None, separation: 0.0, visibility: 1.0, magnitude: 0.0 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Star {
    pub direction: Vec3,
    /// Integrated flux in renderer units; the PSF is applied at render time.
    pub flux: Vec3,
}

/// Everything the renderer needs in addition to the usual `SunCfg`.
#[derive(Clone, Debug, PartialEq)]
pub struct SkyState {
    pub sun: Body,
    pub moon: Body,
    /// Direction from the Moon towards the observer.
    pub moon_view: Vec3,
    /// Direction from the Moon towards the Sun, in renderer coordinates.
    pub moon_sun: Vec3,
    /// Full-Moon irradiance relative to the Sun, including distance but not phase.
    pub moon_full_irradiance: f32,
    /// Lambertian phase law, 1 at full Moon and 0 at new Moon.
    pub moon_phase_law: f32,
    /// Geometric illuminated fraction of the lunar disk, 0..1.
    pub moon_lit: f32,
    /// Radiance gain for the phase-shaded lunar disk.
    pub moon_disk_gain: f32,
    pub show_moon: bool,
    pub show_stars: bool,
    pub stars: Arc<[Star]>,
    pub star_sigma: f32,
    pub eclipse: Eclipse,
    pub jd_utc: f64,
    pub jd_tt: f64,
}
impl Default for SkyState {
    fn default() -> Self {
        Self {
            sun: Body::default(),
            moon: Body::default(),
            moon_view: -Vec3::Y,
            moon_sun: Vec3::Y,
            moon_full_irradiance: 0.0,
            moon_phase_law: 0.0,
            moon_lit: 0.0,
            moon_disk_gain: 0.0,
            show_moon: false,
            show_stars: false,
            stars: Arc::from(Vec::new()),
            star_sigma: STAR_SIGMA,
            eclipse: Eclipse::default(),
            jd_utc: 0.0,
            jd_tt: 0.0,
        }
    }
}
impl SkyState {
    /// Moon irradiance relative to the Sun at the observer, including phase.
    pub fn moon_irradiance(&self) -> f32 {
        self.moon_full_irradiance * self.moon_phase_law
    }
    pub fn enabled(&self) -> bool {
        self.jd_utc > 0.0
    }
}

pub fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

pub fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Julian day at 0h UTC on a Gregorian calendar date.
fn gregorian_jd(year: i32, month: u32, day: u32) -> f64 {
    let (mut y, mut m) = (year as f64, month as f64);
    if m <= 2.0 {
        y -= 1.0;
        m += 12.0;
    }
    let a = (y / 100.0).floor();
    let b = 2.0 - a + (a / 4.0).floor();
    (365.25 * (y + 4716.0)).floor() + (30.6001 * (m + 1.0)).floor() + day as f64 + b - 1524.5
}

/// Convert a local civil date/time and a fixed UTC offset to a UTC Julian day.
pub fn julian_day_utc(year: u32, month: u32, day: u32, hour: f32, utc_offset: f32) -> Result<f64, String> {
    if !(1..=9999).contains(&year) {
        return Err("year must be from 1 to 9999".into());
    }
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year as i32, month) {
        return Err("invalid calendar date".into());
    }
    if !hour.is_finite() || !(0.0..=24.0).contains(&hour) || !utc_offset.is_finite() || !(-14.0..=14.0).contains(&utc_offset) {
        return Err("invalid local time or UTC offset".into());
    }
    Ok(gregorian_jd(year as i32, month, day) + (hour as f64 - utc_offset as f64) / 24.0)
}

/// Inverse of `gregorian_jd`; the returned day includes its fractional part.
fn calendar_decimal(mut jd: f64) -> (i32, u32, f64) {
    jd += 0.5;
    let z = jd.floor() as i64;
    let f = jd - z as f64;
    let a = if z < 2_299_161 {
        z
    } else {
        let alpha = ((z as f64 - 1_867_216.25) / 36_524.25).floor() as i64;
        z + 1 + alpha - (alpha as f64 / 4.0).floor() as i64
    };
    let b = a + 1524;
    let c = ((b as f64 - 122.1) / 365.25).floor() as i64;
    let d = (365.25 * c as f64).floor() as i64;
    let e = ((b - d) as f64 / 30.6001).floor() as i64;
    let day = (b - d) as f64 - (30.6001 * e as f64).floor() + f;
    let month = if e < 14 { e - 1 } else { e - 13 };
    let year = if month > 2 { c - 4716 } else { c - 4715 };
    (year as i32, month as u32, day)
}

/// Keep hand-edited settings in a valid calendar and time range.
pub fn normalize_sky(k: &mut SkyCfg) {
    k.year = k.year.clamp(1, 9999);
    k.month = k.month.clamp(1, 12);
    let mut day = k.day.clamp(1, days_in_month(k.year as i32, k.month));
    let mut hour = if k.hour.is_finite() { k.hour.clamp(0.0, 24.0) } else { 0.0 };
    if hour >= 24.0 {
        hour = 0.0;
        day += 1;
        if day > days_in_month(k.year as i32, k.month) {
            day = 1;
            if k.month == 12 {
                k.month = 1;
                k.year = (k.year + 1).min(9999);
            } else {
                k.month += 1;
            }
        }
    }
    k.day = day;
    k.hour = hour;
    k.utc_offset = if k.utc_offset.is_finite() { k.utc_offset.clamp(-14.0, 14.0) } else { 0.0 };
    k.latitude = if k.latitude.is_finite() { k.latitude.clamp(-90.0, 90.0) } else { 0.0 };
    k.longitude = if k.longitude.is_finite() { k.longitude.clamp(-180.0, 180.0) } else { 0.0 };
    k.observer_alt = if k.observer_alt.is_finite() { k.observer_alt.clamp(-500.0, 90_000.0) } else { 0.0 };
    k.time_lapse_hours = if k.time_lapse_hours.is_finite() { k.time_lapse_hours.clamp(-720.0, 720.0) } else { 0.0 };
}

/// Advance the civil date/time while keeping the UTC offset fixed.
pub fn advance_sky(k: &mut SkyCfg, hours: f32) {
    if !hours.is_finite() || hours == 0.0 {
        return;
    }
    let Ok(jd) = julian_day_utc(k.year, k.month, k.day, k.hour, k.utc_offset) else { return };
    // Add the offset to express the resulting instant in the local civil calendar.
    let local = jd + (hours + k.utc_offset as f32) as f64 / 24.0;
    let (year, month, decimal_day) = calendar_decimal(local);
    let day = decimal_day.floor().max(1.0) as u32;
    let hour = ((decimal_day - day as f64) * 24.0).rem_euclid(24.0) as f32;
    k.year = year.clamp(1, 9999) as u32;
    k.month = month.clamp(1, 12);
    k.day = day.clamp(1, days_in_month(k.year as i32, k.month));
    k.hour = hour;
}

// TAI-UTC effective dates. TT = TAI + 32.184 s. Before 1972 the
// Espenak–Meeus polynomial in astro-rust is used instead.
const LEAP_SECONDS: &[(i32, u32, u32, i32)] = &[
    (1972, 1, 1, 10), (1972, 7, 1, 11), (1973, 1, 1, 12), (1974, 1, 1, 13),
    (1975, 1, 1, 14), (1976, 1, 1, 15), (1977, 1, 1, 16), (1978, 1, 1, 17),
    (1979, 1, 1, 18), (1980, 1, 1, 19), (1981, 7, 1, 20), (1982, 7, 1, 21),
    (1983, 7, 1, 22), (1985, 7, 1, 23), (1988, 1, 1, 24), (1990, 1, 1, 25),
    (1991, 1, 1, 26), (1992, 7, 1, 27), (1993, 7, 1, 28), (1994, 7, 1, 29),
    (1996, 1, 1, 30), (1997, 7, 1, 31), (1999, 1, 1, 32), (2006, 1, 1, 33),
    (2009, 1, 1, 34), (2012, 7, 1, 35), (2015, 7, 1, 36), (2017, 1, 1, 37),
];

fn tt_minus_utc(jd: f64, year: i32, month: u32) -> f64 {
    if year >= 1972 {
        let mut leap = 10;
        for &(y, m, d, seconds) in LEAP_SECONDS {
            if gregorian_jd(y, m, d) <= jd {
                leap = seconds;
            }
        }
        32.184 + leap as f64
    } else {
        astro_time::delta_t(year, month as u8)
    }
}

#[derive(Clone, Copy, Debug)]
struct EqBody {
    /// Geocentric true-equator-of-date vector, km.
    vector: DVec3,
    distance_km: f64,
}

/// Geometric ecliptic longitude, latitude and distance. The Sun distance is
/// in AU and the Moon distance in km, as in astro-rust.
fn raw_ecliptic(jde: f64, moon: bool) -> (f64, f64, f64) {
    if moon {
        let (p, d) = astro_lunar::geocent_ecl_pos(jde);
        (p.long, p.lat, d)
    } else {
        let (p, d) = astro_sun::geocent_ecl_pos(jde);
        // astro-rust 2.1 wraps a negative solar latitude into [0, 2π).
        // Restore the signed latitude before constructing the Cartesian vector.
        let latitude = if p.lat > PI { p.lat - 2.0 * PI } else { p.lat };
        (p.long, latitude, d)
    }
}

fn ecliptic_to_equatorial(longitude: f64, latitude: f64, distance: f64, obliquity: f64) -> DVec3 {
    let (sl, cl) = longitude.sin_cos();
    let (sb, cb) = latitude.sin_cos();
    let (so, co) = obliquity.sin_cos();
    let x = distance * cb * cl;
    let y0 = distance * cb * sl;
    let z0 = distance * sb;
    DVec3::new(x, y0 * co - z0 * so, y0 * so + z0 * co)
}

/// Apply the annual aberration to a nearby body in equatorial coordinates.
/// The Moon needs the same observer-velocity correction as the Sun; applying
/// it to only one body artificially separates them during an eclipse.
fn aberrate_equatorial(vector: DVec3, jde: f64) -> DVec3 {
    let distance = vector.length();
    if distance < 1e-12 {
        return vector;
    }
    let ra = vector.y.atan2(vector.x);
    let dec = vector.z.atan2((vector.x * vector.x + vector.y * vector.y).sqrt());
    let eq = EqPoint { asc: ra, dec };
    let (da, dd) = aberr::stell_aberr_in_eq_coords(&eq, jde);
    let (ra, dec) = (ra + da, dec + dd);
    let (sd, cd) = dec.sin_cos();
    let (sa, ca) = ra.sin_cos();
    DVec3::new(cd * ca, cd * sa, sd) * distance
}

/// Apparent geocentric equatorial vector. Nutation is applied at reception;
/// the Moon is evaluated at its light-time-corrected epoch, and both bodies
/// receive the annual aberration correction.
fn apparent_equatorial(jde: f64, moon: bool) -> EqBody {
    let (l0, b0, d0) = raw_ecliptic(jde, moon);
    let (longitude, latitude, distance) = if moon {
        raw_ecliptic(jde - d0 / C_KM_S / 86_400.0, true)
    } else {
        (l0, b0, d0)
    };
    let (d_psi, d_eps) = nutation::nutation(jde);
    let mean_obliquity = ecliptic::mn_oblq_IAU(jde);
    let aberration = if moon { 0.0 } else { aberr::sol_aberr(distance) };
    let vector = ecliptic_to_equatorial(longitude + d_psi + aberration, latitude, distance, mean_obliquity + d_eps);
    let vector = if moon { aberrate_equatorial(vector, jde) } else { vector };
    let distance_km = if moon { distance } else { distance * AU_KM };
    EqBody { vector: if moon { vector } else { vector * AU_KM }, distance_km }
}

/// Rotate a true-equatorial vector into east/up/north renderer coordinates.
fn horizon(v: DVec3, theta: f64, earth: &crate::earth::EarthFrame) -> Vec3 {
    if v.length_squared() < 1e-30 {
        return Vec3::Y;
    }
    let v = v.normalize();
    let (east, north, up) = earth.basis_at_theta(theta);
    Vec3::new(v.dot(east) as f32, v.dot(up) as f32, v.dot(north) as f32).normalize()
}

fn make_body(geo: &EqBody, observer: DVec3, theta: f64, earth: &crate::earth::EarthFrame, radius_km: f64) -> Body {
    let topo = geo.vector - observer;
    let distance = topo.length().max(1e-9);
    let direction = horizon(topo, theta, earth);
    let altitude = direction.y.clamp(-1.0, 1.0).asin().to_degrees();
    let azimuth = direction.x.atan2(direction.z).to_degrees().rem_euclid(360.0);
    Body {
        direction,
        angular_radius: (radius_km / distance).asin() as f32,
        distance_km: distance,
        right_ascension: topo.y.atan2(topo.x).rem_euclid(2.0 * PI),
        declination: topo.z.atan2((topo.x * topo.x + topo.y * topo.y).sqrt()),
        altitude,
        azimuth,
    }
}

fn angle_between(a: Vec3, b: Vec3) -> f32 {
    a.cross(b).length().atan2(a.dot(b)).max(0.0)
}

/// Area shared by two small circles on the celestial sphere, in steradians.
/// The angular radii here are below a degree for the Sun and Moon, so the
/// tangent-plane circle formula is both stable and accurate.
fn circle_overlap(r1: f64, r2: f64, d: f64) -> f64 {
    if d >= r1 + r2 {
        return 0.0;
    }
    if d <= (r1 - r2).abs() {
        return PI * r1.min(r2).powi(2);
    }
    if d <= 1e-15 {
        return PI * r1.min(r2).powi(2);
    }
    let a = ((d * d + r1 * r1 - r2 * r2) / (2.0 * d * r1)).clamp(-1.0, 1.0).acos();
    let b = ((d * d + r2 * r2 - r1 * r1) / (2.0 * d * r2)).clamp(-1.0, 1.0).acos();
    let q = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2);
    r1 * r1 * a + r2 * r2 * b - 0.5 * q.max(0.0).sqrt()
}

fn eclipse_state(sun: &Body, moon: &Body, enabled: bool) -> Eclipse {
    let separation = angle_between(sun.direction, moon.direction) as f64;
    let rs = sun.angular_radius as f64;
    let rm = moon.angular_radius as f64;
    let overlap = circle_overlap(rs, rm, separation);
    let solar_area = PI * rs * rs;
    let visibility = if !enabled || solar_area <= 0.0 {
        1.0
    } else {
        (1.0 - overlap / solar_area).clamp(0.0, 1.0)
    };
    let classical = (rs + rm - separation) / (2.0 * rs.max(1e-12));
    let kind = if !enabled || solar_area <= 0.0 || overlap <= 1e-16 {
        EclipseKind::None
    } else if separation <= (rm - rs).max(0.0) && rm >= rs {
        EclipseKind::Total
    } else if separation <= (rs - rm).max(0.0) && rs > rm {
        EclipseKind::Annular
    } else {
        EclipseKind::Partial
    };
    // For central eclipses the catalogued magnitude is the ratio of the
    // topocentric apparent diameters, rather than the partial-overlap formula.
    // A disabled or non-overlapping Moon has no eclipse magnitude.
    let magnitude = (if !enabled || kind == EclipseKind::None {
        0.0
    } else if matches!(kind, EclipseKind::Total | EclipseKind::Annular) {
        rm / rs.max(1e-12)
    } else {
        classical.max(0.0)
    }) as f32;
    Eclipse { kind, separation: separation as f32, visibility: visibility as f32, magnitude }
}

/// Integral of the visible lunar surface illumination over the disk. It is
/// used to normalize the disk radiance to the independently calculated flux.
fn lunar_disk_integral(view: Vec3, sun_from_moon: Vec3, radius: f32) -> f32 {
    if radius <= 0.0 || view.length_squared() < 1e-12 {
        return 0.0;
    }
    let view = view.normalize();
    let (a, b) = view.any_orthonormal_pair();
    let n = 96;
    let step = 2.0 / n as f32;
    let mut sum = 0.0;
    for iy in 0..n {
        let y = -1.0 + (iy as f32 + 0.5) * step;
        for ix in 0..n {
            let x = -1.0 + (ix as f32 + 0.5) * step;
            let r2 = x * x + y * y;
            if r2 > 1.0 {
                continue;
            }
            let z = (1.0 - r2).sqrt();
            let normal = view * z + a * x + b * y;
            sum += normal.dot(sun_from_moon).max(0.0);
        }
    }
    sum * radius * radius * step * step
}

struct CatalogStar {
    ra_hours: f64,
    dec_deg: f64,
    magnitude: f64,
    color: [f32; 3],
}
// J2000 positions of the brightest naked-eye stars. Proper motion is small
// over the normal rendering horizon; precession, nutation and aberration are
// applied below for the requested date.
const BRIGHT_STARS: &[CatalogStar] = &[
    CatalogStar { ra_hours: 6.75247, dec_deg: -16.7161, magnitude: -1.46, color: [0.80, 0.88, 1.0] },
    CatalogStar { ra_hours: 6.39919, dec_deg: -52.6958, magnitude: -0.74, color: [1.0, 0.88, 0.72] },
    CatalogStar { ra_hours: 14.26103, dec_deg: 19.1824, magnitude: -0.05, color: [1.0, 0.78, 0.58] },
    CatalogStar { ra_hours: 18.61564, dec_deg: 38.7837, magnitude: 0.03, color: [0.78, 0.86, 1.0] },
    CatalogStar { ra_hours: 5.27817, dec_deg: 45.9980, magnitude: 0.08, color: [1.0, 0.86, 0.66] },
    CatalogStar { ra_hours: 5.24231, dec_deg: -8.2017, magnitude: 0.13, color: [0.78, 0.86, 1.0] },
    CatalogStar { ra_hours: 7.65503, dec_deg: 5.2250, magnitude: 0.34, color: [1.0, 0.90, 0.76] },
    CatalogStar { ra_hours: 1.62861, dec_deg: -57.4031, magnitude: 0.46, color: [0.76, 0.85, 1.0] },
    CatalogStar { ra_hours: 5.91949, dec_deg: 7.4070, magnitude: 0.50, color: [1.0, 0.66, 0.46] },
    CatalogStar { ra_hours: 14.06362, dec_deg: -60.3730, magnitude: 0.61, color: [0.78, 0.86, 1.0] },
    CatalogStar { ra_hours: 19.84639, dec_deg: 8.8680, magnitude: 0.77, color: [0.82, 0.89, 1.0] },
    CatalogStar { ra_hours: 12.44333, dec_deg: -63.0990, magnitude: 0.76, color: [0.78, 0.86, 1.0] },
    CatalogStar { ra_hours: 4.59872, dec_deg: 16.5090, magnitude: 0.85, color: [1.0, 0.72, 0.50] },
    CatalogStar { ra_hours: 16.49017, dec_deg: -26.4320, magnitude: 1.06, color: [1.0, 0.66, 0.46] },
    CatalogStar { ra_hours: 13.41986, dec_deg: -11.1610, magnitude: 0.98, color: [0.80, 0.88, 1.0] },
    CatalogStar { ra_hours: 7.75530, dec_deg: 28.0260, magnitude: 1.14, color: [1.0, 0.82, 0.62] },
    CatalogStar { ra_hours: 22.96083, dec_deg: -29.6220, magnitude: 1.16, color: [0.82, 0.88, 1.0] },
    CatalogStar { ra_hours: 20.69061, dec_deg: 45.2800, magnitude: 1.25, color: [0.82, 0.88, 1.0] },
    CatalogStar { ra_hours: 10.13940, dec_deg: 11.9670, magnitude: 1.35, color: [0.80, 0.88, 1.0] },
    CatalogStar { ra_hours: 7.57670, dec_deg: 31.8880, magnitude: 1.58, color: [0.86, 0.90, 1.0] },
];

fn bright_stars(jde: f64, theta: f64, earth: &crate::earth::EarthFrame, d_psi: f64, d_eps: f64, true_obliquity: f64) -> Vec<Star> {
    BRIGHT_STARS
        .iter()
        .map(|s| {
            let ra = s.ra_hours * PI / 12.0;
            let dec = s.dec_deg.to_radians();
            let (ra, dec) = precess::precess_eq_coords(ra, dec, J2000, jde);
            let eq = EqPoint { asc: ra, dec };
            let (na, nd) = nutation::nutation_in_eq_coords(&eq, d_psi, d_eps, true_obliquity);
            let eq = EqPoint { asc: ra + na, dec: dec + nd };
            let (aa, ad) = aberr::stell_aberr_in_eq_coords(&eq, jde);
            let (ra, dec) = (eq.asc + aa, eq.dec + ad);
            let (sd, cd) = dec.sin_cos();
            let (sa, ca) = ra.sin_cos();
            let direction = horizon(DVec3::new(cd * ca, cd * sa, sd), theta, earth);
            // Apparent magnitude relative to the Sun (-26.74). The factor 10
            // is the renderer's default solar irradiance scale.
            let flux = 10.0 * 10f64.powf(-0.4 * (s.magnitude + 26.74));
            Star { direction, flux: Vec3::from(s.color) * flux as f32 }
        })
        .collect()
}

/// Calculate the complete sky for a user-supplied date, time and place.
pub fn calculate(cfg: &SkyCfg) -> Result<SkyState, String> {
    let jd_utc = julian_day_utc(cfg.year, cfg.month, cfg.day, cfg.hour, cfg.utc_offset)?;
    let (year, month, _) = calendar_decimal(jd_utc);
    let jd_tt = jd_utc + tt_minus_utc(jd_utc, year, month) / 86_400.0;
    // UT1-UTC is below 0.9 s; using UTC here is sufficient for the renderer's
    // angular resolution. The ephemeris itself uses TT above.
    let jd_ut1 = jd_utc;
    let (d_psi, d_eps) = nutation::nutation(jd_tt);
    let mean_obliquity = ecliptic::mn_oblq_IAU(jd_tt);
    let true_obliquity = mean_obliquity + d_eps;
    let greenwich = astro_time::apprnt_sidr(astro_time::mn_sidr(jd_ut1), d_psi, true_obliquity);
    // astro-rust uses west-positive longitude in some APIs; our public setting
    // is east-positive, so local sidereal time is Greenwich + longitude.
    let theta = greenwich + (cfg.longitude as f64).to_radians();
    let earth = crate::earth::EarthFrame::new(cfg.latitude, cfg.longitude, cfg.earth_model);
    let observer = earth.observer_vector_at_theta(cfg.observer_alt, theta);

    let sun_geo = apparent_equatorial(jd_tt, false);
    let moon_geo = apparent_equatorial(jd_tt, true);
    let mut sun = make_body(&sun_geo, observer, theta, &earth, SUN_RADIUS_KM);
    let mut moon = make_body(&moon_geo, observer, theta, &earth, MOON_RADIUS_KM);

    let to_sun = sun_geo.vector - moon_geo.vector;
    let to_earth = -moon_geo.vector;
    let cos_phase = (to_sun.dot(to_earth) / (to_sun.length() * to_earth.length())).clamp(-1.0, 1.0);
    let phase_angle = cos_phase.acos();
    let phase_law = ((phase_angle.sin() + (PI - phase_angle) * phase_angle.cos()) / PI).clamp(0.0, 1.0);
    let lit = ((1.0 + cos_phase) * 0.5).clamp(0.0, 1.0);
    let mut moon_view = -moon.direction;
    let mut moon_sun = horizon(to_sun.normalize(), theta, &earth);
    let sun_distance_au = (sun_geo.distance_km / AU_KM).max(1e-9);
    let full = FULL_MOON_RATIO * (MEAN_MOON_DISTANCE_KM / moon_geo.distance_km).powi(2) / sun_distance_au.powi(2);
    let integral = lunar_disk_integral(moon_view, moon_sun, moon.angular_radius);
    let gain = if integral > 1e-20 { (full * phase_law / integral as f64) as f32 } else { 0.0 };
    // A hidden Moon has no lunar or eclipse effect at all. In particular, it
    // must not leave a black occulting disk or attenuate sunlight.
    let eclipse = eclipse_state(&sun, &moon, cfg.eclipses && cfg.show_moon);
    let mut stars = if cfg.show_stars { bright_stars(jd_tt, theta, &earth, d_psi, d_eps, true_obliquity) } else { vec![] };

    // The ephemeris is expressed in the ellipsoid's east/up/north frame.
    // Rotate every direction together when the selected geoid has a different
    // local plumb line; dot products and eclipse geometry remain unchanged.
    if cfg.earth_model == crate::earth::EarthModel::Geoid {
        let rotation = earth.surface_rotation();
        for body in [&mut sun, &mut moon] {
            body.direction = rotation * body.direction;
            body.altitude = body.direction.y.clamp(-1.0, 1.0).asin().to_degrees();
            body.azimuth = body.direction.x.atan2(body.direction.z).to_degrees().rem_euclid(360.0);
        }
        moon_view = rotation * moon_view;
        moon_sun = rotation * moon_sun;
        for star in &mut stars {
            star.direction = rotation * star.direction;
        }
    }

    Ok(SkyState {
        sun,
        moon,
        moon_view,
        moon_sun,
        moon_full_irradiance: full as f32,
        moon_phase_law: phase_law as f32,
        moon_lit: lit as f32,
        moon_disk_gain: gain,
        show_moon: cfg.show_moon,
        show_stars: cfg.show_stars,
        stars: Arc::from(stars),
        star_sigma: STAR_SIGMA,
        eclipse,
        jd_utc,
        jd_tt,
    })
}

/// Resolve the astronomical settings into the manual Sun fields used by the
/// existing renderer. The returned state carries Moon, stars and eclipse data.
pub fn resolve_settings(s: &mut Settings) -> SkyState {
    if !s.sky.automatic {
        return SkyState::default();
    }
    let Ok(state) = calculate(&s.sky) else { return SkyState::default() };
    s.sun.elevation = state.sun.altitude;
    s.sun.azimuth = state.sun.azimuth;
    s.sun.angular_diameter = (2.0 * state.sun.angular_radius).to_degrees() as f32;
    state
}

/// Resolve astronomy for a rendered frame without erasing video Sun controls.
/// `Settings::at` first calculates the astronomical baseline and then applies
/// keyframes and `sun_move`; when either is present, those final manual values
/// are the rendering Sun. With no animation, the calculated Sun is used as
/// usual. The ephemeris metadata (distance and equatorial coordinates) remains
/// the calculated one; the rendering direction and eclipse geometry follow the
/// manual Sun.
pub(crate) fn resolve_render_settings(s: &mut Settings) -> SkyState {
    if !s.sky.automatic {
        return SkyState::default();
    }
    let Ok(mut state) = calculate(&s.sky) else { return SkyState::default() };
    let animated = !s.animation.keys.is_empty() || s.animation.sun_move != 0.0;
    if animated {
        let elevation = s.sun.elevation;
        let azimuth = s.sun.azimuth;
        let el = elevation.to_radians();
        let az = azimuth.to_radians();
        state.sun.direction = Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos());
        state.sun.altitude = elevation;
        state.sun.azimuth = azimuth.rem_euclid(360.0);
        state.sun.angular_radius = (s.sun.angular_diameter * 0.5).max(0.02).to_radians();
        state.eclipse = eclipse_state(&state.sun, &state.moon, s.sky.eclipses && s.sky.show_moon);
    } else {
        s.sun.elevation = state.sun.altitude;
        s.sun.azimuth = state.sun.azimuth;
        s.sun.angular_diameter = (2.0 * state.sun.angular_radius).to_degrees() as f32;
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(year: u32, month: u32, day: u32, hour: f32) -> SkyCfg {
        SkyCfg { automatic: true, year, month, day, hour, utc_offset: 0.0, latitude: 0.0, longitude: 0.0, ..Default::default() }
    }

    #[test]
    fn julian_dates_and_midnight_rollover() {
        assert!((julian_day_utc(2000, 1, 1, 12.0, 0.0).unwrap() - J2000).abs() < 1e-9);
        assert!((julian_day_utc(1970, 1, 1, 0.0, 0.0).unwrap() - 2_440_587.5).abs() < 1e-9);
        let mut k = config(2024, 12, 31, 23.5);
        advance_sky(&mut k, 1.0);
        assert_eq!((k.year, k.month, k.day, k.hour), (2025, 1, 1, 0.5));
        advance_sky(&mut k, -1.0);
        assert_eq!((k.year, k.month, k.day, k.hour), (2024, 12, 31, 23.5));
    }

    #[test]
    fn meeus_lunar_example() {
        let (lambda, beta, distance) = raw_ecliptic(2_448_724.5, true);
        assert!((lambda.to_degrees() - 133.162655).abs() < 1e-5, "{lambda}");
        assert!((beta.to_degrees() + 3.229126).abs() < 1e-5, "{beta}");
        assert!((distance - 368_409.7).abs() < 0.2, "{distance}");
    }

    #[test]
    fn day_night_and_moon_phase_are_finite() {
        for hour in [0.0, 6.0, 12.0, 18.0, 23.9] {
            let state = calculate(&config(2026, 12, 23, hour)).unwrap();
            assert!(state.sun.direction.is_finite() && state.moon.direction.is_finite());
            assert!((0.0..=1.0).contains(&state.moon_lit));
            assert!(state.moon_irradiance() >= 0.0 && state.moon_disk_gain.is_finite());
        }
        let night = calculate(&config(2026, 12, 23, 0.0)).unwrap();
        let noon = calculate(&config(2026, 12, 23, 12.0)).unwrap();
        assert!(night.sun.altitude < 0.0 && noon.sun.altitude > 0.0);
    }

    #[test]
    fn circle_geometry_covers_partial_total_and_annular() {
        let r = 0.01;
        assert_eq!(circle_overlap(r, r, 3.0 * r), 0.0);
        assert!((circle_overlap(r, r, 0.0) - PI * r * r).abs() < 1e-12);
        assert!(circle_overlap(r, 2.0 * r, 0.0) > 0.0);
        let a = config(2024, 4, 8, 18.288417);
        let mut a = a;
        a.latitude = 25.287;
        a.longitude = -104.138;
        let state = calculate(&a).unwrap();
        assert!((state.sun.altitude - 69.8).abs() < 0.7, "sun altitude {}", state.sun.altitude);
        assert!((state.sun.azimuth - 149.4).abs() < 1.5, "sun azimuth {}", state.sun.azimuth);
        assert_eq!(state.eclipse.kind, EclipseKind::Total, "eclipse {:?}", state.eclipse);
        assert_eq!(state.eclipse.visibility, 0.0, "eclipse {:?}", state.eclipse);
        assert!((state.eclipse.magnitude - 1.0566).abs() < 0.005, "magnitude {}", state.eclipse.magnitude);
        let sun_arcmin = state.sun.angular_radius.to_degrees() * 60.0;
        let moon_arcmin = state.moon.angular_radius.to_degrees() * 60.0;
        assert!((sun_arcmin - 15.97).abs() < 0.15, "solar radius {sun_arcmin} arcmin");
        let geocentric_distance = apparent_equatorial(state.jd_tt, true).distance_km;
        let geocentric_arcmin = (MOON_RADIUS_KM / geocentric_distance).asin().to_degrees() * 60.0;
        assert!((geocentric_arcmin - 16.605).abs() < 0.25, "geocentric lunar radius {geocentric_arcmin} arcmin");
        assert!(state.moon.distance_km < geocentric_distance);
        assert!((moon_arcmin as f64) > geocentric_arcmin, "topocentric parallax is missing");
        let mut disabled = a;
        disabled.eclipses = false;
        let state = calculate(&disabled).unwrap();
        assert_eq!(state.eclipse.kind, EclipseKind::None);
        assert_eq!(state.eclipse.visibility, 1.0);
    }

    #[test]
    fn partial_eclipse_visibility_and_disabled_flags() {
        let body = |direction: Vec3, radius: f32| Body {
            direction: direction.normalize(),
            angular_radius: radius,
            ..Default::default()
        };
        // Equal circles whose centres are one radius apart have a known overlap.
        let separation = 0.01f32;
        let sun = body(Vec3::Z, 0.01);
        let moon = body(Vec3::new(separation.sin(), 0.0, separation.cos()), 0.01);
        let partial = eclipse_state(&sun, &moon, true);
        assert_eq!(partial.kind, EclipseKind::Partial);
        let expected_visibility = 1.0 - (2.0 / 3.0 - 3.0f64.sqrt() / (2.0 * PI)) as f32;
        assert!((partial.visibility - expected_visibility).abs() < 1e-4, "visibility {}", partial.visibility);
        assert!((partial.magnitude - 0.5).abs() < 1e-4, "magnitude {}", partial.magnitude);

        let disabled = eclipse_state(&sun, &moon, false);
        assert_eq!(disabled.kind, EclipseKind::None);
        assert_eq!(disabled.visibility, 1.0);
        assert_eq!(disabled.magnitude, 0.0);
        let far_away = eclipse_state(&sun, &body(Vec3::X, 0.01), true);
        assert_eq!(far_away.kind, EclipseKind::None);
        assert_eq!(far_away.visibility, 1.0);
        assert_eq!(far_away.magnitude, 0.0);
    }

    #[test]
    fn display_flags_are_preserved() {
        let mut cfg = config(2024, 4, 8, 18.288417);
        cfg.latitude = 25.287;
        cfg.longitude = -104.138;
        for show_moon in [false, true] {
            for show_stars in [false, true] {
                for eclipses in [false, true] {
                    cfg.show_moon = show_moon;
                    cfg.show_stars = show_stars;
                    cfg.eclipses = eclipses;
                    let state = calculate(&cfg).unwrap();
                    assert_eq!(state.show_moon, show_moon);
                    assert_eq!(state.show_stars, show_stars);
                    assert_eq!(state.stars.is_empty(), !show_stars);
                    if !show_moon || !eclipses {
                        assert_eq!(state.eclipse.kind, EclipseKind::None);
                        assert_eq!(state.eclipse.visibility, 1.0);
                        assert_eq!(state.eclipse.magnitude, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn render_resolution_preserves_video_sun_controls() {
        use crate::settings::Key;
        let mut s = Settings::default();
        s.sky = config(2026, 6, 21, 12.0);
        s.animation.keys = vec![
            Key { camera: Default::default(), sun_elevation: 20.0, sun_azimuth: 30.0 },
            Key { camera: Default::default(), sun_elevation: 40.0, sun_azimuth: 50.0 },
        ];
        s.animation.sun_move = 5.0;
        let (mut frame, _) = s.at(1.0);
        let state = resolve_render_settings(&mut frame);
        assert!((frame.sun.elevation - 45.0).abs() < 1e-5);
        assert!((frame.sun.azimuth - 50.0).abs() < 1e-5);
        assert!((state.sun.altitude - 45.0).abs() < 1e-5);
        assert!((state.sun.azimuth - 50.0).abs() < 1e-5);
        assert!((state.sun.direction - Vec3::new(45.0f32.to_radians().cos() * 50.0f32.to_radians().sin(), 45.0f32.to_radians().sin(), 45.0f32.to_radians().cos() * 50.0f32.to_radians().cos())).abs().max_element() < 1e-5);
    }

    #[test]
    fn settings_resolution_updates_sun() {
        let mut s = Settings::default();
        s.sky = config(2026, 6, 21, 12.0);
        s.sky.latitude = 55.7864;
        s.sky.longitude = 49.1065;
        s.sky.utc_offset = 3.0;
        let state = resolve_settings(&mut s);
        assert!(state.enabled());
        assert!((s.sun.elevation - state.sun.altitude).abs() < 1e-5);
        assert!((s.sun.angular_diameter - 0.533).abs() < 0.03);
    }
}
