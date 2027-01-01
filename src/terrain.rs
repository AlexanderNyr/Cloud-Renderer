//! Real Earth terrain and hydrography (SRTM15+V2.7 via GMT, Natural Earth).
//!
//! The embedded grids are global, pixel-registered, 3600 x 1800 cells at
//! 0.1 degree (~11 km) spacing. Cell (row, col) centre is at
//! latitude = 90 - (row + 0.5) * 0.1, longitude = -180 + (col + 0.5) * 0.1.
//! Elevations are metres above mean sea level (negative = ocean depth),
//! so oceans, seas and below-sea-level basins are real. Lakes above sea
//! level and rivers come from the separate hydrography bit planes.
//! See `assets/earth/README.txt` for provenance.

use std::sync::OnceLock;

pub const TERRAIN_W: usize = 3600;
pub const TERRAIN_H: usize = 1800;
/// Degrees per cell.
pub const TERRAIN_RES: f64 = 0.1;

fn elevation_values() -> &'static [i16] {
    static VALUES: OnceLock<Vec<i16>> = OnceLock::new();
    VALUES.get_or_init(|| {
        let bytes = include_bytes!("../assets/earth/srtm15-06m.i16");
        bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    })
}

fn hydro_values() -> &'static [u8] {
    static VALUES: OnceLock<Vec<u8>> = OnceLock::new();
    VALUES.get_or_init(|| include_bytes!("../assets/earth/hydro-06m.bits").to_vec())
}

/// Bilinear elevation in metres above mean sea level at (latitude, longitude).
/// Longitude wraps at the antimeridian; latitude is clamped near the poles.
pub fn elevation_m(latitude: f64, longitude: f64) -> f64 {
    let v = elevation_values();
    if v.len() != TERRAIN_W * TERRAIN_H {
        return 0.0;
    }
    let lat = latitude.clamp(-89.95, 89.95);
    let lon = (longitude + 180.0).rem_euclid(360.0) - 180.0;
    let colf = (lon + 180.0) * 10.0 - 0.5;
    let rowf = ((90.0 - lat) * 10.0 - 0.5).clamp(0.0, (TERRAIN_H - 1) as f64);
    let c0 = colf.floor() as i64;
    let r0 = rowf.floor() as usize;
    let fc = (colf - c0 as f64) as f32;
    let fr = (rowf - r0 as f64) as f32;
    let c0w = c0.rem_euclid(TERRAIN_W as i64) as usize;
    let c1w = (c0 + 1).rem_euclid(TERRAIN_W as i64) as usize;
    let r1 = (r0 + 1).min(TERRAIN_H - 1);
    let at = |r: usize, c: usize| v[r * TERRAIN_W + c] as f64;
    let top = at(r0, c0w) + (at(r0, c1w) - at(r0, c0w)) * fc as f64;
    let bot = at(r1, c0w) + (at(r1, c1w) - at(r1, c0w)) * fc as f64;
    top + (bot - top) * fr as f64
}

fn hydro_cell(latitude: f64, longitude: f64) -> u8 {
    let v = hydro_values();
    if v.len() != (TERRAIN_W * TERRAIN_H + 3) / 4 {
        return 0;
    }
    let lat = latitude.clamp(-90.0, 90.0);
    let lon = (longitude + 180.0).rem_euclid(360.0) - 180.0;
    let c = (((lon + 180.0) * 10.0).floor() as usize) % TERRAIN_W;
    let r = (((90.0 - lat) * 10.0).floor() as usize).min(TERRAIN_H - 1);
    let idx = r * TERRAIN_W + c;
    (v[idx / 4] >> ((idx % 4) * 2)) & 0b11
}

/// True where a Natural Earth lake polygon covers the point.
pub fn is_lake(latitude: f64, longitude: f64) -> bool {
    hydro_cell(latitude, longitude) & 0b01 != 0
}

/// True where a Natural Earth river centerline passes through the cell.
pub fn is_river(latitude: f64, longitude: f64) -> bool {
    hydro_cell(latitude, longitude) & 0b10 != 0
}

/// True for ocean, sea, lake or below-sea-level water at the point.
pub fn is_water(latitude: f64, longitude: f64) -> bool {
    elevation_m(latitude, longitude) < 0.0 || is_lake(latitude, longitude)
}

/// Elevation grid packed two i16 cells per u32 word (GPU upload format).
pub(crate) fn packed_elevation_words() -> &'static [u32] {
    static WORDS: OnceLock<Vec<u32>> = OnceLock::new();
    WORDS.get_or_init(|| {
        let v = elevation_values();
        v.chunks_exact(2)
            .map(|c| (c[0] as u16 as u32) | ((c[1] as u16 as u32) << 16))
            .collect()
    })
}

/// Hydrography flags packed sixteen 2-bit cells per u32 word.
/// The file stores four cells per byte (2 bits each), so four file
/// bytes become one word: byte k occupies bits 8k..8k+8, and cell j
/// of the word sits at bits 2j..2j+2 (see the WGSL unpacking).
pub(crate) fn packed_hydro_words() -> &'static [u32] {
    static WORDS: OnceLock<Vec<u32>> = OnceLock::new();
    WORDS.get_or_init(|| {
        let v = hydro_values();
        v.chunks_exact(4)
            .map(|c| {
                (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16) | ((c[3] as u32) << 24)
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn any_in_hood(lat: f64, lon: f64, f: impl Fn(f64, f64) -> bool) -> bool {
        for dr in -2..=2 {
            for dc in -2..=2 {
                if f(lat + dr as f64 * TERRAIN_RES, lon + dc as f64 * TERRAIN_RES) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn grid_dimensions_match_assets() {
        assert_eq!(elevation_values().len(), TERRAIN_W * TERRAIN_H);
        assert_eq!(hydro_values().len(), (TERRAIN_W * TERRAIN_H + 3) / 4);
    }

    #[test]
    fn known_landmarks_have_real_elevations() {
        // Everest area (GMT Gaussian-filtered peak reads about 6.0 km).
        let everest = elevation_m(27.99, 86.93);
        assert!((5000.0..7000.0).contains(&everest), "{everest}");
        // Mariana Trench (filtered depth reads about -9.6 km).
        let mariana = elevation_m(11.35, 142.2);
        assert!((-11000.0..-8000.0).contains(&mariana), "{mariana}");
        // Open Pacific.
        assert!(elevation_m(0.0, -150.0) < -3000.0);
        // Kazan (default scene location): gentle lowland.
        let kazan = elevation_m(55.79, 49.11);
        assert!((0.0..400.0).contains(&kazan), "{kazan}");
        // Sahara plateau.
        assert!(elevation_m(23.0, 12.0) > 300.0);
    }

    #[test]
    fn water_mask_matches_real_seas_and_lakes() {
        assert!(is_water(0.0, -150.0), "Pacific must be water");
        assert!(is_water(42.0, 51.0), "Caspian Sea (below sea level) must be water");
        assert!(is_lake(47.0, -88.0), "Lake Superior must be a lake");
        assert!(is_lake(53.5, 108.0), "Lake Baikal must be a lake");
        assert!(!is_water(23.0, 12.0), "Sahara must be land");
        assert!(!is_water(55.79, 49.11), "Kazan must be land");
    }

    #[test]
    fn rivers_are_where_they_are() {
        assert!(any_in_hood(15.0, 32.5, is_river), "Nile near Sudan");
        assert!(any_in_hood(-3.0, -60.0, is_river), "Amazon in Brazil");
        assert!(any_in_hood(30.0, 112.0, is_river), "Yangtze in China");
        assert!(!any_in_hood(23.0, 12.0, is_river), "no rivers in the Sahara");
        assert!(!any_in_hood(-25.0, 134.0, is_river), "no rivers in central Australia");
    }

    #[test]
    fn packed_words_match_byte_unpacking() {
        // The GPU word packing must agree with the byte-level lookup
        // used on the CPU for every cell (sampled across the grid).
        let words = packed_hydro_words();
        let bytes = hydro_values();
        assert_eq!(words.len(), (TERRAIN_W * TERRAIN_H + 15) / 16);
        for idx in (0..TERRAIN_W * TERRAIN_H).step_by(9973) {
            let from_byte = ((bytes[idx / 4] >> ((idx % 4) * 2)) & 0b11) as u32;
            let from_word = (words[idx / 16] >> ((idx % 16) * 2)) & 0b11;
            assert_eq!(from_byte, from_word, "cell {idx}");
        }
        // Elevation words: two i16 cells per word, low lane first.
        let ewords = packed_elevation_words();
        let evals = elevation_values();
        assert_eq!(ewords.len(), (TERRAIN_W * TERRAIN_H + 1) / 2);
        for idx in (0..TERRAIN_W * TERRAIN_H).step_by(7919) {
            let w = ewords[idx / 2];
            let v = if idx % 2 == 0 { (w & 0xFFFF) as u16 } else { (w >> 16) as u16 };
            assert_eq!(v as i16, evals[idx], "cell {idx}");
        }
    }

    #[test]
    fn antimeridian_and_poles_are_safe() {
        let a = elevation_m(10.0, 179.95);
        let b = elevation_m(10.0, -179.95);
        assert!(a.is_finite() && b.is_finite());
        assert!(elevation_m(89.99, 0.0).is_finite());
        assert!(elevation_m(-89.99, 0.0).is_finite());
        assert!(elevation_m(0.0, 540.0).is_finite());
    }
}
