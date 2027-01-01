EGM2008 geoid undulation grid

Source: GeographicLib egm2008-5.pgm, WGS 84 EGM2008, 5 arc-minute grid.
Source URL: https://geographiclib.sourceforge.io/1.52/geoid.html
Original data: NGA EGM2008, distributed by GeographicLib.

egm2008-5.u16 contains 4320 columns (0E to 359E59') by 2161 rows
(90N to 90S), with one sample every 5 arc-minutes. Samples are unsigned
16-bit little-endian integers. Height in metres above the WGS-84 ellipsoid is
    N = -108 + 0.003 * sample
Rows run north to south. The renderer performs bilinear interpolation with
wrapping in longitude. This is the full 5-arc-minute GeographicLib grid, not
the former coarse one-degree approximation.

Note on how the grid is used at runtime: `geoid_height()` in src/earth.rs
does the exact bilinear lookup above. The local renderer itself
(`EarthFrame::surface_y`, shared by CPU and WGSL) uses a local quadratic
fit `GeoidPolynomial` to the undulation around the observer (9 probes at
+/-100 km), which is smooth on cloud-scene scales and gives identical
heights, normals and ray intersections on CPU and GPU without uploading
the 18.67 MB grid to the GPU.

GeographicLib height relationships: h = N + H and H = h - N, where h is
ellipsoidal height, H is orthometric height and N is geoid undulation.
