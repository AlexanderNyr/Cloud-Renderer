Real Earth terrain and hydrography grids (0.1 degree, global)

srtm15-06m.i16
  Global relief (land topography + ocean bathymetry) from the SRTM15+V2.7
  model (Tozer et al., 2019, doi:10.1029/2019EA000658), as distributed by
  the GMT data server (Generic Mapping Tools, https://oceania.generic-
  mapping-tools.org/server/earth/earth_relief/earth_relief_06m_p.grd).
  SRTM15+V2.7 is built from SRTM and satellite altimetry; elevations are
  in metres above mean sea level (negative values are ocean depth /
  bathymetry, so oceans, seas and below-sea-level basins such as the
  Caspian Sea are real). The GMT file is a pixel-registered 3600 x 1800
  grid of int16 with a 0.5 m quantization step; this asset stores the
  same grid as little-endian int16 metres (values divided by the GMT
  scale factor 0.5 and rounded), row-major north to south:
    cell (row, col) centre is at
      latitude  =  90 - (row + 0.5) * 0.1   degrees north
      longitude = -180 + (col + 0.5) * 0.1  degrees east
  Note: GMT distributes this resolution with a Gaussian Cartesian filter
  (31.5 km full width), so the highest peaks are smoothed (Everest reads
  about 6.0 km here instead of 8.8 km). Coastlines, mountain belts and
  ocean basins are at their real locations.

hydro-06m.bits
  Two bit planes packed into one byte per four cells (2 bits per cell,
  little-endian cell order, same 3600 x 1800 north-to-south layout):
    bit 0 (value 1): lake   (Natural Earth 10m lakes)
    bit 1 (value 2): river  (Natural Earth 10m rivers / lake centerlines)
  Source: Natural Earth (public domain), GeoJSON from
  https://github.com/nvkelso/natural-earth-vector (ne_10m_lakes and
  ne_10m_rivers_lake_centerlines), rasterized at the same 0.1 degree
  grid. Lakes above sea level (Great Lakes, Baikal, Tanganyika, ...) are
  marked here because the elevation grid alone cannot tell a lake surface
  from dry land at the same height. Rivers are drawn as one-cell-wide
  lines (about 11 km at this resolution), so only major rivers are
  visible; small streams are below the grid resolution.

Usage in the renderer (src/terrain.rs):
  - elevation < 0  -> ocean / sea (water surface at sea level)
  - lake flag      -> lake water
  - river flag     -> river water (tint on land)
  - otherwise      -> land, coloured by real elevation and slope
    (snow, rock, sand, lowland green) with procedural detail on top.
