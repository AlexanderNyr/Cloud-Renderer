
// ================================================================ realtime
// The same as live.rs. Appended to gpu.wgsl, whose functions it uses.

const COL = 12.0;
const AIR = 32u;
const AIR_KM = 1200.0;
// `FAR` is a constant of the path tracer.
const DARK = 0.02;
const MANY = vec2(3.08, 0.36);
const SKY = vec2(0.28, 0.0026);
const THICK = 0.24;

struct Lgrid { dims: vec3<f32>, cell: f32, at: u32, sigma: f32, pad: vec2<f32> }
struct Frame {
    size: vec2<f32>, jitter: vec2<f32>,
    columns: vec2<f32>, spread: f32, far: f32,
    up: vec3<f32>, index: u32,
    down: vec3<f32>, count: f32,
    grids: array<Lgrid, 8>,
    air: array<vec4<f32>>,
}
@group(0) @binding(8) var<storage, read> F: Frame;
@group(0) @binding(9) var<storage, read> light: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> picture: array<vec4<f32>>;

fn brick_of(vi: u32, c0: vec3<i32>) -> u32 {
    var c = c0;
    let dims = P.vols[vi].dims;
    if P.vols[vi].repeats != 0u { c.x = wrap(c.x, dims.x); c.z = wrap(c.z, dims.z); }
    if any(c < vec3(0)) || any(c >= dims) { return EMPTY; }
    return heap[P.vols[vi].index_at + u32((c.y * dims.z + c.z) * dims.x + c.x)];
}
// Density without the edge detail.
fn dens_at(vi: u32, p: vec3<f32>) -> f32 {
    let r = p - P.vols[vi].origin;
    let cell = vec3<i32>(floor(r / P.vols[vi].brick));
    let b = brick_of(vi, cell);
    if b == EMPTY { return 0.0; }
    let q = clamp(r / P.vols[vi].voxel - vec3<f32>(cell) * B, vec3(0.0), vec3(7.9999));
    let i = vec3<u32>(q);
    let f = q - vec3<f32>(i);
    let at = P.vols[vi].vox_at + b * 729u + (i.y * 9u + i.z) * 9u + i.x;
    let v = mix(mix(pair(at), pair(at + 9u), f.z), mix(pair(at + 81u), pair(at + 90u), f.z), f.y);
    return mix(v.x, v.y, f.x) * (1.0 / 255.0);
}

fn light_plane(at: u32, nx: i32, x: vec2<i32>, z: vec2<i32>, f: vec2<f32>) -> vec4<f32> {
    let a = mix(light[at + u32(z.x * nx + x.x)], light[at + u32(z.x * nx + x.y)], f.x);
    let b = mix(light[at + u32(z.y * nx + x.x)], light[at + u32(z.y * nx + x.y)], f.x);
    return mix(a, b, f.y);
}
fn cell_at_base(k: u32, q0: vec3<f32>, at: u32) -> vec4<f32> {
    let n = vec3<i32>(F.grids[k].dims);
    let q = q0 - 0.5;
    let i = vec3<i32>(floor(q));
    let f = q - floor(q);
    var x = vec2(i.x, i.x + 1);
    var z = vec2(i.z, i.z + 1);
    if P.vols[k].repeats != 0u {
        x = vec2(wrap(x.x, n.x), wrap(x.y, n.x));
        z = vec2(wrap(z.x, n.z), wrap(z.y, n.z));
    } else {
        x = clamp(x, vec2(0), vec2(n.x - 1));
        z = clamp(z, vec2(0), vec2(n.z - 1));
    }
    let y = clamp(vec2(i.y, i.y + 1), vec2(0), vec2(n.y - 1));
    let s = n.x * n.z;
    return mix(light_plane(at + u32(y.x * s), n.x, x, z, f.xz), light_plane(at + u32(y.y * s), n.x, x, z, f.xz), f.y);
}
fn cell_at(k: u32, q: vec3<f32>) -> vec4<f32> {
    return cell_at_base(k, q, F.grids[k].at);
}
fn moon_cell_at(k: u32, q: vec3<f32>) -> f32 {
    let at = bitcast<u32>(F.grids[k].pad.x);
    return cell_at_base(k, q, at).x;
}
// Where a ray enters and leaves the box of a grid, in cells.
fn cross_box(k: u32, q: vec3<f32>, r: vec3<f32>) -> vec2<f32> {
    let hi = F.grids[k].dims;
    var a = 0.0;
    var b = 1e9;
    for (var i = 0; i < 3; i++) {
        if P.vols[k].repeats != 0u && i != 1 { continue; }
        let d = r[i];
        let m = 1.0 / select(d, 1e-6, abs(d) < 1e-6);
        let x = -q[i] * m;
        let y = (hi[i] - q[i]) * m;
        a = max(a, min(x, y));
        b = min(b, max(x, y));
    }
    return vec2(a, b);
}
fn depths1(k: u32, p: vec3<f32>) -> vec3<f32> {
    let q = (p - P.vols[k].origin) / F.grids[k].cell;
    let hi = F.grids[k].dims;
    let rep = P.vols[k].repeats != 0u;
    let side = rep || (q.x >= 0.0 && q.z >= 0.0 && q.x <= hi.x && q.z <= hi.z);
    if q.y >= 0.0 && q.y <= hi.y && side { return cell_at(k, q).xyz; }
    var r = vec3(0.0);
    let c = cross_box(k, q, P.sun_dir);
    if c.x < c.y { r.x = cell_at(k, q + P.sun_dir * c.x).x; }
    if side {
        if q.y < 0.0 { r.y = cell_at(k, vec3(q.x, 0.0, q.z)).y; }
        else if q.y > hi.y { r.z = cell_at(k, vec3(q.x, hi.y, q.z)).z; }
    }
    return r;
}
fn depths(p: vec3<f32>) -> vec3<f32> {
    var r = vec3(0.0);
    for (var k = 0u; k < u32(F.count); k++) { r += depths1(k, p); }
    return r;
}
fn moon_depths1(k: u32, p: vec3<f32>) -> f32 {
    if K.moon_dir.w <= 0.0 { return 0.0; }
    let q = (p - P.vols[k].origin) / F.grids[k].cell;
    let hi = F.grids[k].dims;
    let rep = P.vols[k].repeats != 0u;
    let side = rep || (q.x >= 0.0 && q.z >= 0.0 && q.x <= hi.x && q.z <= hi.z);
    if q.y >= 0.0 && q.y <= hi.y && side { return moon_cell_at(k, q); }
    let c = cross_box(k, q, K.moon_dir.xyz);
    if c.x < c.y { return moon_cell_at(k, q + K.moon_dir.xyz * c.x); }
    return 0.0;
}
fn moon_depths(p: vec3<f32>) -> f32 {
    var r = 0.0;
    for (var k = 0u; k < u32(F.count); k++) { r += moon_depths1(k, p); }
    return r;
}

struct Air { t: vec3<f32>, l: vec3<f32> }
fn air(px: vec2<f32>, km: f32) -> Air {
    let c = min(px / COL, F.columns - 1.001);
    let i = vec2<u32>(c);
    let f = c - vec2<f32>(i);
    let nx = u32(F.columns.x);
    let k = min(pow(max(km / AIR_KM, 0.0), 1.0 / 3.0), 0.9999) * f32(AIR);
    let ki = u32(k);
    let fk = k - f32(ki);
    var t = vec4(0.0);
    var l = vec4(0.0);
    for (var j = 0u; j < 4u; j++) {
        let w = select(1.0 - f.x, f.x, (j & 1u) != 0u) * select(1.0 - f.y, f.y, j > 1u);
        let at = (((i.y + (j >> 1u)) * nx + i.x + (j & 1u)) * (AIR + 1u) + ki) * 2u;
        t += mix(F.air[at], F.air[at + 2u], fk) * w;
        l += mix(F.air[at + 1u], F.air[at + 3u], fk) * w;
    }
    return Air(t.xyz, l.xyz);
}

fn source(t: vec3<f32>, ph: f32, sun: vec3<f32>) -> vec3<f32> {
    let thick = 1.0 - exp(-THICK * (t.x + t.y + t.z));
    let many = MANY.x * thick / (4.0 * PI * (1.0 + MANY.y * t.x));
    return sun * (ph * exp(-t.x) + many) + F.up * SKY.x / (1.0 + SKY.y * t.y) + F.down * SKY.x / (1.0 + SKY.y * t.z);
}
fn source_moon(t: vec3<f32>, moon_t: f32, ph: f32, moon_ph: f32, sun: vec3<f32>, moon: vec3<f32>) -> vec3<f32> {
    var out = source(t, ph, sun);
    let thick = 1.0 - exp(-THICK * (moon_t + t.y + t.z));
    let many = MANY.x * thick / (4.0 * PI * (1.0 + MANY.y * moon_t));
    out += moon * (moon_ph * exp(-moon_t) + many);
    return out;
}

struct Part { t: f32, l: vec3<f32>, tr: f32 }
fn march(vi: u32, o: vec3<f32>, d: vec3<f32>, t1: f32, jit: f32) -> Part {
    let none = Part(FAR, vec3(0.0), 1.0);
    let lo = P.vols[vi].origin;
    let dims = P.vols[vi].dims;
    let brick = P.vols[vi].brick;
    let rep = P.vols[vi].repeats != 0u;
    let hi = lo + vec3<f32>(dims) * brick;
    var ta = 0.0;
    var te = t1;
    for (var a = 0; a < 3; a++) {
        if rep && a != 1 { continue; }
        if abs(d[a]) < 1e-9 {
            if o[a] < lo[a] || o[a] > hi[a] { return none; }
            continue;
        }
        let i = 1.0 / d[a];
        let x = (lo[a] - o[a]) * i;
        let y = (hi[a] - o[a]) * i;
        ta = max(ta, min(x, y));
        te = min(te, max(x, y));
    }
    if ta >= te { return none; }
    var c = vec3<i32>(floor((o + d * ta - lo) / brick));
    let last = dims - 1;
    c.y = clamp(c.y, 0, last.y);
    if !rep { c = clamp(c, vec3(0), last); }
    var stp = vec3(1);
    var next = vec3(FAR);
    var dt = vec3(FAR);
    for (var a = 0; a < 3; a++) {
        if abs(d[a]) >= 1e-9 {
            let up = d[a] > 0.0;
            stp[a] = select(-1, 1, up);
            next[a] = (f32(c[a] + select(0, 1, up)) * brick + lo[a] - o[a]) / d[a];
            dt[a] = brick / abs(d[a]);
        }
    }
    let sigma = F.grids[vi].sigma;
    let near = F.grids[vi].cell * 0.9;
    let ph = phase_eval(P.vols[vi].phase[1], dot(d, P.sun_dir));
    let moon_ph = phase_eval(P.vols[vi].phase[1], dot(d, K.moon_dir.xyz));
    var tr = 1.0;
    var l = vec3(0.0);
    var at = 0.0;
    var sun = vec3(-1.0);
    var steps = 0;
    loop {
        var a = 2;
        if next.x < next.y { if next.x < next.z { a = 0; } } else if next.y < next.z { a = 1; }
        let tb = min(next[a], te);
        if tb > ta {
            let b = brick_of(vi, c);
            if b != EMPTY {
                let ds = max(P.vols[vi].voxel, ta * F.spread * 1.5);
                var k = ceil(ta / ds - jit);
                loop {
                    let t = (k + jit) * ds;
                    if t >= tb { break; }
                    k += 1.0;
                    let p = o + d * t;
                    let den = density(vi, b, c, p);
                    if den < 0.004 { continue; }
                    steps++;
                    if sun.x < 0.0 { sun = sun_at_point(p); }
                    let fine = 0.25 * dens_at(vi, p + P.sun_dir * (near * 0.12))
                        + 0.35 * dens_at(vi, p + P.sun_dir * (near * 0.42))
                        + 0.4 * dens_at(vi, p + P.sun_dir * (near * 0.8));
                    var dep = depths(p);
                    dep.x = depths(p + P.sun_dir * near).x + fine * sigma * near;
                    var src = source(dep, ph, sun);
                    if max(K.moon_light.x, max(K.moon_light.y, K.moon_light.z)) > 0.0 {
                        let fine_moon = 0.25 * dens_at(vi, p + K.moon_dir.xyz * (near * 0.12))
                            + 0.35 * dens_at(vi, p + K.moon_dir.xyz * (near * 0.42))
                            + 0.4 * dens_at(vi, p + K.moon_dir.xyz * (near * 0.8));
                        let moon_dep = moon_depths(p + K.moon_dir.xyz * near) + fine_moon * sigma * near;
                        src = source_moon(dep, moon_dep, ph, moon_ph, sun, moon_at_point(p));
                    }
                    let q = 1.0 - exp(-sigma * den * ds);
                    l += src * (P.vols[vi].albedo * tr * q);
                    at += t * (tr * q);
                    tr *= 1.0 - q;
                    if tr < DARK || steps > 400 { break; }
                }
                if tr < DARK || steps > 400 { break; }
            }
            ta = tb;
        }
        if next[a] >= te { break; }
        c[a] += stp[a];
        if (a == 1 || !rep) && (c[a] < 0 || c[a] > last[a]) { break; }
        next[a] += dt[a];
    }
    if tr < DARK {
        let k = 1.0 / (1.0 - tr);
        l *= k;
        at *= k;
        tr = 0.0;
    }
    if tr >= 1.0 { return none; }
    return Part(at / (1.0 - tr), l, tr);
}

// Clouds in the water. xyz: light, w: transmittance.
fn mirror(p: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> vec4<f32> {
    var l = vec3(0.0);
    var tr = 1.0;
    for (var i = 0u; i < u32(F.count); i++) {
        let q = (p - P.vols[i].origin) / F.grids[i].cell;
        let ab = cross_box(i, q, d);
        if ab.x >= ab.y { continue; }
        let ds = clamp((ab.y - ab.x) / 12.0, 1.0, 6.0);
        let ph = phase_eval(P.vols[i].phase[1], dot(d, P.sun_dir));
        let moon_ph = phase_eval(P.vols[i].phase[1], dot(d, K.moon_dir.xyz));
        for (var k = 0; k < 12; k++) {
            let t = ab.x + (f32(k) + 0.5) * ds;
            if t > ab.y { break; }
            let c = cell_at(i, q + d * t);
            let m = 1.0 - exp(-c.w * F.grids[i].sigma * F.grids[i].cell * ds);
            var src = source(c.xyz, ph, e);
            if max(K.moon_light.x, max(K.moon_light.y, K.moon_light.z)) > 0.0 {
                src = source_moon(c.xyz, moon_depths1(i, p + d * (t * F.grids[i].cell)), ph, moon_ph, e, moon_at_point(p));
            }
            l += src * (tr * m);
            tr *= 1.0 - m;
        }
    }
    return vec4(l, tr);
}
fn schlick(c: f32) -> f32 { let q = 1.0 - c; return 0.02 + 0.98 * q * q * q * q * q; }
fn live_ground(d: vec3<f32>, dist: f32) -> vec3<f32> {
    var p = camera_o + d * dist;
    p.y = earth_terrain_surface_y(p) + 0.5;
    let dep = depths(p);
    let sun = P.sun_dir;
    let normal = earth_ground_normal(p);
    let sun_cos = dot(sun, normal);
    var e = vec3(0.0);
    if sun_cos > 0.0 { e = sun_at_point(p); }
    let lit = exp(-dep.x);
    var day = e * (max(sun_cos, 0.0) / PI * (lit + 0.25 * (1.0 - lit) / (1.0 + 0.05 * dep.x)));
    let moon_dir = K.moon_dir.xyz;
    let moon_cos = dot(moon_dir, normal);
    let moon_e = moon_at_point(p);
    let moon_t = moon_depths(p);
    let moon_lit = exp(-moon_t);
    day += moon_e * (max(moon_cos, 0.0) / PI * (moon_lit + 0.25 * (1.0 - moon_lit) / (1.0 + 0.05 * moon_t)));
    let sky = F.up / (1.0 + 0.02 * dep.y);
    var water = P.ocean != 0u;
    if !water && P.terrain_a.w > 0.5 {
        water = terrain_elevation(p) < 0.0 || (terrain_flags(p) & 3u) != 0u;
    }
    if !water { return ground_albedo(p, dist) * (day + sky); }
    let tx = earth_tangent_x(p);
    let tz = earth_tangent_z(p);
    var s2 = (0.003 + 0.00512 * P.wind) * 0.5;
    var sl = vec2(0.0);
    let foot = dist * F.spread / max(-dot(d, normal), 0.02);
    var sizes = array<vec2<f32>, 5>(vec2(70.0, 0.16), vec2(24.0, 0.18), vec2(8.0, 0.2), vec2(2.6, 0.2), vec2(0.9, 0.16));
    for (var i = 0u; i < 5u; i++) {
        let size = sizes[i].x;
        let seen = 1.0 - smooth01(size * 0.15, size * 0.6, foot);
        if seen <= 0.0 { continue; }
        let share = sizes[i].y * min(P.waves, 1.2);
        sl += vec2(perlin(p, vec3(size), 50u + i), perlin(p, vec3(size), 70u + i)) * (sqrt(s2 * share) * seen * 3.6);
        s2 *= 1.0 - share * seen * seen * 0.8;
    }
    let n = normalize(normal - tx * sl.x - tz * sl.y);
    let c = max(-dot(d, n), 0.02);
    var r = d + n * (2.0 * c);
    if dot(r, normal) < 0.0 { r -= normal * (2.0 * dot(r, normal)); }
    r += normal * (sqrt(s2) * 0.7);
    let f = schlick(c) / (1.0 + 6.0 * sqrt(s2));
    r = normalize(r);
    let m = mirror(p, r, e);
    var l = (env_at(p, r) * m.w + m.xyz) * f + P.water * (sky + day) * (1.0 - f);
    let hv = normalize(sun - d);
    if dot(hv, normal) > 0.05 {
        let hv_up = dot(hv, normal);
        let q = vec2(-dot(hv, tx) / hv_up - sl.x, -dot(hv, tz) / hv_up - sl.y);
        let pd = exp(-dot(q, q) / (2.0 * s2)) / (TAU * s2);
        l += e * (lit * schlick(max(dot(hv, sun), 0.0)) * pd / (4.0 * hv_up * hv_up * hv_up * hv_up * max(-dot(d, normal), 0.03)));
    }
    if max(moon_e.x, max(moon_e.y, moon_e.z)) > 0.0 && moon_lit > 0.0 {
        let mh = normalize(moon_dir - d);
        if dot(mh, normal) > 0.05 {
            let mh_up = dot(mh, normal);
            let q = vec2(-dot(mh, tx) / mh_up - sl.x, -dot(mh, tz) / mh_up - sl.y);
            let pd = exp(-dot(q, q) / (2.0 * s2)) / (TAU * s2);
            let c4 = mh_up * mh_up * mh_up * mh_up;
            l += moon_e * (moon_lit * schlick(max(dot(mh, moon_dir), 0.0)) * pd / (4.0 * c4 * max(-dot(d, normal), 0.03)));
        }
    }
    return l;
}

fn live_pixel(x: u32, y: u32) -> vec4<f32> {
    let px = vec2(f32(x), f32(y)) + F.jitter;
    let cr = camera_ray(px.x, px.y);
    if cr.w == 0.0 { return vec4(0.0); }
    let d = cr.xyz;
    let land = ground_hit(camera_o, d);
    let end = min(select(F.far, land, land >= 0.0), F.far);
    var h = (x * 0x8DA6B343u) ^ (y * 0xD8163841u) ^ (F.index * 0xCB1AB31Fu);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    let jit = f32((h ^ (h >> 16u)) >> 8u) / 16777216.0;

    var parts: array<Part, 8>;
    let n = u32(F.count);
    for (var i = 0u; i < n; i++) {
        // Sorted by distance as they come.
        let p = march(i, camera_o, d, end, jit);
        var j = i;
        while j > 0u && parts[j - 1u].t > p.t { parts[j] = parts[j - 1u]; j--; }
        parts[j] = p;
    }
    var l = vec3(0.0);
    var tr = 1.0;
    for (var i = 0u; i < n; i++) {
        if parts[i].t >= FAR { break; }
        let a = air(px, parts[i].t * 1e-3);
        l += (parts[i].l * a.t + a.l * (1.0 - parts[i].tr)) * tr;
        tr *= parts[i].tr;
    }
    if P.transparent_bg != 0u { return vec4(l, 1.0 - tr); }
    if tr > 0.0 {
        let a = air(px, select(AIR_KM, land * 1e-3, land >= 0.0));
        var back = vec3(0.0);
        if land >= 0.0 {
            back = a.t * live_ground(d, land);
            l += (back + a.l) * tr;
        } else if (P.hdri_size.w & 2u) != 0u {
            l += (a.t * hdri_sample(d) + a.l) * tr;
        } else {
            back = a.t * celestial(d);
            l += (back + a.l) * tr;
        }
    }
    return vec4(l, 1.0);
}

@compute @workgroup_size(8, 8)
fn live(@builtin(global_invocation_id) id: vec3<u32>) {
    // `per_pass` holds the first row of the strip.
    let y = id.y + job.per_pass;
    if id.x >= job.w || y >= job.h { return; }
    // The lens uses the same per-pixel stochastic stream as the path tracer.
    seed_rng(vec4(id.x, id.y, F.index, 0x9E3779B9u));
    picture[y * job.w + id.x] = live_pixel(id.x, y);
}
