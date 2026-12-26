// The same path tracer as in render.rs, volume.rs and atmosphere.rs, for the GPU.
// A path lives in a slot and is advanced a few events per dispatch, so that every dispatch stays
// short (long ones make the system reset the driver). A finished path adds its sample to the film
// and the slot takes the next sample from the shared job.

const PI = 3.14159265358979;
const TAU = 6.28318530717959;
const FAR = 1e30;
const RG = 6360.0;
const TOP = 100.0;
const TW = 256u; const TH = 64u; const MS = 32u; const EW = 512u; const EH = 256u;
const B = 8.0;
const EMPTY = 0xffffffffu;

struct Vol {
    origin: vec3<f32>, voxel: f32,
    dims: vec3<i32>, brick: f32,
    index_at: u32, maxd_at: u32, detail_at: u32, vox_at: u32,
    detail_scale: f32, detail_k: f32, sigma: f32, albedo: f32,
    // g_hg, g_d, alpha, w_d for the exact, reduced and diffuse phase functions
    phase: array<vec4<f32>, 3>,
    sigma_scale: vec3<f32>, repeats: u32,
}
struct Params {
    cam_x: vec3<f32>, fov_k: f32,
    cam_y: vec3<f32>, max_dist: f32,
    cam_z: vec3<f32>, projection: u32,
    pos: vec3<f32>, clamp_at: f32,
    ray: vec3<f32>, mie_s: f32,
    ozone: vec3<f32>, mie_e: f32,
    sun_dir: vec3<f32>, sun_cos: f32,
    sun_e: vec3<f32>, sun_r: f32,
    ground: vec3<f32>, ms_gain: f32,
    water: vec3<f32>, wind: f32,
    mie_h: f32, mie_g: f32, variation: f32, waves: f32,
    exact_orders: u32, diffuse_order: u32, max_bounces: u32, steps: u32,
    god_rays: u32, transparent_bg: u32, show_disk: u32, ocean: u32,
    trans_at: u32, ms_at: u32, env_at: u32, nvol: u32,
    vols: array<Vol>,
}
struct Job {
    // first pass, first sample within that pass, number of samples, value of `taken` for the first one
    ranges: array<vec4<u32>, 4>,
    total: u32, events: u32, seed: u32, run: u32,
    w: u32, h: u32, per_pass: u32, tiles_x: u32,
}
struct Slot {
    o: vec3<f32>, t: f32,
    d: vec3<f32>, vi: u32,
    beta: vec3<f32>, n: u32,
    l: vec3<f32>, pixel: u32, // pixel + 1; 0 means the slot is free
    rng: vec2<u32>, pad: vec2<u32>,
}
struct Ctl { taken: atomic<u32>, alive: atomic<u32> }

@group(0) @binding(0) var<storage, read> P: Params;
@group(0) @binding(1) var<storage, read> heap: array<u32>;
@group(0) @binding(2) var<storage, read> vox: array<u32>;
@group(0) @binding(3) var<storage, read> job: Job;
@group(0) @binding(4) var<storage, read> segs: array<u32>;
@group(0) @binding(5) var<storage, read_write> slots: array<Slot>;
@group(0) @binding(6) var<storage, read_write> film: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> ctl: Ctl;

var<private> rs: vec2<u32>;
var<private> s: Slot;

// ---------------------------------------------------------------- random numbers

fn rotl(x: u32, k: u32) -> u32 { return (x << k) | (x >> (32u - k)); }

// xoroshiro64**
fn rnd() -> f32 {
    let r = rotl(rs.x * 0x9E3779BBu, 5u) * 5u;
    let b = rs.y ^ rs.x;
    rs = vec2(rotl(rs.x, 26u) ^ b ^ (b << 9u), rotl(b, 13u));
    return f32(r >> 8u) * (1.0 / 16777216.0);
}
fn rnd_exp() -> f32 { return -log(1.0 - rnd()); }
fn rnd_gauss() -> f32 {
    let r = sqrt(2.0 * rnd_exp());
    return r * cos(TAU * rnd());
}
// pcg4d hash
fn seed_rng(a: vec4<u32>) {
    var v = a * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> vec4(16u);
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    rs = vec2(v.x ^ v.z, (v.y ^ v.w) | 1u);
}

// ---------------------------------------------------------------- directions and phase functions

fn around(d: vec3<f32>, u: f32, phi: f32) -> vec3<f32> {
    let r = sqrt(max(1.0 - u * u, 0.0));
    let sg = select(-1.0, 1.0, d.z >= 0.0);
    let a = -1.0 / (sg + d.z);
    let b = d.x * d.y * a;
    let t = vec3(1.0 + sg * d.x * d.x * a, sg * b, -sg * d.x);
    let v = vec3(b, sg + d.y * d.y * a, -d.y);
    return normalize(t * (r * cos(phi)) + v * (r * sin(phi)) + d * u);
}
fn hg(g: f32, u: f32) -> f32 {
    let k = (1.0 - g) * (1.0 - g) + 2.0 * g * (1.0 - u);
    return (1.0 - g * g) / (4.0 * PI * k * sqrt(k));
}
fn sample_hg(g: f32) -> f32 {
    if abs(g) < 1e-3 { return 1.0 - 2.0 * rnd(); }
    let q = (1.0 - g * g) / (1.0 - g + 2.0 * g * rnd());
    return clamp((1.0 + g * g - q * q) / (2.0 * g), -1.0, 1.0);
}
fn phase_eval(p: vec4<f32>, u: f32) -> f32 {
    let dr = hg(p.y, u) * (1.0 + p.z * u * u) / (1.0 + p.z * (1.0 + 2.0 * p.y * p.y) / 3.0);
    return (1.0 - p.w) * hg(p.x, u) + p.w * dr;
}
fn phase_sample(p: vec4<f32>, d: vec3<f32>) -> vec3<f32> {
    var u: f32;
    if rnd() < p.w {
        loop {
            u = sample_hg(p.y);
            if rnd() * (1.0 + p.z) <= 1.0 + p.z * u * u { break; }
        }
    } else {
        u = sample_hg(p.x);
    }
    return around(d, u, TAU * rnd());
}

// ---------------------------------------------------------------- voxels

fn pair(at: u32) -> vec2<f32> {
    let w = vox[at >> 2u];
    let k = (at & 3u) * 8u;
    let a = (w >> k) & 255u;
    if k < 24u { return vec2(f32(a), f32((w >> (k + 8u)) & 255u)); }
    return vec2(f32(a), f32(vox[(at >> 2u) + 1u] & 255u));
}

fn density(vi: u32, b: u32, cell: vec3<i32>, p: vec3<f32>) -> f32 {
    let q = clamp((p - P.vols[vi].origin) / P.vols[vi].voxel - vec3<f32>(cell) * B, vec3(0.0), vec3(7.9999));
    let i = vec3<u32>(q);
    let f = q - vec3<f32>(i);
    let at = P.vols[vi].vox_at + b * 729u + (i.y * 9u + i.z) * 9u + i.x;
    let lo = mix(pair(at), pair(at + 9u), f.z);
    let hi = mix(pair(at + 81u), pair(at + 90u), f.z);
    let v = mix(lo, hi, f.y);
    let d = mix(v.x, v.y, f.x) * (1.0 / 255.0);
    let k = P.vols[vi].detail_k;
    if k == 0.0 || d >= 0.95 { return d; }
    let w = vec3<u32>(vec3<i32>(floor((p - P.vols[vi].origin) * P.vols[vi].detail_scale)) & vec3(63));
    let j = (w.y * 64u + w.z) * 64u + w.x;
    let n = f32((heap[P.vols[vi].detail_at + (j >> 2u)] >> ((j & 3u) * 8u)) & 255u) * (1.0 / 255.0);
    let e = n * k * (1.0 - d);
    return max((d - e) / (1.0 - e), 0.0);
}

fn wrap(a: i32, n: i32) -> i32 { return ((a % n) + n) % n; }

// Walks the non-empty bricks along a ray.
// want_hit: delta tracking, returns the distance to the next collision or -1.
// otherwise: ratio tracking, returns an unbiased transmittance estimate.
fn track(vi: u32, o: vec3<f32>, d: vec3<f32>, t1: f32, scale: f32, want_hit: bool) -> f32 {
    let none = select(1.0, -1.0, want_hit);
    let sig = P.vols[vi].sigma * scale;
    if sig <= 0.0 { return none; }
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
    var tr = 1.0;
    var tau = rnd_exp();
    loop {
        var a = 2;
        if next.x < next.y { if next.x < next.z { a = 0; } } else if next.y < next.z { a = 1; }
        let tb = min(next[a], te);
        if tb > ta {
            var x = c.x;
            var z = c.z;
            if rep { x = wrap(x, dims.x); z = wrap(z, dims.z); }
            let b = heap[P.vols[vi].index_at + u32((c.y * dims.z + z) * dims.x + x)];
            if b != EMPTY {
                let m = bitcast<f32>(heap[P.vols[vi].maxd_at + b]);
                let sm = sig * m;
                var t = ta;
                loop {
                    let q = tau / sm;
                    if t + q >= tb {
                        tau -= (tb - t) * sm;
                        break;
                    }
                    t += q;
                    let v = density(vi, b, c, o + d * t);
                    if want_hit {
                        if rnd() * m < v { return t; }
                    } else {
                        tr *= 1.0 - min(v / m, 1.0);
                        if tr < 0.15 {
                            if tr <= 0.0 || rnd() > tr * 4.0 { return 0.0; }
                            tr = 0.25;
                        }
                    }
                    tau = rnd_exp();
                }
            }
            ta = tb;
        }
        if next[a] >= te { break; }
        c[a] += stp[a];
        if (a == 1 || !rep) && (c[a] < 0 || c[a] > last[a]) { break; }
        next[a] += dt[a];
    }
    return select(tr, -1.0, want_hit);
}

// Nearest collision among all layers: (distance, layer); the distance is negative if there is none.
struct Hit { t: f32, vi: u32 }
fn collide(o: vec3<f32>, d: vec3<f32>, t1: f32, k: u32) -> Hit {
    var h = Hit(-1.0, 0u);
    var end = t1;
    for (var i = 0u; i < P.nvol; i++) {
        let t = track(i, o, d, end, P.vols[i].sigma_scale[k], true);
        if t >= 0.0 {
            end = t;
            h = Hit(t, i);
        }
    }
    return h;
}
fn shadow(o: vec3<f32>, d: vec3<f32>, k: u32) -> f32 {
    var t = 1.0;
    for (var i = 0u; i < P.nvol; i++) {
        t *= track(i, o, d, P.max_dist, P.vols[i].sigma_scale[k], false);
        if t <= 0.0 { break; }
    }
    return t;
}

// ---------------------------------------------------------------- atmosphere (kilometers)

fn lut(at: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3(heap[at], heap[at + 1u], heap[at + 2u]));
}
fn bilinear(at: u32, w: u32, h: u32, px: f32, py: f32) -> vec3<f32> {
    let x = clamp(px, 0.0, f32(w - 1u));
    let y = clamp(py, 0.0, f32(h - 1u));
    let xi = min(u32(x), w - 2u);
    let yi = min(u32(y), h - 2u);
    let i = at + (yi * w + xi) * 3u;
    let r = w * 3u;
    let fx = x - f32(xi);
    return mix(mix(lut(i), lut(i + 3u), fx), mix(lut(i + r), lut(i + r + 3u), fx), y - f32(yi));
}
// f32 is enough here: the altitude change is computed on its own, without subtracting radii.
fn advance(h0: f32, mu: f32, t: f32) -> f32 {
    let r0 = RG + h0;
    let q = t * (t + 2.0 * r0 * mu);
    return h0 + q / (sqrt(max(r0 * r0 + q, 0.0)) + r0);
}
// Distance to the ground (negative if missed) and to the top of the atmosphere.
fn limits(h: f32, mu: f32) -> vec2<f32> {
    let r = RG + h;
    let b = r * mu;
    let cg = h * (RG + r);
    let dg = b * b - cg;
    var g = -1.0;
    if mu < 0.0 && dg >= 0.0 { g = cg / (-b + sqrt(dg)); }
    let ct = (TOP - h) * (r + RG + TOP);
    let q = sqrt(max(b * b + ct, 0.0));
    return vec2(g, select(q - b, ct / (q + b), b > 0.0));
}
struct Local { ray: vec3<f32>, mie: f32, ext: vec3<f32> }
fn local(h: f32) -> Local {
    let ray = P.ray * exp(-h / 8.0);
    let m = exp(-h / P.mie_h);
    let oz = max(1.0 - abs(h - 25.0) / 15.0, 0.0);
    return Local(ray, P.mie_s * m, ray + vec3(P.mie_e * m) + P.ozone * oz);
}
fn smooth01(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn sun_t(h0: f32, mu: f32) -> vec3<f32> {
    let h = clamp(h0, 0.0, TOP);
    let mh = -sqrt(h * (2.0 * RG + h)) / (RG + h);
    let vis = smooth01(-1.0, 1.0, (mu - mh) / P.sun_r);
    if vis <= 0.0 { return vec3(0.0); }
    let v = sqrt(clamp((mu - mh) / (1.0 - mh), 0.0, 1.0));
    return bilinear(P.trans_at, TW, TH, v * f32(TW - 1u), sqrt(h / TOP) * f32(TH - 1u)) * vis;
}
fn sun_at(alt: f32) -> vec3<f32> { return P.sun_e * sun_t(alt * 1e-3, P.sun_dir.y); }
fn ms_at(h: f32, mu: f32) -> vec3<f32> {
    return bilinear(P.ms_at, MS, MS, (mu * 0.5 + 0.5) * f32(MS - 1u), h / TOP * f32(MS) - 0.5) * P.ms_gain;
}
struct Seg { t: vec3<f32>, l: vec3<f32> }
fn segment(o: vec3<f32>, d: vec3<f32>, dist: f32, steps: u32) -> Seg {
    let h0 = o.y * 1e-3;
    let r0 = RG + h0;
    let c = dot(d, P.sun_dir);
    let pr = 3.0 / (16.0 * PI) * (1.0 + c * c);
    let g = P.mie_g;
    let k = 1.0 + g * g - 2.0 * g * c;
    let pm = 3.0 / (8.0 * PI) * (1.0 - g * g) * (1.0 + c * c) / ((2.0 + g * g) * k * sqrt(k));
    let god = P.god_rays != 0u && P.nvol > 0u;
    var t = vec3(1.0);
    var single = vec3(0.0);
    var multi = vec3(0.0);
    var cum = 0.0;
    var pick = -1.0;
    let jit = rnd();
    for (var i = 0u; i < steps; i++) {
        let x0 = f32(i) / f32(steps);
        let x1 = f32(i + 1u) / f32(steps);
        let t0 = dist * x0 * x0;
        let t1 = dist * x1 * x1;
        let tm = mix(t0, t1, 0.25 + 0.5 * jit);
        let h = clamp(advance(h0, d.y, tm), 0.0, TOP);
        let l = local(h);
        let st = exp(-l.ext * (t1 - t0));
        let int = (1.0 - st) / max(l.ext, vec3(1e-9)) * t;
        let ms = (r0 * P.sun_dir.y + tm * c) / (RG + h);
        let v = int * (l.ray * pr + l.mie * pm) * sun_t(h, ms) * P.sun_e;
        multi += int * (l.ray + l.mie) * ms_at(h, ms) * P.sun_e;
        single += v;
        let w = v.x + v.y + v.z;
        cum += w;
        if god && w > 0.0 && rnd() * cum < w { pick = mix(t0, t1, rnd()); }
        t *= st;
    }
    if pick >= 0.0 && pick * 1000.0 <= P.max_dist {
        single *= shadow(o + d * (pick * 1000.0), P.sun_dir, 0u);
    }
    return Seg(t, single + multi);
}
fn env(d: vec3<f32>) -> vec3<f32> {
    let v = asin(clamp(d.y, -1.0, 1.0)) / (PI * 0.5);
    let y = (sign(v) * sqrt(abs(v)) * 0.5 + 0.5) * f32(EH - 1u);
    var x = atan2(d.x, d.z) / TAU * f32(EW) - 0.5;
    if x < 0.0 { x += f32(EW); }
    let xi = u32(x) % EW;
    let xn = (xi + 1u) % EW;
    let yi = min(u32(y), EH - 2u);
    let fx = fract(x);
    let r = P.env_at + yi * EW * 3u;
    let q = r + EW * 3u;
    return mix(mix(lut(r + xi * 3u), lut(r + xn * 3u), fx), mix(lut(q + xi * 3u), lut(q + xn * 3u), fx), y - f32(yi));
}
fn disk(d: vec3<f32>) -> vec3<f32> {
    // The disk is small, so the sine is used as the angle with one correction term.
    let q = length(cross(d, P.sun_dir));
    let ang = q + q * q * q / 6.0;
    if dot(d, P.sun_dir) <= 0.0 || ang > P.sun_r { return vec3(0.0); }
    let m = sqrt(max(1.0 - (ang / P.sun_r) * (ang / P.sun_r), 0.0));
    let dark = vec3(0.40, 0.50, 0.65);
    let l = 1.0 - dark * (1.0 - m);
    // 1-cos in a form that keeps its digits.
    let hs = sin(P.sun_r * 0.5);
    return P.sun_e / (4.0 * PI * hs * hs) * l / (1.0 - dark / 3.0);
}
fn sample_sun() -> vec3<f32> {
    let r = P.sun_r * sqrt(rnd());
    let phi = TAU * rnd();
    return around_offset(P.sun_dir, r, phi);
}
fn around_offset(d: vec3<f32>, r: f32, phi: f32) -> vec3<f32> {
    let sg = select(-1.0, 1.0, d.z >= 0.0);
    let a = -1.0 / (sg + d.z);
    let b = d.x * d.y * a;
    let t = vec3(1.0 + sg * d.x * d.x * a, sg * b, -sg * d.x);
    let v = vec3(b, sg + d.y * d.y * a, -d.y);
    return normalize(d + (t * cos(phi) + v * sin(phi)) * r);
}

// ---------------------------------------------------------------- ground noise

const DOM = 4.0e6;
fn hash(p: vec3<i32>, seed: u32) -> u32 {
    let q = bitcast<vec3<u32>>(p);
    var h = (q.x * 0x8DA6B343u) ^ (q.y * 0xD8163841u) ^ (q.z * 0xCB1AB31Fu) ^ (seed * 0x9E3779B9u);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    return h ^ (h >> 16u);
}
fn grad(h0: u32, d: vec3<f32>) -> f32 {
    let h = h0 & 15u;
    let u = select(d.y, d.x, h < 8u);
    var v = d.z;
    if h < 4u { v = d.y; } else if h == 12u || h == 14u { v = d.x; }
    return select(-u, u, (h & 1u) == 0u) + select(-v, v, (h & 2u) == 0u);
}
fn perlin(p: vec3<f32>, size: vec3<f32>, k: u32) -> f32 {
    let nx = max(round(DOM / size.x), 1.0);
    let nz = max(round(DOM / size.z), 1.0);
    let q = vec3(p.x * nx / DOM, p.y / size.y, p.z * nz / DOM);
    let seed = 99u + k * 7919u;
    let f = floor(q);
    let i = vec3<i32>(f);
    let d = q - f;
    let u = d * d * d * (d * (d * 6.0 - 15.0) + 10.0);
    var c: array<f32, 8>;
    for (var j = 0; j < 8; j++) {
        let o = vec3(j & 1, (j >> 1u) & 1, (j >> 2u) & 1);
        let g = i + o;
        c[j] = grad(hash(vec3(wrap(g.x, i32(nx)), g.y, wrap(g.z, i32(nz))), seed), d - vec3<f32>(o));
    }
    let a = mix(mix(c[0], c[1], u.x), mix(c[2], c[3], u.x), u.y);
    let b = mix(mix(c[4], c[5], u.x), mix(c[6], c[7], u.x), u.y);
    return mix(a, b, u.z);
}
fn fbm(p: vec3<f32>, size: f32, oct: u32, k: u32) -> f32 {
    var a = 1.0;
    var sum = 0.0;
    var f = 1.0;
    for (var o = 0u; o < oct; o++) {
        sum += a * perlin(p + vec3(0.0, f32(o) * 13.7 * size, 0.0), vec3(size / f), k + o * 31u);
        a *= 0.5;
        f *= 2.03;
    }
    return sum;
}

// ---------------------------------------------------------------- ground

fn far_fade(dist: f32, size: f32) -> f32 {
    let q = dist / (size * 900.0);
    return 1.0 / (1.0 + q * q);
}
fn ground_albedo(p: vec3<f32>, dist: f32) -> vec3<f32> {
    if P.variation <= 0.0 { return P.ground; }
    let q = vec3(p.x, 0.0, p.z);
    let a = fbm(q, 2600.0, 3u, 1u);
    let b = fbm(q, 420.0, 3u, 2u) * far_fade(dist, 420.0);
    let c = fbm(q, 45.0, 3u, 3u) * far_fade(dist, 45.0);
    let woods = smooth01(0.05, 0.2, a * 0.7 + b * 0.8 + c * 0.25);
    let dry = smooth01(-0.3, 0.6, fbm(q, 900.0, 2u, 4u) + 0.3 * b);
    let tint = mix(vec3(0.85, 1.0, 0.8), vec3(1.55, 1.25, 0.95), dry);
    return P.ground * mix(vec3(1.0), tint * mix(1.15, 0.42, woods) * (1.0 + 0.6 * c), P.variation);
}
fn fresnel(c: f32) -> f32 {
    let g = sqrt(1.333 * 1.333 - 1.0 + c * c);
    let a = (g - c) / (g + c);
    let b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}
fn cosine_up() -> vec3<f32> {
    let u = sqrt(rnd());
    return around(vec3(0.0, 1.0, 0.0), u, TAU * rnd());
}
struct Bounce { direct: vec3<f32>, dir: vec3<f32>, w: vec3<f32> }
fn shade_ground(p: vec3<f32>, d: vec3<f32>, dist: f32, k: u32) -> Bounce {
    let sun = sample_sun();
    var e = vec3(0.0);
    if sun.y > 0.0 { e = sun_at(0.0); }
    var vis = 0.0;
    if max(e.x, max(e.y, e.z)) > 0.0 { vis = shadow(p, sun, k); }
    if P.ocean == 0u {
        let a = ground_albedo(p, dist);
        return Bounce(a / PI * e * max(sun.y, 0.0) * vis, cosine_up(), a);
    }
    var s2 = (0.003 + 0.00512 * P.wind) * 0.5;
    var sl = vec2(0.0);
    let foot = dist * 0.0012 / max(-d.y, 0.02);
    var sizes = array<vec2<f32>, 5>(vec2(70.0, 0.16), vec2(24.0, 0.18), vec2(8.0, 0.2), vec2(2.6, 0.2), vec2(0.9, 0.16));
    for (var i = 0u; i < 5u; i++) {
        let size = sizes[i].x;
        let seen = 1.0 - smooth01(size * 0.15, size * 0.6, foot);
        if seen <= 0.0 { continue; }
        let share = sizes[i].y * min(P.waves, 1.2);
        let a = sqrt(s2 * share) * seen * 2.0;
        sl += vec2(perlin(p, vec3(size), 50u + i), perlin(p, vec3(size), 70u + i)) * a * 1.8;
        s2 *= 1.0 - share * seen * seen * 0.8;
    }
    let sd = sqrt(s2);
    let n = normalize(vec3(-(sl.x + sd * rnd_gauss()), 1.0, -(sl.y + sd * rnd_gauss())));
    let f = fresnel(max(-dot(d, n), 0.02));
    var direct = P.water / PI * e * max(sun.y, 0.0) * vis;
    let hv = normalize(sun - d);
    if hv.y > 0.05 && vis > 0.0 {
        let q = -hv.xz / hv.y - sl;
        let pd = exp(-dot(q, q) / (2.0 * s2)) / (TAU * s2);
        let c4 = hv.y * hv.y * hv.y * hv.y;
        direct += e * (vis * fresnel(max(dot(hv, sun), 0.0)) * pd / (4.0 * c4 * max(-d.y, 0.03)));
    }
    if rnd() < f {
        var r = d - n * 2.0 * dot(d, n);
        r.y = max(abs(r.y), 1e-3);
        return Bounce(direct, normalize(r), vec3(1.0));
    }
    return Bounce(direct, cosine_up(), P.water);
}
fn ground_hit(o: vec3<f32>, d: vec3<f32>) -> f32 {
    if d.y >= 0.0 { return -1.0; }
    let h = max(o.y, 0.1);
    let r = RG * 1000.0;
    let b = (r + h) * d.y;
    let c = h * (2.0 * r + h);
    let q = b * b - c;
    if q < 0.0 { return -1.0; }
    return c / (-b + sqrt(q));
}

// ---------------------------------------------------------------- film

fn add(at: u32, v: f32) {
    var old = atomicLoad(&film[at]);
    loop {
        let r = atomicCompareExchangeWeak(&film[at], old, bitcast<u32>(bitcast<f32>(old) + v));
        if r.exchanged { break; }
        old = r.old_value;
    }
}
fn finish(alpha: f32) {
    let at = (s.pixel - 1u) * 7u;
    s.pixel = 0u;
    // Bit test: compilers may assume that floats are never infinite.
    let bits = bitcast<vec3<u32>>(s.l) & vec3(0x7f800000u);
    if any(bits == vec3(0x7f800000u)) { return; }
    let m = dot(s.l, vec3(0.2126, 0.7152, 0.0722));
    if alpha > 0.0 {
        add(at, s.l.x);
        add(at + 1u, s.l.y);
        add(at + 2u, s.l.z);
        add(at + 3u, alpha);
        add(at + 4u, m);
        add(at + 5u, m * m);
    }
    atomicAdd(&film[at + 6u], 1u);
}

// ---------------------------------------------------------------- paths

fn tent(u: f32) -> f32 {
    return select(1.0 - sqrt(2.0 - 2.0 * u), sqrt(2.0 * u) - 1.0, u < 0.5);
}
fn stage(n: u32) -> u32 {
    if P.diffuse_order > 0u && n >= max(P.diffuse_order, P.exact_orders) { return 2u; }
    return select(0u, 1u, n >= P.exact_orders);
}
fn continue_with(h: Hit) {
    if h.t < 0.0 {
        s.l += s.beta * env(s.d);
        finish(1.0);
        return;
    }
    s.t = h.t;
    s.vi = h.vi;
}

fn camera_ray(x: f32, y: f32) -> vec4<f32> {
    let w = f32(job.w);
    let h = f32(job.h);
    var d: vec3<f32>;
    if P.projection == 0u {
        d = normalize(vec3((2.0 * x / w - 1.0) * P.fov_k, (1.0 - 2.0 * y / h) * P.fov_k * h / w, 1.0));
    } else if P.projection == 1u {
        let m = min(w, h);
        let a = (2.0 * x - w) / m;
        let b = (h - 2.0 * y) / m;
        let r = sqrt(a * a + b * b);
        if r > 1.0 { return vec4(0.0); }
        let t = r * PI * 0.5;
        var k = 1.0;
        if r > 1e-6 { k = sin(t) / r; }
        d = vec3(a * k, b * k, cos(t));
    } else {
        let a = (x / w - 0.5) * TAU;
        let e = (0.5 - y / h) * PI;
        d = vec3(cos(e) * sin(a), sin(e), cos(e) * cos(a));
    }
    return vec4(P.cam_x * d.x + P.cam_y * d.y + P.cam_z * d.z, 1.0);
}

// Takes the next sample and traces it up to the first collision. false: nothing left to take.
fn start() -> bool {
    if atomicLoad(&ctl.taken) >= job.total { return false; }
    // The counter goes on through the following dispatches, so a failed attempt must not move it.
    let c = atomicAdd(&ctl.taken, 1u);
    if c >= job.total { atomicSub(&ctl.taken, 1u); return false; }
    var r = 0u;
    while r < 3u && c - job.ranges[r].w >= job.ranges[r].z { r++; }
    let at = job.ranges[r].y + (c - job.ranges[r].w);
    let pass_no = job.ranges[r].x + at / job.per_pass;
    let i = at % job.per_pass;
    let sg = segs[i >> 4u];
    let x = (sg % job.tiles_x) * 16u + (i & 15u);
    let y = sg / job.tiles_x;
    if x >= job.w { return true; }
    seed_rng(vec4(y * job.w + x, pass_no, job.seed, job.run));
    s.pixel = y * job.w + x + 1u;
    s.l = vec3(0.0);
    s.beta = vec3(1.0);
    s.n = 0u;
    let jx = 0.5 + tent(rnd()) * 0.75;
    let jy = 0.5 + tent(rnd()) * 0.75;
    let cr = camera_ray(f32(x) + jx, f32(y) + jy);
    if cr.w == 0.0 { finish(0.0); return true; }
    let d = cr.xyz;
    let o = P.pos;
    let lim = limits(o.y * 1e-3, d.y);
    let land = lim.x >= 0.0;
    let end = select(lim.y, lim.x, land);
    let hit = collide(o, d, min(end * 1000.0, P.max_dist), 0u);
    let missed = hit.t < 0.0;
    if P.transparent_bg != 0u && missed { finish(0.0); return true; }
    let km = select(hit.t * 1e-3, end, missed);
    let steps = u32(ceil(f32(P.steps) * clamp(sqrt(km / 40.0), 0.25, 1.0)));
    let sm = segment(o, d, km, steps);
    s.l = sm.l;
    s.beta = sm.t;
    s.o = o;
    s.d = d;
    if !missed {
        s.t = hit.t;
        s.vi = hit.vi;
        return true;
    }
    if land {
        let dist = end * 1000.0;
        var p = o + d * dist;
        p.y = 0.5;
        let b = shade_ground(p, d, dist, 0u);
        s.l += s.beta * b.direct;
        s.beta *= b.w;
        s.o = p;
        s.d = b.dir;
        continue_with(collide(p, b.dir, P.max_dist, 0u));
        return true;
    }
    if P.show_disk != 0u { s.l += s.beta * disk(d); }
    finish(1.0);
    return true;
}

// One scattering event.
fn scatter() {
    let vi = s.vi;
    let k = stage(s.n);
    s.o += s.d * s.t;
    s.beta *= P.vols[vi].albedo;
    let e = sun_at(s.o.y);
    if max(e.x, max(e.y, e.z)) > 0.0 {
        let sd = sample_sun();
        var c = s.beta * e * phase_eval(P.vols[vi].phase[k], dot(s.d, sd)) * shadow(s.o, sd, k);
        if P.clamp_at > 0.0 && s.n > 0u {
            let m = max(c.x, max(c.y, c.z));
            if m > P.clamp_at { c *= P.clamp_at / m; }
        }
        s.l += c;
    }
    s.n++;
    if s.n >= P.max_bounces { finish(1.0); return; }
    let m = max(s.beta.x, max(s.beta.y, s.beta.z));
    if m < 0.05 {
        if rnd() > m * 10.0 { finish(1.0); return; }
        s.beta /= m * 10.0;
    }
    s.d = phase_sample(P.vols[vi].phase[k], s.d);
    let kn = stage(s.n);
    let g = ground_hit(s.o, s.d);
    var end = P.max_dist;
    if g >= 0.0 { end = min(end, g); }
    var h = collide(s.o, s.d, end, kn);
    if h.t < 0.0 && g >= 0.0 && g < 25000.0 {
        var p = s.o + s.d * g;
        p.y = 0.5;
        let b = shade_ground(p, s.d, g, 1u);
        s.l += s.beta * b.direct;
        s.beta *= b.w;
        s.o = p;
        s.d = b.dir;
        h = collide(p, b.dir, P.max_dist, kn);
    }
    continue_with(h);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    s = slots[id.x];
    rs = s.rng;
    for (var i = 0u; i < job.events; i++) {
        if s.pixel == 0u {
            if !start() { break; }
        } else {
            scatter();
        }
    }
    s.rng = rs;
    slots[id.x] = s;
    if s.pixel != 0u { atomicAdd(&ctl.alive, 1u); }
}
