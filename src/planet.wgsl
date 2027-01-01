//! Analytical Earth-centred view, shared by offline and realtime GPU renders.
struct Params {
    origin: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    sun: vec4<f32>,
    sun_color: vec4<f32>,
    atmosphere: vec4<f32>,
    shape: vec4<f32>,
    view: vec4<u32>,
    flags: vec4<u32>,
    camera: vec4<f32>,
    ground: vec4<f32>,
    water: vec4<f32>,
    moon: vec4<f32>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

// Integer lattice hash, bit-identical to planet.rs hash3_u. The previous
// sin-based hash depended on each driver's sin argument reduction.
fn hash3_u(x: u32, y: u32, z: u32) -> f32 {
    var h = (x * 0x8DA6B343u) ^ (y * 0xD8163841u) ^ (z * 0xCB1AB31Fu);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}
fn hash3(p: vec3<f32>) -> f32 {
    return hash3_u(bitcast<u32>(i32(p.x)), bitcast<u32>(i32(p.y)), bitcast<u32>(i32(p.z)));
}
fn hash2(p: vec2<f32>) -> f32 {
    return hash3_u(bitcast<u32>(i32(p.x)), bitcast<u32>(i32(p.y)), 19u);
}
fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / max(b - a, 0.000001), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn value_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    // Spell out the eight corners; WGSL has no nested functions.
    let h000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let h100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let h010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let h110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let h001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let h101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let h011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let h111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));
    let a = mix(h000, h100, u.x);
    let b = mix(h010, h110, u.x);
    let c = mix(h001, h101, u.x);
    let d = mix(h011, h111, u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}
fn fbm(p0: vec3<f32>) -> f32 {
    var q = p0;
    var sum = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 5; i = i + 1) {
        sum = sum + value_noise(q) * amp;
        q = q * 2.03 + vec3<f32>(7.1, 3.7, 5.3);
        amp = amp * 0.5;
    }
    return sum;
}

// x,y are the near/far intersection, or -1,-1 for a miss.
fn sphere_interval(o: vec3<f32>, d: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(o, d);
    let c = dot(o, o) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) { return vec2<f32>(-1.0, -1.0); }
    let root = sqrt(disc);
    let a = -b - root;
    let z = -b + root;
    if (z < 0.0) { return vec2<f32>(-1.0, -1.0); }
    return vec2<f32>(max(a, 0.0), z);
}

fn cloud_density(normal: vec3<f32>) -> f32 {
    if ((p.flags.x & 1u) == 0u || p.shape.w <= 0.0001) { return 0.0; }
    let n = fbm(normal * 7.0 + vec3<f32>(11.0, 3.0, 17.0));
    let detail = fbm(normal * 29.0 + vec3<f32>(2.0, 9.0, 4.0));
    let threshold = 0.78 - p.shape.w * 0.48;
    return sstep(threshold, threshold + 0.16, n + (detail - 0.5) * 0.18) * (0.35 + p.shape.w * 0.65);
}

fn surface_color(point: vec3<f32>) -> vec3<f32> {
    let n = normalize(point);
    let broad = fbm(n * 3.4 + vec3<f32>(4.2, 1.3, 8.1));
    let detail = fbm(n * 17.0 + vec3<f32>(1.0, 7.0, 2.0));
    let land = sstep(0.43, 0.54, broad + (detail - 0.5) * 0.16);
    let ocean = vec3<f32>(0.008, 0.055, 0.18) * (0.55 + detail * 0.9) + p.water.xyz * 0.15;
    let desert = sstep(0.52, 0.68, fbm(n * 5.0 + vec3<f32>(8.0, 2.0, 1.0)));
    var terrain = mix(vec3<f32>(0.12, 0.22, 0.055) * (0.5 + detail), vec3<f32>(0.42, 0.30, 0.14), desert * 0.65);
    terrain = mix(terrain, max(p.ground.xyz, vec3<f32>(0.025, 0.035, 0.018)) * (0.45 + detail), 0.18);
    let ice = sstep(0.91, 0.985, abs(n.z) + (detail - 0.5) * 0.08);
    var albedo = mix(ocean, terrain, land);
    albedo = mix(albedo, vec3<f32>(0.62, 0.72, 0.80), ice);
    let ndl = dot(n, p.sun.xyz);
    let day = sstep(-0.16, 0.22, ndl);
    let direct = p.sun_color.xyz * max(ndl, 0.0) * 2.2;
    let ambient = vec3<f32>(0.012, 0.022, 0.045);
    var color = albedo * (direct * day + ambient);
    let lights = land * (1.0 - day) * sstep(0.62, 0.82, detail) * 0.12;
    color = color + vec3<f32>(1.0, 0.55, 0.18) * lights;
    if ((p.flags.x & 1u) != 0u) {
        let cloud = cloud_density(n);
        let cloud_light = p.sun_color.xyz * (max(ndl, 0.0) * 1.5 + 0.05) + vec3<f32>(0.02);
        color = color * (1.0 - cloud * 0.92) + cloud_light * cloud * 0.92;
    }
    return color;
}

fn star_field(d: vec3<f32>) -> vec3<f32> {
    let lon = atan2(d.y, d.x);
    let lat = asin(clamp(d.z, -1.0, 1.0));
    let uv = vec2<f32>((lon / TAU + 0.5) * 360.0, (lat / PI + 0.5) * 180.0);
    let cell = floor(uv);
    let f = uv - cell;
    let rnd = hash2(cell + vec2<f32>(13.0, 7.0));
    if (rnd < 0.992) { return vec3<f32>(0.0); }
    let center = vec2<f32>(hash2(cell + vec2<f32>(1.0, 2.0)), hash2(cell + vec2<f32>(5.0, 9.0)));
    let delta = f - center;
    let core = exp(-dot(delta, delta) * 400.0);
    let brightness = (rnd - 0.992) / 0.008;
    let tint = hash2(cell + vec2<f32>(21.0, 4.0));
    return vec3<f32>(0.72 + tint * 0.28, 0.80 + tint * 0.20, 1.0) * core * brightness * 0.8;
}
fn disk(d: vec3<f32>, direction: vec3<f32>, radius: f32, color: vec3<f32>) -> vec3<f32> {
    let angle = acos(clamp(dot(d, direction), -1.0, 1.0));
    let edge = 1.0 - sstep(radius * 0.82, radius, angle);
    return color * edge;
}
fn space_color(d: vec3<f32>) -> vec3<f32> {
    var c = vec3<f32>(0.00015, 0.00025, 0.0006);
    if ((p.flags.y & 1u) != 0u) { c = c + star_field(d); }
    if ((p.flags.w & 1u) != 0u && p.moon.w > 0.0) {
        let phase = clamp(dot(normalize(p.moon.xyz), p.sun.xyz) * 0.5 + 0.5, 0.15, 1.0);
        c = c + disk(d, normalize(p.moon.xyz), p.moon.w, vec3<f32>(0.72, 0.76, 0.82) * phase);
    }
    return c;
}
fn hg_phase(mu: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * mu, 0.001), 1.5));
}
struct Atmo { scatter: vec3<f32>, trans: vec3<f32> };
fn atmosphere(o: vec3<f32>, d: vec3<f32>, start: f32, to: f32) -> Atmo {
    var result = Atmo(vec3<f32>(0.0), vec3<f32>(1.0));
    if (to <= start) { return result; }
    let ds = (to - start) / 20.0;
    let mu = dot(d, p.sun.xyz);
    let rayleigh_phase = 0.10 * (1.0 + mu * mu);
    let mie_phase = clamp(hg_phase(mu, p.atmosphere.z), 0.0, 8.0);
    for (var i = 0; i < 20; i = i + 1) {
        let t = start + (f32(i) + 0.5) * ds;
        let point = o + d * t;
        let h = max(length(point) - p.shape.x, 0.0);
        let rho = exp(-h / 8.0);
        let aerosol = exp(-h / 1.8);
        let sunlight = select(1.0, 0.015, sphere_interval(point, p.sun.xyz, p.shape.x).y >= 0.0);
        let beta = vec3<f32>(0.003, 0.009, 0.040) * (rho * p.atmosphere.x) + vec3<f32>(0.0012 * aerosol * p.atmosphere.y);
        let ozone = vec3<f32>(0.0003, 0.001, 0.0002) * (exp(-h / 22.0) * p.atmosphere.w);
        let source = (beta * rayleigh_phase + vec3<f32>(0.0012 * aerosol * p.atmosphere.y * mie_phase) + ozone) * p.sun_color.xyz * sunlight * 0.55;
        result.scatter = result.scatter + source * (ds * result.trans);
        result.trans = result.trans * exp(-beta * ds);
    }
    return result;
}

fn limb_glow(o: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let b = dot(o, d);
    let impact = sqrt(max(dot(o, o) - b * b, 0.0));
    let x = (impact - (p.shape.x + 45.0)) / 55.0;
    let ring = exp(-x * x);
    let closest = o + d * b;
    let light = clamp(dot(normalize(closest), p.sun.xyz) * 0.5 + 0.5, 0.05, 1.0);
    return vec3<f32>(0.01, 0.04, 0.8) * ring * light * 3.0;
}

fn trace(o: vec3<f32>, d: vec3<f32>) -> vec4<f32> {
    let ground_interval = sphere_interval(o, d, p.shape.x);
    var ground_t = -1.0;
    if (ground_interval.y >= 0.0 && ground_interval.x > 0.0001) { ground_t = ground_interval.x; }
    let air = sphere_interval(o, d, p.shape.y);
    if (air.y < 0.0) {
        let c = space_color(d);
        return vec4<f32>(c, 0.0);
    }
    var covered = ground_t > 0.0 && ground_t <= air.y + 0.001;
    var end = air.y;
    if (ground_t > 0.0 && ground_t <= air.y + 0.001) { end = ground_t; }
    var base = space_color(d);
    if (ground_t > 0.0 && ground_t <= air.y + 0.001) { base = surface_color(o + d * ground_t); }
    if ((p.flags.x & 1u) != 0u) {
        let cloud_interval = sphere_interval(o, d, p.shape.z);
        var t = cloud_interval.x;
        if (length(o) < p.shape.z) { t = cloud_interval.y; }
        if (t > 0.001 && t < end) {
            let point = o + d * t;
            let density = cloud_density(normalize(point));
            if (density > 0.001) {
                let n = normalize(point);
                let ndl = dot(n, p.sun.xyz);
                let light = p.sun_color.xyz * (max(ndl, 0.0) * 1.4 + 0.04) + vec3<f32>(0.015);
                base = base * (1.0 - density * 0.9) + light * density * 0.9;
                covered = true;
                end = t;
            }
        }
    }
    let air_result = atmosphere(o, d, air.x, end);
    var color = base * air_result.trans + air_result.scatter;
    color = color + vec3<f32>(0.0, 0.002, 0.008) * (1.0 - air_result.trans.z) * p.atmosphere.w;
    if (ground_t < 0.0) { color = color + limb_glow(o, d); }
    var alpha = select(clamp(1.0 - (air_result.trans.x + air_result.trans.y + air_result.trans.z) / 3.0, 0.0, 1.0), 1.0, covered);
    return vec4<f32>(color, alpha);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = p.view.x;
    let h = p.view.y;
    let local_gid = id.x;
    let gid = u32(p.camera.w) * w + local_gid;
    if (gid >= w * h) { return; }
    let x = f32(gid % w);
    let y = f32(gid / w);
    var jx = 0.5;
    var jy = 0.5;
    if (p.view.w != 0u) {
        jx = hash3_u(gid, p.view.z, p.view.w);
        jy = hash3_u(gid + 17u, p.view.z, p.view.w + 9u);
    }
    let sx = (2.0 * (x + jx) / f32(w) - 1.0);
    let sy = (1.0 - 2.0 * (y + jy) / f32(h));
    var local = vec3<f32>(0.0, 0.0, 1.0);
    if (p.camera.z < 0.5) {
        let k = tan(p.camera.x * PI / 360.0);
        local = normalize(vec3<f32>(sx * k, sy * k * f32(h) / f32(w), 1.0));
    } else if (p.camera.z < 1.5) {
        let m = min(f32(w), f32(h));
        let a = (2.0 * (x + jx) - f32(w)) / m;
        let b = (f32(h) - 2.0 * (y + jy)) / m;
        let r = length(vec2<f32>(a, b));
        if (r > 1.0) { output[local_gid] = vec4<f32>(0.0); return; }
        let t = r * PI * 0.5;
        let k = select(1.0, sin(t) / max(r, 0.000001), r > 0.000001);
        local = vec3<f32>(a * k, b * k, cos(t));
    } else {
        let a = ((x + jx) / f32(w) - 0.5) * TAU;
        let e = (0.5 - (y + jy) / f32(h)) * PI;
        local = vec3<f32>(cos(e) * sin(a), sin(e), cos(e) * cos(a));
    }
    let d = normalize(p.right.xyz * local.x + p.up.xyz * local.y + p.forward.xyz * local.z);
    output[local_gid] = trace(p.origin.xyz, d);
}
