//! GPU path tracer on wgpu (Vulkan, or Metal on macOS). It takes samples from the same queue as the CPU
//! threads; both give the same image up to noise, so their samples are simply added together.
use crate::atmosphere::Atmosphere;
use crate::render::{Film, Px, Scene, SEG};
use crate::settings::{GroundKind, Projection};
use crate::volume::{Volume, DT};
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Target duration of one dispatch, s: short enough to keep the desktop responsive.
const DISPATCH: f32 = 0.03;

pub struct Gpu {
    pub name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    software: bool,
    discrete: bool,
    error: Arc<Mutex<Option<String>>>,
    /// Voxels of the last scene: moving the camera does not upload them again.
    vox: Mutex<Option<(Vec<Arc<Volume>>, wgpu::Buffer)>>,
}

#[derive(Clone)]
pub enum State {
    Starting,
    Ready(Arc<Gpu>),
    Failed(String),
}

static STATES: Mutex<Option<HashMap<String, State>>> = Mutex::new(None);
static NAMES: OnceLock<Vec<String>> = OnceLock::new();

/// The GPU whose name contains `want` (an empty string picks the fastest one). Drivers may need seconds
/// to compile the shader, so the first call only starts the work in the background.
pub fn get(want: &str) -> State {
    let mut g = STATES.lock().unwrap();
    let m = g.get_or_insert_default();
    if let Some(s) = m.get(want) {
        return s.clone();
    }
    m.insert(want.into(), State::Starting);
    let want = want.to_string();
    std::thread::spawn(move || {
        let r = std::panic::catch_unwind(|| open(&want)).unwrap_or(Err("the graphics driver failed".into()));
        let s = r.map_or_else(State::Failed, |g| State::Ready(Arc::new(g)));
        STATES.lock().unwrap().get_or_insert_default().insert(want, s);
    });
    State::Starting
}

/// After a device failure the next render opens the GPU again.
pub fn forget(want: &str) {
    if let Some(m) = STATES.lock().unwrap().as_mut() {
        m.remove(want);
    }
}

fn adapters() -> Vec<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    // A software "GPU" would only compete with our own CPU threads; it is useful for tests.
    let soft = std::env::var_os("CLOUD_RENDER_SOFTWARE_GPU").is_some();
    let mut v = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    v.retain(|a| soft || a.get_info().device_type != wgpu::DeviceType::Cpu);
    v.sort_by_key(|a| match a.get_info().device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        _ => 3,
    });
    v
}

/// Names of all usable GPUs, the fastest first.
pub fn names() -> &'static [String] {
    NAMES.get_or_init(|| {
        std::panic::catch_unwind(|| adapters().iter().map(|a| a.get_info().name).collect()).unwrap_or_default()
    })
}
/// The same, but `None` while `names` has not been called yet.
pub fn known_names() -> Option<&'static [String]> {
    NAMES.get().map(|v| v.as_slice())
}

fn open(want: &str) -> Result<Gpu, String> {
    let w = want.to_lowercase();
    let a = adapters()
        .into_iter()
        .find(|a| a.get_info().name.to_lowercase().contains(&w))
        .ok_or(if want.is_empty() { "no GPU with Vulkan support found".into() } else { format!("no such GPU: {want}") })?;
    let info = a.get_info();
    let (device, queue) = pollster::block_on(a.request_device(&wgpu::DeviceDescriptor {
        label: Some("cloud"),
        required_limits: a.limits(),
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    let error = Arc::new(Mutex::new(None::<String>));
    let e = error.clone();
    device.on_uncaptured_error(Arc::new(move |x: wgpu::Error| {
        e.lock().unwrap().get_or_insert(x.to_string());
    }));
    let e = error.clone();
    device.set_device_lost_callback(move |r, m| {
        if r != wgpu::DeviceLostReason::Destroyed {
            e.lock().unwrap().get_or_insert(format!("the GPU was lost: {m}"));
        }
    });
    let module = device.create_shader_module(wgpu::include_wgsl!("gpu.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("trace"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let g = Gpu {
        name: info.name,
        device,
        queue,
        pipeline,
        software: info.device_type == wgpu::DeviceType::Cpu,
        discrete: info.device_type == wgpu::DeviceType::DiscreteGpu,
        error,
        vox: Mutex::new(None),
    };
    g.check()?;
    Ok(g)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vol {
    origin: [f32; 3],
    voxel: f32,
    dims: [i32; 3],
    brick: f32,
    index_at: u32,
    maxd_at: u32,
    detail_at: u32,
    vox_at: u32,
    detail_scale: f32,
    detail_k: f32,
    sigma: f32,
    albedo: f32,
    phase: [[f32; 4]; 3],
    sigma_scale: [f32; 3],
    repeats: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    cam_x: [f32; 3],
    fov_k: f32,
    cam_y: [f32; 3],
    max_dist: f32,
    cam_z: [f32; 3],
    projection: u32,
    pos: [f32; 3],
    clamp_at: f32,
    ray: [f32; 3],
    mie_s: f32,
    ozone: [f32; 3],
    mie_e: f32,
    sun_dir: [f32; 3],
    sun_cos: f32,
    sun_e: [f32; 3],
    sun_r: f32,
    ground: [f32; 3],
    ms_gain: f32,
    water: [f32; 3],
    wind: f32,
    mie_h: f32,
    mie_g: f32,
    variation: f32,
    waves: f32,
    exact_orders: u32,
    diffuse_order: u32,
    max_bounces: u32,
    steps: u32,
    god_rays: u32,
    transparent: u32,
    show_disk: u32,
    ocean: u32,
    trans_at: u32,
    ms_at: u32,
    env_at: u32,
    nvol: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Job {
    ranges: [[u32; 4]; 4],
    total: u32,
    events: u32,
    seed: u32,
    run: u32,
    w: u32,
    h: u32,
    per_pass: u32,
    tiles_x: u32,
}
const SLOT: u64 = 80;

impl Gpu {
    fn check(&self) -> Result<(), String> {
        self.error.lock().unwrap().take().map_or(Ok(()), Err)
    }
    fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, String> {
        let l = self.device.limits();
        let max = l.max_buffer_size.min(l.max_storage_buffer_binding_size);
        if size > max {
            return Err(format!("{label}: {} MB needed, the GPU allows {} MB", size >> 20, max >> 20));
        }
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16).next_multiple_of(4),
            usage,
            mapped_at_creation: false,
        });
        self.check()?;
        Ok(b)
    }
    #[cfg(test)]
    pub(crate) fn kill(&self) {
        self.device.destroy();
    }
    fn storage(&self, label: &str, data: &[u8]) -> Result<wgpu::Buffer, String> {
        let b = self.buffer(label, data.len() as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
        self.queue.write_buffer(&b, 0, data);
        Ok(b)
    }
    fn wait(&self) -> Result<(), String> {
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        self.check()
    }
    /// Reads a mappable buffer back.
    fn read<T>(&self, b: &wgpu::Buffer, len: u64, f: impl FnOnce(&[u8]) -> T) -> Result<T, String> {
        let s = b.slice(..len);
        let ok = Arc::new(Mutex::new(None));
        let o = ok.clone();
        s.map_async(wgpu::MapMode::Read, move |r| *o.lock().unwrap() = Some(r));
        self.wait()?;
        match ok.lock().unwrap().take() {
            Some(Ok(())) => {}
            _ => return Err("the GPU stopped responding".into()),
        }
        let r = f(&s.get_mapped_range().map_err(|e| e.to_string())?);
        b.unmap();
        Ok(r)
    }

    fn voxels(&self, vols: &[Arc<Volume>]) -> Result<wgpu::Buffer, String> {
        let mut g = self.vox.lock().unwrap();
        if let Some((v, b)) = &*g {
            if v.len() == vols.len() && v.iter().zip(vols).all(|(a, b)| Arc::ptr_eq(a, b)) {
                return Ok(b.clone());
            }
        }
        // Free the old voxels first: both sets may not fit.
        *g = None;
        let size: u64 = vols.iter().map(|v| v.data.len().next_multiple_of(4) as u64).sum::<u64>() + 4;
        if size > u32::MAX as u64 {
            return Err("the voxel grid is larger than 4 GB".into());
        }
        let b = self.buffer("voxels", size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
        let mut at = 0u64;
        for v in vols {
            // In portions, so that the staging memory stays small.
            for c in v.data.chunks(32 << 20) {
                let whole = c.len() / 4 * 4;
                self.queue.write_buffer(&b, at, &c[..whole]);
                if whole < c.len() {
                    let mut t = [0u8; 4];
                    t[..c.len() - whole].copy_from_slice(&c[whole..]);
                    self.queue.write_buffer(&b, at + whole as u64, &t);
                }
                at += c.len().next_multiple_of(4) as u64;
                self.queue.submit([]);
                self.wait()?;
            }
        }
        *g = Some((vols.to_vec(), b.clone()));
        Ok(b)
    }
}

/// One render on the GPU.
pub struct Session {
    pub gpu: Arc<Gpu>,
    job: wgpu::Buffer,
    segs: wgpu::Buffer,
    film: wgpu::Buffer,
    ctl: wgpu::Buffer,
    ctl_read: wgpu::Buffer,
    film_read: wgpu::Buffer,
    bind: wgpu::BindGroup,
    slots: u32,
    /// Slots in use. Grows to `slots` on fast cards; on slow ones a small number keeps the end of a frame,
    /// when the last paths are finished, short.
    used: u32,
    info: Job,
    /// Ranges of samples (first pass, first sample in it, count) not yet started.
    ranges: VecDeque<[u32; 3]>,
    /// Samples started per dispatch, recent maximum.
    rate: u32,
    alive: u32,
    read_at: Instant,
    read_cost: f32,
}

impl Session {
    pub fn new(gpu: Arc<Gpu>, sc: &Scene, film: &Film, run: u32) -> Result<Self, String> {
        // An error left by a cancelled render is not ours.
        let _ = gpu.check();
        let q = &sc.s.quality;
        let a: &Atmosphere = &sc.atm;
        let mut heap: Vec<u32> = vec![];
        let mut vols = vec![];
        let mut vox_at = 0usize;
        for v in &sc.vols {
            let index_at = heap.len() as u32;
            heap.extend_from_slice(&v.index);
            let maxd_at = heap.len() as u32;
            heap.extend(v.maxd.iter().map(|x| x.to_bits()));
            let detail_at = heap.len() as u32;
            debug_assert_eq!(v.detail.len(), DT * DT * DT);
            heap.extend(v.detail.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            vols.push(Vol {
                origin: v.origin.into(),
                voxel: v.voxel,
                dims: v.dims.into(),
                brick: v.brick,
                index_at,
                maxd_at,
                detail_at,
                vox_at: vox_at as u32,
                detail_scale: v.detail_scale,
                detail_k: v.detail_k,
                sigma: v.sigma,
                albedo: v.albedo,
                phase: v.phase.map(|p| p.params()),
                sigma_scale: v.phase.map(|p| p.sigma_scale),
                repeats: v.repeat as u32,
            });
            vox_at += v.data.len().next_multiple_of(4);
        }
        let mut lut = |v: &[glam::Vec3]| {
            let at = heap.len() as u32;
            heap.extend(v.iter().flat_map(|c| c.to_array()).map(f32::to_bits));
            at
        };
        let (trans_at, ms_at, env_at) = (lut(&a.trans), lut(&a.ms), lut(&a.env));
        let g = &sc.s.ground;
        let p = Params {
            cam_x: sc.basis.x_axis.into(),
            fov_k: (sc.s.camera.fov.clamp(1.0, 170.0).to_radians() * 0.5).tan(),
            cam_y: sc.basis.y_axis.into(),
            max_dist: sc.max_dist,
            cam_z: sc.basis.z_axis.into(),
            projection: match sc.s.camera.projection {
                Projection::Perspective => 0,
                Projection::Fisheye => 1,
                Projection::Panorama => 2,
            },
            pos: sc.pos.into(),
            clamp_at: q.clamp,
            ray: a.ray.into(),
            mie_s: a.mie_s,
            ozone: a.ozone.into(),
            mie_e: a.mie_e,
            sun_dir: a.sun_dir.into(),
            sun_cos: a.sun_cos,
            sun_e: a.sun_e.into(),
            sun_r: a.sun_r,
            ground: a.ground.into(),
            ms_gain: a.ms_gain,
            water: g.water_color,
            wind: g.wind,
            mie_h: a.mie_h,
            mie_g: a.mie_g,
            variation: g.variation,
            waves: g.waves,
            exact_orders: q.exact_orders,
            diffuse_order: q.diffuse_order,
            max_bounces: q.max_bounces.max(1),
            steps: sc.s.atmosphere.steps.clamp(4, 256),
            god_rays: sc.s.atmosphere.god_rays as u32,
            transparent: q.transparent as u32,
            show_disk: sc.s.sun.show_disk as u32,
            ocean: (g.kind == GroundKind::Ocean) as u32,
            trans_at,
            ms_at,
            env_at,
            nvol: vols.len() as u32,
        };
        let mut bytes = bytemuck::bytes_of(&p).to_vec();
        // The array in the shader must hold at least one element.
        if vols.is_empty() {
            vols.push(Vol::zeroed());
        }
        bytes.extend_from_slice(bytemuck::cast_slice(&vols));

        use wgpu::BufferUsages as U;
        let slots: u32 = if gpu.software { 4096 } else if gpu.discrete { 1 << 18 } else { 1 << 16 };
        let tiles_x = film.w.div_ceil(SEG);
        let film_size = (film.w * film.h * size_of::<Px>()) as u64;
        let params = gpu.storage("parameters", &bytes)?;
        let heap = gpu.storage("tables", bytemuck::cast_slice(&heap))?;
        let vox = gpu.voxels(&sc.vols)?;
        let job = gpu.buffer("job", size_of::<Job>() as u64, U::STORAGE | U::COPY_DST)?;
        let segs = gpu.buffer("segments", (tiles_x * film.h * 4) as u64, U::STORAGE | U::COPY_DST)?;
        let state = gpu.buffer("paths", slots as u64 * SLOT, U::STORAGE)?;
        let film_buf = gpu.buffer("film", film_size, U::STORAGE | U::COPY_SRC)?;
        let ctl = gpu.buffer("counters", 16, U::STORAGE | U::COPY_SRC | U::COPY_DST)?;
        let ctl_read = gpu.buffer("counters back", 16, U::MAP_READ | U::COPY_DST)?;
        let film_read = gpu.buffer("film back", film_size.min(64 << 20), U::MAP_READ | U::COPY_DST)?;
        let all = [&params, &heap, &vox, &job, &segs, &state, &film_buf, &ctl];
        let entries: Vec<_> = all
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &gpu.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        gpu.check()?;
        let info = Job {
            ranges: [[0; 4]; 4],
            total: 0,
            events: 2,
            seed: q.seed,
            run,
            w: film.w as u32,
            h: film.h as u32,
            per_pass: 1,
            tiles_x: tiles_x as u32,
        };
        Ok(Session {
            job, segs, film: film_buf, ctl, ctl_read, film_read, bind, slots, info,
            used: slots.min(1 << 14),
            ranges: VecDeque::new(),
            rate: slots.min(1 << 14),
            alive: 0,
            read_at: Instant::now(),
            read_cost: 0.0,
            gpu,
        })
    }

    /// Runs samples from `take` until it has no more. `take(n)` gives up to `n` segments as
    /// (pass, first segment in it, count); `done` is told how many samples were started.
    pub fn run(
        &mut self,
        segs: &[u32],
        film: &Film,
        mut take: impl FnMut(u64) -> Option<(u32, u32, u32)>,
        stop: &dyn Fn() -> bool,
        done: &dyn Fn(u32),
    ) -> Result<(), String> {
        self.gpu.queue.write_buffer(&self.segs, 0, bytemuck::cast_slice(segs));
        self.info.per_pass = (segs.len() * SEG) as u32;
        self.ranges.clear();
        while !stop() {
            // Keep two dispatches' worth of samples ready, so that free slots never wait.
            let mut have: u32 = self.ranges.iter().map(|r| r[2]).sum();
            let want = self.rate.saturating_mul(2).clamp(256, 1 << 28);
            while have < want && self.ranges.len() < 4 {
                let Some((pass, at, n)) = take(((want - have) as u64).div_ceil(SEG as u64)) else { break };
                self.ranges.push_back([pass, at * SEG as u32, n * SEG as u32]);
                have += n * SEG as u32;
            }
            if have == 0 {
                break;
            }
            let n = self.dispatch(have)?;
            done(n);
            if self.read_at.elapsed().as_secs_f32() > (self.read_cost * 25.0).max(0.4) {
                self.read_film(film)?;
            }
        }
        Ok(())
    }

    /// Finishes the paths in flight. Dropping them would bias the image towards short paths.
    pub fn drain(&mut self, abort: &dyn Fn() -> bool) -> Result<(), String> {
        self.ranges.clear();
        while self.alive > 0 && !abort() {
            self.dispatch(0)?;
        }
        Ok(())
    }

    /// Advances all paths by a few events; returns the number of samples started.
    fn dispatch(&mut self, total: u32) -> Result<u32, String> {
        let g = &self.gpu;
        self.info.total = total;
        for (a, b) in self.info.ranges.iter_mut().zip(&self.ranges) {
            *a = [b[0], b[1], b[2], 0];
        }
        g.queue.write_buffer(&self.job, 0, bytemuck::bytes_of(&self.info));
        g.queue.write_buffer(&self.ctl, 0, &[0; 16]);
        let t = Instant::now();
        let mut e = g.device.create_command_encoder(&Default::default());
        {
            let mut c = e.begin_compute_pass(&Default::default());
            c.set_pipeline(&g.pipeline);
            c.set_bind_group(0, &self.bind, &[]);
            c.dispatch_workgroups(self.used / 64, 1, 1);
        }
        e.copy_buffer_to_buffer(&self.ctl, 0, &self.ctl_read, 0, 16);
        g.queue.submit([e.finish()]);
        let c: [u32; 4] = g.read(&self.ctl_read, 16, |b| bytemuck::pod_read_unaligned(b))?;
        let k = (DISPATCH / t.elapsed().as_secs_f32().max(1e-5)).clamp(0.5, 2.0);
        self.info.events = ((self.info.events as f32 * k).round() as u32).clamp(1, 256);
        // Unused slots are zeros, that is, free.
        if self.info.events >= 32 && self.used < self.slots {
            self.used = (self.used * 2).min(self.slots);
            self.info.events /= 2;
        }
        let taken = c[0].min(total);
        self.alive = c[1];
        self.rate = taken.max((self.rate as f32 * 0.7) as u32);
        let mut n = taken;
        while let Some(r) = self.ranges.front_mut() {
            if n < r[2] {
                r[0] += (r[1] + n) / self.info.per_pass;
                r[1] = (r[1] + n) % self.info.per_pass;
                r[2] -= n;
                break;
            }
            n -= r[2];
            self.ranges.pop_front();
        }
        Ok(taken)
    }

    /// Copies the accumulated samples to the film.
    pub fn read_film(&mut self, film: &Film) -> Result<(), String> {
        let t = Instant::now();
        let mut out: Vec<Px> = Vec::with_capacity(film.w * film.h);
        let size = (film.w * film.h * size_of::<Px>()) as u64;
        // A whole number of pixels per portion.
        let step = (self.film_read.size() / size_of::<Px>() as u64 * size_of::<Px>() as u64).max(size_of::<Px>() as u64);
        let mut at = 0;
        while at < size {
            let n = step.min(size - at);
            let mut e = self.gpu.device.create_command_encoder(&Default::default());
            e.copy_buffer_to_buffer(&self.film, at, &self.film_read, 0, n);
            self.gpu.queue.submit([e.finish()]);
            self.gpu.read(&self.film_read, n, |b| out.extend_from_slice(bytemuck::cast_slice(b)))?;
            at += n;
        }
        *film.gpu.lock().unwrap() = out;
        self.read_at = Instant::now();
        self.read_cost = t.elapsed().as_secs_f32();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;
    use wgpu::naga;

    /// Needs no GPU: the shader is valid and its structures have the same layout as ours.
    #[test]
    fn shader_is_valid_and_matches_the_structs() {
        let src = include_str!("gpu.wgsl");
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&m)
            .unwrap();
        let get = |name: &str| {
            let t = m.types.iter().find(|t| t.1.name.as_deref() == Some(name)).unwrap().1;
            let naga::TypeInner::Struct { members, span } = &t.inner else { panic!("{name}") };
            let f = members.iter().map(|m| (m.name.clone().unwrap(), m.offset as usize)).collect::<Vec<_>>();
            (f, *span as usize)
        };
        macro_rules! same {
            ($t:ident: $($f:ident),*) => {{
                let (f, span) = get(stringify!($t));
                $(
                    let at = f.iter().find(|x| x.0.trim_end_matches("_bg") == stringify!($f)).expect(stringify!($f)).1;
                    assert_eq!(at, offset_of!($t, $f), "{}.{}", stringify!($t), stringify!($f));
                )*
                (f.len(), span)
            }};
        }
        let v = same!(Vol: origin, voxel, dims, brick, index_at, maxd_at, detail_at, vox_at, detail_scale, detail_k, sigma,
            albedo, phase, sigma_scale, repeats);
        assert_eq!(v, (15, size_of::<Vol>()));
        let v = same!(Job: ranges, total, events, seed, run, w, h, per_pass, tiles_x);
        assert_eq!(v, (9, size_of::<Job>()));
        same!(Params: cam_x, fov_k, cam_y, max_dist, cam_z, projection, pos, clamp_at, ray, mie_s, ozone, mie_e, sun_dir,
            sun_cos, sun_e, sun_r, ground, ms_gain, water, wind, mie_h, mie_g, variation, waves, exact_orders,
            diffuse_order, max_bounces, steps, god_rays, transparent, show_disk, ocean, trans_at, ms_at, env_at, nvol);
        // The volumes follow the parameters directly.
        assert_eq!(get("Params").0.last().unwrap(), &("vols".to_string(), size_of::<Params>()));
        assert_eq!(get("Slot").1 as u64, SLOT);
    }

    #[test]
    fn unknown_card_is_an_error() {
        let e = open("no such card").err().unwrap();
        assert!(e.contains("no such card"), "{e}");
    }
}
