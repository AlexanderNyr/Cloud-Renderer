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
/// Dispatches queued on the GPU at once. When all cores are busy with the CPU half of the work, the system may
/// wake our thread tens of milliseconds late; the card must have something to do meanwhile.
const DEPTH: usize = 3;

/// The thread that feeds the GPU mostly sleeps, but when it wakes it must not queue behind the CPU workers.
pub(crate) fn raise_priority() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        const HIGHEST: i32 = 2;
        // SAFETY: the pseudo handle of the current thread is always valid; a failure changes nothing.
        unsafe { SetThreadPriority(GetCurrentThread(), HIGHEST) };
    }
}

/// Size of the next dispatch, (events per slot, slots in use), from one that ran `events` on `used` slots
/// for `time` seconds. Slots in use never become fewer: they may hold unfinished paths.
fn pace(events: u32, used: u32, slots: u32, time: f32, may_grow: bool) -> (u32, u32) {
    let k = (DISPATCH / time.max(1e-5)).clamp(0.5, if may_grow { 2.0 } else { 1.0 });
    let events = ((events as f32 * k).round() as u32).clamp(1, 256);
    // Unused slots are zeros, that is, free.
    if events >= 32 && used < slots { (events / 2, (used * 2).min(slots)) } else { (events, used) }
}

pub struct Gpu {
    pub name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    /// The realtime shader, compiled when first needed.
    live: OnceLock<Result<wgpu::ComputePipeline, String>>,
    /// The analytical planet shader is independent of the local voxel shader.
    planet: OnceLock<Result<wgpu::ComputePipeline, String>>,
    live_asked: std::sync::atomic::AtomicBool,
    cache: Option<wgpu::PipelineCache>,
    cache_file: Option<std::path::PathBuf>,
    /// How long the driver compiled the path tracing shader, s.
    pub compiled_in: f32,
    pub(crate) software: bool,
    discrete: bool,
    error: Arc<Mutex<Option<String>>>,
    /// Voxels of the last scene: moving the camera does not upload them again.
    vox: Mutex<Option<(Vec<Arc<Volume>>, wgpu::Buffer)>>,
    /// Real terrain grid (SRTM15 + hydrography) for the planet shader,
    /// uploaded once per device.
    terrain: Mutex<Option<wgpu::Buffer>>,
}

#[derive(Clone)]
pub enum State {
    Starting,
    Ready(Arc<Gpu>),
    Failed(String),
}

static STATES: Mutex<Option<HashMap<(String, bool), State>>> = Mutex::new(None);
static NAMES: Mutex<Option<(bool, &'static [String])>> = Mutex::new(None);

fn software_gpu() -> bool {
    std::env::var_os("CLOUD_RENDER_SOFTWARE_GPU").is_some()
}

/// The GPU whose name contains `want` (an empty string picks the fastest one). Drivers may need seconds
/// to compile the shader, so the first call only starts the work in the background.
///
/// The cache key includes whether software (CPU) adapters are allowed: a
/// `Failed` result obtained while software adapters were filtered out must
/// not poison later calls after the flag is set (as tests do), and vice versa.
pub fn get(want: &str) -> State {
    let soft = software_gpu();
    let key = (want.to_string(), soft);
    let mut g = STATES.lock().unwrap();
    let m = g.get_or_insert_default();
    if let Some(s) = m.get(&key) {
        return s.clone();
    }
    m.insert(key.clone(), State::Starting);
    let want_owned = want.to_string();
    std::thread::spawn(move || {
        // Otherwise the driver gets only what the render threads leave of the processor.
        raise_priority();
        let r = std::panic::catch_unwind(|| open(&want_owned)).unwrap_or(Err("the graphics driver failed".into()));
        let s = r.map_or_else(State::Failed, |g| State::Ready(Arc::new(g)));
        STATES.lock().unwrap().get_or_insert_default().insert(key, s);
    });
    State::Starting
}

/// After a device failure the next render opens the GPU again.
pub fn forget(want: &str) {
    if let Some(m) = STATES.lock().unwrap().as_mut() {
        m.retain(|(name, _), _| name != want);
    }
}

fn adapters() -> Vec<wgpu::Adapter> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    // A software "GPU" would only compete with our own CPU threads; it is useful for tests.
    let soft = software_gpu();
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
    let soft = software_gpu();
    let mut slot = NAMES.lock().unwrap();
    if let Some((cached_soft, list)) = &*slot {
        if *cached_soft == soft {
            return list;
        }
    }
    let list: Vec<String> =
        std::panic::catch_unwind(|| adapters().iter().map(|a| a.get_info().name).collect()).unwrap_or_default();
    // Leak the (tiny) list so the `&'static` signature is preserved even when
    // the software-adapter flag changes after the first call (tests do this).
    let leaked: &'static [String] = Box::leak(list.into_boxed_slice());
    *slot = Some((soft, leaked));
    leaked
}
/// The same, but `None` while `names` has not been called yet.
pub fn known_names() -> Option<&'static [String]> {
    NAMES.lock().unwrap().as_ref().map(|(_, list)| *list)
}

fn open(want: &str) -> Result<Gpu, String> {
    // For tests: a driver that needs this many seconds for the shader.
    if let Some(s) = std::env::var("CLOUD_RENDER_SLOW_DRIVER").ok().and_then(|v| v.parse().ok()) {
        std::thread::sleep(std::time::Duration::from_secs_f32(s));
    }
    let w = want.to_lowercase();
    let a = adapters()
        .into_iter()
        .find(|a| a.get_info().name.to_lowercase().contains(&w))
        .ok_or(if want.is_empty() { "no GPU with Vulkan support found".into() } else { format!("no such GPU: {want}") })?;
    let info = a.get_info();
    let (device, queue) = pollster::block_on(a.request_device(&wgpu::DeviceDescriptor {
        label: Some("cloud"),
        required_limits: a.limits(),
        required_features: a.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::PIPELINE_CACHE),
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
    // Compiling may take the driver minutes on an old computer, so the result is kept on disk.
    let cache_file = wgpu::util::pipeline_cache_key(&info).and_then(|k| Some(crate::i18n::config_dir()?.join(k)));
    let cache = device.features().contains(wgpu::Features::PIPELINE_CACHE).then(|| {
        let data = cache_file.as_ref().and_then(|f| std::fs::read(f).ok());
        // SAFETY: the file is written only by `keep_shaders`. wgpu and the driver check its header, and data of
        // another card or driver version is ignored.
        unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor { label: None, data: data.as_deref(), fallback: true })
        }
    });
    let start = Instant::now();
    let module = shader(&device, include_str!("gpu.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("trace"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: cache.as_ref(),
    });
    let compiled_in = start.elapsed().as_secs_f32();
    let g = Gpu {
        live: OnceLock::new(),
        planet: OnceLock::new(),
        live_asked: Default::default(),
        cache,
        cache_file,
        compiled_in,
        name: info.name,
        device,
        queue,
        pipeline,
        software: info.device_type == wgpu::DeviceType::Cpu,
        discrete: info.device_type == wgpu::DeviceType::DiscreteGpu,
        error,
        vox: Mutex::new(None),
        terrain: Mutex::new(None),
    };
    g.check()?;
    g.keep_shaders();
    Ok(g)
}

fn shader(device: &wgpu::Device, src: &str) -> wgpu::ShaderModule {
    let checks = wgpu::ShaderRuntimeChecks { bounds_checks: false, force_loop_bounding: false, ..Default::default() };
    // SAFETY: the shaders are our own. All their loops end; indices are computed from the sizes of the buffers, and
    // the driver checks them on its own where it can. The extra checks only make compiling and running slower.
    unsafe { device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) }, checks) }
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
    /// Formerly the unused `sun_cos` slot; reused to keep the GPU layout stable.
    sun_visibility: f32,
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
    moon_ms_at: u32,
    env_at: u32,
    nvol: u32,
    /// WGSL inserts twelve bytes here to align the following vec4 values.
    pad: [u32; 3],
    /// x: aperture, y: focus distance (m), z: bokeh blades, w: DOF enabled.
    lens: [f32; 4],
    /// x: heap offset, y/z: image size, w: lighting/background flags.
    hdri_size: [u32; 4],
    /// x: rotation (radians), y: linear strength.
    hdri_xform: [f32; 4],
    earth_a: [f32; 4],
    earth_b: [f32; 4],
    earth_c: [f32; 4],
    earth_d: [f32; 4],
    /// x: frame latitude (deg), y: frame longitude (deg), z: cos(lat), w: terrain on (1.0).
    terrain_a: [f32; 4],
    /// x: heap offset of elevation words, y: heap offset of hydro words,
    /// z: grid width (3600), w: grid height (1800).
    terrain_b: [u32; 4],
}
/// Fixed-size celestial data shared by the path tracer and the realtime shader.
/// All vectors are vec4 in WGSL so the Rust and GPU layouts stay identical.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SkyParams {
    /// xyz: topocentric direction, w: angular radius.
    moon_dir: [f32; 4],
    /// xyz: irradiance above the atmosphere, w: disk radiance gain.
    moon_light: [f32; 4],
    /// xyz: direction from the Moon to the observer, w: star PSF sigma.
    moon_view: [f32; 4],
    /// xyz: direction from the Moon to the Sun, w: illuminated fraction.
    moon_sun: [f32; 4],
    /// show Moon, show stars, eclipses, number of stars.
    flags: [u32; 4],
    star_dir: [[f32; 4]; 20],
    /// Integrated stellar flux, including colour.
    star_color: [[f32; 4]; 20],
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
    fn keep_shaders(&self) {
        if let (Some(c), Some(f)) = (&self.cache, &self.cache_file) {
            if let Some(d) = c.get_data() {
                // Without the file the next start is only slower.
                let _ = f.parent().map(std::fs::create_dir_all);
                let part = f.with_extension(format!("{}", std::process::id()));
                if std::fs::write(&part, d).is_err() || std::fs::rename(&part, f).is_err() {
                    let _ = std::fs::remove_file(&part);
                }
            }
        }
    }
    /// The realtime shader. Shares the functions of the path tracer.
    pub(crate) fn live(&self) -> Result<&wgpu::ComputePipeline, String> {
        self.live
            .get_or_init(|| {
                let module = shader(&self.device, concat!(include_str!("gpu.wgsl"), include_str!("live.wgsl")));
                let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("live"),
                    layout: None,
                    module: &module,
                    entry_point: Some("live"),
                    compilation_options: Default::default(),
                    cache: self.cache.as_ref(),
                });
                self.check()?;
                self.keep_shaders();
                Ok(p)
            })
            .as_ref()
            .map_err(|e| e.clone())
    }
    fn planet_pipeline(&self) -> Result<&wgpu::ComputePipeline, String> {
        self.planet
            .get_or_init(|| {
                let module = shader(&self.device, include_str!("planet.wgsl"));
                let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("planet"),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: self.cache.as_ref(),
                });
                self.check()?;
                self.keep_shaders();
                Ok(pipeline)
            })
            .as_ref()
            .map_err(|e| e.clone())
    }

    /// Render one analytical planet frame, in bounded row strips.  The returned
    /// vectors are linear RGB plus alpha, ready for `Film::add_planet_frame`.
    pub(crate) fn planet_frame(&self, sc: &Scene, pass: u32) -> Result<Vec<glam::Vec4>, String> {
        use wgpu::BufferUsages as U;
        let w = sc.s.quality.width as usize;
        let h = sc.s.quality.height as usize;
        if w == 0 || h == 0 {
            return Ok(vec![]);
        }
        let pipeline = self.planet_pipeline()?;
        let terrain_buf = self.terrain_buffer()?;
        // About 16 MB of pixels per strip, and at most 16384 workgroups.
        let rows = ((1 << 20) / w).max(1).min(h);
        let mut result = Vec::with_capacity(w * h);
        for first in (0..h).step_by(rows) {
            let count = w * (h - first).min(rows);
            let bytes = (count * 16) as u64;
            let params = crate::planet::gpu_params(sc, pass, first as u32);
            let uniform = self.buffer("planet parameters", std::mem::size_of::<crate::planet::GpuParams>() as u64, U::UNIFORM | U::COPY_DST)?;
            self.queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
            let output = self.buffer("planet pixels", bytes, U::STORAGE | U::COPY_SRC)?;
            let back = self.buffer("planet pixels back", bytes, U::MAP_READ | U::COPY_DST)?;
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("planet"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: terrain_buf.as_entire_binding() },
                ],
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(count.div_ceil(64) as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &back, 0, bytes);
            self.queue.submit([encoder.finish()]);
            self.check()?;
            let strip = self.read(&back, bytes, |b| {
                bytemuck::pod_collect_to_vec::<u8, f32>(b).chunks_exact(4).map(glam::Vec4::from_slice).collect::<Vec<_>>()
            })?;
            result.extend(strip);
        }
        Ok(result)
    }

    /// Real terrain grid buffer for the planet shader, uploaded once.
    fn terrain_buffer(&self) -> Result<wgpu::Buffer, String> {
        let mut slot = self.terrain.lock().unwrap();
        if let Some(b) = &*slot {
            return Ok(b.clone());
        }
        let mut words = Vec::with_capacity(
            crate::terrain::packed_elevation_words().len()
                + crate::terrain::packed_hydro_words().len(),
        );
        words.extend_from_slice(crate::terrain::packed_elevation_words());
        words.extend_from_slice(crate::terrain::packed_hydro_words());
        let b = self.storage("terrain grid", bytemuck::cast_slice(&words))?;
        *slot = Some(b.clone());
        Ok(b)
    }

    /// Whether the realtime shader is compiled. The first call starts that in the background.
    pub(crate) fn live_ready(this: &Arc<Gpu>) -> Option<Result<(), String>> {
        if !this.live_asked.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let g = this.clone();
            std::thread::spawn(move || {
                raise_priority();
                let _ = g.live();
            });
        }
        this.live.get().map(|r| r.as_ref().map(|_| ()).map_err(|e| e.clone()))
    }
    pub(crate) fn device(&self) -> (&wgpu::Device, &wgpu::Queue) {
        (&self.device, &self.queue)
    }
    pub(crate) fn check(&self) -> Result<(), String> {
        self.error.lock().unwrap().take().map_or(Ok(()), Err)
    }
    pub(crate) fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, String> {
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
    pub(crate) fn storage(&self, label: &str, data: &[u8]) -> Result<wgpu::Buffer, String> {
        let b = self.buffer(label, data.len() as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)?;
        self.queue.write_buffer(&b, 0, data);
        Ok(b)
    }
    fn wait(&self) -> Result<(), String> {
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        self.check()
    }
    /// Reads a mappable buffer back.
    pub(crate) fn read<T>(&self, b: &wgpu::Buffer, len: u64, f: impl FnOnce(&[u8]) -> T) -> Result<T, String> {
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

    pub(crate) fn voxels(&self, vols: &[Arc<Volume>]) -> Result<wgpu::Buffer, String> {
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

/// GPU entry point used by the analytical planet renderer.  Initialization is
/// asynchronous, just as it is for the local renderer; the caller falls back to
/// CPU while the driver is starting.
pub(crate) fn planet_frame(sc: &Scene, pass: u32) -> Result<Vec<glam::Vec4>, String> {
    if sc.s.quality.device == crate::settings::Device::Cpu {
        return Err("CPU was requested".into());
    }
    match get(&sc.s.quality.gpu) {
        State::Ready(g) => g.planet_frame(sc, pass),
        State::Starting => Err("the graphics driver is starting".into()),
        State::Failed(e) => Err(e),
    }
}

/// Offline GPU-only rendering waits for asynchronous device initialization,
/// like `gpu_loop` does for the local path tracer. Realtime uses the
/// non-blocking `planet_frame` instead.
pub(crate) fn planet_frame_offline(
    sc: &Scene,
    pass: u32,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<glam::Vec4>, String> {
    if sc.s.quality.device == crate::settings::Device::Gpu {
        while matches!(get(&sc.s.quality.gpu), State::Starting) {
            if cancel() {
                return Err("cancelled".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    planet_frame(sc, pass)
}

pub(crate) fn planet_card_name(sc: &Scene) -> String {
    match get(&sc.s.quality.gpu) {
        State::Ready(g) => g.name.clone(),
        _ => "GPU".into(),
    }
}

pub(crate) fn planet_compiled_in(sc: &Scene) -> f32 {
    match get(&sc.s.quality.gpu) {
        State::Ready(g) => g.compiled_in,
        _ => 0.0,
    }
}

/// Celestial parameters in the layout declared by `Sky` in `gpu.wgsl`.
pub(crate) fn sky_data(sc: &Scene) -> Vec<u8> {
    let mut p = SkyParams::zeroed();
    if sc.sky.enabled() {
        let sky = &sc.sky;
        // Keep the star catalog available when the Moon is hidden, but zero
        // every lunar parameter. The shaders use these values for lighting,
        // cloud shadows and occultation as well as for the visible disk.
        let visible = sky.show_moon;
        let moon = sc.moon_light();
        p.moon_dir = if visible {
            [sky.moon.direction.x, sky.moon.direction.y, sky.moon.direction.z, sky.moon.angular_radius]
        } else {
            [0.0; 4]
        };
        let irradiance = moon.map_or(glam::Vec3::ZERO, |light| light.irradiance);
        p.moon_light = [irradiance.x, irradiance.y, irradiance.z, if visible { sky.moon_disk_gain } else { 0.0 }];
        p.moon_view = [
            if visible { sky.moon_view.x } else { 0.0 },
            if visible { sky.moon_view.y } else { 0.0 },
            if visible { sky.moon_view.z } else { 0.0 },
            sky.star_sigma,
        ];
        p.moon_sun = [
            if visible { sky.moon_sun.x } else { 0.0 },
            if visible { sky.moon_sun.y } else { 0.0 },
            if visible { sky.moon_sun.z } else { 0.0 },
            if visible { sky.moon_lit } else { 0.0 },
        ];
        p.flags = [visible as u32, sky.show_stars as u32, (visible && sc.s.sky.eclipses) as u32, sky.stars.len().min(20) as u32];
        for (i, star) in sky.stars.iter().take(20).enumerate() {
            p.star_dir[i] = [star.direction.x, star.direction.y, star.direction.z, 0.0];
            p.star_color[i] = [star.flux.x, star.flux.y, star.flux.z, 0.0];
        }
    }
    bytemuck::bytes_of(&p).to_vec()
}

/// The scene as the shaders see it: `Params` followed by the volumes, and the tables.
pub(crate) fn scene_data(sc: &Scene) -> (Vec<u8>, Vec<u32>) {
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
            origin: (v.origin + sc.drift_vector()).into(),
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
    let (trans_at, ms_at, moon_ms_at, env_at) = (lut(&a.trans), lut(&a.ms), lut(&a.moon_ms), lut(&a.env));
    let (hdri_at, hdri_w, hdri_h, hdri_flags) = if let Some(map) = &sc.environment {
        let at = lut(map.pixels());
        let flags = (sc.hdri_lighting() as u32) | ((sc.hdri_background() as u32) << 1);
        (at, map.width, map.height, flags)
    } else {
        (0, 0, 0, 0)
    };
    // Real terrain grid (SRTM15 elevation + hydrography flags) appended
    // to the heap so all shaders sample it through the same buffer.
    let terrain_at = heap.len() as u32;
    heap.extend_from_slice(crate::terrain::packed_elevation_words());
    let hydro_at = heap.len() as u32;
    heap.extend_from_slice(crate::terrain::packed_hydro_words());
    let g = &sc.s.ground;
    let mut earth = sc.earth.shader_coefficients();
    // earth_d.z is shared with the atmospheric LUTs; the other two lanes
    // hold the mixed ellipsoid terms.
    earth[3][2] = a.radius_km as f32;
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
        sun_visibility: a.sun_visibility,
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
        moon_ms_at,
        env_at,
        nvol: vols.len() as u32,
        pad: [0; 3],
        lens: [
            sc.s.camera.aperture,
            sc.s.camera.focus_distance,
            sc.s.camera.bokeh_blades as f32,
            (sc.s.camera.dof && sc.s.camera.projection == Projection::Perspective) as u32 as f32,
        ],
        hdri_size: [hdri_at, hdri_w, hdri_h, hdri_flags],
        hdri_xform: [sc.s.environment.rotation.to_radians(), sc.s.environment.strength, 0.0, 0.0],
        earth_a: earth[0],
        earth_b: earth[1],
        earth_c: earth[2],
        earth_d: earth[3],
        terrain_a: [
            sc.earth.latitude as f32,
            sc.earth.longitude as f32,
            sc.earth.latitude.to_radians().cos() as f32,
            sc.earth.terrain as u32 as f32,
        ],
        terrain_b: [
            terrain_at,
            hydro_at,
            crate::terrain::TERRAIN_W as u32,
            crate::terrain::TERRAIN_H as u32,
        ],
    };
    let mut bytes = bytemuck::bytes_of(&p).to_vec();
    // The array in the shader must hold at least one element.
    if vols.is_empty() {
        vols.push(Vol::zeroed());
    }
    bytes.extend_from_slice(bytemuck::cast_slice(&vols));
    (bytes, heap)
}

/// Results of a dispatch on their way back.
struct Pending {
    index: Option<wgpu::SubmissionIndex>,
    /// Which of the `DEPTH` buffers it writes to.
    at: usize,
    mapped: Arc<Mutex<Option<bool>>>,
    events: u32,
    used: u32,
    total: u32,
    sent: Instant,
}

/// One render on the GPU.
pub struct Session {
    pub gpu: Arc<Gpu>,
    job: wgpu::Buffer,
    segs: wgpu::Buffer,
    film: wgpu::Buffer,
    ctl: wgpu::Buffer,
    ctl_read: Vec<wgpu::Buffer>,
    /// Start and end of every dispatch by the clock of the GPU, if it has one.
    clock: Option<(wgpu::QuerySet, wgpu::Buffer)>,
    pending: VecDeque<Pending>,
    next: usize,
    film_read: wgpu::Buffer,
    bind: wgpu::BindGroup,
    slots: u32,
    /// Slots in use. Grows to `slots` on fast cards; on slow ones a small number keeps the end of a frame,
    /// when the last paths are finished, short.
    used: u32,
    info: Job,
    /// Samples given to the GPU: first pass, first sample in it, count, number of the first one in this round.
    ranges: VecDeque<[u32; 4]>,
    /// Samples given and known to be started in this round.
    given: u32,
    taken: u32,
    #[cfg(test)]
    lag: std::time::Duration,
    /// Samples started per dispatch, recent maximum.
    rate: u32,
    alive: u32,
    /// Time the card spent on our work, s.
    pub busy: f32,
    read_at: Instant,
    read_cost: f32,
}

impl Session {
    pub fn new(gpu: Arc<Gpu>, sc: &Scene, film: &Film, run: u32) -> Result<Self, String> {
        // An error left by a cancelled render is not ours.
        let _ = gpu.check();
        let q = &sc.s.quality;
        let (bytes, heap) = scene_data(sc);

        use wgpu::BufferUsages as U;
        let slots: u32 = if gpu.software { 4096 } else if gpu.discrete { 1 << 18 } else { 1 << 16 };
        let tiles_x = film.w.div_ceil(SEG);
        let film_size = (film.w * film.h * size_of::<Px>()) as u64;
        let params = gpu.storage("parameters", &bytes)?;
        let sky = gpu.storage("sky", &sky_data(sc))?;
        let heap = gpu.storage("tables", bytemuck::cast_slice(&heap))?;
        let vox = gpu.voxels(&sc.vols)?;
        let job = gpu.buffer("job", size_of::<Job>() as u64, U::STORAGE | U::COPY_DST)?;
        let segs = gpu.buffer("segments", (tiles_x * film.h * 4) as u64, U::STORAGE | U::COPY_DST)?;
        let state = gpu.buffer("paths", slots as u64 * SLOT, U::STORAGE)?;
        let film_buf = gpu.buffer("film", film_size, U::STORAGE | U::COPY_SRC)?;
        let ctl = gpu.buffer("counters", 16, U::STORAGE | U::COPY_SRC | U::COPY_DST)?;
        let ctl_read = (0..DEPTH)
            .map(|_| gpu.buffer("counters back", 32, U::MAP_READ | U::COPY_DST))
            .collect::<Result<Vec<_>, _>>()?;
        let clock = if gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            let set = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 2 * DEPTH as u32,
            });
            Some((set, gpu.buffer("clock", 256 * DEPTH as u64, U::QUERY_RESOLVE | U::COPY_SRC)?))
        } else {
            None
        };
        let film_read = gpu.buffer("film back", film_size.min(64 << 20), U::MAP_READ | U::COPY_DST)?;
        let all = [&params, &heap, &vox, &job, &segs, &state, &film_buf, &ctl];
        let mut entries: Vec<_> = all
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        entries.push(wgpu::BindGroupEntry { binding: 11, resource: sky.as_entire_binding() });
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
            job, segs, film: film_buf, ctl, ctl_read, clock, film_read, bind, slots, info,
            used: slots.min(1 << 14),
            pending: VecDeque::new(),
            next: 0,
            ranges: VecDeque::new(),
            given: 0,
            taken: 0,
            #[cfg(test)]
            lag: Default::default(),
            rate: slots.min(1 << 14),
            alive: 0,
            busy: 0.0,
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
        raise_priority();
        self.gpu.queue.write_buffer(&self.segs, 0, bytemuck::cast_slice(segs));
        self.info.per_pass = (segs.len() * SEG) as u32;
        self.restart();
        while !stop() {
            // The counters are 32-bit, a long render is not.
            if self.given > 1 << 30 {
                self.collect_all(done)?;
                self.rebase();
            }
            // Enough samples for everything in the queue and more, so that free slots never wait.
            let want = self.rate.saturating_mul(2 + DEPTH as u32).clamp(256, 1 << 28);
            while self.given - self.taken < want && self.ranges.len() < 4 {
                let need = want - (self.given - self.taken);
                let Some((pass, at, n)) = take((need as u64).div_ceil(SEG as u64)) else { break };
                self.ranges.push_back([pass, at * SEG as u32, n * SEG as u32, self.given]);
                self.given += n * SEG as u32;
            }
            if self.given == self.taken {
                break;
            }
            self.submit();
            if self.pending.len() >= DEPTH {
                done(self.collect(false)?);
            }
            if self.read_at.elapsed().as_secs_f32() > (self.read_cost * 25.0).max(0.4) {
                self.read_film(film)?;
            }
        }
        self.collect_all(done)
    }

    /// Finishes the paths in flight. Dropping them would bias the image towards short paths.
    pub fn drain(&mut self, abort: &dyn Fn() -> bool) -> Result<(), String> {
        self.restart();
        while self.alive > 0 && !abort() {
            self.submit();
            if self.pending.len() >= DEPTH {
                self.collect(true)?;
            }
        }
        self.collect_all(&|_| {})
    }

    /// Forgets the samples that were given but not started. Nothing may be pending.
    fn restart(&mut self) {
        self.ranges.clear();
        (self.given, self.taken) = (0, 0);
        self.gpu.queue.write_buffer(&self.ctl, 0, &[0; 4]);
    }

    /// Counts the samples from zero again, keeping those not started yet. Nothing may be pending.
    fn rebase(&mut self) {
        for r in &mut self.ranges {
            let gone = self.taken.saturating_sub(r[3]);
            *r = [r[0] + (r[1] + gone) / self.info.per_pass, (r[1] + gone) % self.info.per_pass, r[2] - gone, r[3] + gone - self.taken];
        }
        self.given -= self.taken;
        self.taken = 0;
        self.gpu.queue.write_buffer(&self.ctl, 0, &[0; 4]);
    }

    /// Sends a dispatch that advances all paths by a few events. Does not wait.
    fn submit(&mut self) {
        let g = &self.gpu;
        self.info.total = self.given;
        self.info.ranges = [[0; 4]; 4];
        for (a, b) in self.info.ranges.iter_mut().zip(&self.ranges) {
            *a = *b;
        }
        g.queue.write_buffer(&self.job, 0, bytemuck::bytes_of(&self.info));
        // Only the number of living paths starts from zero every time.
        g.queue.write_buffer(&self.ctl, 4, &[0; 4]);
        let at = self.next;
        self.next = (at + 1) % DEPTH;
        let q = 2 * at as u32;
        let mut e = g.device.create_command_encoder(&Default::default());
        {
            let mut c = e.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: self.clock.as_ref().map(|c| wgpu::ComputePassTimestampWrites {
                    query_set: &c.0,
                    beginning_of_pass_write_index: Some(q),
                    end_of_pass_write_index: Some(q + 1),
                }),
            });
            c.set_pipeline(&g.pipeline);
            c.set_bind_group(0, &self.bind, &[]);
            c.dispatch_workgroups(self.used / 64, 1, 1);
        }
        let back = &self.ctl_read[at];
        e.copy_buffer_to_buffer(&self.ctl, 0, back, 0, 16);
        if let Some((set, b)) = &self.clock {
            e.resolve_query_set(set, q..q + 2, b, 256 * at as u64);
            e.copy_buffer_to_buffer(b, 256 * at as u64, back, 16, 16);
        }
        let index = g.queue.submit([e.finish()]);
        let mapped = Arc::new(Mutex::new(None));
        let m = mapped.clone();
        back.slice(..).map_async(wgpu::MapMode::Read, move |r| *m.lock().unwrap() = Some(r.is_ok()));
        self.pending.push_back(Pending {
            index, at, mapped,
            events: self.info.events,
            used: self.used,
            total: self.given,
            sent: Instant::now(),
        });
    }

    /// Waits for the oldest dispatch; returns the number of samples started.
    fn collect(&mut self, draining: bool) -> Result<u32, String> {
        let Some(p) = self.pending.pop_front() else { return Ok(0) };
        let g = &self.gpu;
        g.device
            .poll(wgpu::PollType::Wait { submission_index: p.index, timeout: None })
            .map_err(|e| e.to_string())?;
        g.check()?;
        #[cfg(test)]
        std::thread::sleep(self.lag);
        if *p.mapped.lock().unwrap() != Some(true) {
            return Err("the GPU stopped responding".into());
        }
        let b = &self.ctl_read[p.at];
        let bytes: [u8; 32] = b.slice(..).get_mapped_range().map_err(|e| e.to_string())?[..].try_into().unwrap();
        b.unmap();
        let c: [u32; 4] = bytemuck::pod_read_unaligned(&bytes[..16]);
        let t: [u64; 2] = bytemuck::pod_read_unaligned(&bytes[16..]);
        // Our own clock also counts the wait for other dispatches and for a free core: taking that for the time
        // of the GPU would make the dispatches smaller and smaller.
        let time = if self.clock.is_some() && t[1] > t[0] {
            (t[1] - t[0]) as f32 * g.queue.get_timestamp_period() * 1e-9
        } else {
            p.sent.elapsed().as_secs_f32() / (self.pending.len() + 1) as f32
        };
        self.busy += time;
        let taken = c[0].min(p.total) - self.taken;
        self.taken += taken;
        self.alive = c[1];
        // Without new samples most slots stand idle, and the time says nothing about a full load.
        let full = draining || self.taken < p.total;
        let (events, used) = pace(p.events, p.used, self.slots, time, full);
        self.info.events = events;
        self.used = self.used.max(used);
        self.rate = taken.max((self.rate as f32 * 0.7) as u32);
        while self.ranges.front().is_some_and(|r| r[3] + r[2] <= self.taken) {
            self.ranges.pop_front();
        }
        Ok(taken)
    }

    fn collect_all(&mut self, done: &dyn Fn(u32)) -> Result<(), String> {
        while !self.pending.is_empty() {
            done(self.collect(false)?);
        }
        Ok(())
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
        let live = [src, include_str!("live.wgsl")].concat();
        let l = naga::front::wgsl::parse_str(&live).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&live)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&l).unwrap();
        let planet = include_str!("planet.wgsl");
        let pm = naga::front::wgsl::parse_str(planet).unwrap_or_else(|e| panic!("{}", e.emit_to_string(planet)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&pm).unwrap();
        assert_eq!(std::mem::size_of::<crate::planet::GpuParams>(), 15 * 16);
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
            sun_visibility, sun_e, sun_r, ground, ms_gain, water, wind, mie_h, mie_g, variation, waves, exact_orders,
            diffuse_order, max_bounces, steps, god_rays, transparent, show_disk, ocean, trans_at, ms_at, moon_ms_at, env_at, nvol,
            lens, hdri_size, hdri_xform, earth_a, earth_b, earth_c, earth_d, terrain_a, terrain_b);
        let sky = get("Sky");
        assert_eq!(sky.1, size_of::<SkyParams>());
        for (name, expected) in [
            ("moon_dir", offset_of!(SkyParams, moon_dir)),
            ("moon_light", offset_of!(SkyParams, moon_light)),
            ("moon_view", offset_of!(SkyParams, moon_view)),
            ("moon_sun", offset_of!(SkyParams, moon_sun)),
            ("flags", offset_of!(SkyParams, flags)),
            ("star_dir", offset_of!(SkyParams, star_dir)),
            ("star_color", offset_of!(SkyParams, star_color)),
        ] {
            assert_eq!(sky.0.iter().find(|f| f.0 == name).unwrap().1, expected, "Sky.{name}");
        }
        // The volumes follow the parameters directly.
        assert_eq!(get("Params").0.last().unwrap(), &("vols".to_string(), size_of::<Params>()));
        assert_eq!(get("Slot").1 as u64, SLOT);
    }

    #[test]
    fn hdri_parameters_and_pixels_are_uploaded() {
        let mut sc = scene();
        sc.s.environment.enabled = true;
        sc.s.environment.strength = 3.0;
        sc.environment = Some(std::sync::Arc::new(crate::environment::EnvironmentMap::synthetic()));
        let (bytes, heap) = scene_data(&sc);
        let p: Params = bytemuck::pod_read_unaligned(&bytes[..std::mem::size_of::<Params>()]);
        assert_eq!(p.hdri_size[1..], [2, 1, 3]);
        assert!((p.hdri_xform[1] - 3.0).abs() < 1e-6);
        assert!(heap.len() > 512 * 256 * 3);
    }

    #[test]
    fn sky_parameters_hide_all_moon_data() {
        use crate::render::{Cache, Progress};
        use crate::settings::{Device, Settings};

        let mut s = Settings { layers: vec![], ..Default::default() };
        s.quality.device = Device::Cpu;
        let mut cache = Cache::default();
        cache.quick = true;
        let mut sc = Scene::build(&s, &mut cache, &Progress::default()).unwrap();
        sc.sky.jd_utc = crate::astronomy::J2000;
        sc.sky.jd_tt = crate::astronomy::J2000;
        sc.sky.show_moon = true;
        sc.sky.show_stars = true;
        sc.sky.moon.direction = glam::Vec3::Z;
        sc.sky.moon.angular_radius = 0.01;
        sc.sky.moon_full_irradiance = 1.0;
        sc.sky.moon_phase_law = 1.0;
        sc.sky.moon_disk_gain = 1.0;
        sc.sky.moon_view = glam::Vec3::Y;
        sc.sky.moon_sun = glam::Vec3::Y;
        sc.s.sky.automatic = true;
        sc.s.sky.show_moon = true;
        sc.s.sky.eclipses = true;
        let read = |sc: &Scene| {
            let bytes = sky_data(sc);
            bytemuck::pod_read_unaligned::<SkyParams>(&bytes)
        };

        let p = read(&sc);
        assert_eq!((p.flags[0], p.flags[2]), (1, 1));
        assert!(p.moon_dir[3] > 0.0 && p.moon_light[0] > 0.0);

        sc.sky.show_moon = false;
        sc.s.sky.show_moon = false;
        let p = read(&sc);
        assert_eq!((p.flags[0], p.flags[2]), (0, 0));
        assert_eq!(p.moon_dir, [0.0; 4]);
        assert_eq!(p.moon_light, [0.0; 4]);
        assert_eq!(p.moon_view[..3], [0.0; 3]);
        assert!(p.moon_view[3] > 0.0, "the star PSF size must survive");
    }

    #[test]
    fn unknown_card_is_an_error() {
        let e = open("no such card").err().unwrap();
        assert!(e.contains("no such card"), "{e}");
    }

    /// A model of a card: whatever its speed, the size settles at the target time and stays there.
    #[test]
    fn dispatches_settle_at_the_target_time() {
        // Events per second: an old card, a modern one, and one that cannot be loaded fully.
        for speed in [3e5, 3e6, 3e8, 2e9, 1e13f32] {
            let slots = 1 << 18;
            let (mut e, mut u) = (2, 1 << 14);
            let mut time = 0.0;
            for i in 0..60 {
                time = e as f32 * u as f32 / speed;
                // Long dispatches make the driver reset the card.
                assert!(i < 3 || time < 0.08, "{speed}: {time} s");
                let old = u;
                (e, u) = pace(e, u, slots, time, true);
                assert!(u >= old && u <= slots && (1..=256).contains(&e));
            }
            assert!(speed > 2e9 || e == 1 || (0.015..0.06).contains(&time), "{speed}: {time} s");
            assert!(speed > 1e7 || u == 1 << 14, "a slow card does not need more slots");
        }
        // Idle slots are not a reason to grow, an overload is always a reason to shrink.
        assert_eq!(pace(8, 1 << 14, 1 << 18, 0.001, false), (8, 1 << 14));
        assert_eq!(pace(8, 1 << 14, 1 << 18, 0.1, false), (4, 1 << 14));
    }

    fn card() -> Option<Arc<Gpu>> {
        std::env::set_var("CLOUD_RENDER_SOFTWARE_GPU", "1");
        if names().is_empty() {
            assert!(std::env::var_os("CLOUD_RENDER_REQUIRE_GPU").is_none(), "no Vulkan device");
            eprintln!("skipped: no Vulkan device");
            return None;
        }
        Some(Arc::new(open("").unwrap()))
    }
    fn scene() -> Scene {
        let mut s = crate::settings::Settings::default();
        (s.quality.width, s.quality.height, s.quality.voxel_scale) = (40, 24, 0.12);
        // This helper only inspects packed GPU data; it must not start the
        // asynchronous GPU device (which would cache a Failed state before
        // tests enable software adapters).
        s.quality.device = crate::settings::Device::Cpu;
        Scene::build(&s, &mut Default::default(), &Default::default()).unwrap()
    }

    /// Our thread wakes up late, as happens when the CPU renders too. The card must keep working.
    #[test]
    fn late_wakeups_do_not_starve_the_card() {
        let Some(g) = card() else { return };
        let sc = scene();
        let film = Film::new(40, 24);
        let segs: Vec<u32> = (0..24 * 3).collect();
        let speed = |lag: u64| {
            let mut s = Session::new(g.clone(), &sc, &film, 0).unwrap();
            s.lag = std::time::Duration::from_millis(lag);
            let (t, n, mut at) = (Instant::now(), std::sync::atomic::AtomicU32::new(0), 0);
            let relaxed = std::sync::atomic::Ordering::Relaxed;
            let take = |k: u64| {
                let r = (at / 72, at % 72, k as u32);
                at += k as u32;
                Some(r)
            };
            s.run(&segs, &film, take, &|| t.elapsed().as_secs_f32() > 4.0, &|k| {
                n.fetch_add(k, relaxed);
            })
            .unwrap();
            eprintln!("wakeup {lag} ms late: {} samples, {} events per dispatch, clock: {}", n.load(relaxed), s.info.events, s.clock.is_some());
            n.load(relaxed) as f32
        };
        // The driver may compile the shader at the first dispatch.
        speed(0);
        let (a, b) = (speed(0), speed(40));
        assert!(b > 0.4 * a, "{a} samples without delays, {b} with them");
    }

    /// Counting from zero in the middle of a round loses and repeats nothing.
    #[test]
    fn long_rounds_restart_the_counter() {
        let Some(g) = card() else { return };
        let sc = scene();
        let film = Film::new(40, 24);
        let segs: Vec<u32> = (0..24 * 3).collect();
        let mut s = Session::new(g, &sc, &film, 0).unwrap();
        s.info.per_pass = 72 * 16;
        s.gpu.queue.write_buffer(&s.segs, 0, bytemuck::cast_slice(&segs));
        s.ranges = [[0, 0, 5 * 1152 + 160, 0], [5, 160, 4 * 1152 - 160, 5 * 1152 + 160]].into();
        s.given = 9 * 1152;
        let mut started = 0;
        while started < 9 * 1152 {
            s.submit();
            started += s.collect(false).unwrap();
            s.rebase();
            assert_eq!(s.given, 9 * 1152 - started);
        }
        s.drain(&|| false).unwrap();
        s.read_film(&film).unwrap();
        let f = film.gpu.lock().unwrap();
        assert!(f.iter().all(|p| p.n == 9), "{:?}", f.iter().map(|p| p.n).collect::<Vec<_>>());
    }
}
