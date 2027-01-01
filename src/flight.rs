//! Realtime view: a thread draws what `set` asked for last, as large as the time allows.
//! While the camera moves, the resolution follows the speed of the computer; when it stops, the picture grows to
//! its full size and becomes smoother with every pass.
use crate::live::{adapt, Sum};
use crate::post;
use crate::render::{Cache, Progress, Scene};
use crate::settings::Settings;
use crate::video::Fast;
use glam::{Vec3, Vec4};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Time for a frame in motion, s, and for a pass of a still picture: that long the next motion may be delayed.
const MOVING: f32 = 1.0 / 20.0;
const STILL: f32 = 0.25;
/// The same for a picture that has been still for a few passes.
const REST: f32 = 1.0;
/// Passes after which a still picture does not improve visibly.
const ENOUGH: u32 = 64;
/// Coarser than the final frame, like the preview, and shared with it.
pub const VOXELS: f32 = 0.35;

#[derive(Clone, PartialEq, Default)]
struct Want {
    s: Settings,
    drift: [f32; 2],
    /// Size of the place on the screen, pixels.
    size: [usize; 2],
}

/// Evolution changes only a phase, not the layer's shape parameters. Such
/// changes must not be debounced or cancel an already running voxel bake:
/// animation playback supplies a new phase on every display update.
fn hard_layer_change(a: &Settings, b: &Settings) -> bool {
    a.layers.len() != b.layers.len()
        || a.layers.iter().zip(&b.layers).any(|(a, b)| {
            let (mut a, mut b) = (a.clone(), b.clone());
            a.evolution_phase = 0.0;
            b.evolution_phase = 0.0;
            a != b
        })
}

/// A finished picture.
pub struct Shot {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
    pub passes: u32,
    pub fps: f32,
    /// Name of the card in use and its part of the work, 0..1.
    pub card: Option<(String, f32)>,
    pub error: Option<String>,
    /// An HDRI could not be read; the procedural sky is used as a fallback.
    pub environment_error: Option<String>,
}

#[derive(Default)]
struct Shared {
    want: Mutex<Option<Want>>,
    wake: Condvar,
    stop: AtomicBool,
    shot: Mutex<Option<Shot>>,
    prog: Mutex<Arc<Progress>>,
    failed: Mutex<Option<String>>,
}

pub struct Flight {
    all: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Flight {
    /// `ready` is called after every picture.
    pub fn start(cache: Arc<Mutex<Cache>>, threads: usize, ready: impl Fn() + Send + Sync + 'static) -> Flight {
        let all = Arc::new(Shared::default());
        let me = all.clone();
        let thread = std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
                pool.install(|| work(&me, &cache, &ready));
                Ok::<(), String>(())
            }));
            match r {
                Ok(Ok(())) => return,
                Ok(Err(e)) => *me.failed.lock().unwrap() = Some(e),
                Err(_) => *me.failed.lock().unwrap() = Some("internal error".into()),
            }
            ready();
        });
        Flight { all, thread: Some(thread) }
    }

    /// Asks for this scene. `drift` is the way the clouds have moved, m.
    pub fn set(&self, s: &Settings, drift: [f32; 2], size: [usize; 2]) {
        let mut w = self.all.want.lock().unwrap();
        let new = Want { s: s.clone(), drift, size };
        if w.as_ref() == Some(&new) {
            return;
        }
        if w.as_ref().is_some_and(|w| hard_layer_change(&w.s, s)) {
            // The clouds being built are already outdated. A phase-only
            // evolution is allowed to finish so playback can keep advancing.
            self.all.prog.lock().unwrap().cancel.store(true, Relaxed);
        }
        *w = Some(new);
        self.all.wake.notify_all();
    }
    /// The newest picture, once.
    pub fn take(&self) -> Option<Shot> {
        self.all.shot.lock().unwrap().take()
    }
    /// Progress of building the clouds, 0..1.
    pub fn building(&self) -> Option<f32> {
        let p = self.all.prog.lock().unwrap();
        p.baking.load(Relaxed).then(|| p.bake.load(Relaxed) as f32 / 1000.0)
    }
    pub fn failed(&self) -> Option<String> {
        self.all.failed.lock().unwrap().clone()
    }
}
impl Drop for Flight {
    fn drop(&mut self) {
        self.all.stop.store(true, Relaxed);
        self.all.prog.lock().unwrap().cancel.store(true, Relaxed);
        {
            let _w = self.all.want.lock();
            self.all.wake.notify_all();
        }
        // Waiting frees the cache and the card for whatever comes next.
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The largest size with the same shape that has at most `px` pixels and fits into `place`.
fn fit(frame: (u32, u32), place: [usize; 2], px: f32) -> (u32, u32) {
    let (w, h) = (frame.0 as f32, frame.1 as f32);
    let k = (place[0] as f32 / w).min(place[1] as f32 / h).min((px / (w * h)).sqrt());
    (((w * k).round() as u32).max(16), ((h * k).round() as u32).max(16))
}

fn work(all: &Shared, cache: &Mutex<Cache>, ready: &(dyn Fn() + Sync)) {
    let mut fast = Fast::default();
    let mut sum = Sum::default();
    let mut old: Option<Want> = None;
    let mut scene: Option<Scene> = None;
    let mut environment_error = None;
    // Pixels per second, measured.
    let mut speed = 1.0e6f32;
    let mut size = (0, 0);
    let mut light: Option<f32> = None;
    let mut hold = 1;
    let (mut last, mut fps) = (Instant::now(), 0.0f32);
    loop {
        let mut want = {
            let mut w = all.want.lock().unwrap();
            loop {
                if all.stop.load(Relaxed) {
                    return;
                }
                if w.is_some() && !(*w == old && sum.n >= ENOUGH) {
                    break w.clone().unwrap();
                }
                w = all.wake.wait_timeout(w, Duration::from_millis(500)).unwrap().0;
            }
        };
        let changed = old.as_ref() != Some(&want);
        // While sliders of the clouds move, the old clouds stay; building starts when they rest.
        if let (Some(o), true) = (&old, changed) {
            if hard_layer_change(&o.s, &want.s) {
                std::thread::sleep(Duration::from_millis(200));
                let now = all.want.lock().unwrap().clone().unwrap();
                if hard_layer_change(&now.s, &want.s) {
                    continue;
                }
                want = now;
            }
        }
        let start = Instant::now();
        let moving = changed && old.is_some();
        // A still picture grows step by step, so that it never blocks for longer than it should.
        let px = speed * if changed || size.0 == 0 { MOVING } else if sum.n < 8 { STILL } else { REST };
        let mut grown = false;
        if changed || sum.n == 2 || sum.n == 8 {
            let new = fit_of(&want, px);
            // The speed is never exact: small differences are not worth starting over.
            let whole = fit_of(&want, f32::MAX);
            grown = !changed && (new.0 as f32 > size.0 as f32 * 1.2 || new == whole && new.0 > size.0);
            if changed || grown {
                // Neither should the size flicker during a flight.
                let near = moving && size.0 > 0 && (new.0 as f32 / size.0 as f32 - 1.0).abs() < 0.12 && shape(&old) == shape(&Some(want.clone()));
                if !near {
                    size = new;
                }
            }
        }
        let mut s = want.s.clone();
        let q = &mut s.quality;
        (q.width, q.height, q.voxel_scale, q.transparent) = (size.0, size.1, VOXELS, false);
        let same = scene.as_ref().is_some_and(|sc| sc.s == s) && !changed;
        if !same {
            let p = Arc::new(Progress::default());
            *all.prog.lock().unwrap() = p.clone();
            if all.stop.load(Relaxed) {
                return;
            }
            let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
            c.quick = true;
            let sc = Scene::build(&s, &mut c, &p);
            c.quick = false;
            drop(c);
            p.baking.store(false, Relaxed);
            let Some(mut sc) = sc else { continue };
            environment_error = p.environment_error.lock().unwrap().clone();
            sc.drift = Vec3::new(want.drift[0], 0.0, want.drift[1]);
            scene = Some(sc);
            sum = Sum::default();
            // The first passes of a larger picture are rougher than what is on the screen.
            hold = if grown { 4 } else { 1 };
        }
        let sc = scene.as_ref().unwrap();
        let built = start.elapsed().as_secs_f32();
        let (w, h) = (size.0 as usize, size.1 as usize);
        let f: Vec<Vec4> = fast.frame(sc, sum.n);
        sum.add(w, h, f);
        let hdr = sum.picture();
        let e = post::exposure(&hdr, &want.s.post);
        let e = adapt(light.filter(|_| moving || sum.n > 1), e, last.elapsed().as_secs_f32());
        light = Some(e);
        let rgb = crate::video::bytes(&post::develop_at(&hdr, &want.s.post, e));
        // Building clouds is rare and does not count.
        let took = start.elapsed().as_secs_f32() - if built > 0.2 { built } else { 0.0 };
        speed = 0.6 * speed + 0.4 * (w * h) as f32 / took.max(1e-4);
        let gap = last.elapsed().as_secs_f32().max(1e-4);
        last = Instant::now();
        fps = if fps > 0.0 { 0.8 * fps + 0.2 / gap } else { 1.0 / gap };
        old = Some(want);
        if sum.n < hold {
            continue;
        }
        *all.shot.lock().unwrap() = Some(Shot {
            w,
            h,
            rgb,
            passes: sum.n,
            fps,
            card: fast.card.clone().filter(|_| fast.live.error.is_none()).map(|n| (n, 1.0 - fast.live.cpu_share())),
            error: fast.live.error.clone(),
            environment_error: environment_error.clone(),
        });
        ready();
    }
}

fn fit_of(w: &Want, px: f32) -> (u32, u32) {
    fit((w.s.quality.width, w.s.quality.height), w.size, px)
}
fn shape(w: &Option<Want>) -> Option<(u32, u32, [usize; 2])> {
    w.as_ref().map(|w| (w.s.quality.width, w.s.quality.height, w.size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Device;

    fn wait(f: &Flight, what: &str, ok: impl Fn(&Shot) -> bool) -> Shot {
        let t = Instant::now();
        loop {
            if let Some(s) = f.take() {
                if ok(&s) {
                    return s;
                }
            }
            assert!(f.failed().is_none() && t.elapsed() < Duration::from_secs(120), "{what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn sizes_fit() {
        assert_eq!(fit((1920, 1080), [960, 960], 1e9), (960, 540));
        assert_eq!(fit((100, 200), [900, 400], 1e9), (200, 400));
        let (w, h) = fit((1920, 1080), [960, 960], 60_000.0);
        assert!((59_000..61_000).contains(&(w * h)) && (w as f32 / h as f32 - 1.778).abs() < 0.02);
        assert_eq!(fit((4000, 10), [10, 10], 5.0), (16, 16));
    }

    /// The whole way: a still view becomes full size and smooth, a new view replaces it at once, stopping stops.
    #[test]
    fn flight() {
        let mut s = Settings::default();
        s.quality.device = Device::Cpu;
        s.layers[0].voxels = 200;
        let f = Flight::start(Default::default(), 2, || {});
        f.set(&s, [0.0; 2], [240, 240]);
        let a = wait(&f, "a still picture", |s| s.w == 240 && s.passes >= 3);
        assert_eq!((a.h, a.rgb.len()), (135, 240 * 135 * 3));
        s.camera.yaw = 60.0;
        f.set(&s, [0.0; 2], [240, 240]);
        let b = wait(&f, "the new view", |s| s.passes == 1);
        assert!(b.w <= 240);
        let b = wait(&f, "the new view, still", |s| s.w == 240 && s.passes >= 3);
        assert!(a.rgb != b.rgb);
        // Other clouds, changed while they are being built.
        for i in 1..4 {
            s.layers[0].seed = i;
            f.set(&s, [0.0; 2], [240, 240]);
            std::thread::sleep(Duration::from_millis(120));
        }
        wait(&f, "other clouds", |s| s.passes >= 2);
        let t = Instant::now();
        drop(f);
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    /// The picture at rest does not use the processor forever.
    #[test]
    fn a_finished_picture_rests() {
        let mut s = Settings::default();
        s.quality.device = Device::Cpu;
        s.layers.clear();
        let f = Flight::start(Default::default(), 2, || {});
        f.set(&s, [0.0; 2], [64, 64]);
        wait(&f, "all passes", |s| s.passes >= ENOUGH);
        std::thread::sleep(Duration::from_millis(300));
        f.take();
        std::thread::sleep(Duration::from_millis(300));
        assert!(f.take().is_none());
    }
}
