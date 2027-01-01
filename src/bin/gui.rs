#![cfg_attr(windows, windows_subsystem = "windows")]
//! Program window: settings on the left, frame on the right. Rendering runs in a separate thread.
use cloud_render::{flight::*, gpu, post, project, render::*, settings::*, video};
use cloud_render::i18n::{self, tr, trf};
use eframe::egui::{self, Color32, RichText, Ui};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

struct Job {
    id: u64,
    preview: bool,
    settings: Settings,
    film: Arc<Film>,
    prog: Arc<Progress>,
    scene: Arc<Mutex<Option<Arc<Scene>>>>,
    failed: Arc<Mutex<Option<String>>>,
    done: Arc<AtomicBool>,
    start: Instant,
    /// Passes already done at the start (for the time estimate when continuing).
    first_pass: u32,
    took: Option<Duration>,
}

struct Developed {
    job: u64,
    preview: bool,
    img: egui::ColorImage,
    hdr: Arc<Hdr>,
    /// Denoising key: skip the work if the frame and the strength are unchanged.
    key: (u64, u32, u32),
    took: Duration,
}

enum DevelopMessage {
    Ready(Developed),
    Failed { job: u64, error: String },
}

#[derive(Clone)]
struct BatchItem {
    settings: Settings,
    output: PathBuf,
}

#[derive(Clone)]
struct ActiveBatch {
    index: usize,
    job: u64,
    output: PathBuf,
}

/// A video being made.
struct Movie {
    state: Arc<video::State>,
    done: Arc<Mutex<Option<Result<bool, String>>>>,
    path: PathBuf,
    start: Instant,
}

struct App {
    flight: Option<Flight>,
    /// Size of the picture area, pixels.
    place: [usize; 2],
    /// The realtime picture on the screen, without its pixels.
    shot: Option<Shot>,
    /// Flight speed, m/s.
    speed: f32,
    /// Planetary flight speed, km/s.
    planet_speed: f32,
    moved: Instant,
    /// Start of the playback of the camera path.
    play: Option<Instant>,
    film: Option<Movie>,
    s: Settings,
    /// Explicit project file and undo/redo state.
    project_path: Option<PathBuf>,
    history: project::EditHistory<Settings>,
    last_edit: Option<Instant>,
    /// Projects waiting for their turn in the batch queue.
    batch: Vec<BatchItem>,
    batch_index: usize,
    batch_active: Option<ActiveBatch>,
    job: Option<Job>,
    next_id: u64,
    cache: Arc<Mutex<Cache>>,
    tex: Option<egui::TextureHandle>,
    shown: Option<Developed>,
    rx: mpsc::Receiver<DevelopMessage>,
    tx: mpsc::Sender<DevelopMessage>,
    busy: bool,
    dirty: bool,
    last_dev: Instant,
    live: bool,
    previewed: Option<Settings>,
    changed_at: Instant,
    autosave: bool,
    saved_job: u64,
    layer: usize,
    fit: bool,
    zoom: f32,
    msg: (String, bool),
    saved: Arc<Mutex<Option<(String, bool)>>>,
    /// Files being written now.
    saving: Arc<AtomicUsize>,
    preset: &'static str,
    more: u32,
}

fn threads(n: u32) -> usize {
    if n > 0 {
        return n as usize;
    }
    // Leave one core for the system and the window.
    std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(1).max(1)
}

/// Scale a preview without forcing both dimensions to at least 16 pixels.
/// The old independent clamp turned a 32768×1 frame into a square preview.
fn preview_dimensions(w: u32, h: u32) -> (u32, u32) {
    let k = (480.0 / w.max(h) as f32).min(1.0);
    let scale = |v: u32| ((v as f32 * k).round() as u32).max(1);
    (scale(w), scale(h))
}

fn panic_message(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or(tr("render failure").into())
}

fn catch_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(panic_message)
}

fn has_render_samples(p: &Progress) -> bool {
    p.pass.load(Relaxed) > 0
        || p.rows.load(Relaxed) > 0
        || p.cpu_samples.load(Relaxed) > 0
        || p.gpu_samples.load(Relaxed) > 0
}

impl App {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let initial = Settings::default();
        App {
            flight: None,
            place: [960, 540],
            shot: None,
            speed: 300.0,
            planet_speed: 7.5,
            moved: Instant::now(),
            play: None,
            film: None,
            s: initial.clone(),
            project_path: None,
            history: project::EditHistory::new(initial),
            last_edit: None,
            batch: vec![],
            batch_index: 0,
            batch_active: None,
            job: None,
            next_id: 1,
            cache: Default::default(),
            tex: None,
            shown: None,
            rx,
            tx,
            busy: false,
            dirty: false,
            last_dev: Instant::now(),
            live: true,
            previewed: None,
            changed_at: Instant::now(),
            autosave: true,
            saved_job: 0,
            layer: 0,
            fit: true,
            zoom: 1.0,
            msg: (String::new(), false),
            saved: Default::default(),
            saving: Default::default(),
            preset: "Summer cumulus",
            more: 512,
        }
    }

    fn running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| !j.done.load(Relaxed))
    }
    fn final_running(&self) -> bool {
        self.running() && self.job.as_ref().is_some_and(|j| !j.preview)
    }
    fn stop(&self) {
        if let Some(j) = &self.job {
            j.prog.cancel.store(true, Relaxed);
        }
    }

    /// Replace the editable project without leaving a render with different settings running.
    fn replace_settings(&mut self, s: Settings) {
        // Loading another project or using history also cancels an active queue.
        self.batch_active = None;
        self.leave_realtime();
        if let Some(j) = &self.job {
            j.prog.discard.store(true, Relaxed);
        }
        self.stop();
        self.job = None;
        self.s = s;
        self.play = None;
        self.previewed = None;
        self.changed_at = Instant::now();
        self.dirty = true;
        self.preset = "Custom";
    }

    fn record_settings(&mut self) {
        let coalesce = self.last_edit.is_some_and(|t| t.elapsed() < Duration::from_millis(600));
        if self.history.record_coalesced(self.s.clone(), coalesce) {
            self.last_edit = Some(Instant::now());
        }
    }

    fn undo(&mut self) {
        if let Some(s) = self.history.undo() {
            self.last_edit = None;
            self.replace_settings(s);
        }
    }

    fn redo(&mut self) {
        if let Some(s) = self.history.redo() {
            self.last_edit = None;
            self.replace_settings(s);
        }
    }

    fn load_project(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter(tr("JSON settings"), &["json"]).pick_file() else { return };
        match project::load(&path) {
            Ok(s) => {
                self.replace_settings(s);
                self.project_path = Some(path.clone());
                self.msg = (trf("Opened: {}", &[&path.display()]), false);
            }
            Err(e) => self.msg = (trf("Could not open the file: {}", &[&e]), true),
        }
    }

    fn write_project(&mut self, path: &Path) {
        self.msg = match project::save(path, &self.s) {
            Ok(()) => {
                self.project_path = Some(path.to_path_buf());
                (trf("Saved: {}", &[&path.display()]), false)
            }
            Err(e) => (trf("Could not save {}: {}", &[&path.display(), &e]), true),
        };
    }

    fn save_project(&mut self) {
        if let Some(path) = self.project_path.clone() {
            self.write_project(&path);
        } else {
            self.save_project_as();
        }
    }

    fn save_project_as(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter(tr("JSON settings"), &["json"])
            .set_file_name("cloud.json")
            .save_file()
        {
            self.write_project(&path);
        }
    }

    fn start(&mut self, preview: bool, ctx: &egui::Context) {
        self.leave_realtime();
        if let Some(j) = &self.job {
            // The old frame is replaced: no need to finish its paths.
            j.prog.discard.store(true, Relaxed);
        }
        self.stop();
        let mut s = self.s.clone();
        if preview {
            (s.quality.width, s.quality.height) = preview_dimensions(s.quality.width, s.quality.height);
            s.quality.spp = 48;
            s.quality.voxel_scale = 0.35;
            s.quality.noise_threshold = 0.0;
            s.quality.time_limit_min = 0.0;
        }
        self.previewed = Some(self.s.clone());
        let film = Arc::new(Film::new(s.quality.width as usize, s.quality.height as usize));
        self.next_id += 1;
        self.job = Some(Job {
            id: self.next_id,
            preview,
            film,
            prog: Default::default(),
            scene: Default::default(),
            failed: Default::default(),
            done: Default::default(),
            start: Instant::now(),
            first_pass: 0,
            took: None,
            settings: s,
        });
        self.msg.0.clear();
        let target = self.job.as_ref().unwrap().settings.quality.spp.max(1);
        self.spawn(target, ctx);
    }

    fn enter_realtime(&mut self, ctx: &egui::Context) {
        if let Some(j) = &self.job {
            j.prog.discard.store(true, Relaxed);
        }
        self.stop();
        if self.flight.is_none() {
            let ctx = ctx.clone();
            self.flight = Some(Flight::start(self.cache.clone(), threads(self.s.quality.threads), move || ctx.request_repaint()));
        }
        self.moved = Instant::now();
        self.msg.0.clear();
    }

    /// The preview comes back by itself.
    fn leave_realtime(&mut self) {
        if self.flight.take().is_some() {
            self.previewed = None;
        }
        self.play = None;
        self.shot = None;
    }

    /// Flight with the keyboard, and the newest picture.
    fn realtime(&mut self, ctx: &egui::Context) {
        let Some(f) = &self.flight else { return };
        if let Some(e) = f.failed() {
            self.leave_realtime();
            self.msg = (trf("Render error: {}", &[&e]), true);
            return;
        }
        if let Some(mut s) = f.take() {
            let img = egui::ColorImage::from_rgb([s.w, s.h], &std::mem::take(&mut s.rgb));
            self.tex = Some(ctx.load_texture("frame", img, egui::TextureOptions::LINEAR));
            self.shown = None;
            self.shot = Some(s);
        }
        let dt = self.moved.elapsed().as_secs_f32().min(0.2);
        self.moved = Instant::now();
        // Letters typed into a number field do not steer.
        if !ctx.wants_keyboard_input() {
            let way = ctx.input(|i| {
                use egui::Key::*;
                let k = |a, b| i.key_down(a) as i32 as f32 - i.key_down(b) as i32 as f32;
                let m = if i.modifiers.shift { 5.0 } else { 1.0 };
                [k(D, A) * m, k(E, Q) * m, k(W, S) * m]
            });
            if way != [0.0; 3] {
                self.play = None;
                if self.s.planet.enabled {
                    cloud_render::planet::fly(&mut self.s, way, self.planet_speed * dt);
                } else {
                    fly(&mut self.s.camera, way, self.speed * dt);
                }
                ctx.request_repaint();
            }
        }
        let (s, drift) = match self.play {
            Some(t) => {
                ctx.request_repaint_after(Duration::from_millis(15));
                self.s.at((t.elapsed().as_secs_f32() / self.s.animation.seconds).fract())
            }
            None => (self.s.clone(), [0.0; 2]),
        };
        self.flight.as_ref().unwrap().set(&s, drift, self.place);
    }

    fn make_video(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.leave_realtime();
        if let Some(j) = &self.job {
            j.prog.discard.store(true, Relaxed);
        }
        self.stop();
        self.job = None;
        self.msg.0.clear();
        let f = Movie { state: Default::default(), done: Default::default(), path, start: Instant::now() };
        let (s, st, done, path, ctx) = (self.s.clone(), f.state.clone(), f.done.clone(), f.path.clone(), ctx.clone());
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads(s.quality.threads)).build().map_err(|e| e.to_string())?;
                pool.install(|| video::make(&s, &path, &st))
            }));
            *done.lock().unwrap() = Some(r.unwrap_or_else(|_| Err(tr("render failure").into())));
            ctx.request_repaint();
        });
        self.film = Some(f);
    }

    /// The last frame of the video being made, and its end.
    fn watch_video(&mut self, ctx: &egui::Context) {
        let Some(f) = &self.film else { return };
        if let Some((w, h, rgb)) = f.state.picture.lock().unwrap().take() {
            let img = fit_texture(egui::ColorImage::from_rgb([w, h], &rgb), ctx.input(|i| i.max_texture_side));
            self.tex = Some(ctx.load_texture("frame", img, egui::TextureOptions::LINEAR));
            self.shown = None;
        }
        ctx.request_repaint_after(Duration::from_millis(150));
        let end = f.done.lock().unwrap().take();
        if let Some(r) = end {
            self.msg = match r {
                Ok(true) => (trf("Saved: {}", &[&f.path.display()]), false),
                Ok(false) => (tr("Stopped. To continue, create the video again with the same settings and file name.").into(), false),
                Err(e) => (trf("Could not save {}: {}", &[&f.path.display(), &e]), true),
            };
            self.film = None;
            // The last frame stays until something changes.
            self.previewed = Some(self.s.clone());
        }
    }

    fn video_ui(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let mut film = None;
        section(ui, "Video", false, |ui| {
            let a = &mut self.s.animation;
            num(ui, &mut a.seconds, 0.5..=120.0, "Length, s", "");
            int(ui, &mut a.fps, 1..=60, "Frames per second", "");
            ui.label(RichText::new(tr("Camera path")).strong());
            ui.label(RichText::new(tr("Aim the camera and add views: the video passes through them smoothly. The position of the Sun is remembered too.")).weak());
            let mut change = None;
            for i in 0..a.keys.len() {
                ui.horizontal(|ui| {
                    if ui.button(trf("View {}", &[&(i + 1)])).on_hover_text(tr("Go to this view")).clicked() {
                        change = Some((i, 0));
                    }
                    if ui.button(tr("Replace")).on_hover_text(tr("Put the current view here")).clicked() {
                        change = Some((i, 1));
                    }
                    if ui.button(tr("Delete")).clicked() {
                        change = Some((i, 2));
                    }
                });
            }
            let s = &mut self.s;
            let now = Key { camera: s.camera.clone(), sun_elevation: s.sun.elevation, sun_azimuth: s.sun.azimuth };
            match change {
                Some((i, 0)) => {
                    let k = s.animation.keys[i].clone();
                    (s.camera, s.sun.elevation, s.sun.azimuth) = (k.camera, k.sun_elevation, k.sun_azimuth);
                    self.play = None;
                }
                Some((i, 1)) => s.animation.keys[i] = now,
                Some((i, _)) => {
                    s.animation.keys.remove(i);
                }
                None => {
                    if ui.button(tr("+ current view")).clicked() {
                        s.animation.keys.push(now);
                    }
                }
            }
            let a = &mut self.s.animation;
            num(ui, &mut a.orbit, -360.0..=360.0, "Flight around the cloud, °", "The camera circles around the cloud, or around a point ahead of it.");
            num(ui, &mut a.sun_move, -90.0..=90.0, "Sun rises (+) or sets (−) by, °", "");
            num(ui, &mut a.drift, 0.0..=500.0, "Speed of the clouds, m/s", "Real clouds move at 5–30 m/s; faster is a time-lapse.");
            num(ui, &mut a.drift_dir, 0.0..=360.0, "They move towards, °", "");
            num(ui, &mut a.evolution, 0.0..=10.0, "Shape evolution / s", "Advances cloud shape and texture during video and realtime playback. Zero keeps them fixed.");
            ui.label(RichText::new(tr("Quality")).strong());
            ui.horizontal(|ui| {
                ui.selectable_value(&mut a.fast, true, tr("Fast")).on_hover_text(tr("Ray marching as in realtime: seconds per frame, slightly different light."));
                ui.selectable_value(&mut a.fast, false, tr("Exact")).on_hover_text(tr("Path tracing with the settings of the frame quality: minutes per frame. Use a noise threshold and denoising."));
            });
            if a.fast {
                int(ui, &mut a.passes, 1..=64, "Passes per frame", "More passes give smoother edges.");
            }
            ui.checkbox(&mut a.keep_frames, tr("Keep the frames (PNG)"));
            let (w, h) = (self.s.quality.width, self.s.quality.height);
            ui.label(trf("{} frames, {}×{}", &[&self.s.frames(), &w, &h]));
            let fits = w.max(h) <= 3840 && w.min(h) <= 2160;
            if !fits {
                ui.colored_label(Color32::from_rgb(240, 110, 90), tr("A video can be up to 3840×2160: reduce the frame size."));
            }
            ui.horizontal(|ui| {
                let free = self.film.is_none() && !self.final_running();
                if self.play.is_some() {
                    if ui.button(tr("Stop playing")).clicked() {
                        self.play = None;
                    }
                } else if ui.add_enabled(free, egui::Button::new(tr("Play"))).on_hover_text(tr("Show the movement in realtime")).clicked() {
                    self.enter_realtime(&ctx);
                    self.play = Some(Instant::now());
                }
                if ui.add_enabled(free && fits, egui::Button::new(tr("Create video…"))).clicked() {
                    film = rfd::FileDialog::new().set_file_name("cloud.mp4").add_filter(tr("MP4 video (H.264)"), &["mp4"]).save_file();
                }
            });
        });
        if let Some(mut p) = film {
            if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")) {
                let mut n = p.into_os_string();
                n.push(".mp4");
                p = n.into();
            }
            self.make_video(p, &ctx);
        }
    }

    fn start_batch(&mut self, ctx: &egui::Context) {
        if self.batch_active.is_some() || self.batch.is_empty() || self.running() {
            return;
        }
        self.batch_index = 0;
        self.start_batch_item(ctx);
    }

    fn start_batch_item(&mut self, ctx: &egui::Context) {
        let Some(item) = self.batch.get(self.batch_index).cloned() else {
            self.msg = (tr("Batch complete").into(), false);
            return;
        };
        self.replace_settings(item.settings);
        self.start(false, ctx);
        let Some(job) = self.job.as_ref().map(|j| j.id) else { return };
        self.batch_active = Some(ActiveBatch { index: self.batch_index, job, output: item.output });
    }

    /// The normal render job saves its frame; only then the next queued project starts.
    fn watch_batch(&mut self, ctx: &egui::Context) {
        let Some(active) = self.batch_active.clone() else { return };
        let Some(job) = self.job.as_ref() else {
            self.batch_active = None;
            return;
        };
        if job.id != active.job || !job.done.load(Relaxed) || job.took.is_none() {
            return;
        }
        if let Some(error) = job.failed.lock().unwrap().clone() {
            self.batch_active = None;
            self.msg = (trf("Render error: {}", &[&error]), true);
            return;
        }
        // Keep the active marker until save_to has cloned this item's post settings.
        self.save_to(vec![active.output], ctx);
        self.batch_active = None;
        self.batch_index = active.index + 1;
        if self.batch_index < self.batch.len() {
            self.start_batch_item(ctx);
        } else {
            self.msg = (tr("Batch complete").into(), false);
        }
    }

    fn stop_batch(&mut self) {
        self.batch_active = None;
        self.stop();
        self.msg = (tr("Batch stopped").into(), false);
    }

    fn batch_ui(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        section(ui, "Batch render queue", false, |ui| {
            if self.batch_active.is_some() {
                ui.label(tr("Batch queue is running"));
                if ui.button(tr("Stop queue")).clicked() {
                    self.stop_batch();
                }
                return;
            }
            if ui.button(tr("Add current project…")).clicked() {
                let mut dialog = rfd::FileDialog::new().set_file_name("cloud.png");
                for (extension, name) in post::FORMATS {
                    dialog = dialog.add_filter(tr(name), &[*extension]);
                }
                if let Some(mut path) = dialog.save_file() {
                    if path.extension().is_none() {
                        path.set_extension("png");
                    }
                    match post::check_path(&path) {
                        Ok(()) => self.batch.push(BatchItem { settings: self.s.clone(), output: path }),
                        Err(e) => self.msg = (trf("Could not save {}: {}", &[&path.display(), &e]), true),
                    }
                }
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(!self.batch.is_empty() && !self.running(), egui::Button::new(tr("Start queue"))).clicked() {
                    self.start_batch(&ctx);
                }
                if ui.add_enabled(!self.batch.is_empty(), egui::Button::new(tr("Clear queue"))).clicked() {
                    self.batch.clear();
                    self.batch_index = 0;
                }
            });
            let mut remove = None;
            for (i, item) in self.batch.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(trf("{} — {}", &[&(i + 1), &item.output.display()]));
                    if ui.button(tr("Delete")).clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = remove {
                self.batch.remove(i);
                self.batch_index = 0;
            }
        });
    }

    /// Continue a finished or stopped frame for another `n` samples.
    fn extend(&mut self, n: u32, ctx: &egui::Context) {
        let Some(j) = &mut self.job else { return };
        let old = j.prog.pass.load(Relaxed);
        let p = Progress::default();
        p.pass.store(old, Relaxed);
        j.prog = Arc::new(p);
        j.done = Default::default();
        j.start = Instant::now();
        j.first_pass = old;
        j.took = None;
        self.saved_job = 0;
        self.spawn(old + n, ctx);
    }

    fn spawn(&mut self, target: u32, ctx: &egui::Context) {
        let j = self.job.as_ref().unwrap();
        let (s, film, prog, slot, failed, done) =
            (j.settings.clone(), j.film.clone(), j.prog.clone(), j.scene.clone(), j.failed.clone(), j.done.clone());
        let (cache, ctx) = (self.cache.clone(), ctx.clone());
        prog.target.store(target, Relaxed);
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads(s.quality.threads))
                    .build()
                    .map_err(|e| e.to_string())?;
                pool.install(|| {
                    let have = slot.lock().unwrap().clone();
                    let sc = match have {
                        Some(sc) => sc,
                        None => {
                            // The cache is shared: a new render waits until the cancelled one releases it.
                            let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
                            match Scene::build(&s, &mut c, &prog) {
                                Some(sc) => {
                                    let sc = Arc::new(sc);
                                    *slot.lock().unwrap() = Some(sc.clone());
                                    sc
                                }
                                None => return Ok(()),
                            }
                        }
                    };
                    render(&sc, &film, &prog, target);
                    Ok::<(), String>(())
                })
            }));
            let e = match r {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(e),
                Err(p) => Some(panic_message(p)),
            };
            *failed.lock().unwrap() = e;
            done.store(true, Relaxed);
            ctx.request_repaint();
        });
    }

    /// Develops the current frame in the background so the window does not freeze at 4K.
    fn develop(&mut self, ctx: &egui::Context) {
        let Some(j) = &self.job else {
            self.dirty = false;
            return;
        };
        let pass = j.prog.pass.load(Relaxed);
        if self.busy {
            return;
        }
        if pass == 0 && j.prog.rows.load(Relaxed) == 0 {
            // Nothing to show; a job that ended this way will not have more.
            self.dirty &= !j.done.load(Relaxed);
            return;
        }
        self.busy = true;
        self.dirty = false;
        self.last_dev = Instant::now();
        let finished = j.done.load(Relaxed);
        let (id, preview, film, p) = (j.id, j.preview, j.film.clone(), self.s.post.clone());
        // The preview is always slightly denoised, the final frame only after rendering.
        let strength = if preview { p.denoise.max(0.6) } else if finished { p.denoise } else { 0.0 };
        let key = (id, if finished { pass } else { u32::MAX }, strength.to_bits());
        let cached = self.shown.as_ref().filter(|d| finished && d.key == key).map(|d| d.hdr.clone());
        let alpha = j.settings.quality.transparent;
        let side = ctx.input(|i| i.max_texture_side);
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let result = catch_panic(|| {
                let t = Instant::now();
                let hdr = cached.unwrap_or_else(|| Arc::new(post::denoise(&film.snapshot(), strength)));
                // The same picture as in the saved file.
                let c = if alpha { post::develop(&post::straight(&hdr), &p) } else { post::develop(&hdr, &p) };
                let px = c
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let v = *c * 255.0 + 0.5;
                        let a = hdr.alpha[i];
                        if !alpha || a >= 0.999 {
                            return Color32::from_rgb(v.x as u8, v.y as u8, v.z as u8);
                        }
                        // Transparency is shown over a checkerboard.
                        let b = if (i % hdr.w / 12 + i / hdr.w / 12) % 2 == 0 { 70.0 } else { 95.0 };
                        let m = v * a + b * (1.0 - a);
                        Color32::from_rgb(m.x as u8, m.y as u8, m.z as u8)
                    })
                    .collect();
                let img = fit_texture(egui::ColorImage { size: [hdr.w, hdr.h], pixels: px }, side);
                Developed { job: id, preview, img, hdr, key, took: t.elapsed() }
            });
            // Always send a completion message: a panic must not leave `busy` set forever.
            let message = match result {
                Ok(d) => DevelopMessage::Ready(d),
                Err(error) => DevelopMessage::Failed { job: id, error },
            };
            let _ = tx.send(message);
            ctx.request_repaint();
        });
    }

    /// Saving in the background: denoising and compressing 4K takes seconds.
    fn save_to(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        let Some(j) = &self.job else { return };
        self.saving.fetch_add(1, Relaxed);
        let saving = self.saving.clone();
        let p = if self.batch_active.is_some() { j.settings.post.clone() } else { self.s.post.clone() };
        let (film, alpha) = (j.film.clone(), j.settings.quality.transparent);
        let (slot, ctx) = (self.saved.clone(), ctx.clone());
        self.msg = (tr("Saving…").into(), false);
        std::thread::spawn(move || {
            // Decrement even if the thread panics, so on_exit never waits forever.
            struct Guard(Arc<AtomicUsize>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Relaxed);
                }
            }
            let _guard = Guard(saving.clone());
            let result = catch_panic(|| {
                let h = post::denoise(&film.snapshot(), p.denoise);
                let mut m = (String::new(), false);
                for path in &paths {
                    m = match post::save(&h, &p, alpha, path) {
                        Ok(()) => (trf("Saved: {}", &[&path.display()]), false),
                        Err(e) => (trf("Could not save {}: {}", &[&path.display(), &e]), true),
                    };
                    if m.1 {
                        break;
                    }
                }
                m
            });
            let m = match result {
                Ok(m) => m,
                Err(e) => (trf("Could not save: {}", &[&e]), true),
            };
            *slot.lock().unwrap() = Some(m);
            ctx.request_repaint();
        });
    }

    /// Writes a finished frame, or a stopped partial frame, once.
    fn autosave_frame(&mut self, ctx: &egui::Context) {
        let fin = self.job.as_ref().filter(|j| {
            !j.preview && j.done.load(Relaxed) && has_render_samples(&j.prog) && j.id != self.saved_job
        });
        if let Some(id) = fin.map(|j| j.id) {
            if self.autosave {
                self.saved_job = id;
                let dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or(PathBuf::from(".")).join("renders");
                let _ = std::fs::create_dir_all(&dir);
                let settings = self.job.as_ref().map(|j| Settings { post: self.s.post.clone(), ..j.settings.clone() });
                let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
                let name = format!("cloud_{t}_{id}");
                // With its settings next to it, the frame can always be repeated or refined.
                if let Some(settings) = settings {
                    if let Ok(text) = serde_json::to_string_pretty(&settings) {
                        let _ = std::fs::write(dir.join(format!("{name}.json")), text);
                    }
                }
                self.save_to(vec![dir.join(format!("{name}.exr")), dir.join(format!("{name}.png"))], ctx);
            }
        }
    }

    fn settings_ui(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            // Native names are recognizable in any current language.
            let mut lang = i18n::current();
            ui.label("Language");
            egui::ComboBox::from_id_salt("language").width(160.0).height(320.0).selected_text(i18n::LANGS[lang].name).show_ui(ui, |ui| {
                for (i, l) in i18n::LANGS.iter().enumerate() {
                    ui.selectable_value(&mut lang, i, l.name);
                }
            });
            if lang != i18n::current() {
                i18n::set(lang);
                i18n::store();
                set_fonts(ui.ctx());
                self.msg.0.clear();
            }
        });
        ui.horizontal(|ui| {
            ui.label(tr("Scene"));
            egui::ComboBox::from_id_salt("preset").width(250.0).selected_text(tr(self.preset)).show_ui(ui, |ui| {
                for (_, name, s) in presets() {
                    if ui.selectable_label(self.preset == name, tr(name)).clicked() {
                        // Keep the user's quality and resolution.
                        let q = self.s.quality.clone();
                        // The views belong to the old scene.
                        let a = Animation { keys: vec![], ..self.s.animation.clone() };
                        self.s = Settings { quality: q, animation: a, ..s };
                        self.play = None;
                        self.preset = name;
                        self.layer = 0;
                    }
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button(tr("Load project…")).clicked() {
                self.load_project();
                self.layer = 0;
            }
            if ui.button(tr("Save project")).clicked() {
                self.save_project();
            }
            if ui.button(tr("Save project as…")).clicked() {
                self.save_project_as();
            }
            if let Some(path) = &self.project_path {
                ui.label(trf("Project: {}", &[&path.display()]));
            }
        });
        ui.separator();

        let s = &mut self.s;
        section(ui, "Planetary / orbital view", false, |ui| {
            let p = &mut s.planet;
            ui.checkbox(&mut p.enabled, tr("Planet scale (free flight around Earth)"));
            if p.enabled {
                ui.label(tr("Earth-centred kilometres; local voxel domains are not used."));
                num(ui, &mut p.latitude, -90.0..=90.0, "Latitude, °", "Geocentric latitude, north positive.");
                num(ui, &mut p.longitude, -180.0..=180.0, "Longitude, °", "East positive; flight wraps at the date line.");
                log(ui, &mut p.altitude_km, 0.001..=1_000_000.0, "Altitude, km", "Height above the spherical Earth reference surface.");
                ui.checkbox(&mut p.look_at_earth, tr("Look at Earth"));
                ui.checkbox(&mut p.clouds, tr("Global cloud shell"));
                num(ui, &mut p.cloud_coverage, 0.0..=1.0, "Cloud coverage", "Procedural clouds around the whole planet.");
                ui.label(tr("Realtime: WASD flies, Q/E changes altitude, drag looks around."));
            }
        });
        section(ui, "Clouds", true, |ui| {
            ui.horizontal_wrapped(|ui| {
                for i in 0..s.layers.len() {
                    ui.selectable_value(&mut self.layer, i, trf("Layer {}", &[&(i + 1)]));
                }
                if s.layers.len() < 4 && ui.button(tr("+ layer")).clicked() {
                    s.layers.push(CloudLayer::of(CloudKind::Cirrus));
                    self.layer = s.layers.len() - 1;
                }
                if !s.layers.is_empty() && ui.button(tr("Delete")).clicked() {
                    s.layers.remove(self.layer.min(s.layers.len() - 1));
                    self.layer = 0;
                }
            });
            let i = self.layer.min(s.layers.len().saturating_sub(1));
            let Some(l) = s.layers.get_mut(i) else {
                ui.label(tr("No layers: clear sky."));
                return;
            };
            ui.checkbox(&mut l.enabled, tr("Layer enabled"));
            let old = l.kind;
            combo(ui, "Type", &mut l.kind, CloudKind::ALL, CloudKind::label);
            if l.kind != old {
                *l = CloudLayer { seed: l.seed, enabled: l.enabled, ..CloudLayer::of(l.kind) };
            }
            let hero = matches!(l.kind, CloudKind::Cumulus | CloudKind::Cumulonimbus);
            let layered = matches!(l.kind, CloudKind::Stratocumulus | CloudKind::Altocumulus | CloudKind::Stratus);
            let cirrus = l.kind == CloudKind::Cirrus;
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut l.seed).prefix(tr("Variant ")));
                if ui.button(tr("New shape")).clicked() {
                    l.seed = l.seed.wrapping_mul(1664525).wrapping_add(1013904223) % 100_000;
                }
            });
            ui.label(RichText::new(tr("Size and position")).strong());
            num(ui, &mut l.base_alt, 0.0..=14000.0, "Base altitude, m", "");
            num(ui, &mut l.height, 50.0..=14000.0, "Vertical thickness, m", "");
            num(ui, &mut l.width, 100.0..=20000.0, if hero { "Width, m" } else { "Cloud / cell size, m" }, "");
            if hero {
                num(ui, &mut l.pos_x, -30000.0..=30000.0, "Offset right, m", "");
                num(ui, &mut l.pos_z, -30000.0..=30000.0, "Offset away, m", "");
            } else {
                num(ui, &mut l.coverage, 0.0..=1.0, "Sky coverage", "");
                num(ui, &mut l.domain_km, 2.0..=80.0, "Tile size, km", "One tile is voxelized. A smaller tile gives finer clouds but more visible repetition.");
                ui.checkbox(&mut l.repeat, tr("Repeat to the horizon"));
            }
            if !layered && !cirrus {
                int(ui, &mut l.turrets, 1..=60, "Convective towers", "");
            }
            num(ui, &mut l.shear, 0.0..=6000.0, "Wind shear, m", "How far the top is shifted from the base.");
            num(ui, &mut l.wind_dir, 0.0..=360.0, "Wind direction, °", "");
            if !cirrus {
                ui.label(RichText::new(tr("Texture")).strong());
                num(ui, &mut l.billow_size, 20.0..=3000.0, "Billow size, m", "");
                num(ui, &mut l.billow_strength, 0.0..=1.5, "Billow strength", "How strongly the billows bulge out.");
                int(ui, &mut l.octaves, 1..=9, "Detail octaves", "Each octave adds billows half the size.");
                num(ui, &mut l.gain, 0.2..=0.85, "Fine detail weight", "");
                num(ui, &mut l.warp, 0.0..=1.5, "Turbulence", "Swirls the shape.");
                num(ui, &mut l.edge, 2.0..=300.0, "Edge softness, m", "");
                num(ui, &mut l.wisp, 0.0..=1.0, "Wispiness", "Share of ragged, evaporating edges.");
                num(ui, &mut l.base_rough, 0.0..=400.0, "Base roughness, m", "");
            }
            num(ui, &mut l.detail, 0.0..=1.0, "Edge micro-detail", "Erosion finer than a voxel, evaluated while rendering.");
            ui.label(RichText::new(tr("Physics")).strong());
            log(ui, &mut l.lwc, 0.001..=5.0, "Water content, g/m³", "Cumulus 0.3–1, thunderstorms 1–3, stratus 0.1–0.3, cirrus 0.01–0.05.");
            num(ui, &mut l.droplet, 5.0..=50.0, "Droplet diameter, µm", "Sets the Mie phase function and the density: small droplets make a cloud whiter and denser.");
            num(ui, &mut l.adiabatic, 0.0..=1.0, "Water increase with height", "1 is a nearly adiabatic profile with a more transparent base.");
            log(ui, &mut l.absorption, 0.0..=0.1, "Absorption (soot)", "0 is pure water. 0.001 already darkens a thick cloud noticeably.");
            int(ui, &mut l.voxels, 64..=3072, "Voxels along the longest side", "Memory and build time grow roughly as the square to the cube.");
        });

        section(ui, "Astronomy", true, |ui| {
            let k = &mut s.sky;
            combo(ui, "Earth model", &mut k.earth_model, cloud_render::earth::EarthModel::ALL, cloud_render::earth::EarthModel::label);
            ui.checkbox(&mut k.automatic, tr("Calculate from date, time and place"));
            if k.automatic {
                int(ui, &mut k.year, 1..=9999, "Year", "");
                int(ui, &mut k.month, 1..=12, "Month", "");
                int(ui, &mut k.day, 1..=31, "Day", "");
                num(ui, &mut k.hour, 0.0..=24.0, "Local hour", "");
                num(ui, &mut k.utc_offset, -14.0..=14.0, "UTC offset (hours)", "");
                num(ui, &mut k.latitude, -90.0..=90.0, "Latitude (°)", "");
                num(ui, &mut k.longitude, -180.0..=180.0, "Longitude (°)", "");
                num(ui, &mut k.observer_alt, -500.0..=90000.0, "Observer altitude (m)", "");
                ui.checkbox(&mut k.show_moon, tr("Show the Moon"));
                ui.checkbox(&mut k.show_stars, tr("Show stars"));
                ui.checkbox(&mut k.eclipses, tr("Solar eclipses"));
                num(ui, &mut k.time_lapse_hours, -720.0..=720.0, "Time-lapse over video (hours)", "");
            }
        });

        section(ui, "HDRI environment", false, |ui| {
            let e = &mut s.environment;
            ui.checkbox(&mut e.enabled, tr("Use HDRI"));
            ui.horizontal(|ui| {
                ui.label(tr("HDRI file"));
                if ui.button(tr("Choose file…")).clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(tr("HDRI images"), &["hdr", "exr", "png", "jpg", "jpeg", "tif", "tiff"])
                        .pick_file()
                    {
                        e.path = path.to_string_lossy().into_owned();
                        e.enabled = true;
                    }
                }
            });
            ui.label(if e.path.is_empty() { tr("No file selected") } else { e.path.as_str() });
            num(ui, &mut e.strength, 0.0..=10.0, "Brightness", "Linear radiance multiplier for the environment.");
            num(ui, &mut e.rotation, -180.0..=180.0, "Rotation, °", "Rotation of the panorama around the vertical axis.");
            ui.checkbox(&mut e.background, tr("Visible background"));
            ui.checkbox(&mut e.lighting, tr("Environment lighting"));
        });

        section(ui, "Sun", true, |ui| {
            let a = &mut s.sun;
            num(ui, &mut a.elevation, -8.0..=90.0, "Height above the horizon, °", "Below 6° it is sunset.");
            num(ui, &mut a.azimuth, -180.0..=360.0, "Azimuth, °", "0 is behind the cloud (backlight), 90 on the right, 180 behind the camera.");
            log(ui, &mut a.intensity, 0.01..=20.0, "Brightness", "");
            num(ui, &mut a.angular_diameter, 0.1..=10.0, "Angular diameter, °", "The real Sun is 0.533°. Larger means softer shadows.");
            ui.horizontal(|ui| {
                ui.color_edit_button_rgb(&mut a.color);
                ui.label(tr("Color above the atmosphere"));
            });
            ui.checkbox(&mut a.show_disk, tr("Show the disk"));
        });

        section(ui, "Atmosphere", false, |ui| {
            let a = &mut s.atmosphere;
            num(ui, &mut a.haze, 0.0..=20.0, "Haze (aerosol)", "1 is a clear day, 5 and above is murk.");
            num(ui, &mut a.haze_height, 0.1..=6.0, "Haze layer height, km", "");
            num(ui, &mut a.haze_g, 0.0..=0.95, "Haze directionality", "Higher values give a brighter glow around the Sun.");
            num(ui, &mut a.rayleigh, 0.0..=5.0, "Rayleigh scattering", "Blue of the sky and red of the sunset.");
            num(ui, &mut a.ozone, 0.0..=5.0, "Ozone", "Depth of blue at twilight.");
            num(ui, &mut a.multi_scatter, 0.0..=2.0, "Multiple scattering", "1 is physically correct.");
            ui.checkbox(&mut a.god_rays, tr("Light shafts and cloud shadows in haze"));
            int(ui, &mut a.steps, 8..=128, "Atmosphere steps", "");
        });

        section(ui, "Ground", false, |ui| {
            let g = &mut s.ground;
            combo(ui, "Surface", &mut g.kind, GroundKind::ALL, GroundKind::label);
            ui.checkbox(&mut g.terrain, tr("Real Earth terrain (SRTM15)"))
                .on_hover_text(tr("Real topography, oceans, lakes and rivers from SRTM15+V2.7 (0.1 degree grid). Off = smooth ellipsoid/geoid reference surface."));
            ui.horizontal(|ui| {
                ui.color_edit_button_rgb(&mut s.atmosphere.ground_albedo);
                ui.label(tr("Albedo")).on_hover_text(tr("Light reflected from the ground illuminates cloud bases."));
            });
            if g.kind == GroundKind::Land {
                num(ui, &mut g.variation, 0.0..=1.0, "Landscape variation", "");
            } else {
                num(ui, &mut g.wind, 0.0..=20.0, "Wind over water, m/s", "");
                num(ui, &mut g.waves, 0.0..=1.2, "Visible waves", "");
                ui.horizontal(|ui| {
                    ui.color_edit_button_rgb(&mut g.water_color);
                    ui.label(tr("Water body color"));
                });
            }
        });

        section(ui, "Camera", true, |ui| {
            let planet_mode = s.planet.enabled;
            let track_earth = s.planet.look_at_earth;
            let c = &mut s.camera;
            combo(ui, "Projection", &mut c.projection, Projection::ALL, Projection::label);
            if !planet_mode || !track_earth {
                num(ui, &mut c.yaw, -180.0..=180.0, "Yaw, °", "You can also drag the preview with the mouse.");
                num(ui, &mut c.pitch, -90.0..=90.0, "Pitch, °", "");
            }
            num(ui, &mut c.roll, -180.0..=180.0, "Roll, °", "");
            if c.projection == Projection::Perspective {
                num(ui, &mut c.fov, 5.0..=130.0, "Field of view, °", "");
            }
            if !planet_mode {
                num(ui, &mut c.alt, 2.0..=20000.0, "Camera altitude, m", "");
                num(ui, &mut c.x, -60000.0..=60000.0, "Position X, m", "");
                num(ui, &mut c.z, -60000.0..=60000.0, "Position Z, m", "More negative is farther from the cloud.");
            } else {
                ui.label(tr("Position is set in Planetary / orbital view."));
            }
            if c.projection == Projection::Perspective && !planet_mode {
                ui.checkbox(&mut c.dof, tr("Depth of field"));
                if c.dof {
                    num(ui, &mut c.focus_distance, 1.0..=100000.0, "Focus distance, m", "Distance to the sharp plane.");
                    num(ui, &mut c.aperture, 0.0..=1.0, "Aperture / bokeh", "Relative lens opening; the lens radius is scaled for cloud-scale scenes.");
                    int(ui, &mut c.bokeh_blades, 0..=16, "Bokeh blades (0 = circle)", "Three to sixteen blades make a polygonal aperture.");
                }
            }
        });

        section(ui, "Frame quality", true, |ui| {
            let q = &mut s.quality;
            ui.horizontal_wrapped(|ui| {
                for &(n, spp, b, v) in QUALITY_PRESETS {
                    let on = q.spp == spp && q.max_bounces == b && q.voxel_scale == v;
                    if ui.selectable_label(on, tr(n)).clicked() {
                        (q.spp, q.max_bounces, q.voxel_scale) = (spp, b, v);
                        q.diffuse_order = if spp >= 8192 { 0 } else { 24 };
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut q.width).range(16..=16384));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut q.height).range(16..=16384));
                egui::ComboBox::from_id_salt("res").selected_text(tr("Sizes")).width(110.0).show_ui(ui, |ui| {
                    for (n, w, h) in [
                        ("HD 1280×720", 1280, 720),
                        ("Full HD 1920×1080", 1920, 1080),
                        ("2K 2560×1440", 2560, 1440),
                        ("4K 3840×2160", 3840, 2160),
                        ("8K 7680×4320", 7680, 4320),
                        ("Square 2048×2048", 2048, 2048),
                        ("Portrait 1080×1920", 1080, 1920),
                        ("Panorama 4096×2048", 4096, 2048),
                    ] {
                        if ui.selectable_label(false, tr(n)).clicked() {
                            (q.width, q.height) = (w, h);
                        }
                    }
                });
            });
            ui.add(egui::Slider::new(&mut q.spp, 1..=65536).logarithmic(true).text(tr("Samples per pixel")))
                .on_hover_text(tr("Four times the samples halves the noise."));
            num(ui, &mut q.noise_threshold, 0.0..=20.0, "Noise threshold, % (0 = off)", "Converged areas stop rendering and time goes to noisy ones. Use 1–2% for a clean frame.");
            int(ui, &mut q.max_bounces, 1..=5000, "Max scattering events", "Light scatters hundreds of times in thick clouds; too few events darken them.");
            int(ui, &mut q.exact_orders, 0..=50, "Orders with exact Mie", "Matters for the silver lining and the glow around the Sun.");
            int(ui, &mut q.diffuse_order, 0..=200, "Diffuse mode from order", "Speeds up convergence with about 1% error. 0 means a full exact calculation.");
            num(ui, &mut q.voxel_scale, 0.25..=4.0, "Voxel multiplier", "Shape detail of all layers.");
            num(ui, &mut q.clamp, 0.0..=200.0, "Firefly clamp", "0 turns it off.");
            num(ui, &mut q.max_distance_km, 5.0..=400.0, "Cloud distance, km", "");
            num(ui, &mut q.time_limit_min, 0.0..=1440.0, "Time limit, min (0 = none)", "");
            combo(ui, "Render on", &mut q.device, Device::ALL, Device::label);
            let names = gpu::known_names().unwrap_or_default();
            // Settings from another computer may name a card that is not here: let the user change that.
            if q.device != Device::Cpu && (names.len() > 1 || !q.gpu.is_empty()) {
                let now = if q.gpu.is_empty() { tr("Fastest") } else { q.gpu.as_str() };
                let mut pick = q.gpu.clone();
                egui::ComboBox::from_label(tr("Graphics card")).width(200.0).selected_text(now).show_ui(ui, |ui| {
                    ui.selectable_value(&mut pick, String::new(), tr("Fastest"));
                    for n in names {
                        ui.selectable_value(&mut pick, n.clone(), n);
                    }
                });
                q.gpu = pick;
            }
            int(ui, &mut q.threads, 0..=256, "Threads (0 = all but one)", "");
            int(ui, &mut q.seed, 0..=9999, "Noise seed", "");
            ui.checkbox(&mut q.transparent, tr("Transparent background (PNG/EXR alpha)"));
        });

        let before = s.post.clone();
        section(ui, "Develop (no re-render)", true, |ui| {
            let p = &mut s.post;
            ui.checkbox(&mut p.auto_exposure, tr("Auto exposure"));
            num(ui, &mut p.ev, -6.0..=6.0, "Exposure compensation, EV", "");
            combo(ui, "Tone curve", &mut p.tonemap, ToneMap::ALL, ToneMap::label);
            num(ui, &mut p.contrast, 0.5..=2.0, "Contrast", "");
            num(ui, &mut p.saturation, 0.0..=2.0, "Saturation", "");
            num(ui, &mut p.temperature, -1.0..=1.0, "Warmth", "");
            num(ui, &mut p.tint, -1.0..=1.0, "Magenta / green", "");
            num(ui, &mut p.bloom, 0.0..=0.5, "Lens glow", "");
            num(ui, &mut p.bloom_radius, 0.2..=10.0, "Glow radius", "");
            num(ui, &mut p.vignette, 0.0..=1.0, "Vignette", "");
            num(ui, &mut p.grain, 0.0..=1.0, "Film grain", "");
            num(ui, &mut p.denoise, 0.0..=2.0, "Denoising", "Applied after rendering. 0 is the raw trace; 0.5–1 suits short renders.");
        });
        if before != s.post {
            self.dirty = true;
        }
        self.video_ui(ui);
        self.batch_ui(ui);
    }

    fn top_bar(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            let can_edit = self.batch_active.is_none() && !self.final_running();
            if ui.add_enabled(can_edit && self.history.can_undo(), egui::Button::new(tr("Undo"))).clicked() {
                self.undo();
            }
            if ui.add_enabled(can_edit && self.history.can_redo(), egui::Button::new(tr("Redo"))).clicked() {
                self.redo();
            }
            if let Some(f) = &self.film {
                if ui.button(RichText::new(tr("Stop")).strong()).clicked() {
                    f.state.stop();
                }
                return;
            }
            let run = self.running();
            if self.final_running() {
                if ui.button(RichText::new(tr("Stop")).strong()).clicked() {
                    if self.batch_active.is_some() {
                        self.stop_batch();
                    } else {
                        self.stop();
                    }
                }
            } else {
                let b = egui::Button::new(RichText::new(tr("Render")).strong().color(Color32::WHITE)).fill(Color32::from_rgb(30, 100, 180));
                if ui.add(b).on_hover_text(tr("Render the frame at full quality")).clicked() {
                    self.start(false, ctx);
                }
                let mut on = self.flight.is_some();
                let tip = tr("Fly with W A S D, Q and E (down and up), faster with Shift; drag the picture to look around. The light is computed approximately.");
                if ui.checkbox(&mut on, tr("Realtime")).on_hover_text(tip).changed() {
                    if on {
                        self.enter_realtime(ctx);
                    } else {
                        self.leave_realtime();
                    }
                }
                if on {
                    if self.s.planet.enabled {
                        ui.add(egui::Slider::new(&mut self.planet_speed, 0.01..=100000.0).logarithmic(true).max_decimals(3).text(tr("Flight speed, km/s")));
                    } else {
                        ui.add(egui::Slider::new(&mut self.speed, 5.0..=5000.0).logarithmic(true).max_decimals(0).text(tr("Flight speed, m/s")));
                    }
                    ui.separator();
                    ui.checkbox(&mut self.autosave, tr("Autosave"));
                    return;
                }
                ui.checkbox(&mut self.live, tr("Preview on changes"));
                if !self.live && ui.button(tr("Preview")).clicked() {
                    self.start(true, ctx);
                }
            }
            let ready = self.job.as_ref().is_some_and(|j| !j.preview && j.prog.pass.load(Relaxed) > 0);
            if ready && !run {
                ui.separator();
                ui.add(egui::DragValue::new(&mut self.more).range(1..=65536));
                if ui.button(tr("Add samples")).clicked() {
                    self.extend(self.more, ctx);
                }
            }
            if self.job.as_ref().is_some_and(|j| j.prog.pass.load(Relaxed) > 0) {
                ui.separator();
                if ui.button(tr("Save image…")).clicked() {
                    let mut d = rfd::FileDialog::new().set_file_name("cloud.png");
                    for (e, n) in post::FORMATS {
                        d = d.add_filter(tr(n), &[*e]);
                    }
                    if let Some(mut p) = d.save_file() {
                        // Linux dialogs do not add it.
                        if p.extension().is_none() {
                            p.set_extension("png");
                        }
                        self.save_to(vec![p], ctx);
                    }
                }
            }
            ui.checkbox(&mut self.autosave, tr("Autosave")).on_hover_text(tr("Finished and stopped partial frames are written as PNG and EXR to the renders folder next to the program, together with their settings (JSON)."));
            ui.separator();
            ui.checkbox(&mut self.fit, tr("Fit"));
            if !self.fit {
                ui.add(egui::Slider::new(&mut self.zoom, 0.1..=8.0).logarithmic(true).text(tr("Zoom")));
            }
        });
    }

    fn status(&mut self, ui: &mut Ui) {
        if let Some(f) = &self.film {
            let st = &f.state;
            let (i, n, first) = (st.frame.load(Relaxed), st.frames.load(Relaxed).max(1), st.first.load(Relaxed));
            let el = f.start.elapsed().as_secs_f32();
            let bar = if st.encoding.load(Relaxed) {
                trf("Encoding the video: frame {} of {}", &[&i, &n])
            } else {
                let left = if i > first { hms(el / (i - first) as f32 * (n - i) as f32) } else { "…".into() };
                trf("Video: frame {} of {}, elapsed {}, about {} left", &[&(i + 1).min(n), &n, &hms(el), &left])
            };
            ui.add(egui::ProgressBar::new(i as f32 / n as f32).text(bar));
            let p = st.now.lock().unwrap().clone();
            let t = if p.baking.load(Relaxed) {
                trf("Building clouds {}%", &[&(p.bake.load(Relaxed) / 10)])
            } else if !self.s.animation.fast && !st.encoding.load(Relaxed) {
                trf("{} / {} samples", &[&p.pass.load(Relaxed), &p.target.load(Relaxed)])
            } else {
                " ".into()
            };
            ui.label(t);
            let environment_error = p.environment_error.lock().unwrap().clone();
            if let Some(e) = environment_error {
                ui.colored_label(Color32::from_rgb(240, 170, 90), trf("Could not open the file: {}", &[&e]));
            }
        } else if let Some(f) = &self.flight {
            if let Some(b) = f.building() {
                ui.add(egui::ProgressBar::new(b).text(trf("Building clouds {}%", &[&(b * 100.0).round()])));
            } else {
                let t = self.shot.as_ref().map_or(" ".into(), |s| trf("Realtime: {}×{}, {} frames per second, {} passes", &[&s.w, &s.h, &s.fps.round(), &s.passes]));
                ui.label(t);
            }
            ui.label(match &self.shot {
                Some(Shot { environment_error: Some(e), .. }) => trf("Could not open the file: {}", &[&e]),
                Some(Shot { error: Some(e), .. }) => trf("The GPU is not used: {}", &[&e]),
                Some(Shot { card: Some((n, k)), .. }) => trf("CPU {}% + {} {}%", &[&((1.0 - k) * 100.0).round(), n, &(k * 100.0).round()]),
                _ => " ".into(),
            });
        } else if let Some(j) = &mut self.job {
            if j.done.load(Relaxed) && j.took.is_none() {
                j.took = Some(j.start.elapsed());
                self.dirty = true;
                if !j.preview {
                    // Edits made during a render must not erase the finished frame.
                    self.previewed = Some(self.s.clone());
                }
                if let Some(e) = j.failed.lock().unwrap().clone() {
                    self.msg = (trf("Render error: {}", &[&e]), true);
                }
            }
            let (pass, target) = (j.prog.pass.load(Relaxed), j.prog.target.load(Relaxed).max(1));
            let kind = if j.preview { tr("Preview") } else { tr("Render") };
            if let Some(t) = j.took {
                let mem = j.scene.lock().unwrap().as_ref().map_or(0.0, |s| s.vols.iter().map(|v| v.memory_mb()).sum::<f32>());
                ui.label(trf("{}: {} samples, {}, voxels {} MB", &[&kind, &pass, &hms(t.as_secs_f32()), &mem.round()]));
            } else if j.prog.baking.load(Relaxed) {
                let f = j.prog.bake.load(Relaxed) as f32 / 1000.0;
                ui.add(egui::ProgressBar::new(f).text(trf("{}: building clouds {}%", &[&kind, &(f * 100.0).round()])));
            } else {
                let rows = j.prog.rows.load(Relaxed) as f32 / j.film.h as f32;
                let f = ((pass as f32 + rows.min(1.0)) / target as f32).min(1.0);
                let done = f * target as f32 - j.first_pass as f32;
                let el = j.start.elapsed().as_secs_f32();
                let left = if done > 0.05 { hms(el / done * (target as f32 * (1.0 - f))) } else { "…".into() };
                let act = j.prog.active.load(Relaxed) / 10;
                ui.add(egui::ProgressBar::new(f).text(trf(
                    "{}: {} / {} samples, elapsed {}, up to {} left, {}% of the frame active",
                    &[&kind, &pass, &target, &hms(el), &left, &act],
                )));
            }
            if let Some(e) = j.prog.environment_error.lock().unwrap().clone() {
                ui.colored_label(Color32::from_rgb(240, 170, 90), trf("Could not open the file: {}", &[&e]));
            }
            let (c, g) = (j.prog.cpu_samples.load(Relaxed), j.prog.gpu_samples.load(Relaxed));
            let error = j.prog.gpu_error.lock().unwrap().clone();
            let red = error.is_some() && j.settings.quality.device == Device::Gpu;
            // Always one line, otherwise the picture would jump at every restart of the preview.
            let t = match error {
                Some(e) => trf("The GPU is not used: {}", &[&e]),
                None if g > 0 => {
                    let k = 100.0 / (c + g) as f32;
                    let name = j.prog.gpu_name.lock().unwrap().clone();
                    trf("CPU {}% + {} {}%", &[&(c as f32 * k).round(), &name, &(g as f32 * k).round()])
                }
                None => " ".into(),
            };
            ui.colored_label(if red { Color32::from_rgb(240, 110, 90) } else { ui.visuals().text_color() }, t);
        }
        if !self.msg.0.is_empty() {
            let c = if self.msg.1 { Color32::from_rgb(240, 110, 90) } else { ui.visuals().text_color() };
            ui.colored_label(c, &self.msg.0);
        }
    }
}

/// A frame larger than the graphics driver accepts is shown reduced by a whole factor.
fn fit_texture(img: egui::ColorImage, side: usize) -> egui::ColorImage {
    let [w, h] = img.size;
    let f = w.max(h).div_ceil(side.max(1)).max(1);
    if f == 1 {
        return img;
    }
    let size = [w.div_ceil(f), h.div_ceil(f)];
    let pixels = (0..size[0] * size[1])
        .map(|i| {
            let (x, y) = (i % size[0] * f, i / size[0] * f);
            let (mut sum, mut n) = ([0u32; 3], 0);
            for b in y..(y + f).min(h) {
                for c in &img.pixels[b * w + x..b * w + (x + f).min(w)] {
                    sum = [sum[0] + c.r() as u32, sum[1] + c.g() as u32, sum[2] + c.b() as u32];
                    n += 1;
                }
            }
            Color32::from_rgb((sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8)
        })
        .collect();
    egui::ColorImage { size, pixels }
}

/// Moves the camera right, up and forward by parts of `way`.
fn fly(c: &mut Camera, k: [f32; 3], way: f32) {
    let (ys, yc) = c.yaw.to_radians().sin_cos();
    let (ps, pc) = c.pitch.to_radians().sin_cos();
    c.x = (c.x + (k[0] * yc + k[2] * ys * pc) * way).clamp(-1e6, 1e6);
    c.z = (c.z + (-k[0] * ys + k[2] * yc * pc) * way).clamp(-1e6, 1e6);
    c.alt = (c.alt + (k[1] + k[2] * ps) * way).clamp(2.0, 20000.0);
}

fn hms(s: f32) -> String {
    let s = s.max(0.0) as u64;
    match s {
        0..=59 => trf("{} s", &[&s]),
        60..=3599 => trf("{} min {} s", &[&(s / 60), &(s % 60)]),
        _ => trf("{} h {} min", &[&(s / 3600), &(s % 3600 / 60)]),
    }
}

fn section(ui: &mut Ui, t: &'static str, open: bool, f: impl FnOnce(&mut Ui)) {
    egui::CollapsingHeader::new(RichText::new(tr(t)).size(15.0).strong()).id_salt(t).default_open(open).show(ui, f);
}
fn num(ui: &mut Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, t: &'static str, tip: &'static str) {
    let w = ui.add(egui::Slider::new(v, r).text(tr(t)).max_decimals(3));
    if !tip.is_empty() {
        w.on_hover_text(tr(tip));
    }
}
fn log(ui: &mut Ui, v: &mut f32, r: std::ops::RangeInclusive<f32>, t: &'static str, tip: &'static str) {
    let w = ui.add(egui::Slider::new(v, r).logarithmic(true).smallest_positive(1e-5).text(tr(t)).max_decimals(5));
    if !tip.is_empty() {
        w.on_hover_text(tr(tip));
    }
}
fn int(ui: &mut Ui, v: &mut u32, r: std::ops::RangeInclusive<u32>, t: &'static str, tip: &'static str) {
    let w = ui.add(egui::Slider::new(v, r).text(tr(t)));
    if !tip.is_empty() {
        w.on_hover_text(tr(tip));
    }
}
fn combo<T: Copy + PartialEq>(ui: &mut Ui, t: &'static str, v: &mut T, all: &[T], name: fn(T) -> &'static str) {
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt(t).width(200.0).selected_text(tr(name(*v))).show_ui(ui, |ui| {
            for x in all {
                ui.selectable_value(v, *x, tr(name(*x)));
            }
        });
        ui.label(tr(t));
    });
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        if let Some(m) = self.saved.lock().unwrap().take() {
            self.msg = m;
        }
        if !ctx.wants_keyboard_input() && self.batch_active.is_none() {
            let (undo, redo) = ctx.input(|i| {
                let command = i.modifiers.command;
                (
                    command && i.key_pressed(egui::Key::Z) && !i.modifiers.shift,
                    command && ((i.key_pressed(egui::Key::Z) && i.modifiers.shift) || i.key_pressed(egui::Key::Y)),
                )
            });
            if undo {
                self.undo();
            } else if redo {
                self.redo();
            }
        }
        self.realtime(ctx);
        self.watch_video(ctx);
        while let Ok(message) = self.rx.try_recv() {
            self.busy = false;
            match message {
                DevelopMessage::Ready(mut d) => {
                    // Do not show the result of a cancelled render over the new one.
                    if self.flight.is_none() && self.film.is_none() && self.job.as_ref().is_some_and(|j| j.id == d.job) {
                        let img = std::mem::take(&mut d.img);
                        self.tex = Some(ctx.load_texture("frame", img, egui::TextureOptions::LINEAR));
                        self.shown = Some(d);
                    }
                }
                DevelopMessage::Failed { job, error } => {
                    if self.job.as_ref().is_some_and(|j| j.id == job) {
                        self.dirty = false;
                        self.msg = (trf("Render error: {}", &[&error]), true);
                    }
                }
            }
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.add_space(4.0);
            self.top_bar(ui, ctx);
            ui.add_space(4.0);
        });
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.add_space(3.0);
            self.status(ui);
            ui.add_space(3.0);
        });
        egui::SidePanel::left("settings").default_width(430.0).width_range(340.0..=640.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| self.settings_ui(ui));
        });
        egui::CentralPanel::default().frame(egui::Frame::new().fill(Color32::from_gray(18))).show(ctx, |ui| {
            let room = ui.available_size() * ctx.pixels_per_point();
            self.place = [room.x.max(16.0) as usize, room.y.max(16.0) as usize];
            let Some(t) = &self.tex else {
                ui.centered_and_justified(|ui| ui.label(tr("Building the preview…")));
                return;
            };
            let size = t.size_vec2();
            let preview = self.shown.as_ref().is_some_and(|d| d.preview);
            let free = self.flight.is_some();
            let resp = if self.fit || preview || free {
                let k = (ui.available_size() / size).min_elem();
                ui.centered_and_justified(|ui| {
                    ui.add(egui::Image::new((t.id(), size * k)).fit_to_exact_size(size * k).sense(egui::Sense::drag()))
                })
                .inner
            } else {
                let k = self.zoom / ctx.pixels_per_point();
                egui::ScrollArea::both().auto_shrink(false).show(ui, |ui| ui.image((t.id(), size * k))).inner
            };
            if (preview || free) && resp.dragged() && !self.final_running() && self.film.is_none() {
                self.play = None;
                let angle = match self.s.camera.projection {
                    Projection::Perspective => self.s.camera.fov,
                    Projection::Fisheye => 180.0,
                    Projection::Panorama => 360.0,
                };
                let k = angle / resp.rect.width().max(1.0);
                let c = &mut self.s.camera;
                let d = resp.drag_delta() * k;
                c.yaw = (c.yaw - d.x + 180.0).rem_euclid(360.0) - 180.0;
                c.pitch = (c.pitch + d.y).clamp(-90.0, 90.0);
                if self.s.planet.enabled {
                    self.s.planet.look_at_earth = false;
                }
            }
        });

        // Live preview: restarts after a short pause in changes. Developing does not affect it.
        let mut cmp = self.s.clone();
        if let Some(p) = &self.previewed {
            cmp.post = p.post.clone();
            cmp.animation = p.animation.clone();
            for (a, b) in [(&mut cmp.quality, &p.quality)] {
                // Parameters that do not change how the preview looks.
                (a.spp, a.noise_threshold, a.time_limit_min, a.threads, a.voxel_scale, a.seed) =
                    (b.spp, b.noise_threshold, b.time_limit_min, b.threads, b.voxel_scale, b.seed);
                (a.device, a.gpu) = (b.device, b.gpu.clone());
            }
        }
        let stale = self.previewed.as_ref() != Some(&cmp);
        // A frame that finished a moment ago is not processed yet: a preview must not replace it unsaved.
        let pending = self.job.as_ref().is_some_and(|j| !j.preview && j.took.is_none());
        if self.live && !pending && stale && self.flight.is_none() && self.film.is_none() && self.batch_active.is_none() {
            let quiet = self.changed_at.elapsed() > Duration::from_millis(250);
            if self.previewed.is_none() || quiet {
                self.start(true, ctx);
                self.changed_at = Instant::now();
            }
            ctx.request_repaint_after(Duration::from_millis(60));
        }

        let every = self.shown.as_ref().map_or(0.3, |d| (d.took.as_secs_f32() * 8.0).clamp(0.3, 20.0));
        if self.flight.is_none() && self.film.is_none() && (self.dirty || self.running() && self.last_dev.elapsed().as_secs_f32() > every) {
            self.develop(ctx);
        }
        if self.flight.is_some() || self.film.is_some() {
            // Developing is part of every frame there.
            self.dirty = false;
        }
        if self.running() || self.busy || self.dirty {
            ctx.request_repaint_after(Duration::from_millis(150));
        }

        self.watch_batch(ctx);
        self.record_settings();
        self.autosave_frame(ctx);
    }

    /// Closing the window in the middle of a render keeps what is done, and files are written to the end.
    fn on_exit(&mut self, _: Option<&eframe::glow::Context>) {
        let ctx = egui::Context::default();
        let final_job = self.final_running();
        self.stop();
        self.flight = None;
        if let Some(f) = &self.film {
            f.state.stop();
            let t = Instant::now();
            while f.done.lock().unwrap().is_none() && t.elapsed() < Duration::from_secs(60) {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        let t = Instant::now();
        while final_job && self.running() && t.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(20));
        }
        self.autosave_frame(&ctx);
        let t = Instant::now();
        while self.saving.load(Relaxed) > 0 && t.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// The default font has no CJK glyphs. Each language puts its own variant first,
/// because the same code points are drawn differently in Chinese and Japanese.
fn set_fonts(ctx: &egui::Context) {
    const SC: &[u8] = include_bytes!("../../assets/fonts/NotoSansSC-subset.otf");
    const JP: &[u8] = include_bytes!("../../assets/fonts/NotoSansJP-subset.otf");
    const KR: &[u8] = include_bytes!("../../assets/fonts/NotoSansKR-subset.otf");
    let mut order = [("sc", SC), ("jp", JP), ("kr", KR)];
    match i18n::LANGS[i18n::current()].code {
        "ja" => order.swap(0, 1),
        "ko" => order.swap(0, 2),
        _ => {}
    }
    let mut f = egui::FontDefinitions::default();
    for (name, data) in order {
        f.font_data.insert(name.into(), Arc::new(egui::FontData::from_static(data)));
        for list in f.families.values_mut() {
            list.push(name.into());
        }
    }
    ctx.set_fonts(f);
}

fn main() -> eframe::Result {
    i18n::load();
    // Asking the drivers may take a while, so it happens in the background.
    std::thread::spawn(gpu::names);
    let o = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1440.0, 900.0]).with_min_inner_size([900.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Cloud Render",
        o,
        Box::new(|cc| {
            set_fonts(&cc.egui_ctx);
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            cc.egui_ctx.style_mut(|s| s.spacing.slider_width = 150.0);
            Ok(Box::new(App::new()))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_frames_fit_the_texture_limit() {
        let img = |w: usize, h: usize| egui::ColorImage {
            size: [w, h],
            pixels: (0..w * h).map(|i| if i % w % 2 == 0 { Color32::BLACK } else { Color32::from_rgb(200, 100, 50) }).collect(),
        };
        assert_eq!(fit_texture(img(64, 32), 64).size, [64, 32]);
        let s = fit_texture(img(130, 40), 65);
        assert_eq!((s.size, s.pixels.len()), ([65, 20], 1300));
        assert!(s.pixels.iter().all(|c| *c == Color32::from_rgb(100, 50, 25)));
        // Sizes that do not divide evenly keep their last row and column.
        assert_eq!(fit_texture(img(101, 33), 40).size, [34, 11]);
    }

    #[test]
    fn develop_panics_become_error_messages() {
        let result = catch_panic(|| -> () { panic!("develop test") });
        assert_eq!(result.unwrap_err(), "develop test");
    }

    #[test]
    fn partial_render_has_samples_before_the_first_full_pass() {
        let p = Progress::default();
        assert!(!has_render_samples(&p));
        p.cpu_samples.store(1, Relaxed);
        assert!(has_render_samples(&p));
    }

    #[test]
    fn preview_preserves_extreme_aspect_ratios() {
        assert_eq!(preview_dimensions(1920, 1080), (480, 270));
        assert_eq!(preview_dimensions(32768, 1), (480, 1));
        assert_eq!(preview_dimensions(1, 32768), (1, 480));
        assert_eq!(preview_dimensions(320, 200), (320, 200));
    }

    #[test]
    fn flying() {
        let mut c = Camera { x: 0.0, z: 0.0, alt: 1000.0, yaw: 0.0, pitch: 0.0, ..Default::default() };
        fly(&mut c, [0.0, 0.0, 1.0], 100.0);
        assert_eq!((c.x, c.alt, c.z), (0.0, 1000.0, 100.0));
        c.yaw = 90.0;
        fly(&mut c, [0.0, 1.0, 1.0], 100.0);
        assert!((c.x - 100.0).abs() < 0.01 && c.alt == 1100.0);
        // Right of someone looking along X is back along Z.
        fly(&mut c, [1.0, 0.0, 0.0], 100.0);
        assert!((c.z - 0.0).abs() < 0.01);
        fly(&mut c, [0.0, -1.0, 0.0], 5000.0);
        assert_eq!(c.alt, 2.0);
    }

    #[test]
    fn durations() {
        i18n::set(0);
        assert_eq!([hms(-3.0), hms(59.9), hms(60.0), hms(3725.0)], ["0 s", "59 s", "1 min 0 s", "1 h 2 min"]);
    }

    #[test]
    fn at_least_one_thread() {
        assert!(threads(0) >= 1);
        assert_eq!(threads(5), 5);
    }
}
