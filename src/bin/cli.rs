//! Command-line version: rendering without a window (servers, batch jobs).
use cloud_render::{gpu, post, render::*, settings::*, video};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const HELP: &str = "\
CloudRenderCli - renders a frame or a video of clouds

  CloudRenderCli [options]

  --preset NAME       ready-made scene (see --list)
  --settings FILE     JSON settings (saved from the program window)
  --out FILE          result: .png .jpg .tiff .exr .hdr (default cloud.png)
  --size WxH          resolution, for example 3840x2160
  --spp N             samples per pixel
  --voxels K          voxel detail multiplier
  --noise P           noise threshold, % (adaptive sampling)
  --denoise S         denoising strength, 0-2
  --threads N         number of threads (0 = all)
  --device D          both (default), cpu or gpu
  --gpu NAME          part of the GPU name (default: the fastest one)
  --gpus              list the GPUs
  --set path=value    any setting: --set sun.elevation=12 --set layers.0.lwc=0.8
  --video FILE.mp4    make a video instead of a picture
  --seconds N         its length (default 10)
  --fps N             frames per second (default 24)
  --method M          fast (ray marching, default) or exact (path tracing, as for pictures)
  --passes N          passes per frame of the fast method (default 8)
  --orbit DEG         flight around the cloud
  --sun-move DEG      change of the height of the Sun
  --wind M/S          speed of the clouds; its direction is animation.drift_dir
                      A stopped video continues when the same command is run again.
  --dump FILE         write the resulting settings to JSON and exit
  --list              list the scenes
  --version           print the version
";

fn set(v: &mut serde_json::Value, kv: &str) -> Result<(), String> {
    let (path, val) = kv.split_once('=').ok_or("--set expects path=value")?;
    let ptr = format!("/{}", path.replace('.', "/"));
    let slot = v.pointer_mut(&ptr).ok_or(format!("no such setting: {path}"))?;
    let text = slot.is_string();
    *slot = match serde_json::from_str(val) {
        // A name such as 1060 is still text.
        Ok(v) if !text || matches!(v, serde_json::Value::String(_)) => v,
        _ => val.into(),
    };
    Ok(())
}

fn run() -> Result<(), String> {
    let mut a = std::env::args().skip(1);
    let mut s = Settings::default();
    let mut out = "cloud.png".to_string();
    let (mut sets, mut dump, mut film) = (vec![], None, None);
    while let Some(k) = a.next() {
        if k == "--help" || k == "-h" {
            print!("{HELP}");
            return Ok(());
        }
        if k == "--version" || k == "-V" {
            println!("cloud-renderer {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        if k == "--gpus" {
            for n in gpu::names() {
                println!("{n}");
            }
            return Ok(());
        }
        if k == "--list" {
            for (n, t, _) in presets() {
                println!("{n:12} {t}");
            }
            return Ok(());
        }
        let v = a.next().ok_or(format!("option {k} needs a value"))?;
        let bad = |_| format!("invalid value for {k}: {v}");
        match k.as_str() {
            "--preset" => {
                s = presets().into_iter().find(|p| p.0 == v).ok_or(format!("no such scene: {v} (see --list)"))?.2
            }
            "--settings" => {
                let t = std::fs::read_to_string(&v).map_err(|e| format!("{v}: {e}"))?;
                s = Settings::parse(&t).map_err(|e| format!("{v}: {e}"))?;
            }
            "--out" => out = v,
            "--size" => {
                let (w, h) = v.split_once(['x', 'X']).ok_or("--size expects WxH")?;
                sets.push(format!("quality.width={w}"));
                sets.push(format!("quality.height={h}"));
            }
            "--spp" => sets.push(format!("quality.spp={}", v.parse::<u32>().map_err(|e| bad(e.to_string()))?)),
            "--voxels" => sets.push(format!("quality.voxel_scale={v}")),
            "--noise" => sets.push(format!("quality.noise_threshold={v}")),
            "--denoise" => sets.push(format!("post.denoise={v}")),
            "--threads" => sets.push(format!("quality.threads={v}")),
            "--device" => sets.push(format!("quality.device={}", match v.to_lowercase().as_str() {
                "both" => "Both",
                "cpu" => "Cpu",
                "gpu" => "Gpu",
                _ => return Err(bad(String::new())),
            })),
            "--gpu" => sets.push(format!("quality.gpu=\"{}\"", v.replace(['"', '\\'], ""))),
            "--set" => sets.push(v),
            "--video" => film = Some(v),
            "--seconds" => sets.push(format!("animation.seconds={v}")),
            "--fps" => sets.push(format!("animation.fps={v}")),
            "--passes" => sets.push(format!("animation.passes={v}")),
            "--orbit" => sets.push(format!("animation.orbit={v}")),
            "--sun-move" => sets.push(format!("animation.sun_move={v}")),
            "--wind" => sets.push(format!("animation.drift={v}")),
            "--method" => sets.push(format!("animation.fast={}", match v.to_lowercase().as_str() {
                "fast" => true,
                "exact" => false,
                _ => return Err(bad(String::new())),
            })),
            "--dump" => dump = Some(v),
            _ => return Err(format!("unknown option {k}\n\n{HELP}")),
        }
    }
    let mut j = serde_json::to_value(&s).unwrap();
    for kv in &sets {
        set(&mut j, kv)?;
    }
    let mut s: Settings = serde_json::from_value(j).map_err(|e| e.to_string())?;
    if !(1..=32768).contains(&s.quality.width) || !(1..=32768).contains(&s.quality.height) {
        return Err("width and height must be from 1 to 32768".into());
    }
    s.sanitize();
    if let Some(f) = dump {
        return std::fs::write(&f, serde_json::to_string_pretty(&s).unwrap()).map_err(|e| e.to_string());
    }
    if let Some(f) = film {
        return make_video(&s, Path::new(&f));
    }
    let q = &s.quality;
    // A single frame is held in RAM as Px (28 bytes) plus several full-size
    // copies for the snapshot and denoising. Refuse absurd areas up front
    // instead of dying in the allocator after building the clouds.
    if (q.width as u64) * (q.height as u64) > 100_000_000 {
        return Err(format!(
            "frame {}x{} is too large ({} megapixels, limit 100)",
            q.width,
            q.height,
            (q.width as u64 * q.height as u64) / 1_000_000
        )
        .into());
    }
    // Better now than after hours of rendering.
    post::check_path(Path::new(&out))?;
    rayon::ThreadPoolBuilder::new().num_threads(q.threads as usize).build_global().map_err(|e| e.to_string())?;
    let p = Progress::default();
    let t0 = Instant::now();
    eprintln!("Building clouds...");
    let sc = Scene::build(&s, &mut Cache::default(), &p).ok_or("cancelled")?;
    if let Some(e) = &*p.environment_error.lock().unwrap() {
        eprintln!("The HDRI is not used: {e}");
    }
    eprintln!(
        "Built in {:.1} s, memory {:.0} MB",
        t0.elapsed().as_secs_f32(),
        // Sum over an empty iterator is -0.0 in std, which would print "-0".
        sc.vols.iter().map(|v| v.memory_mb()).sum::<f32>().max(0.0)
    );
    let film = Film::new(q.width as usize, q.height as usize);
    let t1 = Instant::now();
    let took = std::thread::scope(|sp| {
        let job = sp.spawn(|| {
            render(&sc, &film, &p, q.spp);
            t1.elapsed()
        });
        // `is_finished` is also true after a panic, so an internal error cannot hang the program.
        while !job.is_finished() {
            std::thread::park_timeout(Duration::from_millis(200));
            let f = p.pass.load(Ordering::Relaxed) as f32
                + p.rows.load(Ordering::Relaxed) as f32 / q.height as f32;
            let f = (f / q.spp as f32).min(1.0);
            let el = t1.elapsed().as_secs_f32();
            eprint!(
                "\r{:5.1}%  elapsed {:.0} s, left ~{:.0} s, active tiles {}%   ",
                f * 100.0,
                el,
                el / f.max(1e-4) * (1.0 - f),
                p.active.load(Ordering::Relaxed) / 10
            );
        }
        eprintln!();
        job.join()
    });
    let took = took.map_err(|_| "the render failed")?.as_secs_f64();
    let (c, g) = (p.cpu_samples.load(Ordering::Relaxed) as f64, p.gpu_samples.load(Ordering::Relaxed) as f64);
    eprintln!("Render: {took:.1} s, {:.3} million samples/s", (c + g) * 1e-6 / took.max(1e-3));
    if let Some(e) = &*p.gpu_error.lock().unwrap() {
        eprintln!("The GPU is not used: {e}");
    }
    if g > 0.0 {
        let ((at, busy), made) = (*p.gpu_joined.lock().unwrap(), *p.gpu_compiled.lock().unwrap());
        eprintln!("GPU: shader compiled in {made:.1} s, joined after {at:.1} s, computed for {busy:.1} s since");
        eprintln!("CPU {:.0}%, {} {:.0}%", 100.0 * c / (c + g), p.gpu_name.lock().unwrap(), 100.0 * g / (c + g));
    }
    let h = post::denoise(&film.snapshot(), s.post.denoise);
    post::save(&h, &s.post, q.transparent, Path::new(&out))?;
    println!("Saved: {out}");
    Ok(())
}

fn make_video(s: &Settings, path: &Path) -> Result<(), String> {
    video::check(s, path)?;
    rayon::ThreadPoolBuilder::new().num_threads(s.quality.threads as usize).build_global().map_err(|e| e.to_string())?;
    let st = video::State::default();
    let t = Instant::now();
    let r = std::thread::scope(|sp| {
        let job = sp.spawn(|| video::make(s, path, &st));
        while !job.is_finished() {
            std::thread::park_timeout(Duration::from_millis(200));
            let (i, n, first) =
                (st.frame.load(Ordering::Relaxed), st.frames.load(Ordering::Relaxed), st.first.load(Ordering::Relaxed));
            let el = t.elapsed().as_secs_f32();
            if st.encoding.load(Ordering::Relaxed) {
                eprint!("\rEncoding: frame {i} of {n}                                   ");
            } else if i > first {
                eprint!("\rFrame {i} of {n}, elapsed {el:.0} s, left ~{:.0} s   ", el / (i - first) as f32 * (n - i) as f32);
            } else {
                eprint!("\rFrame {i} of {n}, elapsed {el:.0} s   ");
            }
        }
        eprintln!();
        job.join()
    });
    r.map_err(|_| "the render failed")??;
    let environment_error = st.now.lock().unwrap().environment_error.lock().unwrap().clone();
    if let Some(e) = environment_error {
        eprintln!("The HDRI is not used: {e}");
    }
    let (n, first) = (s.frames(), st.first.load(Ordering::Relaxed));
    let el = t.elapsed().as_secs_f32();
    eprintln!("Video: {} frames in {el:.1} s, {:.2} s per frame", n - first, el / (n - first).max(1) as f32);
    println!("Saved: {}", path.display());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
