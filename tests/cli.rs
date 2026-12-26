//! The command-line program as the user runs it.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A folder of its own for every test, removed at the end.
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("cloud_render_cli_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cli(dir: &Path, args: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_CloudRenderCli")).current_dir(dir).args(args.split_whitespace()).output().unwrap()
}
fn ok(dir: &Path, args: &str) -> String {
    let o = cli(dir, args);
    assert!(o.status.success(), "{args}: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap() + &String::from_utf8_lossy(&o.stderr)
}
/// The error message of a command that must fail.
fn fails(dir: &Path, args: &str) -> String {
    let o = cli(dir, args);
    assert_eq!(o.status.code(), Some(1), "{args}");
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(e.contains("Error: "), "{args}: {e}");
    e
}
const QUICK: &str = "--size 32x20 --spp 4 --voxels 0.1 --device cpu --threads 2";

#[test]
fn information() {
    let d = Dir::new("info");
    let help = ok(&d.0, "--help");
    for o in ["--preset", "--settings", "--out", "--size", "--device", "--gpus", "--set", "--dump", "--version", "--video", "--seconds", "--fps", "--method", "--passes", "--orbit", "--sun-move", "--wind"] {
        assert!(help.contains(o), "{o} is not documented");
    }
    assert!(ok(&d.0, "--version").contains(env!("CARGO_PKG_VERSION")));
    let list = ok(&d.0, "--list");
    for (name, title, _) in cloud_render::settings::presets() {
        assert!(list.contains(name) && list.contains(title));
    }
    ok(&d.0, "--gpus");
}

#[test]
fn every_scene_renders() {
    let d = Dir::new("scenes");
    for (name, _, _) in cloud_render::settings::presets() {
        let t = ok(&d.0, &format!("--preset {name} {QUICK} --out {name}.png"));
        assert!(t.contains("Render: ") && t.contains(&format!("Saved: {name}.png")), "{t}");
        let i = image::open(d.0.join(format!("{name}.png"))).unwrap().to_rgb32f();
        assert_eq!(i.dimensions(), (32, 20));
        let mean = i.iter().sum::<f32>() / i.len() as f32;
        assert!((0.1..0.95).contains(&mean), "{name}: brightness {mean}");
        let spread = i.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / i.len() as f32;
        assert!(spread > 1e-4, "{name}: an empty picture");
    }
}

#[test]
fn all_formats() {
    let d = Dir::new("formats");
    for e in ["png", "jpg", "tiff", "exr", "hdr"] {
        ok(&d.0, &format!("{QUICK} --out a.{e}"));
        assert_eq!(image::image_dimensions(d.0.join(format!("a.{e}"))).unwrap(), (32, 20));
    }
    ok(&d.0, &format!("{QUICK} --set quality.transparent=true --out t.png"));
    let i = image::open(d.0.join("t.png")).unwrap();
    assert!(i.color().has_alpha());
    let i = i.to_rgba16();
    assert!(i.pixels().any(|p| p.0[3] == 0) && i.pixels().any(|p| p.0[3] == 65535));
}

/// The same command gives the same picture, and saved settings repeat it.
#[test]
fn settings_file_repeats_the_frame() {
    let d = Dir::new("repeat");
    let args = format!("--preset silver {QUICK} --set sun.elevation=12 --set layers.0.lwc=0.8 --set post.tonemap=Aces");
    ok(&d.0, &format!("{args} --dump s.json"));
    assert!(!d.0.join("cloud.png").exists(), "--dump must not render");
    let s = cloud_render::settings::Settings::parse(&std::fs::read_to_string(d.0.join("s.json")).unwrap()).unwrap();
    assert_eq!((s.sun.elevation, s.layers[0].lwc, s.quality.width), (12.0, 0.8, 32));
    ok(&d.0, &format!("{args} --out a.png"));
    ok(&d.0, "--settings s.json --out b.png");
    let [a, b] = ["a.png", "b.png"].map(|f| image::open(d.0.join(f)).unwrap().to_rgb32f());
    assert!(a.iter().zip(b.iter()).all(|(a, b)| (a - b).abs() < 1e-3));
}

#[test]
fn set_keeps_text_and_numbers_apart() {
    let d = Dir::new("set");
    ok(&d.0, "--set quality.gpu=1060 --dump a.json");
    ok(&d.0, "--gpu RTX --set quality.time_limit_min=2 --device GPU --dump b.json");
    let read = |f| cloud_render::settings::Settings::parse(&std::fs::read_to_string(d.0.join(f)).unwrap()).unwrap().quality;
    assert_eq!(read("a.json").gpu, "1060");
    let q = read("b.json");
    assert_eq!((q.gpu.as_str(), q.time_limit_min, q.device), ("RTX", 2.0, cloud_render::settings::Device::Gpu));
}

#[test]
fn mistakes_are_explained() {
    let d = Dir::new("errors");
    std::fs::write(d.0.join("bad.json"), "{ not json").unwrap();
    for (args, text) in [
        ("--preset nothing", "no such scene"),
        ("--settings missing.json", "missing.json"),
        ("--settings bad.json", "bad.json"),
        ("--frobnicate 1", "unknown option"),
        ("--spp", "needs a value"),
        ("--spp many", "invalid value for --spp"),
        ("--device toaster", "invalid value for --device"),
        ("--size 100", "WxH"),
        ("--size 0x10", "width and height"),
        ("--size 99999x10", "width and height"),
        ("--set sun.elevation", "path=value"),
        ("--set sun.color.9=1", "no such setting"),
        ("--set sun.elevation=high", "invalid type"),
        ("--set layers.0.kind=Tornado", "unknown variant"),
    ] {
        let e = fails(&d.0, args);
        assert!(e.contains(text), "{args}: {e}");
    }
}

/// A frame that cannot be saved must be refused at once, not after hours of work.
#[test]
fn unwritable_result_is_refused_before_rendering() {
    let d = Dir::new("refuse");
    for out in ["a.bmp", "picture", "no/such/folder/a.png"] {
        let e = fails(&d.0, &format!("--spp 1000000 --size 4000x4000 --out {out}"));
        assert!(!e.contains("Building"), "{out}: {e}");
    }
}

#[test]
fn unknown_card_does_not_stop_the_render() {
    let d = Dir::new("card");
    let t = ok(&d.0, "--size 32x20 --spp 4 --voxels 0.1 --device gpu --gpu nonexistent --out a.png");
    assert!(t.contains("The GPU is not used") && d.0.join("a.png").exists(), "{t}");
}

#[test]
fn videos() {
    let d = Dir::new("video");
    let all = "--seconds 0.5 --fps 8 --orbit 30 --sun-move -5 --wind 50 --video";
    for m in ["fast", "exact"] {
        let t = ok(&d.0, &format!("{QUICK} --method {m} --passes 2 {all} {m}.mp4"));
        assert!(t.contains("Video: 4 frames") && t.contains(&format!("Saved: {m}.mp4")), "{t}");
        let f = std::fs::read(d.0.join(format!("{m}.mp4"))).unwrap();
        assert!(&f[4..8] == b"ftyp" && f.windows(4).any(|w| w == b"moov"));
        // Nothing else is left.
        assert!(!d.0.join(format!("{m}.mp4.frames")).exists());
    }
    assert!(fails(&d.0, &format!("{QUICK} --video a.avi")).contains(".mp4"));
    assert!(fails(&d.0, &format!("{QUICK} --method slow --video a.mp4")).contains("--method"));
    assert!(fails(&d.0, "--size 7680x4320 --video a.mp4").contains("3840x2160"));
}
