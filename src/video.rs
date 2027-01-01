//! Video: renders the frames of an animation and encodes them to MP4 (H.264).
//! Frames are first written as PNG next to the video, so that hours of work survive a stop or a power cut:
//! making the same video again continues from the last frame.
use crate::live::{self, Live, Sum};
use crate::post;
use crate::render::{render, Cache, Film, Hdr, Progress, Scene};
use crate::rng::Rng;
use crate::settings::{Device, Settings};
use glam::Vec3;
use openh264::encoder::*;
use openh264::formats::YUVBuffer;
use openh264::OpenH264API;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// State of the work visible from outside.
#[derive(Default)]
pub struct State {
    pub cancel: AtomicBool,
    pub frame: AtomicU32,
    pub frames: AtomicU32,
    /// Frames that were ready from the last time.
    pub first: AtomicU32,
    pub encoding: AtomicBool,
    /// The render of the current frame.
    pub now: Mutex<Arc<Progress>>,
    /// The last finished frame, 8-bit RGB.
    pub picture: Mutex<Option<(usize, usize, Vec<u8>)>>,
}
impl State {
    pub fn stop(&self) {
        self.cancel.store(true, Relaxed);
        let p = self.now.lock().unwrap();
        p.discard.store(true, Relaxed);
        p.cancel.store(true, Relaxed);
    }
}

/// Contents of `progress.json` in the folder with the frames.
#[derive(Serialize, Deserialize)]
struct Saved {
    version: String,
    settings: Settings,
    done: u32,
    exposure: f32,
}

/// Whether a video can be written there with this size. Asked before a long render.
pub fn check(s: &Settings, path: &Path) -> Result<(), String> {
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")) {
        return Err("the video file must end in .mp4".into());
    }
    match path.parent() {
        Some(d) if !d.as_os_str().is_empty() && !d.is_dir() => return Err(format!("no such folder: {}", d.display())),
        _ if path.is_dir() => return Err(format!("{} is a folder", path.display())),
        _ => {}
    }
    let (w, h) = (s.quality.width, s.quality.height);
    if w.min(h) < 16 || w.max(h) > 3840 || w.min(h) > 2160 {
        return Err(format!("the frame size of a video must be from 16x16 to 3840x2160, not {w}x{h}"));
    }
    // The MP4 duration is stored as u32 ticks (512 per frame). More than
    // 8,000,000 frames would overflow it, so refuse such videos up front.
    if s.frames() > 8_000_000 {
        return Err(format!(
            "the video is too long: {} frames (limit 8000000)",
            s.frames()
        ));
    }
    Ok(())
}

/// The folder where the frames of a video wait for encoding.
pub fn frames_dir(path: &Path) -> PathBuf {
    let mut n = path.as_os_str().to_owned();
    n.push(".frames");
    n.into()
}

/// Settings that change the picture: the video may be continued on other hardware.
fn essence(s: &Settings) -> Settings {
    let mut s = s.clone();
    let q = &mut s.quality;
    (q.device, q.gpu, q.threads) = (Device::Both, String::new(), 0);
    s.animation.keep_frames = false;
    s
}

/// Renders and encodes the whole video. Returns `false` if it was stopped; the frames stay for the next time.
pub fn make(s: &Settings, path: &Path, st: &State) -> Result<bool, String> {
    check(s, path)?;
    let mut s = s.clone();
    // Video has no transparency.
    s.quality.transparent = false;
    let dir = frames_dir(path);
    let note = dir.join("progress.json");
    let n = s.frames();
    st.frames.store(n, Relaxed);
    let old = std::fs::read_to_string(&note).ok().and_then(|t| serde_json::from_str::<Saved>(&t).ok());
    let old = old.filter(|o| o.version == env!("CARGO_PKG_VERSION") && essence(&o.settings) == essence(&s));
    let (first, mut exposure) = old.map_or((0, None), |o| (o.done.min(n), (o.done > 0).then_some(o.exposure)));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    st.first.store(first, Relaxed);

    let mut fast = Fast::default();
    let mut cache = Cache::default();
    for i in first..n {
        st.frame.store(i, Relaxed);
        if st.cancel.load(Relaxed) {
            return Ok(false);
        }
        let p = Arc::new(Progress::default());
        *st.now.lock().unwrap() = p.clone();
        if st.cancel.load(Relaxed) {
            return Ok(false);
        }
        let (mut now, d) = s.at(i as f32 / (n - 1).max(1) as f32);
        now.quality.seed = now.quality.seed.wrapping_add(i);
        let Some(mut sc) = Scene::build(&now, &mut cache, &p) else { return Ok(false) };
        sc.drift = Vec3::new(d[0], 0.0, d[1]);
        let h = if s.animation.fast {
            fast.picture(&sc, s.animation.passes, &st.cancel)
        } else {
            let film = Film::new(now.quality.width as usize, now.quality.height as usize);
            render(&sc, &film, &p, now.quality.spp);
            film.snapshot()
        };
        if st.cancel.load(Relaxed) {
            return Ok(false);
        }
        let h = post::denoise(&h, s.post.denoise);
        let e = live::adapt(exposure, post::exposure(&h, &s.post), 1.0 / s.animation.fps as f32);
        exposure = Some(e);
        let rgb = bytes(&post::develop_at(&h, &s.post, e));
        let f = dir.join(format!("{i:06}.png"));
        // The note is written after the frame, and both by renaming: a half-written file never counts.
        let part = dir.join("part");
        image::RgbImage::from_raw(h.w as u32, h.h as u32, rgb.clone())
            .unwrap()
            .save_with_format(&part, image::ImageFormat::Png)
            .map_err(|e| e.to_string())?;
        std::fs::rename(&part, &f).map_err(|e| e.to_string())?;
        let t = Saved { version: env!("CARGO_PKG_VERSION").into(), settings: s.clone(), done: i + 1, exposure: e };
        std::fs::write(&part, serde_json::to_string(&t).unwrap()).map_err(|e| e.to_string())?;
        std::fs::rename(&part, &note).map_err(|e| e.to_string())?;
        *st.picture.lock().unwrap() = Some((h.w, h.h, rgb));
    }

    st.encoding.store(true, Relaxed);
    let (w, h) = (s.quality.width as usize & !1, s.quality.height as usize & !1);
    let part = dir.join("part.mp4");
    let mut out = Mp4::new(&part, w, h, s.animation.fps)?;
    for i in 0..n {
        st.frame.store(i, Relaxed);
        if st.cancel.load(Relaxed) {
            return Ok(false);
        }
        let f = dir.join(format!("{i:06}.png"));
        let img = image::open(&f).map_err(|e| format!("{}: {e}", f.display()))?.to_rgb8();
        out.add(&img, img.width() as usize)?;
    }
    out.finish()?;
    // Not across disks: the frames lie next to the video.
    std::fs::rename(&part, path).map_err(|e| format!("{}: {e}", path.display()))?;
    st.frame.store(n, Relaxed);
    if !s.animation.keep_frames {
        // Only our own files.
        for i in 0..n {
            let _ = std::fs::remove_file(dir.join(format!("{i:06}.png")));
        }
        let _ = std::fs::remove_file(&note);
        let _ = std::fs::remove_dir(&dir);
    }
    Ok(true)
}

/// The fast renderer together with the choice of the device.
#[derive(Default)]
pub struct Fast {
    pub live: Live,
    /// Name of the card that took part.
    pub card: Option<String>,
}
impl Fast {
    pub fn frame(&mut self, sc: &Scene, index: u32) -> Vec<glam::Vec4> {
        if sc.s.planet.enabled {
            self.card = None;
            return crate::planet::realtime(sc, index);
        }
        let q = &sc.s.quality;
        let g = match live::card(q) {
            Ok(g) => g,
            Err(e) => {
                self.live.error = Some(e);
                None
            }
        };
        self.card = g.as_ref().map(|g| g.name.clone());
        self.live.frame(sc, index, g.as_ref(), q.device == Device::Both)
    }
    pub fn picture(&mut self, sc: &Scene, passes: u32, cancel: &AtomicBool) -> Hdr {
        let (w, h) = (sc.s.quality.width as usize, sc.s.quality.height as usize);
        let mut sum = Sum::default();
        for i in 0..passes.max(1) {
            if cancel.load(Relaxed) && i > 0 {
                break;
            }
            sum.add(w, h, self.frame(sc, i));
        }
        sum.picture()
    }
}

/// 8 bits with dithering against bands in the sky. The pattern stands still: a changing one costs bitrate.
pub fn bytes(c: &[Vec3]) -> Vec<u8> {
    let mut rng = Rng::new(9, 9);
    c.iter().flat_map(|c| c.to_array()).map(|v| (v * 255.0 + rng.f()).min(255.0) as u8).collect()
}

/// RGB to planar YUV 4:2:0, BT.709, limited range.
fn yuv(rgb: &[u8], stride: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3 / 2];
    let (y, c) = out.split_at_mut(w * h);
    let (u, v) = c.split_at_mut(w * h / 4);
    let px = |x: usize, y: usize| {
        let i = (y * stride + x) * 3;
        Vec3::new(rgb[i] as f32, rgb[i + 1] as f32, rgb[i + 2] as f32)
    };
    let k = Vec3::new(0.2126, 0.7152, 0.0722);
    for j in 0..h {
        for i in 0..w {
            y[j * w + i] = (16.5 + px(i, j).dot(k) * 219.0 / 255.0) as u8;
        }
    }
    for j in 0..h / 2 {
        for i in 0..w / 2 {
            let (a, b) = (i * 2, j * 2);
            let m = (px(a, b) + px(a + 1, b) + px(a, b + 1) + px(a + 1, b + 1)) * 0.25;
            let l = m.dot(k);
            u[j * w / 2 + i] = (128.5 + (m.z - l) / 1.8556 * 224.0 / 255.0) as u8;
            v[j * w / 2 + i] = (128.5 + (m.x - l) / 1.5748 * 224.0 / 255.0) as u8;
        }
    }
    out
}

/// A minimal MP4 writer: one H.264 track with a constant frame rate.
struct Mp4 {
    file: BufWriter<File>,
    enc: Encoder,
    w: usize,
    h: usize,
    fps: u32,
    sps: Vec<u8>,
    pps: Vec<u8>,
    sizes: Vec<u32>,
    keys: Vec<u32>,
    at: u64,
}

/// Start of the pictures in the file: after `ftyp` and the header of `mdat`.
const DATA: u64 = 32 + 16;

fn atom(name: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let n = 8 + parts.iter().map(|p| p.len()).sum::<usize>();
    [&(n as u32).to_be_bytes(), &name[..], &parts.concat()].concat()
}
fn be(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_be_bytes()).collect()
}

impl Mp4 {
    fn new(path: &Path, w: usize, h: usize, fps: u32) -> Result<Self, String> {
        // Clouds are soft and need little, but dark gradients need more than the usual web video.
        let rate = (w * h) as f64 * fps as f64 * 0.22 + 300_000.0;
        let c = EncoderConfig::new()
            .bitrate(BitRate::from_bps(rate.min(100e6) as u32))
            .max_frame_rate(FrameRate::from_hz(fps as f32))
            .rate_control_mode(RateControlMode::Quality)
            .skip_frames(false)
            // Never so coarse that the sky shows steps.
            .qp(QpRange::new(8, 22))
            .complexity(Complexity::High)
            .profile(Profile::High)
            .scene_change_detect(false)
            .intra_frame_period(IntraFramePeriod::from_num_frames(fps * 2))
            .vui(VuiConfig::bt709());
        let enc = Encoder::with_api_config(OpenH264API::from_source(), c).map_err(|e| e.to_string())?;
        let mut file = BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
        let head = [atom(b"ftyp", &[b"isom", &be(&[512]), b"isomiso2avc1mp41"]), vec![0; 16]].concat();
        debug_assert_eq!(head.len() as u64, DATA);
        file.write_all(&head).map_err(|e| e.to_string())?;
        Ok(Mp4 { file, enc, w, h, fps, sps: vec![], pps: vec![], sizes: vec![], keys: vec![], at: 0 })
    }

    fn add(&mut self, rgb: &[u8], stride: usize) -> Result<(), String> {
        let y = YUVBuffer::from_vec(yuv(rgb, stride, self.w, self.h), self.w, self.h);
        let ms = self.sizes.len() as u64 * 1000 / self.fps as u64;
        let b = self.enc.encode_at(&y, openh264::Timestamp::from_millis(ms)).map_err(|e| e.to_string())?;
        let mut data = vec![];
        let mut key = false;
        for l in 0..b.num_layers() {
            let l = b.layer(l).unwrap();
            for k in 0..l.nal_count() {
                let n = l.nal_unit(k).unwrap();
                // Start codes of 3 or 4 bytes are replaced by the length.
                let n = &n[n.iter().position(|b| *b == 1).map_or(0, |p| p + 1)..];
                match n.first().map(|b| b & 31) {
                    Some(7) => self.sps = n.to_vec(),
                    Some(8) => self.pps = n.to_vec(),
                    Some(t) => {
                        key |= t == 5;
                        data.extend((n.len() as u32).to_be_bytes());
                        data.extend(n);
                    }
                    None => {}
                }
            }
        }
        if data.is_empty() {
            return Err("the video encoder skipped a frame".into());
        }
        self.sizes.push(data.len() as u32);
        if key {
            self.keys.push(self.sizes.len() as u32);
        }
        self.at += data.len() as u64;
        self.file.write_all(&data).map_err(|e| e.to_string())
    }

    fn finish(mut self) -> Result<(), String> {
        let n = self.sizes.len() as u32;
        if self.sps.len() < 4 || self.pps.is_empty() {
            return Err("the video encoder gave no headers".into());
        }
        // Ticks per frame; the duration is in ticks everywhere.
        let tick = 512;
        let scale = self
            .fps
            .checked_mul(tick)
            .ok_or("video timescale overflow")?;
        let len = n
            .checked_mul(tick)
            .ok_or("video duration overflow: too many frames")?;
        let unit = be(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]);
        let mut avcc = vec![1, self.sps[1], self.sps[2], self.sps[3], 0xff, 0xe1];
        avcc.extend((self.sps.len() as u16).to_be_bytes());
        avcc.extend(&self.sps);
        avcc.push(1);
        avcc.extend((self.pps.len() as u16).to_be_bytes());
        avcc.extend(&self.pps);
        if self.sps[1] >= 100 {
            // 4:2:0, 8 bits.
            avcc.extend([0xfd, 0xf8, 0xf8, 0]);
        }
        let size = ((self.w as u32) << 16) | self.h as u32;
        let mut entry = be(&[0, 1, 0, 0, 0, 0, size, 0x480000, 0x480000, 0]);
        entry.extend(1u16.to_be_bytes());
        entry.extend([0; 32]);
        entry.extend([0, 24, 0xff, 0xff]);
        let color = [&b"nclx"[..], &[0, 1, 0, 1, 0, 1, 0]].concat();
        let avc1 = atom(b"avc1", &[&entry, &atom(b"avcC", &[&avcc]), &atom(b"colr", &[&color])]);
        let stbl = atom(
            b"stbl",
            &[
                &atom(b"stsd", &[&be(&[0, 1]), &avc1]),
                &atom(b"stts", &[&be(&[0, 1, n, tick])]),
                &atom(b"stss", &[&be(&[0, self.keys.len() as u32]), &be(&self.keys)]),
                &atom(b"stsc", &[&be(&[0, 1, 1, n, 1])]),
                &atom(b"stsz", &[&be(&[0, 0, n]), &be(&self.sizes)]),
                &atom(b"stco", &[&be(&[0, 1, DATA as u32])]),
            ],
        );
        let dref = atom(b"dref", &[&be(&[0, 1]), &atom(b"url ", &[&be(&[1])])]);
        let minf = atom(b"minf", &[&atom(b"vmhd", &[&be(&[1, 0, 0])]), &atom(b"dinf", &[&dref]), &stbl]);
        let hdlr = atom(b"hdlr", &[&be(&[0, 0]), b"vide", &[0; 12], b"video\0"]);
        // 0x55C4 is "undetermined language".
        let mdhd = atom(b"mdhd", &[&be(&[0, 0, 0, scale, len, 0x55C4_0000])]);
        let mdia = atom(b"mdia", &[&mdhd, &hdlr, &minf]);
        let tkhd = atom(b"tkhd", &[&be(&[3, 0, 0, 1, 0, len, 0, 0, 0, 0]), &unit, &be(&[(self.w as u32) << 16, (self.h as u32) << 16])]);
        let mvhd = atom(b"mvhd", &[&be(&[0, 0, 0, scale, len, 0x10000, 0x0100_0000, 0, 0]), &unit, &be(&[0, 0, 0, 0, 0, 0, 2])]);
        let moov = atom(b"moov", &[&mvhd, &atom(b"trak", &[&tkhd, &mdia])]);
        let done = (|| {
            self.file.write_all(&moov)?;
            self.file.seek(SeekFrom::Start(32))?;
            // A 64-bit size: long 4K videos exceed 4 GB.
            self.file.write_all(&[&be(&[1])[..], b"mdat", &(self.at + 16).to_be_bytes()].concat())?;
            self.file.flush()?;
            self.file.get_ref().sync_all()
        })();
        done.map_err(|e: std::io::Error| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openh264::decoder::Decoder;
    use openh264::formats::YUVSource;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("cloud_render_video_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    /// Contents of a nested atom.
    fn find<'a>(mut d: &'a [u8], path: &[&[u8; 4]]) -> &'a [u8] {
        for name in path {
            loop {
                let mut n = u32::from_be_bytes(d[..4].try_into().unwrap()) as usize;
                let mut head = 8;
                if n == 1 {
                    (n, head) = (u64::from_be_bytes(d[8..16].try_into().unwrap()) as usize, 16);
                }
                if d[4..8] == name[..] {
                    d = &d[head..n];
                    break;
                }
                d = &d[n..];
            }
        }
        d
    }
    fn nums(d: &[u8]) -> Vec<u32> {
        d.chunks_exact(4).map(|c| u32::from_be_bytes(c.try_into().unwrap())).collect()
    }
    /// Decodes a file the way a player does, by its tables: frames in RGB.
    fn play(file: &Path) -> (usize, usize, Vec<Vec<u8>>) {
        let f = std::fs::read(file).unwrap();
        let stbl = [b"moov", b"trak", b"mdia", b"minf", b"stbl"];
        let t = |n: &'static [u8; 4]| find(&f, &[&stbl[..], &[n]].concat());
        let avcc = find(&t(b"stsd")[8 + 86..], &[b"avcC"]);
        let sps = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
        let pps = &avcc[8 + sps + 1..];
        let pps = &pps[2..2 + u16::from_be_bytes([pps[0], pps[1]]) as usize];
        let mut dec = Decoder::new().unwrap();
        let start = [&[0, 0, 0, 1], &avcc[8..8 + sps], &[0, 0, 0, 1], pps].concat();
        let mut at = nums(t(b"stco"))[2] as usize;
        let mut out = vec![];
        let mut size = (0, 0);
        for (i, n) in nums(t(b"stsz"))[3..].iter().enumerate() {
            let mut s = &f[at..at + *n as usize];
            at += *n as usize;
            let mut packet = if i == 0 { start.clone() } else { vec![] };
            while !s.is_empty() {
                let n = u32::from_be_bytes(s[..4].try_into().unwrap()) as usize;
                packet.extend([0, 0, 0, 1]);
                packet.extend(&s[4..4 + n]);
                s = &s[4 + n..];
            }
            let p = dec.decode(&packet).unwrap().expect("no picture");
            size = p.dimensions();
            let (y, u, v) = (p.y(), p.u(), p.v());
            let (sy, su, _) = p.strides();
            let mut rgb = vec![];
            for j in 0..size.1 {
                for i in 0..size.0 {
                    let l = (y[j * sy + i] as f32 - 16.0) * 255.0 / 219.0;
                    let (b, r) = ((u[j / 2 * su + i / 2] as f32 - 128.0) * 255.0 / 224.0, (v[j / 2 * su + i / 2] as f32 - 128.0) * 255.0 / 224.0);
                    let c = [l + 1.5748 * r, l - 0.1873 * b - 0.4681 * r, l + 1.8556 * b];
                    rgb.extend(c.map(|v| v.clamp(0.0, 255.0) as u8));
                }
            }
            out.push(rgb);
        }
        assert_eq!(at, DATA as usize + find(&f, &[b"mdat"]).len());
        (size.0, size.1, out)
    }

    /// Every frame comes back in order, with its colors.
    #[test]
    fn encoded_video_plays() {
        let d = dir("codec");
        let f = d.join("a.mp4");
        let (w, h) = (98, 50);
        // An odd source size: the last column is left out.
        let frame = |i: usize| -> Vec<u8> {
            (0..51 * 99).flat_map(|k| {
                let (x, y) = (k % 99, k / 99);
                if x < 40 { [40 + i as u8 * 6, 90, 200] } else if y < 25 { [220, 120, 40] } else { [(x * 2) as u8, (y * 4) as u8, 128] }
            }).collect()
        };
        let mut m = Mp4::new(&f, w, h, 10).unwrap();
        for i in 0..30 {
            m.add(&frame(i), 99).unwrap();
        }
        m.finish().unwrap();
        let (pw, ph, v) = play(&f);
        assert_eq!((pw, ph, v.len()), (w, h, 30));
        for (i, p) in v.iter().enumerate() {
            let src = frame(i);
            for (x, y) in [(10, 10), (20, 40), (70, 10), (80, 40)] {
                for c in 0..3 {
                    let (a, b) = (p[(y * w + x) * 3 + c] as i32, src[(y * 99 + x) * 3 + c] as i32);
                    assert!((a - b).abs() <= 8, "frame {i} at {x},{y}: {a} instead of {b}");
                }
            }
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    fn tiny(fast: bool) -> Settings {
        let mut s = Settings::default();
        let q = &mut s.quality;
        (q.width, q.height, q.voxel_scale, q.spp, q.device) = (48, 32, 0.12, 4, Device::Cpu);
        let a = &mut s.animation;
        (a.seconds, a.fps, a.orbit, a.sun_move, a.drift, a.fast, a.passes) = (0.6, 10, 40.0, -15.0, 100.0, fast, 2);
        s
    }

    #[test]
    fn both_methods_make_a_video() {
        let d = dir("make");
        for fast in [true, false] {
            let f = d.join(format!("{fast}.mp4"));
            assert_eq!(make(&tiny(fast), &f, &State::default()), Ok(true));
            let (w, h, v) = play(&f);
            assert_eq!((w, h, v.len()), (48, 32, 6));
            assert!(v[0] != v[5], "nothing moves");
            assert!(!frames_dir(&f).exists());
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A stopped video continues where it was and ends up the same as one made in one go.
    #[test]
    fn stopping_loses_nothing() {
        let d = dir("resume");
        let mut s = tiny(true);
        s.animation.keep_frames = true;
        let (a, b) = (d.join("a.mp4"), d.join("b.mp4"));
        assert_eq!(make(&s, &a, &State::default()), Ok(true));
        let st = State::default();
        std::thread::scope(|t| {
            let j = t.spawn(|| make(&s, &b, &st));
            while st.frame.load(Relaxed) < 2 && !j.is_finished() {
                std::thread::yield_now();
            }
            st.stop();
            assert_eq!(j.join().unwrap(), Ok(false));
        });
        assert!(!b.exists() && frames_dir(&b).join("000001.png").exists());
        let st = State::default();
        assert_eq!(make(&s, &b, &st), Ok(true));
        assert!(st.first.load(Relaxed) >= 2);
        assert!(std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap());
        // Other settings start from the beginning.
        s.animation.orbit = 10.0;
        let st = State::default();
        assert_eq!(make(&s, &b, &st), Ok(true));
        assert_eq!(st.first.load(Relaxed), 0);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn impossible_videos_are_refused() {
        let mut s = tiny(true);
        for p in ["a.avi", "a", "no/such/folder/a.mp4"] {
            assert!(check(&s, Path::new(p)).is_err(), "{p}");
        }
        s.quality.width = 7680;
        assert!(check(&s, Path::new("a.mp4")).unwrap_err().contains("3840x2160"));
    }

    #[test]
    fn too_many_frames_are_refused() {
        let mut s = tiny(true);
        s.animation.seconds = 36_000.0;
        s.animation.fps = 240;
        assert!(s.frames() > 8_000_000);
        assert!(check(&s, Path::new("a.mp4")).is_err());
    }
}
