//! Interface translations. The English text is the key; other languages live in `locales/*.json`.
use std::collections::HashMap;
use std::fmt::Display;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

pub struct Lang {
    pub code: &'static str,
    /// Name in the language itself.
    pub name: &'static str,
    json: &'static str,
}

macro_rules! lang {
    ($code:literal, $name:literal) => {
        Lang { code: $code, name: $name, json: include_str!(concat!("../locales/", $code, ".json")) }
    };
}

/// In order of priority; the first one is the default.
pub const LANGS: &[Lang] = &[
    Lang { code: "en", name: "English", json: "{}" },
    lang!("zh-CN", "简体中文"),
    lang!("ja", "日本語"),
    lang!("ru", "Русский"),
    lang!("es", "Español"),
    lang!("de", "Deutsch"),
    lang!("pt", "Português"),
    lang!("fr", "Français"),
    lang!("ko", "한국어"),
];

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static TABLES: LazyLock<Vec<HashMap<String, String>>> =
    LazyLock::new(|| LANGS.iter().map(|l| serde_json::from_str(l.json).expect("broken locale file")).collect());

pub fn current() -> usize {
    CURRENT.load(Ordering::Relaxed)
}
pub fn set(i: usize) {
    CURRENT.store(i.min(LANGS.len() - 1), Ordering::Relaxed);
}

/// Translates an English string; a string without a translation is returned as is.
pub fn tr(key: &'static str) -> &'static str {
    TABLES[current()].get(key).map_or(key, |s| s.as_str())
}

/// Like `tr`, but replaces each `{}` with the next argument.
pub fn trf(key: &'static str, args: &[&dyn Display]) -> String {
    let mut parts = tr(key).split("{}");
    let mut out = parts.next().unwrap_or_default().to_string();
    for (i, p) in parts.enumerate() {
        if let Some(a) = args.get(i) {
            out += &a.to_string();
        }
        out += p;
    }
    out
}

/// Folder for what the program remembers between starts.
pub(crate) fn config_dir() -> Option<PathBuf> {
    let base = match std::env::var_os("APPDATA") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".config"),
    };
    Some(base.join("cloud-renderer"))
}
fn file() -> Option<PathBuf> {
    Some(config_dir()?.join("language"))
}

/// Restores the language chosen last time.
pub fn load() {
    if let Some(t) = file().and_then(|f| std::fs::read_to_string(f).ok()) {
        if let Some(i) = LANGS.iter().position(|l| l.code == t.trim()) {
            set(i);
        }
    }
}
/// Remembers the language. Failure is harmless: the next start will be in English.
pub fn store() {
    if let Some(f) = file() {
        let _ = f.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(f, LANGS[current()].code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{post, settings::*};

    /// Strings that are the same in every language.
    const SAME: &[&str] = &["JPEG", "Radiance HDR", "ACES", "Filmic (Hable)", "Reinhard"];

    #[test]
    fn locales_are_complete() {
        let base = &TABLES[1];
        for (l, t) in LANGS.iter().zip(TABLES.iter()).skip(1) {
            assert_eq!(t.len(), base.len(), "{}", l.code);
            for (k, v) in t {
                assert!(base.contains_key(k) && !v.is_empty(), "{}: {k}", l.code);
                assert_eq!(k.matches("{}").count(), v.matches("{}").count(), "{}: {k}", l.code);
            }
        }
    }

    #[test]
    fn every_name_is_translated() {
        let mut names: Vec<&str> = presets().iter().map(|p| p.1).collect();
        names.extend(QUALITY_PRESETS.iter().map(|p| p.0));
        names.extend(post::FORMATS.iter().map(|p| p.1));
        names.extend(CloudKind::ALL.iter().map(|x| x.label()));
        names.extend(GroundKind::ALL.iter().map(|x| x.label()));
        names.extend(Device::ALL.iter().map(|x| x.label()));
        names.extend(Projection::ALL.iter().map(|x| x.label()));
        names.extend(ToneMap::ALL.iter().map(|x| x.label()));
        names.extend(crate::earth::EarthModel::ALL.iter().map(|x| x.label()));
        for n in names {
            assert!(SAME.contains(&n) || TABLES[1].contains_key(n), "{n}");
        }
    }

    /// Every key must still be used by the window or by the settings.
    #[test]
    fn no_stale_keys() {
        let src = [include_str!("bin/gui.rs"), include_str!("settings.rs"), include_str!("post.rs"), include_str!("earth.rs")].concat();
        for k in TABLES[1].keys() {
            assert!(src.contains(&format!("\"{k}\"")), "unused key: {k}");
        }
    }

    #[test]
    fn placeholders_are_filled_in_order() {
        // No other test changes the language.
        assert_eq!(trf("Saved: {}", &[&"a{}b"]), "Saved: a{}b");
        assert_eq!(trf("Could not save {}: {}", &[&"x", &7]), "Could not save x: 7");
        assert_eq!(trf("Could not save {}: {}", &[&"x"]), "Could not save x: ");
        assert_eq!(tr("no such key"), "no such key");
    }

    #[test]
    fn languages_are_in_the_agreed_order() {
        assert_eq!(LANGS.iter().map(|l| l.code).collect::<Vec<_>>(), ["en", "zh-CN", "ja", "ru", "es", "de", "pt", "fr", "ko"]);
    }

    /// Every string shown by the window must be in the locale files, otherwise it stays English unnoticed.
    #[test]
    fn window_has_no_untranslated_strings() {
        let src = include_str!("bin/gui.rs");
        for f in ["tr(\"", "trf(\n                    \"", "trf(\""] {
            for part in src.split(f).skip(1) {
                let k = &part[..part.find('"').unwrap()];
                assert!(TABLES[1].contains_key(k), "not translated: {k}");
            }
        }
    }
}
