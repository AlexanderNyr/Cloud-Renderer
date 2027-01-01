//! Project files and edit history shared by the window and command-line tools.
use crate::settings::Settings;
use std::path::Path;

/// Reads a project JSON file. Missing fields and unsafe values are handled by `Settings`.
pub fn load(path: &Path) -> Result<Settings, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Settings::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes a project in the same JSON format accepted by `--settings`.
/// The write is atomic (temporary file + rename in the same folder), so a
/// power cut cannot leave a half-written project behind.
pub fn save(path: &Path, settings: &Settings) -> Result<(), String> {
    let text = serde_json::to_string_pretty(settings).map_err(|e| e.to_string())?;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let stem = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.join(format!(".{stem}.tmp-{}", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })?;
    Ok(())
}

/// A bounded undo/redo history. `record_coalesced` is useful for sliders and camera drags:
/// a burst of changes becomes one undo step instead of hundreds of tiny steps.
#[derive(Clone, Debug)]
pub struct EditHistory<T> {
    current: T,
    past: Vec<T>,
    future: Vec<T>,
}

impl<T: Clone + PartialEq> EditHistory<T> {
    const LIMIT: usize = 100;

    pub fn new(current: T) -> Self {
        Self { current, past: vec![], future: vec![] }
    }

    pub fn current(&self) -> &T {
        &self.current
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    /// Records a new state. A new edit invalidates the redo branch.
    pub fn record(&mut self, next: T) -> bool {
        if next == self.current {
            return false;
        }
        self.past.push(self.current.clone());
        if self.past.len() > Self::LIMIT {
            self.past.remove(0);
        }
        self.current = next;
        self.future.clear();
        true
    }

    /// Like `record`, but consecutive changes in one gesture share the first undo step.
    pub fn record_coalesced(&mut self, next: T, coalesce: bool) -> bool {
        if next == self.current {
            return false;
        }
        if coalesce && !self.past.is_empty() {
            self.current = next;
            self.future.clear();
            return true;
        }
        self.record(next)
    }

    pub fn undo(&mut self) -> Option<T> {
        let previous = self.past.pop()?;
        self.future.push(self.current.clone());
        self.current = previous.clone();
        Some(previous)
    }

    pub fn redo(&mut self) -> Option<T> {
        let next = self.future.pop()?;
        self.past.push(self.current.clone());
        self.current = next.clone();
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_undoes_and_redoes_without_losing_the_branch() {
        let mut h = EditHistory::new(0);
        assert!(h.record(1));
        assert!(h.record(2));
        assert_eq!(h.undo(), Some(1));
        assert_eq!(h.undo(), Some(0));
        assert_eq!(h.undo(), None);
        assert_eq!(h.redo(), Some(1));
        assert_eq!(h.redo(), Some(2));
        assert_eq!(h.redo(), None);
        h.undo();
        assert!(h.record(7));
        assert!(!h.can_redo());
        assert_eq!(h.undo(), Some(1));
        assert_eq!(h.redo(), Some(7));
    }

    #[test]
    fn coalesced_history_has_one_step_per_gesture() {
        let mut h = EditHistory::new("a");
        h.record_coalesced("b", false);
        h.record_coalesced("c", true);
        h.record_coalesced("d", true);
        assert_eq!(h.current(), &"d");
        assert_eq!(h.undo(), Some("a"));
        assert_eq!(h.redo(), Some("d"));
    }

    #[test]
    fn project_json_round_trip() {
        let mut s = Settings::default();
        s.camera.yaw = 42.0;
        s.quality.width = 640;
        let dir = std::env::temp_dir().join(format!("cloud_render_project_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("scene.json");
        save(&path, &s).unwrap();
        assert_eq!(load(&path).unwrap(), s);
        std::fs::write(&path, "not json").unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
