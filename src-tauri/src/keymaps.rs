//! Hot-loadable `.keymap.json` packs for extending legacy font support without rebuilding.

use kannada_codec::{apply_custom_pivot, PivotKind};
use serde::Deserialize;
use std::{fs, path::PathBuf};

#[derive(Clone, Debug)]
pub struct CustomKeymap {
    pub id: String,
    pub label: String,
    pub pivot: PivotKind,
    pub entries: Vec<(u16, String)>,
}

#[derive(Deserialize)]
struct RawKeymapFile {
    id: String,
    label: String,
    #[serde(default = "default_pivot")]
    pivot: String,
    map: std::collections::HashMap<String, String>,
}

fn default_pivot() -> String {
    "nudi_mono".to_owned()
}

pub fn load_custom_keymaps_from_dir(dir: &std::path::Path) -> Vec<CustomKeymap> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut loaded = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file()
            || !path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".keymap.json"))
        {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<RawKeymapFile>(&raw) else {
            continue;
        };
        let pivot = if parsed.pivot.eq_ignore_ascii_case("nudi_bi") {
            PivotKind::NudiBi
        } else {
            PivotKind::NudiMono
        };
        let mut pairs = Vec::new();
        for (k, v) in parsed.map {
            if let Ok(code) = k.parse::<u16>() {
                pairs.push((code, v));
            }
        }
        if !parsed.id.trim().is_empty() && !pairs.is_empty() {
            loaded.push(CustomKeymap {
                id: parsed.id.trim().to_owned(),
                label: format!("{} (Custom JSON)", parsed.label.trim()),
                pivot,
                entries: pairs,
            });
        }
    }
    loaded.sort_by(|a, b| a.id.cmp(&b.id));
    loaded
}

pub fn load_all_custom_keymaps() -> Vec<CustomKeymap> {
    let mut all = Vec::new();
    let mut dirs = vec![PathBuf::from("keymaps")];
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        dirs.push(PathBuf::from(home).join(".mathadu-mallige").join("keymaps"));
    }
    for dir in dirs {
        all.extend(load_custom_keymaps_from_dir(&dir));
    }
    all
}

pub fn convert_with_custom_keymap(text: &str, keymap: &CustomKeymap) -> String {
    let borrowed: Vec<(u16, &str)> = keymap
        .entries
        .iter()
        .map(|(k, v)| (*k, v.as_str()))
        .collect();
    apply_custom_pivot(text, keymap.pivot, &borrowed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_applies_custom_keymap_json() {
        let tmp = std::env::temp_dir().join("mathadu_mallige_keymap_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(
            tmp.join("demo.keymap.json"),
            r#"{"id":"demo","label":"Demo Font","pivot":"nudi_mono","map":{"65":"C","80":"P","192":"\u00c0"}}"#,
        )
        .unwrap();

        let maps = load_custom_keymaps_from_dir(&tmp);
        assert_eq!(maps.len(), 1);
        assert_eq!(maps[0].id, "demo");
        assert_eq!(convert_with_custom_keymap("ಅ", &maps[0]), "A");

        let _ = fs::remove_dir_all(&tmp);
    }
}
