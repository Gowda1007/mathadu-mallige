use serde::Serialize;
use std::{
    collections::HashSet,
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    process::Command,
};
use zip::ZipArchive;

const MAX_UPLOAD_BYTES: usize = 32 * 1024 * 1024;
const MAX_ZIP_ENTRIES: usize = 512;
const NOTO_KANNADA_TTF_URL: &str =
    "https://github.com/google/fonts/raw/main/ofl/notosanskannada/NotoSansKannada%5Bwdth%2Cwght%5D.ttf";
const DOWNLOAD_SCAN_KEYWORDS: &[&str] = &[
    "nudi",
    "baraha",
    "akruti",
    "srilipi",
    "shree",
    "surabhi",
    "nandi",
    "kntt",
    "knb",
    "prakashak",
    "praja",
    "dharma",
    "janna",
    "suchi",
    "winkey",
    "noto",
    "kannada",
    "tunga",
    "kedage",
    "mallige",
];

const ALLOWED_OFFICIAL_URLS: &[&str] = &[
    "https://www.kagapa.in/downloads/Nudi%20files/Fonts.zip",
    "https://www.kagapa.in/software.php",
    "https://fonts.google.com/noto/specimen/Noto+Sans+Kannada",
    "https://fonts.google.com/?subset=kannada",
    "https://fonts.sanchaya.net",
    "https://github.com/sanchaya/kannada-font-converter",
    "https://github.com/Gowda1007/mathadu-mallige",
    "https://github.com/Gowda1007/mathadu-mallige/issues",
];

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FontFamilyStatus {
    pub id: String,
    pub label: String,
    pub installed: bool,
    pub matched_files: Vec<String>,
    pub official_url: Option<String>,
    pub license_note: String,
    pub guide: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FontDetectionReport {
    pub os: String,
    pub font_install_dir: String,
    pub installed_count: usize,
    pub families: Vec<FontFamilyStatus>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FontInstallResult {
    pub installed_files: Vec<String>,
    pub target_dir: String,
    pub note: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadFontCandidate {
    pub filename: String,
    pub path: String,
    pub size_kb: u64,
}

struct FamilySpec {
    id: &'static str,
    label: &'static str,
    keywords: &'static [&'static str],
    official_url: Option<&'static str>,
    license_note: &'static str,
    guide: &'static str,
}

const FONT_FAMILIES: &[FamilySpec] = &[
    FamilySpec {
        id: "nudi",
        label: "Nudi (KaGaPa)",
        keywords: &["nudi"],
        official_url: Some("https://www.kagapa.in/downloads/Nudi%20files/Fonts.zip"),
        license_note: "Govt of Karnataka / KaGaPa (direct official Fonts.zip)",
        guide: "1) Click 'Official Site' to download KaGaPa's official Fonts.zip directly in your browser. 2) Click 'Scan Downloads' above to install all Nudi .ttf files in 1 click.",
    },
    FamilySpec {
        id: "noto",
        label: "Noto Sans / Serif Kannada",
        keywords: &["notosanskannada", "notoserifkannada"],
        official_url: Some("https://fonts.google.com/noto/specimen/Noto+Sans+Kannada"),
        license_note: "SIL Open Font License 1.1",
        guide: "Click '1-Click Install' to download and install automatically, or use Official Site and click 'Scan Downloads'.",
    },
    FamilySpec {
        id: "baraha",
        label: "Baraha",
        keywords: &["baraha"],
        official_url: None,
        license_note: "Commercial software (auto-detected if installed)",
        guide: "If you already have Baraha .ttf/.zip files on your PC, import them via Scan Downloads or Import .ttf/.zip.",
    },
    FamilySpec {
        id: "akruti",
        label: "Akruti (Mono / Bi)",
        keywords: &["akruti"],
        official_url: None,
        license_note: "Commercial software (auto-detected if installed)",
        guide: "If you already have licensed Akruti .ttf/.zip files on your PC, import them via Scan Downloads or Import .ttf/.zip.",
    },
    FamilySpec {
        id: "srilipi",
        label: "SriLipi / Shree Deccan",
        keywords: &["srilipi", "shree", "shreelipi"],
        official_url: None,
        license_note: "Commercial software (auto-detected if installed)",
        guide: "If you already have licensed Shree-Lipi .ttf/.zip files on your PC, import them via Scan Downloads or Import .ttf/.zip.",
    },
    FamilySpec {
        id: "surabhi",
        label: "Surabhi (KND / KN)",
        keywords: &["surabhi"],
        official_url: None,
        license_note: "Legacy software (auto-detected if installed)",
        guide: "If you already have Surabhi .ttf/.zip files, import them via Scan Downloads or Import .ttf/.zip.",
    },
    FamilySpec {
        id: "ism",
        label: "ISM / Nandi",
        keywords: &["nandi", "kntt", "knb"],
        official_url: None,
        license_note: "Commercial software (auto-detected if installed)",
        guide: "If you already have ISM/Nandi .ttf/.zip files, import them via Scan Downloads or Import .ttf/.zip.",
    },
    FamilySpec {
        id: "prakashak",
        label: "Prakashak / Dharma / Janna / Suchi / WinKey",
        keywords: &["prakashak", "praja", "dharma", "janna", "suchi", "winkey"],
        official_url: None,
        license_note: "Legacy third-party fonts (no active vendor site)",
        guide: "If you already have .ttf/.otf/.zip files for these legacy fonts, place them in Downloads and click 'Scan Downloads' or 'Import' above.",
    },
    FamilySpec {
        id: "revival",
        label: "Tunga / Kedage / Mallige",
        keywords: &["tunga", "kedage", "mallige"],
        official_url: Some("https://fonts.google.com/?subset=kannada"),
        license_note: "System / open Kannada Unicode fonts",
        guide: "Usually pre-installed on Windows/Linux. If missing, download open Kannada TTFs from Google Fonts (Official Site) and click 'Scan Downloads'.",
    },
];

pub fn current_os_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    }
}

pub fn user_font_install_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "windows")]
    {
        let local_app_data =
            std::env::var_os("LOCALAPPDATA").ok_or_else(|| "LOCALAPPDATA is not set".to_owned())?;
        Ok(PathBuf::from(local_app_data)
            .join("Microsoft")
            .join("Windows")
            .join("Fonts"))
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").ok_or_else(|| "HOME is not set".to_owned())?;
        Ok(PathBuf::from(home).join("Library").join("Fonts"))
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let home = std::env::var_os("HOME").ok_or_else(|| "HOME is not set".to_owned())?;
        Ok(PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("fonts")
            .join("mathadu-mallige"))
    }
}

fn system_font_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Some(windir) = std::env::var_os("WINDIR") {
            dirs.push(PathBuf::from(windir).join("Fonts"));
        } else {
            dirs.push(PathBuf::from(r"C:\Windows\Fonts"));
        }
        if let Ok(user_dir) = user_font_install_dir() {
            dirs.push(user_dir);
        }
    }
    #[cfg(target_os = "macos")]
    {
        dirs.push(PathBuf::from("/System/Library/Fonts"));
        dirs.push(PathBuf::from("/Library/Fonts"));
        if let Ok(user_dir) = user_font_install_dir() {
            dirs.push(user_dir);
        }
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        dirs.push(PathBuf::from("/usr/share/fonts"));
        dirs.push(PathBuf::from("/usr/local/share/fonts"));
        if let Some(home) = std::env::var_os("HOME") {
            let h = PathBuf::from(home);
            dirs.push(h.join(".local/share/fonts"));
            dirs.push(h.join(".fonts"));
        }
    }
    dirs
}

fn collect_font_filenames(dirs: &[PathBuf]) -> Vec<String> {
    let mut names = Vec::new();
    let mut stack: Vec<PathBuf> = dirs.to_vec();
    let mut visited = HashSet::new();

    while let Some(dir) = stack.pop() {
        if !visited.insert(dir.clone()) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if is_font_file(&path) {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    names.push(name.to_owned());
                }
            }
        }
    }
    names
}

fn is_font_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "ttf" | "otf" | "ttc"))
}

fn normalize_font_key(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub fn detect_fonts_in_dirs(dirs: &[PathBuf]) -> FontDetectionReport {
    let all_files = collect_font_filenames(dirs);
    let families: Vec<FontFamilyStatus> = FONT_FAMILIES
        .iter()
        .map(|spec| {
            let mut matched: Vec<String> = all_files
                .iter()
                .filter(|fname| {
                    let norm = normalize_font_key(fname);
                    spec.keywords.iter().any(|kw| norm.contains(kw))
                })
                .cloned()
                .collect();
            matched.sort();
            matched.dedup();
            matched.truncate(6);
            FontFamilyStatus {
                id: spec.id.to_owned(),
                label: spec.label.to_owned(),
                installed: !matched.is_empty(),
                matched_files: matched,
                official_url: spec.official_url.map(str::to_owned),
                license_note: spec.license_note.to_owned(),
                guide: spec.guide.to_owned(),
            }
        })
        .collect();

    let installed_count = families.iter().filter(|f| f.installed).count();
    let install_dir = user_font_install_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    FontDetectionReport {
        os: current_os_name().to_owned(),
        font_install_dir: install_dir,
        installed_count,
        families,
    }
}

pub fn scan_font_status() -> FontDetectionReport {
    let dirs = system_font_search_dirs();
    detect_fonts_in_dirs(&dirs)
}

pub fn user_downloads_dir() -> Result<PathBuf, String> {
    #[cfg(target_os = "windows")]
    let base =
        std::env::var_os("USERPROFILE").ok_or_else(|| "USERPROFILE is not set".to_owned())?;
    #[cfg(not(target_os = "windows"))]
    let base = std::env::var_os("HOME").ok_or_else(|| "HOME is not set".to_owned())?;
    Ok(PathBuf::from(base).join("Downloads"))
}

pub fn scan_downloads_in_dir(dir: &Path) -> Vec<DownloadFontCandidate> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if !(lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.ends_with(".zip")) {
            continue;
        }
        let norm = normalize_font_key(fname);
        if !DOWNLOAD_SCAN_KEYWORDS.iter().any(|kw| norm.contains(kw)) {
            continue;
        }
        let size_kb = entry
            .metadata()
            .map(|m| m.len().div_ceil(1024))
            .unwrap_or(0);
        found.push(DownloadFontCandidate {
            filename: fname.to_owned(),
            path: path.to_string_lossy().into_owned(),
            size_kb,
        });
    }
    found.sort_by(|a, b| a.filename.cmp(&b.filename));
    found.truncate(20);
    found
}

pub fn scan_downloads_for_fonts() -> Result<Vec<DownloadFontCandidate>, String> {
    let dir = user_downloads_dir()?;
    Ok(scan_downloads_in_dir(&dir))
}

pub fn install_font_from_downloads_path(path_str: &str) -> Result<FontInstallResult, String> {
    let downloads = fs::canonicalize(user_downloads_dir()?)
        .map_err(|e| format!("Downloads folder unavailable: {e}"))?;
    let target =
        fs::canonicalize(Path::new(path_str)).map_err(|e| format!("Font file not found: {e}"))?;
    if !target.starts_with(&downloads) {
        return Err(
            "Only files inside your Downloads folder can be installed directly.".to_owned(),
        );
    }
    let meta = fs::metadata(&target).map_err(|e| format!("Could not read file metadata: {e}"))?;
    if meta.len() > MAX_UPLOAD_BYTES as u64 {
        return Err("Selected file exceeds 32 MB limit.".to_owned());
    }
    let filename = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Invalid filename".to_owned())?
        .to_owned();
    let bytes = fs::read(&target).map_err(|e| format!("Failed reading {filename}: {e}"))?;
    install_font_bytes(&filename, &bytes)
}

pub fn install_noto_kannada() -> Result<FontInstallResult, String> {
    #[cfg(target_os = "windows")]
    let curl_bin = "curl.exe";
    #[cfg(not(target_os = "windows"))]
    let curl_bin = "curl";

    let mut cmd = Command::new(curl_bin);
    cmd.args(["-fsSL", "--max-time", "25", NOTO_KANNADA_TTF_URL]);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let output = cmd
        .output()
        .map_err(|e| format!("Failed running {curl_bin}: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "Could not download Noto Sans Kannada (status {}).",
            output.status
        ));
    }
    install_font_bytes("NotoSansKannada-Variable.ttf", &output.stdout)
}

pub fn open_official_font_url(url: &str) -> Result<(), String> {
    if !ALLOWED_OFFICIAL_URLS.contains(&url) {
        return Err(format!("Blocked non-official URL: {url}"));
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(url)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        Ok(())
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(url)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        Ok(())
    }
}

fn sanitize_font_filename(raw: &str) -> Option<String> {
    let fname = Path::new(raw).file_name()?.to_str()?;
    let ext = Path::new(fname)
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    if !matches!(ext.as_str(), "ttf" | "otf") {
        return None;
    }
    let clean: String = fname
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ') {
                c
            } else {
                '_'
            }
        })
        .collect();
    Some(clean)
}

pub fn install_font_bytes(filename: &str, bytes: &[u8]) -> Result<FontInstallResult, String> {
    if bytes.is_empty() || bytes.len() > MAX_UPLOAD_BYTES {
        return Err(format!(
            "File size must be between 1 byte and {} MB.",
            MAX_UPLOAD_BYTES / (1024 * 1024)
        ));
    }
    let target_dir = user_font_install_dir()?;
    fs::create_dir_all(&target_dir)
        .map_err(|e| format!("Could not create user fonts directory: {e}"))?;

    let mut pending: Vec<(String, Vec<u8>)> = Vec::new();
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".zip") {
        let cursor = Cursor::new(bytes);
        let mut archive =
            ZipArchive::new(cursor).map_err(|e| format!("Invalid ZIP archive: {e}"))?;
        let count = archive.len().min(MAX_ZIP_ENTRIES);
        for idx in 0..count {
            let mut entry = archive
                .by_index(idx)
                .map_err(|e| format!("Failed reading ZIP entry: {e}"))?;
            if entry.is_dir() {
                continue;
            }
            let Some(clean_name) = sanitize_font_filename(entry.name()) else {
                continue;
            };
            let mut buf = Vec::new();
            std::io::Read::read_to_end(&mut entry, &mut buf)
                .map_err(|e| format!("Failed extracting {clean_name}: {e}"))?;
            if !buf.is_empty() {
                pending.push((clean_name, buf));
            }
        }
    } else if let Some(clean_name) = sanitize_font_filename(filename) {
        pending.push((clean_name, bytes.to_vec()));
    } else {
        return Err("Unsupported file type. Please select .ttf, .otf, or .zip.".to_owned());
    }

    if pending.is_empty() {
        return Err("No .ttf or .otf font files were found.".to_owned());
    }

    let mut installed_files = Vec::new();
    for (clean_name, data) in pending {
        let dest = target_dir.join(&clean_name);
        fs::write(&dest, &data).map_err(|e| format!("Failed writing {}: {e}", dest.display()))?;
        register_installed_font(&clean_name, &dest)?;
        installed_files.push(clean_name);
    }

    let note = notify_os_font_change();
    Ok(FontInstallResult {
        installed_files,
        target_dir: target_dir.to_string_lossy().into_owned(),
        note,
    })
}

#[cfg(target_os = "windows")]
fn register_installed_font(filename: &str, dest: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::{
        core::PCWSTR,
        Win32::System::Registry::{
            RegCreateKeyExW, RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_SET_VALUE,
            REG_OPTION_NON_VOLATILE, REG_SZ,
        },
    };

    let subkey: Vec<u16> =
        std::ffi::OsStr::new(r"Software\Microsoft\Windows NT\CurrentVersion\Fonts")
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    let suffix = if filename.to_ascii_lowercase().ends_with(".otf") {
        "OpenType"
    } else {
        "TrueType"
    };
    let value_name: Vec<u16> = std::ffi::OsStr::new(&format!("{stem} ({suffix})"))
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let value_data: Vec<u16> = dest
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    unsafe {
        let mut hkey = HKEY::default();
        let res = RegCreateKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            None,
            REG_OPTION_NON_VOLATILE,
            KEY_SET_VALUE,
            None,
            &mut hkey,
            None,
        );
        if res.is_err() {
            return Err("Could not open HKCU Fonts registry key".to_owned());
        }
        let byte_slice =
            std::slice::from_raw_parts(value_data.as_ptr().cast::<u8>(), value_data.len() * 2);
        let set_res = RegSetValueExW(
            hkey,
            PCWSTR(value_name.as_ptr()),
            Some(0),
            REG_SZ,
            Some(byte_slice),
        );
        if set_res.is_err() {
            return Err("Could not register font in HKCU".to_owned());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "windows"))]
fn register_installed_font(_filename: &str, _dest: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(target_os = "windows")]
fn notify_os_font_change() -> String {
    use windows::Win32::{
        Foundation::{LPARAM, WPARAM},
        UI::WindowsAndMessaging::{PostMessageW, HWND_BROADCAST, WM_FONTCHANGE},
    };
    unsafe {
        let _ = PostMessageW(Some(HWND_BROADCAST), WM_FONTCHANGE, WPARAM(0), LPARAM(0));
    }
    "Installed per-user and notified Windows apps (WM_FONTCHANGE).".to_owned()
}

#[cfg(target_os = "macos")]
fn notify_os_font_change() -> String {
    "Installed to ~/Library/Fonts (macOS CoreText updates automatically).".to_owned()
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
fn notify_os_font_change() -> String {
    let _ = Command::new("fc-cache").arg("-f").status();
    "Installed to ~/.local/share/fonts/mathadu-mallige and refreshed fontconfig.".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_installed_fonts_from_filenames() {
        let tmp = std::env::temp_dir().join("mathadu_mallige_font_scan_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("Nudi01e.ttf"), b"dummy").unwrap();
        fs::write(tmp.join("NotoSansKannada-Regular.ttf"), b"dummy").unwrap();

        let report = detect_fonts_in_dirs(std::slice::from_ref(&tmp));
        let nudi = report.families.iter().find(|f| f.id == "nudi").unwrap();
        let noto = report.families.iter().find(|f| f.id == "noto").unwrap();
        let akruti = report.families.iter().find(|f| f.id == "akruti").unwrap();
        assert!(nudi.installed);
        assert!(noto.installed);
        assert!(!akruti.installed);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn official_url_allowlist_blocks_arbitrary_urls() {
        assert!(open_official_font_url("https://evil.example.com/nudi.exe").is_err());
    }

    #[test]
    fn sanitizes_font_filenames_and_rejects_non_fonts() {
        assert_eq!(
            sanitize_font_filename("../evil/Nudi 01.ttf").as_deref(),
            Some("Nudi 01.ttf")
        );
        assert_eq!(sanitize_font_filename("malware.exe"), None);
    }

    #[test]
    fn scans_downloads_for_kannada_font_archives_and_ttfs() {
        let tmp = std::env::temp_dir().join("mathadu_mallige_downloads_scan_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("Nudi_6.1_fonts.zip"), b"zip").unwrap();
        fs::write(tmp.join("NotoSansKannada.ttf"), b"ttf").unwrap();
        fs::write(tmp.join("random_invoice.pdf"), b"pdf").unwrap();
        fs::write(tmp.join("other_archive.zip"), b"zip").unwrap();

        let found = scan_downloads_in_dir(&tmp);
        let names: Vec<&str> = found.iter().map(|f| f.filename.as_str()).collect();
        assert_eq!(names, vec!["NotoSansKannada.ttf", "Nudi_6.1_fonts.zip"]);

        let _ = fs::remove_dir_all(&tmp);
    }
}
