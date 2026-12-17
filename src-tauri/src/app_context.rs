//! Active foreground app & OS keyboard layout awareness (Windows/macOS/Linux).

use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveAppContext {
    pub process_name: String,
    pub keyboard_layout_id: String,
    pub keyboard_layout_label: String,
    pub is_word_or_dtp: bool,
    pub is_legacy_dtp: bool,
    pub recommended_mode: String,
    pub recommended_font_id: String,
}

pub fn is_legacy_dtp_process(process_name: &str) -> bool {
    let lower = process_name.to_ascii_lowercase();
    lower.contains("coreldrw")
        || lower.contains("pagemaker")
        || lower.contains("pm70")
        || lower.contains("indesign")
        || lower.contains("photoshop")
        || lower.contains("illustrator")
        || lower.contains("quark")
}

pub fn is_word_or_dtp_process(process_name: &str) -> bool {
    let lower = process_name.to_ascii_lowercase();
    is_legacy_dtp_process(process_name)
        || lower.contains("winword")
        || lower.contains("soffice")
        || lower.contains("wps")
}

pub fn detected_nudi_font_id() -> &'static str {
    static NUDI_FONT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NUDI_FONT.get_or_init(|| {
        let report = crate::fonts::scan_font_status();
        if let Some(f) = report
            .families
            .iter()
            .find(|f| f.installed && f.id.starts_with("nudi"))
        {
            return f.id.clone();
        }
        if let Some(f) = report
            .families
            .iter()
            .find(|f| f.installed && f.id != "noto")
        {
            return f.id.clone();
        }
        "nudi".to_owned()
    })
}

pub fn recommend_script_for_app(process_name: &str, lang_id: u16) -> (&'static str, String) {
    if is_legacy_dtp_process(process_name) {
        return ("nudi", detected_nudi_font_id().to_owned());
    }
    let lower = process_name.to_ascii_lowercase();
    if (lower.contains("winword") || lower.contains("soffice") || lower.contains("wps"))
        && (lang_id & 0x03FF) != 0x4B
    {
        let rec = detected_nudi_font_id();
        if rec.starts_with("nudi") {
            return ("nudi", rec.to_owned());
        }
    }
    ("unicode", "unicode".to_owned())
}

pub fn describe_hkl(lang_id: u16) -> String {
    match lang_id & 0x03FF {
        0x4B => "Kannada (OS Layout)".to_owned(),
        0x09 => "English (US / Global)".to_owned(),
        0x39 => "Hindi / Indic".to_owned(),
        _ => format!("OS Layout 0x{lang_id:04X}"),
    }
}

pub fn current_app_context() -> ActiveAppContext {
    #[cfg(windows)]
    {
        windows_ctx::read()
    }
    #[cfg(not(windows))]
    {
        ActiveAppContext {
            process_name: "system".to_owned(),
            keyboard_layout_id: "default".to_owned(),
            keyboard_layout_label: "OS Default Layout".to_owned(),
            is_word_or_dtp: false,
            is_legacy_dtp: false,
            recommended_mode: "unicode".to_owned(),
            recommended_font_id: "unicode".to_owned(),
        }
    }
}

pub fn focus_last_external_or_notepad() {
    #[cfg(windows)]
    {
        windows_ctx::focus_last_external_or_notepad();
    }
}

#[cfg(windows)]
mod windows_ctx {
    use super::{describe_hkl, is_word_or_dtp_process, ActiveAppContext};
    use std::sync::atomic::{AtomicIsize, Ordering};
    use windows::Win32::{
        Foundation::{CloseHandle, HWND},
        System::Threading::{
            OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
            PROCESS_QUERY_LIMITED_INFORMATION,
        },
        UI::{
            Input::KeyboardAndMouse::GetKeyboardLayout,
            WindowsAndMessaging::{
                GetForegroundWindow, GetWindowThreadProcessId, IsWindow, SetForegroundWindow,
            },
        },
    };

    static LAST_EXTERNAL_HWND: AtomicIsize = AtomicIsize::new(0);

    pub(super) fn focus_last_external_or_notepad() {
        unsafe {
            let current = GetForegroundWindow();
            if !current.0.is_null() {
                let mut pid: u32 = 0;
                GetWindowThreadProcessId(current, Some(&mut pid));
                if pid != 0 && pid != std::process::id() {
                    LAST_EXTERNAL_HWND.store(current.0 as isize, Ordering::Relaxed);
                    return;
                }
            }
            let raw = LAST_EXTERNAL_HWND.load(Ordering::Relaxed);
            if raw != 0 {
                let hwnd = HWND(raw as *mut core::ffi::c_void);
                if IsWindow(Some(hwnd)).as_bool() {
                    let _ = SetForegroundWindow(hwnd);
                    return;
                }
            }
        }
        let _ = std::process::Command::new("notepad.exe").spawn();
    }

    pub(super) fn read() -> ActiveAppContext {
        unsafe {
            let hwnd = GetForegroundWindow();
            let mut pid: u32 = 0;
            let tid = if !hwnd.0.is_null() {
                GetWindowThreadProcessId(hwnd, Some(&mut pid))
            } else {
                0
            };
            if pid != 0 && pid != std::process::id() && !hwnd.0.is_null() {
                LAST_EXTERNAL_HWND.store(hwnd.0 as isize, Ordering::Relaxed);
            }

            let hkl = GetKeyboardLayout(tid);
            let lang_id = (hkl.0 as usize & 0xFFFF) as u16;
            let layout_id = format!("0x{lang_id:04X}");
            let layout_label = describe_hkl(lang_id);

            let mut process_name = "unknown".to_owned();
            if pid != 0 {
                if let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                    let mut buf = [0u16; 260];
                    let mut len = buf.len() as u32;
                    if QueryFullProcessImageNameW(
                        handle,
                        PROCESS_NAME_WIN32,
                        windows::core::PWSTR(buf.as_mut_ptr()),
                        &mut len,
                    )
                    .is_ok()
                    {
                        let full = String::from_utf16_lossy(&buf[..len as usize]);
                        if let Some(name) = full.rsplit('\\').next() {
                            process_name = name.to_owned();
                        }
                    }
                    let _ = CloseHandle(handle);
                }
            }

            let is_legacy_dtp = super::is_legacy_dtp_process(&process_name);
            let is_word_or_dtp = is_word_or_dtp_process(&process_name);
            let (rec_mode, rec_font) = super::recommend_script_for_app(&process_name, lang_id);
            ActiveAppContext {
                process_name,
                keyboard_layout_id: layout_id,
                keyboard_layout_label: layout_label,
                is_word_or_dtp,
                is_legacy_dtp,
                recommended_mode: rec_mode.to_owned(),
                recommended_font_id: rec_font,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_word_and_dtp_processes() {
        assert!(is_word_or_dtp_process("WINWORD.EXE"));
        assert!(is_word_or_dtp_process("CorelDRW.exe"));
        assert!(!is_word_or_dtp_process("chrome.exe"));
    }

    #[test]
    fn describes_kannada_and_english_hkls() {
        assert!(describe_hkl(0x044B).contains("Kannada"));
        assert!(describe_hkl(0x0409).contains("English"));
    }
}
