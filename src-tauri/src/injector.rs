use crate::keymaps::{self, CustomKeymap};
use crate::server::InputMode;
use kannada_codec::LegacyFont;

const CP1252_C1_GLYPHS: [char; 32] = [
    '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}', '\u{017D}', '\u{008F}',
    '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}', '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
];

fn legacy_glyph(character: char) -> char {
    let codepoint = character as u32;
    if (0x80..=0x9F).contains(&codepoint) {
        CP1252_C1_GLYPHS[(codepoint - 0x80) as usize]
    } else {
        character
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Key {
    Space,
    Enter,
    Backspace,
}

pub fn encode_text_for_mode(
    text: &str,
    mode: InputMode,
    font_id: &str,
    custom_keymaps: &[CustomKeymap],
) -> String {
    match mode {
        InputMode::Unicode => text.to_owned(),
        InputMode::Nudi => {
            if let Some(custom) = custom_keymaps.iter().find(|k| k.id == font_id) {
                keymaps::convert_with_custom_keymap(text, custom)
            } else {
                let font = LegacyFont::from_id(font_id).unwrap_or(LegacyFont::Nudi);
                kannada_codec::unicode_to_legacy(text, font)
            }
        }
    }
}

pub fn inject_text_with_options(
    text: &str,
    mode: InputMode,
    font_id: &str,
    custom_keymaps: &[CustomKeymap],
    paste_fallback: bool,
) -> Result<(), String> {
    let ctx = crate::app_context::current_app_context();
    let effective_mode = if ctx.is_legacy_dtp {
        InputMode::Nudi
    } else if !ctx.is_word_or_dtp && ctx.recommended_mode == "unicode" {
        InputMode::Unicode
    } else {
        mode
    };
    let effective_font_id =
        if effective_mode == InputMode::Nudi && (font_id.is_empty() || font_id == "nudi") {
            ctx.recommended_font_id.as_str()
        } else {
            font_id
        };

    let encoded = encode_text_for_mode(text, effective_mode, effective_font_id, custom_keymaps);
    let effective_paste =
        paste_fallback || (effective_mode == InputMode::Nudi && ctx.is_word_or_dtp);

    #[cfg(windows)]
    {
        if effective_paste {
            let mapped: String = if effective_mode == InputMode::Nudi {
                encoded.chars().map(legacy_glyph).collect()
            } else {
                encoded
            };
            windows_impl::inject_via_paste(&mapped)
        } else {
            windows_impl::inject_text(&encoded, effective_mode)
        }
    }

    #[cfg(target_os = "macos")]
    {
        let _ = paste_fallback;
        let mapped: String = if effective_mode == InputMode::Nudi {
            encoded.chars().map(legacy_glyph).collect()
        } else {
            encoded
        };
        macos_impl::inject_text(&mapped)
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        let mapped: String = if mode == InputMode::Nudi {
            encoded.chars().map(legacy_glyph).collect()
        } else {
            encoded
        };
        if paste_fallback {
            linux_impl::inject_via_paste(&mapped)
        } else {
            linux_impl::inject_text(&mapped)
        }
    }
}

pub fn inject_key(key: Key) -> Result<(), String> {
    #[cfg(windows)]
    {
        windows_impl::inject_key(key)
    }

    #[cfg(target_os = "macos")]
    {
        macos_impl::inject_key(key)
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        linux_impl::inject_key(key)
    }
}

pub fn inject_repeated_key(key: Key, count: usize) -> Result<(), String> {
    if count == 0 {
        return Ok(());
    }

    #[cfg(windows)]
    {
        windows_impl::inject_repeated_key(key, count)
    }

    #[cfg(not(windows))]
    {
        for _ in 0..count {
            inject_key(key)?;
        }
        Ok(())
    }
}

#[cfg(windows)]
mod windows_impl {
    use super::{legacy_glyph, Key};
    use crate::server::InputMode;
    use std::mem::size_of;
    use windows::Win32::{
        Foundation::{HANDLE, HGLOBAL},
        System::{
            DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData},
            Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE},
        },
        UI::Input::KeyboardAndMouse::{
            SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS,
            KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, VIRTUAL_KEY, VK_BACK, VK_CONTROL, VK_RETURN,
            VK_SPACE, VK_V,
        },
    };

    const CF_UNICODETEXT: u32 = 13;

    pub(super) fn inject_text(text: &str, mode: InputMode) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }

        let inputs = match mode {
            InputMode::Unicode => unicode_inputs(text),
            InputMode::Nudi => legacy_inputs(text)?,
        };
        send_inputs(&inputs)
    }

    pub(super) fn inject_via_paste(text: &str) -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        let utf16: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        let byte_len = utf16.len() * size_of::<u16>();

        unsafe {
            OpenClipboard(None).map_err(|_| "Could not open Windows clipboard".to_owned())?;
            let _ = EmptyClipboard();
            let hmem: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, byte_len).map_err(|_| {
                let _ = CloseClipboard();
                "GlobalAlloc failed for clipboard".to_owned()
            })?;
            let ptr = GlobalLock(hmem) as *mut u16;
            if ptr.is_null() {
                let _ = CloseClipboard();
                return Err("GlobalLock failed for clipboard".to_owned());
            }
            std::ptr::copy_nonoverlapping(utf16.as_ptr(), ptr, utf16.len());
            let _ = GlobalUnlock(hmem);
            let set_res = SetClipboardData(CF_UNICODETEXT, Some(HANDLE(hmem.0)));
            let _ = CloseClipboard();
            set_res.map_err(|_| "SetClipboardData failed".to_owned())?;
        }

        let paste_seq = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_CONTROL,
                        wScan: 0,
                        dwFlags: KEYBD_EVENT_FLAGS(0),
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_V,
                        wScan: 0,
                        dwFlags: KEYBD_EVENT_FLAGS(0),
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_V,
                        wScan: 0,
                        dwFlags: KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_CONTROL,
                        wScan: 0,
                        dwFlags: KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
        ];
        send_inputs(&paste_seq)
    }

    pub(super) fn inject_key(key: Key) -> Result<(), String> {
        inject_repeated_key(key, 1)
    }

    pub(super) fn inject_repeated_key(key: Key, count: usize) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }

        let virtual_key = match key {
            Key::Space => VK_SPACE,
            Key::Enter => VK_RETURN,
            Key::Backspace => VK_BACK,
        };
        let inputs = (0..count)
            .flat_map(|_| key_pair(virtual_key))
            .collect::<Vec<_>>();
        send_inputs(&inputs)
    }

    fn unicode_inputs(text: &str) -> Vec<INPUT> {
        text.encode_utf16()
            .flat_map(|unit| {
                [
                    unicode_input(unit, KEYBD_EVENT_FLAGS(0)),
                    unicode_input(unit, KEYEVENTF_KEYUP),
                ]
            })
            .collect()
    }

    fn legacy_inputs(text: &str) -> Result<Vec<INPUT>, String> {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        let mut inputs = Vec::new();

        for character in normalized.chars() {
            match character {
                '\n' => inputs.extend(key_pair(VK_RETURN)),
                character => {
                    inputs.extend(unicode_inputs(&legacy_glyph(character).to_string()));
                }
            }
        }

        Ok(inputs)
    }

    fn key_pair(virtual_key: VIRTUAL_KEY) -> [INPUT; 2] {
        [
            key_input(virtual_key, KEYBD_EVENT_FLAGS(0)),
            key_input(virtual_key, KEYEVENTF_KEYUP),
        ]
    }

    fn key_input(virtual_key: VIRTUAL_KEY, flags: KEYBD_EVENT_FLAGS) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: virtual_key,
                    wScan: 0,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn unicode_input(unit: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(0),
                    wScan: unit,
                    dwFlags: KEYEVENTF_UNICODE | flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn send_inputs(inputs: &[INPUT]) -> Result<(), String> {
        if inputs.is_empty() {
            return Ok(());
        }

        let inserted = unsafe { SendInput(inputs, size_of::<INPUT>() as i32) } as usize;
        if inserted != inputs.len() {
            return Err(format!(
                "SendInput accepted {inserted} of {} events; Windows may have blocked input to the focused application",
                inputs.len()
            ));
        }

        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::Key;
    use std::io::Write;
    use std::process::{Command, Stdio};

    pub fn inject_via_paste(text: &str) -> Result<(), String> {
        use std::io::Write;
        use std::process::Stdio;
        if let Ok(mut child) = Command::new("wl-copy").stdin(Stdio::piped()).spawn() {
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|s| s.success()) {
                if let Ok(st) = Command::new("wtype")
                    .args(["-M", "ctrl", "v", "-m", "ctrl"])
                    .status()
                {
                    if st.success() {
                        return Ok(());
                    }
                }
            }
        }
        if let Ok(mut child) = Command::new("xclip")
            .args(["-selection", "clipboard"])
            .stdin(Stdio::piped())
            .spawn()
        {
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|s| s.success()) {
                if let Ok(st) = Command::new("xdotool").args(["key", "ctrl+v"]).status() {
                    if st.success() {
                        return Ok(());
                    }
                }
            }
        }
        inject_text(text)
    }

    pub fn inject_text(text: &str) -> Result<(), String> {
        let mut child = Command::new("pbcopy")
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("pbcopy failed: {e}"))?;
        if let Some(stdin) = child.stdin.as_mut() {
            stdin
                .write_all(text.as_bytes())
                .map_err(|e| format!("pbcopy write failed: {e}"))?;
        }
        let status = child
            .wait()
            .map_err(|e| format!("pbcopy wait failed: {e}"))?;
        if !status.success() {
            return Err("pbcopy exited with an error".into());
        }
        let paste = Command::new("osascript")
            .args([
                "-e",
                "tell application \"System Events\" to keystroke \"v\" using command down",
            ])
            .status()
            .map_err(|e| format!("osascript failed: {e}"))?;
        if paste.success() {
            Ok(())
        } else {
            Err("macOS Accessibility permission may be required for System Events".into())
        }
    }

    pub fn inject_key(key: Key) -> Result<(), String> {
        let code = match key {
            Key::Space => "49",
            Key::Enter => "36",
            Key::Backspace => "51",
        };
        let status = Command::new("osascript")
            .args([
                "-e",
                &format!("tell application \"System Events\" to key code {code}"),
            ])
            .status()
            .map_err(|e| format!("osascript key failed: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err("macOS Accessibility permission may be required for System Events".into())
        }
    }
}

#[cfg(all(not(windows), not(target_os = "macos")))]
mod linux_impl {
    use super::Key;
    use std::process::Command;

    pub fn inject_via_paste(text: &str) -> Result<(), String> {
        use std::io::Write;
        use std::process::Stdio;
        if let Ok(mut child) = Command::new("wl-copy").stdin(Stdio::piped()).spawn() {
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|s| s.success()) {
                if let Ok(st) = Command::new("wtype")
                    .args(["-M", "ctrl", "v", "-m", "ctrl"])
                    .status()
                {
                    if st.success() {
                        return Ok(());
                    }
                }
            }
        }
        if let Ok(mut child) = Command::new("xclip")
            .args(["-selection", "clipboard"])
            .stdin(Stdio::piped())
            .spawn()
        {
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|s| s.success()) {
                if let Ok(st) = Command::new("xdotool").args(["key", "ctrl+v"]).status() {
                    if st.success() {
                        return Ok(());
                    }
                }
            }
        }
        inject_text(text)
    }

    pub fn inject_text(text: &str) -> Result<(), String> {
        if let Ok(status) = Command::new("wtype").arg(text).status() {
            if status.success() {
                return Ok(());
            }
        }
        if let Ok(status) = Command::new("xdotool")
            .args(["type", "--clearmodifiers", "--delay", "0", "--", text])
            .status()
        {
            if status.success() {
                return Ok(());
            }
        }
        Err("Install xdotool (X11) or wtype (Wayland) to enable Linux keystroke typing.".into())
    }

    pub fn inject_key(key: Key) -> Result<(), String> {
        let (w_key, x_key) = match key {
            Key::Space => ("space", "space"),
            Key::Enter => ("Return", "Return"),
            Key::Backspace => ("BackSpace", "BackSpace"),
        };
        if let Ok(status) = Command::new("wtype").args(["-k", w_key]).status() {
            if status.success() {
                return Ok(());
            }
        }
        if let Ok(status) = Command::new("xdotool").args(["key", x_key]).status() {
            if status.success() {
                return Ok(());
            }
        }
        Err("Install xdotool (X11) or wtype (Wayland) to enable Linux keystroke typing.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::{encode_text_for_mode, legacy_glyph};
    use crate::server::InputMode;

    #[test]
    fn legacy_glyphs_use_cp1252_for_the_c1_range() {
        assert_eq!(legacy_glyph('\u{0080}'), '\u{20AC}');
        assert_eq!(legacy_glyph('\u{0091}'), '\u{2018}');
        assert_eq!(legacy_glyph('\u{0093}'), '\u{201C}');
        assert_eq!(legacy_glyph('\u{009F}'), '\u{0178}');
        assert_eq!(legacy_glyph('\u{0081}'), '\u{0081}');
        assert_eq!(legacy_glyph('A'), 'A');
        assert_eq!(legacy_glyph('À'), 'À');
        assert_eq!(legacy_glyph('😀'), '😀');
    }

    #[test]
    fn unicode_mode_keeps_the_original_text() {
        assert_eq!(
            encode_text_for_mode("ಕನ್ನಡ", InputMode::Unicode, "nudi", &[]),
            "ಕನ್ನಡ"
        );
    }

    #[test]
    fn nudi_mode_uses_the_deterministic_codec() {
        assert_eq!(
            encode_text_for_mode("ಕರ್ನಾಟಕ", InputMode::Nudi, "nudi", &[]),
            "PÀgï£ÁlPÀ"
        );
    }
}
