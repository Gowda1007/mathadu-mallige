//! Realtime hand-typing layout engine (Phonetic / KaGaPa / InScript -> Canonical Kannada Unicode).

use crate::server::ServerState;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TypingLayout {
    #[default]
    Off,
    Phonetic,
    Kagapa,
    Inscript,
}

#[derive(Clone, Debug, Default)]
pub struct TypingEngineState {
    pub layout: Arc<Mutex<TypingLayout>>,
    hook_started: Arc<AtomicBool>,
}

impl TypingEngineState {
    pub fn get_layout(&self) -> TypingLayout {
        *self.layout.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_layout(&self, next: TypingLayout) {
        if let Ok(mut guard) = self.layout.lock() {
            *guard = next;
        }
    }

    /// Starts the global keyboard hook thread on demand when a non-`Off` layout is selected.
    pub fn ensure_hook(&self, server: ServerState) {
        if self.get_layout() == TypingLayout::Off {
            return;
        }
        if self.hook_started.swap(true, Ordering::SeqCst) {
            return;
        }

        #[cfg(windows)]
        windows_hook::spawn_hook(Arc::clone(&self.layout), server);

        #[cfg(not(windows))]
        let _ = server;
    }
}

/// Converts a keystroke string using the selected hand-typing layout into canonical Kannada Unicode.
pub fn convert_hand_typing(layout: TypingLayout, text: &str) -> String {
    match layout {
        TypingLayout::Off => text.to_owned(),
        TypingLayout::Phonetic => kannada_codec::kanglish::kanglish_to_kannada(text),
        TypingLayout::Kagapa => map_chars(text, kagapa_char),
        TypingLayout::Inscript => map_chars(text, inscript_char),
    }
}

/// Computes `(backspaces_needed, suffix_to_inject)` to transition `prev` -> `next` in-place.
#[allow(dead_code)]
fn diff_replacement(prev: &str, next: &str) -> (usize, String) {
    let mut common_chars = 0usize;
    let mut common_bytes = 0usize;
    for (a, b) in prev.chars().zip(next.chars()) {
        if a != b {
            break;
        }
        common_chars += 1;
        common_bytes += a.len_utf8();
    }
    let backspaces = prev.chars().count().saturating_sub(common_chars);
    (backspaces, next[common_bytes..].to_owned())
}

fn map_chars(input: &str, mapper: fn(char) -> Option<&'static str>) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for ch in input.chars() {
        if let Some(mapped) = mapper(ch) {
            out.push_str(mapped);
        } else {
            out.push(ch);
        }
    }
    out
}

fn kagapa_char(ch: char) -> Option<&'static str> {
    Some(match ch {
        'a' => "ಅ",
        'A' => "ಆ",
        'i' => "ಇ",
        'I' => "ಈ",
        'u' => "ಉ",
        'U' => "ಊ",
        'R' => "ಋ",
        'e' => "ಎ",
        'E' => "ಏ",
        'Y' => "ಐ",
        'o' => "ಒ",
        'O' => "ಓ",
        'V' => "ಔ",
        'M' => "ಂ",
        'H' => "ಃ",
        'k' => "ಕ",
        'K' => "ಖ",
        'g' => "ಗ",
        'G' => "ಘ",
        'Z' => "ಙ",
        'c' => "ಚ",
        'C' => "ಛ",
        'j' => "ಜ",
        'J' => "ಝ",
        'z' => "ಞ",
        'q' => "ಟ",
        'Q' => "ಠ",
        'w' => "ಡ",
        'W' => "ಢ",
        'N' => "ಣ",
        't' => "ತ",
        'T' => "ಥ",
        'd' => "ದ",
        'D' => "ಧ",
        'n' => "ನ",
        'p' => "ಪ",
        'P' => "ಫ",
        'b' => "ಬ",
        'B' => "ಭ",
        'm' => "ಮ",
        'y' => "ಯ",
        'r' => "ರ",
        'l' => "ಲ",
        'v' => "ವ",
        'S' => "ಶ",
        'x' => "ಷ",
        's' => "ಸ",
        'h' => "ಹ",
        'L' => "ಳ",
        'f' => "್",
        _ => return None,
    })
}

fn inscript_char(ch: char) -> Option<&'static str> {
    Some(match ch {
        'k' => "ಕ",
        'K' => "ಖ",
        'i' => "ಗ",
        'I' => "ಘ",
        'U' => "ಙ",
        ';' => "ಚ",
        ':' => "ಛ",
        'p' => "ಜ",
        'P' => "ಝ",
        '}' => "ಞ",
        '\'' => "ಟ",
        '"' => "ಠ",
        '[' => "ಡ",
        '{' => "ಢ",
        'C' => "ಣ",
        'l' => "ತ",
        'L' => "ಥ",
        'o' => "ದ",
        'O' => "ಧ",
        'v' => "ನ",
        'h' => "ಪ",
        'H' => "ಫ",
        'y' => "ಬ",
        'Y' => "ಭ",
        'c' => "ಮ",
        '/' => "ಯ",
        'j' => "ರ",
        'n' => "ಲ",
        'b' => "ವ",
        'M' => "ಶ",
        '<' => "ಷ",
        'm' => "ಸ",
        'u' => "ಹ",
        'N' => "ಳ",
        'd' => "್",
        'e' => "ಾ",
        'f' => "ಿ",
        'r' => "ೀ",
        'g' => "ು",
        't' => "ೂ",
        'z' => "ೆ",
        's' => "ೇ",
        'w' => "ೈ",
        'a' => "ೋ",
        'q' => "ೌ",
        'x' => "ಂ",
        '_' => "ಃ",
        _ => return None,
    })
}

#[cfg(windows)]
mod windows_hook {
    use super::{convert_hand_typing, diff_replacement, TypingLayout};
    use crate::injector::{self, Key};
    use crate::server::ServerState;
    use std::sync::mpsc::{self, Sender};
    use std::sync::{Arc, Mutex, OnceLock};
    use windows::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, GetKeyState, VK_BACK, VK_CAPITAL, VK_CONTROL, VK_LWIN, VK_MENU,
        VK_RETURN, VK_RWIN, VK_SHIFT, VK_SPACE,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, GetMessageW, SetWindowsHookExW, UnhookWindowsHookEx, KBDLLHOOKSTRUCT,
        LLKHF_INJECTED, MSG, WH_KEYBOARD_LL, WM_KEYDOWN,
    };

    enum HookEvent {
        Char(char),
        Backspace,
        Reset,
    }

    static HOOK_TX: OnceLock<Sender<HookEvent>> = OnceLock::new();
    static HOOK_LAYOUT: OnceLock<Arc<Mutex<TypingLayout>>> = OnceLock::new();

    pub(super) fn spawn_hook(layout: Arc<Mutex<TypingLayout>>, server: ServerState) {
        let (tx, rx) = mpsc::channel::<HookEvent>();
        let _ = HOOK_TX.set(tx);
        let _ = HOOK_LAYOUT.set(Arc::clone(&layout));

        std::thread::Builder::new()
            .name("mallige-typing-worker".to_string())
            .spawn(move || {
                let mut raw_word = String::new();
                let mut prev_output = String::new();

                while let Ok(event) = rx.recv() {
                    let active_layout = *layout.lock().unwrap_or_else(|e| e.into_inner());
                    if active_layout == TypingLayout::Off {
                        raw_word.clear();
                        prev_output.clear();
                        continue;
                    }

                    match event {
                        HookEvent::Reset => {
                            raw_word.clear();
                            prev_output.clear();
                        }
                        HookEvent::Backspace => {
                            if raw_word.pop().is_none() {
                                prev_output.clear();
                                let _ = injector::inject_key(Key::Backspace);
                                continue;
                            }
                            if active_layout == TypingLayout::Phonetic {
                                let next_output = convert_hand_typing(active_layout, &raw_word);
                                apply_diff(&prev_output, &next_output, &server);
                                prev_output = next_output;
                            } else {
                                let _ = injector::inject_key(Key::Backspace);
                            }
                        }
                        HookEvent::Char(ch) => {
                            if active_layout == TypingLayout::Phonetic {
                                raw_word.push(ch);
                                let next_output = convert_hand_typing(active_layout, &raw_word);
                                apply_diff(&prev_output, &next_output, &server);
                                prev_output = next_output;
                            } else {
                                raw_word.clear();
                                prev_output.clear();
                                let mut buf = [0u8; 4];
                                let s = ch.encode_utf8(&mut buf);
                                let mapped = convert_hand_typing(active_layout, s);
                                let (mode, font_id, keymaps, paste) = server.injection_config();
                                let _ = injector::inject_text_with_options(
                                    &mapped, mode, &font_id, &keymaps, paste,
                                );
                            }
                        }
                    }
                }
            })
            .ok();

        std::thread::Builder::new()
            .name("mallige-typing-hook".to_string())
            .spawn(|| unsafe {
                let Ok(hook) =
                    SetWindowsHookExW(WH_KEYBOARD_LL, Some(low_level_keyboard_proc), None, 0)
                else {
                    eprintln!("Failed to install WH_KEYBOARD_LL typing hook");
                    return;
                };
                let mut msg = MSG::default();
                while GetMessageW(&mut msg, None, 0, 0).as_bool() {}
                let _ = UnhookWindowsHookEx(hook);
            })
            .ok();
    }

    fn apply_diff(prev: &str, next: &str, server: &ServerState) {
        let (backspaces, suffix) = diff_replacement(prev, next);
        if backspaces > 0 {
            let _ = injector::inject_repeated_key(Key::Backspace, backspaces);
        }
        if !suffix.is_empty() {
            let (mode, font_id, keymaps, paste) = server.injection_config();
            let _ = injector::inject_text_with_options(&suffix, mode, &font_id, &keymaps, paste);
        }
    }

    fn is_down(vk: i32) -> bool {
        unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
    }

    fn vk_to_ascii(vk: u32, shift: bool, caps: bool) -> Option<char> {
        let upper = shift ^ caps;
        match vk {
            0x41..=0x5A => {
                let base = (vk - 0x41) as u8;
                Some(if upper {
                    (b'A' + base) as char
                } else {
                    (b'a' + base) as char
                })
            }
            0x30..=0x39 => {
                let idx = (vk - 0x30) as usize;
                let normal = b"0123456789";
                let shifted = b")!@#$%^&*(";
                Some(if shift { shifted[idx] } else { normal[idx] } as char)
            }
            0xBA => Some(if shift { ':' } else { ';' }),
            0xBB => Some(if shift { '+' } else { '=' }),
            0xBC => Some(if shift { '<' } else { ',' }),
            0xBD => Some(if shift { '_' } else { '-' }),
            0xBE => Some(if shift { '>' } else { '.' }),
            0xBF => Some(if shift { '?' } else { '/' }),
            0xDB => Some(if shift { '{' } else { '[' }),
            0xDD => Some(if shift { '}' } else { ']' }),
            0xDE => Some(if shift { '"' } else { '\'' }),
            _ => None,
        }
    }

    unsafe extern "system" fn low_level_keyboard_proc(
        n_code: i32,
        w_param: WPARAM,
        l_param: LPARAM,
    ) -> LRESULT {
        if n_code < 0 {
            return unsafe { CallNextHookEx(None, n_code, w_param, l_param) };
        }

        let kbd = unsafe { &*(l_param.0 as *const KBDLLHOOKSTRUCT) };
        if (kbd.flags.0 & LLKHF_INJECTED.0) != 0 {
            return unsafe { CallNextHookEx(None, n_code, w_param, l_param) };
        }

        let layout_active = HOOK_LAYOUT
            .get()
            .and_then(|l| l.lock().ok().map(|g| *g != TypingLayout::Off))
            .unwrap_or(false);
        if !layout_active {
            return unsafe { CallNextHookEx(None, n_code, w_param, l_param) };
        }

        if w_param.0 as u32 == WM_KEYDOWN {
            let ctrl_or_alt_or_win = is_down(i32::from(VK_CONTROL.0))
                || is_down(i32::from(VK_MENU.0))
                || is_down(i32::from(VK_LWIN.0))
                || is_down(i32::from(VK_RWIN.0));
            if ctrl_or_alt_or_win {
                if let Some(tx) = HOOK_TX.get() {
                    let _ = tx.send(HookEvent::Reset);
                }
                return unsafe { CallNextHookEx(None, n_code, w_param, l_param) };
            }

            if kbd.vkCode == u32::from(VK_SPACE.0) || kbd.vkCode == u32::from(VK_RETURN.0) {
                if let Some(tx) = HOOK_TX.get() {
                    let _ = tx.send(HookEvent::Reset);
                }
                return unsafe { CallNextHookEx(None, n_code, w_param, l_param) };
            }

            if kbd.vkCode == u32::from(VK_BACK.0) {
                if let Some(tx) = HOOK_TX.get() {
                    let _ = tx.send(HookEvent::Backspace);
                }
                return LRESULT(1);
            }

            let shift = is_down(i32::from(VK_SHIFT.0));
            let caps = unsafe { (GetKeyState(i32::from(VK_CAPITAL.0)) & 0x0001) != 0 };
            if let Some(ch) = vk_to_ascii(kbd.vkCode, shift, caps) {
                if let Some(tx) = HOOK_TX.get() {
                    let _ = tx.send(HookEvent::Char(ch));
                }
                return LRESULT(1);
            }
        }

        unsafe { CallNextHookEx(None, n_code, w_param, l_param) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_phonetic_kagapa_and_inscript() {
        assert_eq!(
            convert_hand_typing(TypingLayout::Phonetic, "namaskaara"),
            "ನಮಸ್ಕಾರ"
        );
        assert_eq!(convert_hand_typing(TypingLayout::Kagapa, "k"), "ಕ");
        assert_eq!(convert_hand_typing(TypingLayout::Inscript, "k"), "ಕ");
        assert_eq!(convert_hand_typing(TypingLayout::Off, "abc"), "abc");
    }

    #[test]
    fn computes_in_place_diff_for_phonetic_typing() {
        assert_eq!(diff_replacement("ಕ್", "ಕ"), (1, "".to_string()));
        assert_eq!(diff_replacement("ನಮ", "ನಮಸ್"), (0, "ಸ್".to_string()));
    }
}
