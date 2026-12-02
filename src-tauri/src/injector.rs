use crate::server::InputMode;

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

fn text_for_mode(text: &str, mode: InputMode) -> String {
    match mode {
        InputMode::Unicode => text.to_owned(),
        InputMode::Nudi => kannada_codec::unicode_to_nudi(text),
    }
}

pub fn inject_text(text: &str, mode: InputMode) -> Result<(), String> {
    let encoded = text_for_mode(text, mode);

    #[cfg(windows)]
    {
        windows_impl::inject_text(&encoded, mode)
    }

    #[cfg(not(windows))]
    {
        let _ = encoded;
        Err("SendInput is available only on Windows".into())
    }
}

pub fn inject_key(key: Key) -> Result<(), String> {
    #[cfg(windows)]
    {
        windows_impl::inject_key(key)
    }

    #[cfg(not(windows))]
    {
        let _ = key;
        Err("SendInput is available only on Windows".into())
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
        let _ = (key, count);
        Err("SendInput is available only on Windows".into())
    }
}

#[cfg(windows)]
mod windows_impl {
    use super::{legacy_glyph, Key};
    use crate::server::InputMode;
    use std::mem::size_of;
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP,
        KEYEVENTF_UNICODE, VIRTUAL_KEY, VK_BACK, VK_RETURN, VK_SPACE,
    };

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

#[cfg(test)]
mod tests {
    use super::{legacy_glyph, text_for_mode};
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
        assert_eq!(text_for_mode("ಕನ್ನಡ", InputMode::Unicode), "ಕನ್ನಡ");
    }

    #[test]
    fn nudi_mode_uses_the_deterministic_codec() {
        assert_eq!(text_for_mode("ಕರ್ನಾಟಕ", InputMode::Nudi), "PÀgï£ÁlPÀ");
    }
}
