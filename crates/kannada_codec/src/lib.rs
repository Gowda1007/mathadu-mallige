pub mod kanglish;
mod sanchaya_maps;

pub use kanglish::kanglish_to_kannada;

const VIRAMA: char = '್';
const REPH: &str = "ð";
const SPACER: char = 'ö';
const VOWEL_LENGTH: char = 'ೕ';

const INDEPENDENT_VOWELS: &[(char, &str)] = &[
    ('ಅ', "C"),
    ('ಆ', "D"),
    ('ಇ', "E"),
    ('ಈ', "F"),
    ('ಉ', "G"),
    ('ಊ', "H"),
    ('ಋ', "IÄ"),
    ('ೠ', "IÆ"),
    ('ಎ', "J"),
    ('ಏ', "K"),
    ('ಐ', "L"),
    ('ಒ', "M"),
    ('ಓ', "N"),
    ('ಔ', "O"),
];

const MODIFIERS: &[(char, &str)] = &[('ಂ', "A"), ('ಃ', "B")];
const DIGITS: &[(char, char)] = &[
    ('೦', '0'),
    ('೧', '1'),
    ('೨', '2'),
    ('೩', '3'),
    ('೪', '4'),
    ('೫', '5'),
    ('೬', '6'),
    ('೭', '7'),
    ('೮', '8'),
    ('೯', '9'),
];

#[derive(Clone, Copy)]
struct Consonant {
    unicode: char,
    bare: &'static str,
    halant: &'static str,
    forms: [&'static str; 12],
    vattu: &'static str,
}

const CONSONANTS: &[Consonant] = &[
    Consonant {
        unicode: 'ಕ',
        bare: "PÀ",
        halant: "Pï",
        forms: [
            "PÁ", "Q", "QÃ", "PÀÄ", "PÀÆ", "PÀÈ", "PÉ", "PÉÃ", "PÉÊ", "PÉÆ", "PÉÆÃ", "PË",
        ],
        vattu: "Ì",
    },
    Consonant {
        unicode: 'ಖ',
        bare: "R",
        halant: "Sï",
        forms: [
            "SÁ", "T", "TÃ", "RÄ", "RÆ", "RÈ", "SÉ", "SÉÃ", "SÉÊ", "SÉÆ", "SÉÆÃ", "SË",
        ],
        vattu: "Í",
    },
    Consonant {
        unicode: 'ಗ',
        bare: "UÀ",
        halant: "Uï",
        forms: [
            "UÁ", "V", "VÃ", "UÀÄ", "UÀÆ", "UÀÈ", "UÉ", "UÉÃ", "UÉÊ", "UÉÆ", "UÉÆÃ", "UË",
        ],
        vattu: "Î",
    },
    Consonant {
        unicode: 'ಘ',
        bare: "WÀ",
        halant: "Wï",
        forms: [
            "WÁ", "X", "XÃ", "WÀÄ", "WÀÆ", "WÀÈ", "WÉ", "WÉÃ", "WÉÊ", "WÉÆ", "WÉÆÃ", "WË",
        ],
        vattu: "Ï",
    },
    Consonant {
        unicode: 'ಙ',
        bare: "Y",
        halant: "Yï",
        forms: ["", "", "", "", "", "", "", "", "", "", "", ""],
        vattu: "Ð",
    },
    Consonant {
        unicode: 'ಚ',
        bare: "ZÀ",
        halant: "Zï",
        forms: [
            "ZÁ", "a", "aÃ", "ZÀÄ", "ZÀÆ", "ZÀÈ", "ZÉ", "ZÉÃ", "ZÉÊ", "ZÉÆ", "ZÉÆÃ", "ZË",
        ],
        vattu: "Ñ",
    },
    Consonant {
        unicode: 'ಛ',
        bare: "bÀ",
        halant: "bï",
        forms: [
            "bÁ", "c", "cÃ", "bÀÄ", "bÀÆ", "bÀÈ", "bÉ", "bÉÃ", "bÉÊ", "bÉÆ", "bÉÆÃ", "bË",
        ],
        vattu: "Ò",
    },
    Consonant {
        unicode: 'ಜ',
        bare: "d",
        halant: "eï",
        forms: [
            "eÁ", "f", "fÃ", "dÄ", "dÆ", "dÈ", "eÉ", "eÉÃ", "eÉÊ", "eÉÆ", "eÉÆÃ", "eË",
        ],
        vattu: "Ó",
    },
    Consonant {
        unicode: 'ಝ',
        bare: "gÀhÄ",
        halant: "gÀhiï",
        forms: [
            "gÀhiÁ", "jhÄ", "jhÄÃ", "gÀhÄÄ", "gÀhÄÆ", "gÀhÄÈ", "gÉhÄ", "gÉhÄÃ", "gÉhÄÊ", "gÉhÆ",
            "gÉhÆÃ", "gÀhiË",
        ],
        vattu: "Ô",
    },
    Consonant {
        unicode: 'ಞ',
        bare: "k",
        halant: "kï",
        forms: ["", "", "", "", "", "", "", "", "", "", "", ""],
        vattu: "Õ",
    },
    Consonant {
        unicode: 'ಟ',
        bare: "l",
        halant: "mï",
        forms: [
            "mÁ", "n", "nÃ", "lÄ", "lÆ", "lÈ", "mÉ", "mÉÃ", "mÉÊ", "mÉÆ", "mÉÆÃ", "mË",
        ],
        vattu: "Ö",
    },
    Consonant {
        unicode: 'ಠ',
        bare: "oÀ",
        halant: "oï",
        forms: [
            "oÁ", "p", "pÃ", "oÀÄ", "oÀÆ", "oÀÈ", "oÉ", "oÉÃ", "oÉÊ", "oÉÆ", "oÉÆÃ", "oË",
        ],
        vattu: "×",
    },
    Consonant {
        unicode: 'ಡ',
        bare: "qÀ",
        halant: "qï",
        forms: [
            "qÁ", "r", "rÃ", "qÀÄ", "qÀÆ", "qÀÈ", "qÉ", "qÉÃ", "qÉÊ", "qÉÆ", "qÉÆÃ", "qË",
        ],
        vattu: "Ø",
    },
    Consonant {
        unicode: 'ಢ',
        bare: "qsÀ",
        halant: "qsï",
        forms: [
            "qsÁ", "rü", "rüÃ", "qsÀÄ", "qsÀÆ", "qsÀÈ", "qsÉ", "qsÉÃ", "qsÉÊ", "qsÉÆ", "qsÉÆÃ",
            "qsË",
        ],
        vattu: "Ù",
    },
    Consonant {
        unicode: 'ಣ',
        bare: "t",
        halant: "uï",
        forms: [
            "uÁ", "tÂ", "tÂÃ", "tÄ", "tÆ", "tÈ", "uÉ", "uÉÃ", "uÉÊ", "uÉÆ", "uÉÆÃ", "uË",
        ],
        vattu: "Ú",
    },
    Consonant {
        unicode: 'ತ',
        bare: "vÀ",
        halant: "vï",
        forms: [
            "vÁ", "w", "wÃ", "vÀÄ", "vÀÆ", "vÀÈ", "vÉ", "vÉÃ", "vÉÊ", "vÉÆ", "vÉÆÃ", "vË",
        ],
        vattu: "Û",
    },
    Consonant {
        unicode: 'ಥ',
        bare: "xÀ",
        halant: "xï",
        forms: [
            "xÁ", "y", "yÃ", "xÀÄ", "xÀÆ", "xÀÈ", "xÉ", "xÉÃ", "xÉÊ", "xÉÆ", "xÉÆÃ", "xË",
        ],
        vattu: "Ü",
    },
    Consonant {
        unicode: 'ದ',
        bare: "zÀ",
        halant: "zï",
        forms: [
            "zÁ", "¢", "¢Ã", "zÀÄ", "zÀÆ", "zÀÈ", "zÉ", "zÉÃ", "zÉÊ", "zÉÆ", "zÉÆÃ", "zË",
        ],
        vattu: "Ý",
    },
    Consonant {
        unicode: 'ಧ',
        bare: "zsÀ",
        halant: "zsï",
        forms: [
            "zsÁ", "¢ü", "¢üÃ", "zsÀÄ", "zsÀÆ", "zsÀÈ", "zsÉ", "zsÉÃ", "zsÉÊ", "zsÉÆ", "zsÉÆÃ",
            "zsË",
        ],
        vattu: "Þ",
    },
    Consonant {
        unicode: 'ನ',
        bare: "£À",
        halant: "£ï",
        forms: [
            "£Á", "¤", "¤Ã", "£ÀÄ", "£ÀÆ", "£ÀÈ", "£É", "£ÉÃ", "£ÉÊ", "£ÉÆ", "£ÉÆÃ", "£Ë",
        ],
        vattu: "ß",
    },
    Consonant {
        unicode: 'ಪ',
        bare: "¥À",
        halant: "¥ï",
        forms: [
            "¥Á", "¦", "¦Ã", "¥ÀÅ", "¥ÀÇ", "¥ÀÈ", "¥É", "¥ÉÃ", "¥ÉÊ", "¥ÉÆ", "¥ÉÆÃ", "¥Ë",
        ],
        vattu: "à",
    },
    Consonant {
        unicode: 'ಫ',
        bare: "¥sÀ",
        halant: "¥sï",
        forms: [
            "¥sÁ",
            "¦ü",
            "¦üÃ",
            "¥sÀÄ",
            "¥sÀÆ",
            "¥sÀÈ",
            "¥sÉ",
            "¥sÉÃ",
            "¥sÉÊ",
            "¥sÉÆ",
            "¥sÉÆÃ",
            "¥sË",
        ],
        vattu: "á",
    },
    Consonant {
        unicode: 'ಬ',
        bare: "§",
        halant: "¨ï",
        forms: [
            "¨Á", "©", "©Ã", "§Ä", "§Æ", "§È", "¨É", "¨ÉÃ", "¨ÉÊ", "¨ÉÆ", "¨ÉÆÃ", "¨Ë",
        ],
        vattu: "â",
    },
    Consonant {
        unicode: 'ಭ',
        bare: "¨sÀ",
        halant: "¨sï",
        forms: [
            "¨sÁ",
            "©ü",
            "©üÃ",
            "¨sÀÄ",
            "¨sÀÆ",
            "¨sÀÈ",
            "¨sÉ",
            "¨sÉÃ",
            "¨sÉÊ",
            "¨sÉÆ",
            "¨sÉÆÃ",
            "¨sË",
        ],
        vattu: "ã",
    },
    Consonant {
        unicode: 'ಮ',
        bare: "ªÀÄ",
        halant: "ªÀiï",
        forms: [
            "ªÀiÁ", "«Ä", "«ÄÃ", "ªÀÄÄ", "ªÀÄÆ", "ªÀÄÈ", "ªÉÄ", "ªÉÄÃ", "ªÉÄÊ", "ªÉÆ", "ªÉÆÃ",
            "ªÀiË",
        ],
        vattu: "ä",
    },
    Consonant {
        unicode: 'ಯ',
        bare: "AiÀÄ",
        halant: "AiÀiï",
        forms: [
            "AiÀiÁ", "¬Ä", "¬ÄÃ", "AiÀÄÄ", "AiÀÄÆ", "AiÀÄÈ", "AiÉÄ", "AiÉÄÃ", "AiÉÄÊ", "AiÉÆ",
            "AiÉÆÃ", "AiÀiË",
        ],
        vattu: "å",
    },
    Consonant {
        unicode: 'ರ',
        bare: "gÀ",
        halant: "gï",
        forms: [
            "gÁ", "j", "jÃ", "gÀÄ", "gÀÆ", "gÀÈ", "gÉ", "gÉÃ", "gÉÊ", "gÉÆ", "gÉÆÃ", "gË",
        ],
        vattu: "æ",
    },
    Consonant {
        unicode: 'ಲ',
        bare: "®",
        halant: "¯ï",
        forms: [
            "¯Á", "°", "°Ã", "®Ä", "®Æ", "®È", "¯É", "¯ÉÃ", "¯ÉÊ", "¯ÉÆ", "¯ÉÆÃ", "¯Ë",
        ],
        vattu: "è",
    },
    Consonant {
        unicode: 'ವ',
        bare: "ªÀ",
        halant: "ªï",
        forms: [
            "ªÁ", "«", "«Ã", "ªÀÅ", "ªÀÇ", "ªÀÈ", "ªÉ", "ªÉÃ", "ªÉÊ", "ªÉÇ", "ªÉÇÃ", "ªË",
        ],
        vattu: "é",
    },
    Consonant {
        unicode: 'ಶ',
        bare: "±À",
        halant: "±ï",
        forms: [
            "±Á", "²", "²Ã", "±ÀÄ", "±ÀÆ", "±ÀÈ", "±É", "±ÉÃ", "±ÉÊ", "±ÉÆ", "±ÉÆÃ", "±Ë",
        ],
        vattu: "ê",
    },
    Consonant {
        unicode: 'ಷ',
        bare: "µÀ",
        halant: "µï",
        forms: [
            "µÁ", "¶", "¶Ã", "µÀÄ", "µÀÆ", "µÀÈ", "µÉ", "µÉÃ", "µÉÊ", "µÉÆ", "µÉÆÃ", "µË",
        ],
        vattu: "ë",
    },
    Consonant {
        unicode: 'ಸ',
        bare: "¸À",
        halant: "¸ï",
        forms: [
            "¸Á", "¹", "¹Ã", "¸ÀÄ", "¸ÀÆ", "¸ÀÈ", "¸É", "¸ÉÃ", "¸ÉÊ", "¸ÉÆ", "¸ÉÆÃ", "¸Ë",
        ],
        vattu: "ì",
    },
    Consonant {
        unicode: 'ಹ',
        bare: "ºÀ",
        halant: "ºï",
        forms: [
            "ºÁ", "»", "»Ã", "ºÀÄ", "ºÀÆ", "ºÀÈ", "ºÉ", "ºÉÃ", "ºÉÊ", "ºÉÆ", "ºÉÆÃ", "ºË",
        ],
        vattu: "í",
    },
    Consonant {
        unicode: 'ಳ',
        bare: "¼À",
        halant: "¼ï",
        forms: [
            "¼Á", "½", "½Ã", "¼ÀÄ", "¼ÀÆ", "¼ÀÈ", "¼É", "¼ÉÃ", "¼ÉÊ", "¼ÉÆ", "¼ÉÆÃ", "¼Ë",
        ],
        vattu: "î",
    },
];

/// Converts Kannada Unicode text to the legacy Nudi font encoding.
///
/// Spaces, punctuation, unsupported characters, and join controls are passed through.
pub fn unicode_to_nudi(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut output = String::new();
    let mut index = 0;

    while index < chars.len() {
        // Sanchaya Nudi/Baraha mappings (GPL-3.0-or-later):
        // https://github.com/sanchaya/kannada-font-converter
        if chars[index] == 'ಕ'
            && chars.get(index + 1) == Some(&VIRAMA)
            && chars.get(index + 2) == Some(&'ಷ')
        {
            output.push('x');
            index += 3;
        } else if chars[index] == 'ಜ'
            && chars.get(index + 1) == Some(&VIRAMA)
            && chars.get(index + 2) == Some(&'ಞ')
        {
            output.push_str("GY");
            index += 3;
        } else if let Some(entry) = find_consonant(chars[index]) {
            if let Some((matra, consumed)) = parse_matra(&chars, index + 1) {
                if let Some(encoded) = encode_consonant(chars[index], Some(matra), false) {
                    output.push_str(&encoded);
                    index += 1 + consumed;
                    continue;
                }
            }

            if chars.get(index + 1) == Some(&VIRAMA) {
                output.push_str(entry.halant);
                index += 2;
            } else {
                output.push_str(entry.bare);
                index += 1;
            }
        } else if let Some((_, legacy)) = INDEPENDENT_VOWELS
            .iter()
            .find(|&&(unicode, _)| unicode == chars[index])
        {
            output.push_str(legacy);
            index += 1;
        } else if let Some((_, legacy)) = MODIFIERS
            .iter()
            .find(|&&(unicode, _)| unicode == chars[index])
        {
            output.push_str(legacy);
            index += 1;
        } else if let Some((_, ascii)) =
            DIGITS.iter().find(|&&(unicode, _)| unicode == chars[index])
        {
            output.push(*ascii);
            index += 1;
        } else if chars[index] == VIRAMA {
            output.push('ï');
            index += 1;
        } else if chars[index] == 'ಽ' {
            output.push('„');
            index += 1;
        } else {
            output.push(chars[index]);
            index += 1;
        }
    }

    output
}

/// Converts legacy Nudi font-encoded text to Kannada Unicode.
///
/// Unrecognized bytes are passed through unchanged. Since legacy Nudi reuses
/// ASCII bytes, recognized sequences are decoded even inside mixed text.
/// The ambiguous `xï` sequence is decoded as `ಕ್ಷ್` before a consonant and
/// as `ಥ್` otherwise.
pub fn nudi_to_unicode(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut output = String::new();
    let mut index = 0;

    while index < chars.len() {
        if chars[index] == '°'
            && index > 0
            && chars[index - 1].is_ascii_digit()
        {
            output.push('°');
            index += 1;
            continue;
        }
        if chars[index] == 'x'
            && chars.get(index + 1) == Some(&'ï')
            && starts_with_consonant_encoding(&chars, index + 2)
        {
            output.push_str("ಕ್ಷ್");
            index += 2;
        } else if let Some((decoded, consumed)) = decode_cluster(&chars, index) {
            output.push_str(&decoded);
            index += consumed;
        } else if let Some((decoded, consumed)) = decode_simple(&chars, index) {
            output.push_str(&decoded);
            index += consumed;
        } else {
            output.push(chars[index]);
            index += 1;
        }
    }

    output
}

fn starts_with_consonant_encoding(chars: &[char], start: usize) -> bool {
    decode_cluster(chars, start)
        .or_else(|| decode_simple(chars, start))
        .is_some_and(|(decoded, _)| decoded.chars().any(|ch| find_consonant(ch).is_some()))
}

fn encode_consonant(
    consonant: char,
    matra: Option<usize>,
    trailing_halant: bool,
) -> Option<String> {
    let entry = find_consonant(consonant)?;
    if trailing_halant {
        return matra.is_none().then(|| entry.halant.to_owned());
    }

    match matra {
        Some(index) => entry
            .forms
            .get(index)
            .filter(|&&form| !form.is_empty())
            .map(|&form| form.to_owned()),
        None => Some(entry.bare.to_owned()),
    }
}

fn parse_matra(chars: &[char], start: usize) -> Option<(usize, usize)> {
    match chars.get(start).copied()? {
        'ಾ' => Some((0, 1)),
        'ಿ' if chars.get(start + 1) == Some(&VOWEL_LENGTH) => Some((2, 2)),
        'ಿ' => Some((1, 1)),
        'ೀ' => Some((2, 1)),
        'ು' => Some((3, 1)),
        'ೂ' => Some((4, 1)),
        'ೃ' => Some((5, 1)),
        'ೆ' if chars.get(start + 1) == Some(&'ೖ') => Some((8, 2)),
        'ೆ' if chars.get(start + 1) == Some(&'ೂ') && chars.get(start + 2) == Some(&VOWEL_LENGTH) => {
            Some((10, 3))
        }
        'ೆ' if chars.get(start + 1) == Some(&'ೂ') => Some((9, 2)),
        'ೆ' if chars.get(start + 1) == Some(&VOWEL_LENGTH) => Some((7, 2)),
        'ೆ' => Some((6, 1)),
        'ೇ' => Some((7, 1)),
        'ೈ' => Some((8, 1)),
        'ೊ' => Some((9, 1)),
        'ೋ' => Some((10, 1)),
        'ೌ' => Some((11, 1)),
        _ => None,
    }
}

fn find_consonant(ch: char) -> Option<&'static Consonant> {
    CONSONANTS.iter().find(|entry| entry.unicode == ch)
}

fn decode_cluster(chars: &[char], start: usize) -> Option<(String, usize)> {
    let input: String = chars[start..].iter().collect();
    let mut best: Option<(String, usize, usize)> = None;

    for entry in CONSONANTS {
        for matra_index in 0..=12 {
            let form = if matra_index == 0 {
                entry.bare
            } else {
                entry.forms[matra_index - 1]
            };
            if form.is_empty() {
                continue;
            }

            let expected_tail = match matra_index {
                3 | 8 | 11 => Some('Ã'),
                9 => Some('Ê'),
                _ => None,
            };
            let prefix = match expected_tail {
                Some(tail) if form.ends_with(tail) => &form[..form.len() - tail.len_utf8()],
                _ => form,
            };
            let Some(remainder) = input.strip_prefix(prefix) else {
                continue;
            };

            let (has_reph, vattus, consumed_legacy) = parse_cluster_suffix(remainder);
            if !has_reph && vattus.is_empty() {
                continue;
            }

            let after_vattus = &remainder[consumed_legacy..];
            let actual_tail = after_vattus
                .chars()
                .next()
                .filter(|ch| *ch == 'Ã' || *ch == 'Ê');
            if actual_tail != expected_tail {
                continue;
            }
            let mut consumed =
                prefix.chars().count() + remainder[..consumed_legacy].chars().count();
            if actual_tail.is_some() {
                consumed += 1;
            }

            let mut decoded = String::new();
            if has_reph {
                decoded.push('ರ');
                decoded.push(VIRAMA);
            }
            decoded.push(entry.unicode);

            for &vattu in &vattus {
                decoded.push(VIRAMA);
                decoded.push(vattu);
            }

            if matra_index > 0 {
                if let Some(sign) = matra_char(matra_index - 1) {
                    decoded.push(sign);
                }
            }

            while let Some((modifier, count)) = match_modifier(&chars[start + consumed..]) {
                decoded.push(modifier);
                consumed += count;
            }

            let score = prefix.chars().count() + vattus.len() + usize::from(has_reph);
            if best
                .as_ref()
                .is_none_or(|(_, _, best_score)| score > *best_score)
            {
                best = Some((decoded, consumed, score));
            }
        }
    }

    best.map(|(decoded, consumed, _)| (decoded, consumed))
}

fn parse_cluster_suffix(input: &str) -> (bool, Vec<char>, usize) {
    let mut chars = input.chars().peekable();
    let mut consumed = 0;
    let has_reph = input.starts_with(REPH);
    if has_reph {
        for ch in REPH.chars() {
            chars.next();
            consumed += ch.len_utf8();
        }
    }

    let mut vattus = Vec::new();
    loop {
        if chars.peek() == Some(&SPACER) {
            chars.next();
            consumed += SPACER.len_utf8();
        }
        let Some(ch) = chars.peek().copied() else {
            break;
        };
        let Some(vattu) = vattu_for_code(ch) else {
            break;
        };
        chars.next();
        consumed += ch.len_utf8();
        vattus.push(vattu);
    }

    (has_reph, vattus, consumed)
}

fn vattu_for_code(code: char) -> Option<char> {
    if code == 'ç' {
        return Some('ರ');
    }
    CONSONANTS
        .iter()
        .find(|entry| entry.vattu.chars().count() == 1 && entry.vattu.starts_with(code))
        .map(|entry| entry.unicode)
}

fn matra_char(index: usize) -> Option<char> {
    match index {
        0 => Some('ಾ'),
        1 => Some('ಿ'),
        2 => Some('ೀ'),
        3 => Some('ು'),
        4 => Some('ೂ'),
        5 => Some('ೃ'),
        6 => Some('ೆ'),
        7 => Some('ೇ'),
        8 => Some('ೈ'),
        9 => Some('ೊ'),
        10 => Some('ೋ'),
        11 => Some('ೌ'),
        _ => None,
    }
}

fn match_modifier(chars: &[char]) -> Option<(char, usize)> {
    let ch = *chars.first()?;
    MODIFIERS
        .iter()
        .find(|&&(_, legacy)| legacy.chars().count() == 1 && legacy.starts_with(ch))
        .map(|&(unicode, legacy)| (unicode, legacy.chars().count()))
}

fn decode_simple(chars: &[char], start: usize) -> Option<(String, usize)> {
    let input: String = chars[start..].iter().collect();
    let mut best: Option<(String, usize)> = None;

    for (legacy, unicode) in [("GY", "ಜ್ಞ"), ("x", "ಕ್ಷ"), ("ï", "್")] {
        if input.starts_with(legacy) {
            choose_longest(&mut best, unicode.to_owned(), legacy);
        }
    }

    for &(unicode, legacy) in INDEPENDENT_VOWELS.iter().chain(MODIFIERS) {
        if input.starts_with(legacy) {
            choose_longest(&mut best, unicode.to_string(), legacy);
        }
    }

    for entry in CONSONANTS {
        for &(unicode, legacy) in &[(entry.unicode, entry.bare), (entry.unicode, entry.halant)] {
            if !legacy.is_empty() && input.starts_with(legacy) {
                let decoded = if legacy == entry.halant {
                    format!("{}{VIRAMA}", unicode)
                } else {
                    unicode.to_string()
                };
                choose_longest(&mut best, decoded, legacy);
            }
        }

        for (index, &legacy) in entry.forms.iter().enumerate() {
            if !legacy.is_empty() && input.starts_with(legacy) {
                let mut decoded = entry.unicode.to_string();
                if let Some(sign) = matra_char(index) {
                    decoded.push(sign);
                }
                choose_longest(&mut best, decoded, legacy);
            }
        }
    }

    if input.starts_with("„") {
        choose_longest(&mut best, "ಽ".to_owned(), "„");
    }

    if let Some(&digit) = chars.get(start) {
        if digit.is_ascii_digit() {
            if let Some((unicode, _)) = DIGITS.iter().find(|&&(_, ascii)| ascii == digit) {
                choose_longest(&mut best, unicode.to_string(), &input[..digit.len_utf8()]);
            }
        }
    }

    best
}

fn choose_longest(best: &mut Option<(String, usize)>, decoded: String, legacy: &str) {
    let consumed = legacy.chars().count();
    if best
        .as_ref()
        .is_none_or(|(_, best_consumed)| consumed > *best_consumed)
    {
        *best = Some((decoded, consumed));
    }
}

#[cfg(test)]
mod tests {
    use super::{nudi_to_unicode, unicode_to_nudi};

    #[test]
    fn encodes_required_nudi_clusters() {
        let cases = [
            ("ಕರ್ನಾಟಕ", "PÀgï£ÁlPÀ"),
            ("ಸರ್ವಜ್ಞ", "¸ÀgïªÀGY"),
            ("ಸ್ತ್ರೀ", "¸ïvïjÃ"),
            ("ಲಕ್ಷ್ಮೀ", "®xï«ÄÃ"),
            ("ಜ್ಞಾನ", "GYಾ£À"),
        ];

        for (unicode, nudi) in cases {
            assert_eq!(unicode_to_nudi(unicode), nudi, "{unicode}");
        }
    }

    #[test]
    fn encodes_reph_and_vattakshara_ordering() {
        let cases = [
            ("ರ್ಕ", "gïPÀ"),
            ("ಕ್ರಿ", "Pïj"),
            ("ತ್ರ", "vïgÀ"),
            ("ಸ್ತ್ರೀ", "¸ïvïjÃ"),
        ];

        for (unicode, nudi) in cases {
            assert_eq!(unicode_to_nudi(unicode), nudi, "{unicode}");
            assert_eq!(nudi_to_unicode(nudi), unicode, "{nudi}");
        }
    }

    #[test]
    fn round_trips_required_nudi_clusters() {
        for input in ["ಕರ್ನಾಟಕ", "ಸರ್ವಜ್ಞ", "ಸ್ತ್ರೀ", "ಲಕ್ಷ್ಮೀ", "ಜ್ಞಾನ"]
        {
            assert_eq!(nudi_to_unicode(&unicode_to_nudi(input)), input);
        }
    }

    #[test]
    fn round_trips_words_punctuation_spaces_and_newlines() {
        let input = "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?\nನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ.";
        assert_eq!(nudi_to_unicode(&unicode_to_nudi(input)), input);
    }

    #[test]
    fn accepts_decomposed_matras_and_join_controls() {
        let input = "ಕೋ"; // E + UU + vowel length mark
        assert_eq!(unicode_to_nudi(input), "PÉÆÃ");
        assert_eq!(unicode_to_nudi("ಕ್ಷ"), "x");
        assert_eq!(unicode_to_nudi("ಕ್‍ಷ"), "Pï‍µÀ");
        assert_eq!(unicode_to_nudi("ಕ್‌ಷ"), "Pï‌µÀ");
        assert_eq!(nudi_to_unicode("PÉÆÃ"), "ಕೋ");
    }

    #[test]
    fn encodes_canonical_and_decomposed_vowel_signs() {
        let cases = [
            ("ಕೈ", "PÉÊ"),
            ("ಕೈ", "PÉÊ"),
            ("ಕೊ", "PÉÆ"),
            ("ಕೊ", "PÉÆ"),
            ("ಕೋ", "PÉÆÃ"),
            ("ಕೋ", "PÉÆÃ"),
            ("ಕೌ", "PË"),
        ];

        for (unicode, nudi) in cases {
            assert_eq!(unicode_to_nudi(unicode), nudi, "{unicode}");
        }
    }

    #[test]
    fn preserves_join_controls_in_legacy_output() {
        for (unicode, nudi) in [("ಕ್‍ಷ", "Pï‍µÀ"), ("ಕ್‌ಷ", "Pï‌µÀ")] {
            assert_eq!(unicode_to_nudi(unicode), nudi);
            assert_eq!(nudi_to_unicode(nudi), unicode);
        }
    }

    #[test]
    fn resolves_the_ambiguous_ksha_halant_sequence_contextually() {
        assert_eq!(nudi_to_unicode("xï«ÄÃ"), "ಕ್ಷ್ಮೀ");
        assert_eq!(nudi_to_unicode("xï"), "ಥ್");
    }

    #[test]
    fn preserves_non_kannada_text_and_unknown_legacy_bytes() {
        assert_eq!(unicode_to_nudi("Hello, 123!\n"), "Hello, 123!\n");
        assert_eq!(nudi_to_unicode("!?\n"), "!?\n");
    }

    #[test]
    fn covers_vowels_modifiers_digits_and_ascii_punctuation() {
        assert_eq!(
            unicode_to_nudi("ಋ ಕೃ ಂಃ ೦೧೨೩೪೫೬೭೮೯"),
            "IÄ PÀÈ AB 0123456789"
        );
        assert_eq!(
            nudi_to_unicode("IÄ PÀÈ AB 0123456789"),
            "ಋ ಕೃ ಂಃ ೦೧೨೩೪೫೬೭೮೯"
        );

        let punctuation = "!?. ,:;()[]{}<>+-=_&%$#@/\\'\"`~";
        assert_eq!(unicode_to_nudi(punctuation), punctuation);
        assert_eq!(nudi_to_unicode(punctuation), punctuation);
    }

    #[test]
    fn maps_standalone_halant_and_digits() {
        assert_eq!(unicode_to_nudi("ಕ್ ೧೨೩"), "Pï 123");
        assert_eq!(nudi_to_unicode("Pï 123"), "ಕ್ ೧೨೩");
    }

    #[test]
    fn converts_unicode_to_all_sanchaya_legacy_fonts() {
        use crate::{match_font_to_legacy_id, unicode_to_legacy, LegacyFont};
        let sample = "ಕನ್ನಡ";
        assert_eq!(unicode_to_legacy(sample, LegacyFont::Nudi), unicode_to_nudi(sample));
        for &font in LegacyFont::all() {
            let out = unicode_to_legacy(sample, font);
            assert!(!out.is_empty(), "empty output for {:?}", font);
            assert_eq!(LegacyFont::from_id(font.id()), Some(font));
        }
        assert_ne!(
            unicode_to_legacy(sample, LegacyFont::AkrutiMono),
            unicode_to_legacy(sample, LegacyFont::Nudi)
        );
        assert_ne!(
            unicode_to_legacy(sample, LegacyFont::Suchi),
            unicode_to_legacy(sample, LegacyFont::Nudi)
        );
        assert_eq!(unicode_to_nudi("ಪು ಪೂ"), "¥ÀÅ ¥ÀÇ");
        assert_eq!(nudi_to_unicode("12°"), "೧೨°");
        assert_eq!(nudi_to_unicode(&unicode_to_nudi("೧೨°")), "೧೨°");
        assert_eq!(match_font_to_legacy_id("NUDI 02 K.TTF"), Some("nudi01e"));
        assert_eq!(match_font_to_legacy_id("Nudi 05 e.ttf"), Some("nudi5"));
        assert_eq!(match_font_to_legacy_id("NudiWeb.ttf"), Some("nudi"));
        assert_eq!(
            match_font_to_legacy_id("SHREE-KAN-0850"),
            Some("srilipikan850")
        );
        assert_eq!(match_font_to_legacy_id("AkrutiKan"), Some("akrutimono"));
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LegacyFont {
    Nudi,
    Nudi01e,
    Nudi5,
    Prakashak,
    AkrutiMono,
    AkrutiBi,
    SriLipiKan850,
    SriLipi850,
    ShreeDeccan,
    SurabhiKnd,
    SurabhiKn,
    IsmKntt,
    IsmKnbTt,
    Dharma,
    Janna,
    Suchi,
    WinKey,
}

impl LegacyFont {
    pub fn all() -> &'static [LegacyFont] {
        &[
            LegacyFont::Nudi,
            LegacyFont::Nudi01e,
            LegacyFont::Nudi5,
            LegacyFont::Prakashak,
            LegacyFont::AkrutiMono,
            LegacyFont::AkrutiBi,
            LegacyFont::SriLipiKan850,
            LegacyFont::SriLipi850,
            LegacyFont::ShreeDeccan,
            LegacyFont::SurabhiKnd,
            LegacyFont::SurabhiKn,
            LegacyFont::IsmKntt,
            LegacyFont::IsmKnbTt,
            LegacyFont::Dharma,
            LegacyFont::Janna,
            LegacyFont::Suchi,
            LegacyFont::WinKey,
        ]
    }

    pub fn id(self) -> &'static str {
        match self {
            LegacyFont::Nudi => "nudi",
            LegacyFont::Nudi01e => "nudi01e",
            LegacyFont::Nudi5 => "nudi5",
            LegacyFont::Prakashak => "prakashak",
            LegacyFont::AkrutiMono => "akrutimono",
            LegacyFont::AkrutiBi => "akrutibi",
            LegacyFont::SriLipiKan850 => "srilipikan850",
            LegacyFont::SriLipi850 => "srilipi850",
            LegacyFont::ShreeDeccan => "shreedeccan",
            LegacyFont::SurabhiKnd => "surabhiknd",
            LegacyFont::SurabhiKn => "surabhikn",
            LegacyFont::IsmKntt => "ismkntt",
            LegacyFont::IsmKnbTt => "ismknbtt",
            LegacyFont::Dharma => "dharma",
            LegacyFont::Janna => "janna",
            LegacyFont::Suchi => "suchikan",
            LegacyFont::WinKey => "winkey",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            LegacyFont::Nudi => "Nudi / Baraha (Full)",
            LegacyFont::Nudi01e => "Nudi 01e / 4.x (Classic)",
            LegacyFont::Nudi5 => "Nudi 5.0 / 6.0 (Modern)",
            LegacyFont::Prakashak => "Prakashak / Praja (Sanchaya Pivot)",
            LegacyFont::AkrutiMono => "Akruti Mono (Sanchaya Pivot)",
            LegacyFont::AkrutiBi => "Akruti Bi (Sanchaya Pivot)",
            LegacyFont::SriLipiKan850 => "SriLipi KAN-850 (Sanchaya Pivot)",
            LegacyFont::SriLipi850 => "SriLipi 850 (Sanchaya Pivot)",
            LegacyFont::ShreeDeccan => "Shree Deccan (Sanchaya Pivot)",
            LegacyFont::SurabhiKnd => "Surabhi KND (Sanchaya Pivot)",
            LegacyFont::SurabhiKn => "Surabhi KN (Sanchaya Pivot)",
            LegacyFont::IsmKntt => "ISM KNTT-Nandi (Sanchaya Pivot)",
            LegacyFont::IsmKnbTt => "ISM KNB TT-Nandi (Sanchaya Pivot)",
            LegacyFont::Dharma => "Dharma ILs (Sanchaya Pivot)",
            LegacyFont::Janna => "Janna Mono (Sanchaya Pivot)",
            LegacyFont::Suchi => "Suchi Kan (Sanchaya Pivot)",
            LegacyFont::WinKey => "WinKey KanEng (Sanchaya Pivot)",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::all().iter().copied().find(|font| font.id() == id)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PivotKind {
    NudiMono,
    NudiBi,
}

pub fn apply_custom_pivot(text: &str, kind: PivotKind, x2nudi: &[(u16, &str)]) -> String {
    let nudi = unicode_to_nudi(text);
    match kind {
        PivotKind::NudiMono => pivot_nudi_to_x(&nudi, x2nudi),
        PivotKind::NudiBi => pivot_nudi_to_x_via_bi(&nudi, x2nudi),
    }
}

pub fn match_font_to_legacy_id(font_name: &str) -> Option<&'static str> {
    let norm: String = font_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if norm.contains("nudi01") || norm.contains("nudi02") || norm.contains("nudi03") || norm.contains("nudi04") || norm.contains("nudi4") {
        Some("nudi01e")
    } else if norm.contains("nudi05") || norm.contains("nudi5") || norm.contains("nudi06") || norm.contains("nudi6") {
        Some("nudi5")
    } else if norm.contains("nudi") || norm.contains("baraha") {
        Some("nudi")
    } else if norm.contains("shreedeccan") {
        Some("shreedeccan")
    } else if norm.contains("srilipi850") || norm.contains("shreelipi850") {
        Some("srilipi850")
    } else if norm.contains("srilipi") || norm.contains("shree") {
        Some("srilipikan850")
    } else if norm.contains("akrutibi") {
        Some("akrutibi")
    } else if norm.contains("akruti") {
        Some("akrutimono")
    } else if norm.contains("surabhikn") {
        Some("surabhikn")
    } else if norm.contains("surabhi") {
        Some("surabhiknd")
    } else if norm.contains("knb") {
        Some("ismknbtt")
    } else if norm.contains("kntt") || norm.contains("ism") || norm.contains("nandi") {
        Some("ismkntt")
    } else if norm.contains("prakashak") || norm.contains("praja") {
        Some("prakashak")
    } else if norm.contains("dharma") {
        Some("dharma")
    } else if norm.contains("janna") {
        Some("janna")
    } else if norm.contains("suchi") {
        Some("suchikan")
    } else if norm.contains("winkey") {
        Some("winkey")
    } else {
        None
    }
}

pub fn unicode_to_legacy(text: &str, font: LegacyFont) -> String {
    let nudi = unicode_to_nudi(text);
    match font {
        LegacyFont::Nudi | LegacyFont::Nudi01e | LegacyFont::Nudi5 => nudi,
        LegacyFont::Prakashak => pivot_nudi_to_x(&nudi, sanchaya_maps::PRAKASH2_X2NUDI),
        LegacyFont::AkrutiMono => pivot_nudi_to_x(&nudi, sanchaya_maps::AKRUTI2_X2NUDI),
        LegacyFont::SriLipiKan850 => pivot_nudi_to_x(&nudi, sanchaya_maps::SHREE2_X2NUDI),
        LegacyFont::SurabhiKnd => pivot_nudi_to_x(&nudi, sanchaya_maps::SURABHI_X2NUDI),
        LegacyFont::IsmKntt => pivot_nudi_to_x(&nudi, sanchaya_maps::ISMKNTT_X2NUDI),
        LegacyFont::Dharma => pivot_nudi_to_x(&nudi, sanchaya_maps::DHARMA_X2NUDI),
        LegacyFont::Janna => pivot_nudi_to_x(&nudi, sanchaya_maps::JANNA_X2NUDI),
        LegacyFont::SriLipi850 => pivot_nudi_to_x(&nudi, sanchaya_maps::SRILIPI850_X2NUDI),
        LegacyFont::ShreeDeccan => pivot_nudi_to_x(&nudi, sanchaya_maps::SHREEDECCAN_X2NUDI),
        LegacyFont::SurabhiKn => pivot_nudi_to_x(&nudi, sanchaya_maps::SURABHIKN_X2NUDI),
        LegacyFont::Suchi => pivot_nudi_to_x_via_bi(&nudi, sanchaya_maps::SUCHI_X2NUDIBI),
        LegacyFont::IsmKnbTt => pivot_nudi_to_x_via_bi(&nudi, sanchaya_maps::ISMKNBTT_X2NUDIBI),
        LegacyFont::AkrutiBi => pivot_nudi_to_x_via_bi(&nudi, sanchaya_maps::AKRUTIBI_X2NUDIBI),
        LegacyFont::WinKey => pivot_nudi_to_x_via_bi(&nudi, sanchaya_maps::WINKEY_X2NUDIBI),
    }
}

fn pivot_nudi_to_x_via_bi(nudi_mono: &str, x2nudibi: &[(u16, &str)]) -> String {
    let has_implicit_a = x2nudibi.iter().any(|&(_, frag)| {
        substitute_by_map(frag, sanchaya_maps::NUDIBI2MONO) == "\u{c0}"
    });
    let trimmed = drop_unneeded_bare_a(nudi_mono, has_implicit_a);
    let bi = substitute_by_map(&trimmed, sanchaya_maps::NUDIMONO2BI);
    let mut inverse: Vec<(&str, char)> = Vec::with_capacity(x2nudibi.len());
    for &(code, frag) in x2nudibi {
        if !frag.is_empty() && !inverse.iter().any(|&(k, _)| k == frag) {
            if let Some(ch) = char::from_u32(u32::from(code)) {
                inverse.push((frag, ch));
            }
        }
    }
    inverse.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

    let mut out = String::with_capacity(bi.len());
    let mut rest = bi.as_str();
    while let Some(first) = rest.chars().next() {
        if let Some(&(frag, ch)) = inverse.iter().find(|&&(frag, _)| rest.starts_with(frag)) {
            out.push(ch);
            rest = &rest[frag.len()..];
        } else {
            out.push(first);
            rest = &rest[first.len_utf8()..];
        }
    }
    out
}

fn drop_unneeded_bare_a(nudi_mono: &str, has_implicit_a: bool) -> String {
    if has_implicit_a {
        return nudi_mono.to_owned();
    }
    let mut out = String::with_capacity(nudi_mono.len());
    let mut last_was_bare = false;
    for ch in nudi_mono.chars() {
        if last_was_bare && ch == '\u{c0}' {
            last_was_bare = false;
            continue;
        }
        out.push(ch);
        last_was_bare = is_bare_base_letter(ch);
    }
    out
}

fn is_bare_base_letter(ch: char) -> bool {
    matches!(ch, 'P' | 'U' | 'W' | 'Z' | 'b' | 'o' | 'q' | 'v' | 'z' | 'g')
}

fn substitute_by_map(input: &str, map: &[(u16, &str)]) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let code = ch as u32;
        if let Ok(code16) = u16::try_from(code) {
            if let Some((_, frag)) = map.iter().find(|&&(k, _)| k == code16) {
                out.push_str(frag);
                continue;
            }
        }
        out.push(ch);
    }
    out
}

fn pivot_nudi_to_x(input: &str, x2nudi: &[(u16, &str)]) -> String {
    let mut inverse: Vec<(&str, char)> = Vec::with_capacity(x2nudi.len());
    let mut has_implicit_a = false;
    for &(code, frag) in x2nudi {
        if frag == "\u{c0}" {
            has_implicit_a = true;
        }
        if !frag.is_empty() && !inverse.iter().any(|&(k, _)| k == frag) {
            if let Some(ch) = char::from_u32(u32::from(code)) {
                inverse.push((frag, ch));
            }
        }
    }
    inverse.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut last_was_bare_base = false;

    while let Some(first) = rest.chars().next() {
        if last_was_bare_base && first == '\u{c0}' && !has_implicit_a {
            rest = &rest[first.len_utf8()..];
            last_was_bare_base = false;
            continue;
        }
        if let Some(&(frag, ch)) = inverse.iter().find(|&&(frag, _)| rest.starts_with(frag)) {
            out.push(ch);
            rest = &rest[frag.len()..];
            last_was_bare_base = frag.chars().last().is_some_and(is_bare_base_letter);
            continue;
        }
        let code = first as u32;
        let is_claimed = u16::try_from(code)
            .ok()
            .is_some_and(|c| x2nudi.iter().any(|&(k, _)| k == c));
        if !is_claimed {
            out.push(first);
        }
        last_was_bare_base = is_bare_base_letter(first);
        rest = &rest[first.len_utf8()..];
    }
    out
}

/// Detects whether a text selection is Kannada Unicode, legacy Nudi/ASCII, or plain Latin.
pub fn detect_text_script(text: &str) -> &'static str {
    let has_kannada_unicode = text.chars().any(|c| ('\u{0C80}'..='\u{0CFF}').contains(&c));
    if has_kannada_unicode {
        return "unicode";
    }
    let has_nudi_markers = text.chars().any(|c| {
        matches!(
            c,
            'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Æ' | 'Ç' | 'È' | 'É' | 'Ê' | 'Ë' | 'Ì'
                | 'Í' | 'Î' | 'Ï' | 'Ñ' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | '×' | 'Ø' | 'Ù'
                | 'Ú' | 'Û' | 'Ü' | 'Ý' | 'Þ' | 'ß' | 'à' | 'á' | 'â' | 'ã' | 'ä' | 'å'
                | 'æ' | 'ç' | 'è' | 'é' | 'ê' | 'ë' | 'ì' | 'í' | 'î' | 'ï' | 'ð' | 'ñ'
                | 'ò' | 'ó' | 'ô' | 'õ' | 'ö' | '÷' | 'ø' | 'ù' | 'ú' | 'û' | 'ü' | 'ý'
                | 'þ' | 'ÿ'
        )
    });
    if has_nudi_markers {
        "nudi"
    } else {
        "latin"
    }
}

/// Converts selected text between Kannada Unicode and legacy Nudi (or target legacy font).
pub fn convert_selected_text(text: &str, target: &str) -> String {
    let script = detect_text_script(text);
    if target == "unicode" {
        if script == "nudi" {
            nudi_to_unicode(text)
        } else {
            text.to_owned()
        }
    } else {
        let font = LegacyFont::from_id(target).unwrap_or(LegacyFont::Nudi);
        if script == "nudi" {
            let uni = nudi_to_unicode(text);
            unicode_to_legacy(&uni, font)
        } else {
            unicode_to_legacy(text, font)
        }
    }
}

#[cfg(test)]
mod selection_tests {
    use super::{convert_selected_text, detect_text_script};

    #[test]
    fn detects_and_converts_between_unicode_and_nudi() {
        assert_eq!(detect_text_script("ನಮಸ್ಕಾರ"), "unicode");
        let nudi = convert_selected_text("ನಮಸ್ಕಾರ", "nudi");
        assert_eq!(detect_text_script(&nudi), "nudi");
        assert_eq!(convert_selected_text(&nudi, "unicode"), "ನಮಸ್ಕಾರ");
    }
}
