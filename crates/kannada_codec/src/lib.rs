const VIRAMA: char = '್';
const ZERO_WIDTH_JOINER: char = '\u{200D}';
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
            "¥Á", "¦", "¦Ã", "¥ÀÄ", "¥ÀÆ", "¥ÀÈ", "¥É", "¥ÉÃ", "¥ÉÊ", "¥ÉÆ", "¥ÉÆÃ", "¥Ë",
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
/// Spaces, punctuation, and unsupported characters are passed through. ZWJ
/// is a formatting control and is omitted from legacy output. Other
/// unsupported characters, including ZWNJ, are passed through.
pub fn unicode_to_nudi(input: &str) -> String {
    let chars: Vec<char> = input
        .chars()
        .filter(|&ch| ch != ZERO_WIDTH_JOINER)
        .collect();
    let mut output = String::new();
    let mut index = 0;

    while index < chars.len() {
        if chars[index] == 'ರ'
            && chars.get(index + 1) == Some(&VIRAMA)
            && chars
                .get(index + 2)
                .is_some_and(|&ch| find_consonant(ch).is_some())
        {
            let (encoded, end) = encode_akshara(&chars, index + 2, true);
            output.push_str(&encoded);
            index = end;
        } else if find_consonant(chars[index]).is_some() {
            let (encoded, end) = encode_akshara(&chars, index, false);
            output.push_str(&encoded);
            index = end;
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
        } else if chars[index] == 'ಽ' {
            output.push_str("„");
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
pub fn nudi_to_unicode(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut output = String::new();
    let mut index = 0;

    while index < chars.len() {
        if let Some((decoded, consumed)) = decode_cluster(&chars, index) {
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

fn encode_akshara(chars: &[char], start: usize, has_reph: bool) -> (String, usize) {
    let base = chars[start];
    let mut index = start + 1;
    let mut vattus = Vec::new();
    let mut has_trailing_halant = false;

    while chars.get(index) == Some(&VIRAMA) {
        match chars.get(index + 1).copied() {
            Some(next) if find_consonant(next).is_some() => {
                vattus.push(next);
                index += 2;
            }
            _ => {
                has_trailing_halant = true;
                index += 1;
                break;
            }
        }
    }

    let matra = parse_matra(chars, index);
    if let Some((_, consumed)) = matra {
        index += consumed;
    }

    let mut modifiers = Vec::new();
    while let Some(&modifier) = chars.get(index) {
        if let Some((_, legacy)) = MODIFIERS.iter().find(|&&(unicode, _)| unicode == modifier) {
            modifiers.push(*legacy);
            index += 1;
        } else {
            break;
        }
    }

    let Some(mut encoded) =
        encode_consonant(base, matra.map(|(form, _)| form), has_trailing_halant)
    else {
        return (chars[start..index].iter().collect(), index);
    };

    if !vattus.is_empty() || has_reph {
        if let Some(tail) = take_tail_mark(&mut encoded) {
            if has_reph {
                encoded.push_str(REPH);
            }

            for (position, &vattu) in vattus.iter().enumerate() {
                if vattu == 'ಯ' && position == 1 {
                    encoded.push(SPACER);
                }
                encoded.push_str(vattu_code(vattu, position > 0));
            }

            if !vattus.is_empty() && tail == 'Ê' && vattus.len() > 1 {
                encoded.push(SPACER);
            }
            encoded.push(tail);
        } else {
            if has_reph {
                encoded.push_str(REPH);
            }

            for (position, &vattu) in vattus.iter().enumerate() {
                if vattu == 'ಯ' && position == 1 {
                    encoded.push(SPACER);
                }
                encoded.push_str(vattu_code(vattu, position > 0));
            }
        }
    }

    for modifier in modifiers {
        encoded.push_str(modifier);
    }

    (encoded, index)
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

fn take_tail_mark(encoded: &mut String) -> Option<char> {
    let tail = encoded.chars().last()?;
    if tail == 'Ã' || tail == 'Ê' {
        encoded.pop();
        Some(tail)
    } else {
        None
    }
}

fn vattu_code(consonant: char, stacked: bool) -> &'static str {
    if consonant == 'ರ' && stacked {
        "ç"
    } else {
        find_consonant(consonant)
            .map(|entry| entry.vattu)
            .unwrap_or("")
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
            ("ಕರ್ನಾಟಕ", "PÀ£ÁðlPÀ"),
            ("ಸರ್ವಜ್ಞ", "¸ÀªÀðdÕ"),
            ("ಸ್ತ್ರೀ", "¹ÛçÃ"),
            ("ಲಕ್ಷ್ಮೀ", "®QëäÃ"),
            ("ಜ್ಞಾನ", "eÁÕ£À"),
        ];

        for (unicode, nudi) in cases {
            assert_eq!(unicode_to_nudi(unicode), nudi, "{unicode}");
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
        assert_eq!(unicode_to_nudi("ಕ್‍ಷ"), "PÀë");
        assert_eq!(unicode_to_nudi("ಕ್‌ಷ"), "Pï‌µÀ");
        assert_eq!(nudi_to_unicode("PÉÆÃ"), "ಕೋ");
    }

    #[test]
    fn preserves_non_kannada_text_and_unknown_legacy_bytes() {
        assert_eq!(unicode_to_nudi("Hello, 123!\n"), "Hello, 123!\n");
        assert_eq!(nudi_to_unicode("!?\n"), "!?\n");
    }

    #[test]
    fn maps_standalone_halant_and_digits() {
        assert_eq!(unicode_to_nudi("ಕ್ ೧೨೩"), "Pï 123");
        assert_eq!(nudi_to_unicode("Pï 123"), "ಕ್ ೧೨೩");
    }
}
