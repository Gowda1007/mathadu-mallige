//! Deterministic Kanglish (phonetic Latin) to Kannada Unicode transliterator (M9).

const VOWELS: &[(&str, &str, &str)] = &[
    ("aa", "ಆ", "ಾ"),
    ("ai", "ಐ", "ೈ"),
    ("au", "ಔ", "ೌ"),
    ("ou", "ಔ", "ೌ"),
    ("ee", "ಈ", "ೀ"),
    ("ii", "ಈ", "ೀ"),
    ("oo", "ಊ", "ೂ"),
    ("uu", "ಊ", "ೂ"),
    ("Ru", "ಋ", "ೃ"),
    ("a", "ಅ", ""),
    ("A", "ಆ", "ಾ"),
    ("i", "ಇ", "ಿ"),
    ("I", "ಈ", "ೀ"),
    ("u", "ಉ", "ು"),
    ("U", "ಊ", "ೂ"),
    ("R", "ಋ", "ೃ"),
    ("e", "ಎ", "ೆ"),
    ("E", "ಏ", "ೇ"),
    ("o", "ಒ", "ೊ"),
    ("O", "ಓ", "ೋ"),
];

const CONSONANTS: &[(&str, &str)] = &[
    ("ksh", "ಕ್ಷ"),
    ("chh", "ಛ"),
    ("kh", "ಖ"),
    ("gh", "ಘ"),
    ("nG", "ಙ"),
    ("ng", "ಂಗ"),
    ("ch", "ಚ"),
    ("jh", "ಝ"),
    ("ny", "ಞ"),
    ("Th", "ಠ"),
    ("Dh", "ಢ"),
    ("th", "ಥ"),
    ("dh", "ಧ"),
    ("ph", "ಫ"),
    ("bh", "ಭ"),
    ("sh", "ಶ"),
    ("Sh", "ಷ"),
    ("jn", "ಜ್ಞ"),
    ("gn", "ಜ್ಞ"),
    ("k", "ಕ"),
    ("g", "ಗ"),
    ("c", "ಚ"),
    ("j", "ಜ"),
    ("T", "ಟ"),
    ("D", "ಡ"),
    ("N", "ಣ"),
    ("t", "ತ"),
    ("d", "ದ"),
    ("n", "ನ"),
    ("p", "ಪ"),
    ("f", "ಫ"),
    ("b", "ಬ"),
    ("m", "ಮ"),
    ("y", "ಯ"),
    ("r", "ರ"),
    ("l", "ಲ"),
    ("L", "ಳ"),
    ("v", "ವ"),
    ("w", "ವ"),
    ("S", "ಶ"),
    ("s", "ಸ"),
    ("h", "ಹ"),
];

pub fn kanglish_to_kannada(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    let mut rest = input;

    while !rest.is_empty() {
        if let Some((c_latin, c_kn)) = CONSONANTS.iter().find(|&&(pat, _)| rest.starts_with(pat)) {
            out.push_str(c_kn);
            rest = &rest[c_latin.len()..];

            if let Some((v_latin, _, matra)) = VOWELS.iter().find(|&&(pat, _, _)| rest.starts_with(pat)) {
                out.push_str(matra);
                rest = &rest[v_latin.len()..];
            } else if rest.starts_with('M') {
                out.push('ಂ');
                rest = &rest[1..];
            } else if rest.starts_with('H') {
                out.push('ಃ');
                rest = &rest[1..];
            } else if rest.chars().next().is_some_and(|ch| ch.is_ascii_alphabetic()) {
                out.push('್');
            } else {
                // Word-final consonant without explicit vowel keeps halant in Kanglish
                out.push('್');
            }
            continue;
        }

        if let Some((v_latin, indep, _)) = VOWELS.iter().find(|&&(pat, _, _)| rest.starts_with(pat)) {
            out.push_str(indep);
            rest = &rest[v_latin.len()..];
            continue;
        }

        if rest.starts_with('M') {
            out.push('ಂ');
            rest = &rest[1..];
            continue;
        }
        if rest.starts_with('H') {
            out.push('ಃ');
            rest = &rest[1..];
            continue;
        }

        let ch = rest.chars().next().unwrap();
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }

    out
}

#[cfg(test)]
mod tests {
    use super::kanglish_to_kannada;

    #[test]
    fn transliterates_common_kanglish_words() {
        assert_eq!(kanglish_to_kannada("namaskaara"), "ನಮಸ್ಕಾರ");
        assert_eq!(kanglish_to_kannada("kannaDa"), "ಕನ್ನಡ");
        assert_eq!(kanglish_to_kannada("bengalUru"), "ಬೆಂಗಲೂರು");
        assert_eq!(kanglish_to_kannada("amma"), "ಅಮ್ಮ");
    }

    #[test]
    fn preserves_spaces_and_punctuation() {
        assert_eq!(kanglish_to_kannada("namaskaara, 123!"), "ನಮಸ್ಕಾರ, 123!");
    }
}
