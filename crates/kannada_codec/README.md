# kannada_codec

This dependency-free crate converts Kannada Unicode text to and from the
Windows-1252 character representation used by legacy Nudi fonts. Unmatched
characters pass through unchanged; Nudi reuses ASCII bytes, so recognized
sequences are decoded as Kannada even within mixed text. ZWJ is omitted to use
the corresponding Nudi ligature, while ZWNJ is preserved as an unsupported
formatting character. Decomposed Kannada vowel signs are emitted in their
canonical precomposed form when decoded.

The Nudi glyph values and ordering rules in this crate are adapted from the
CC BY 4.0 mapping reference at
[unicodetononunicode.com](https://unicodetononunicode.com/data/kannada-mapping.json).
The converter implementation is independently written for this crate.
