# Third-Party Notices

This file records known third-party material used by the project. The project
license does not replace or relicense these materials. Consult each source for
its complete terms.

## Kannada Unicode to Nudi/Baraha mappings

- **Work:** Kannada Unicode to Nudi / Baraha mapping tables
- **Source:** [unicodetononunicode.com mapping data](https://unicodetononunicode.com/data/kannada-mapping.json)
- **Attribution:** Unicode to Non Unicode (unicodetononunicode.com)
- **License:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The mapping facts and ordering rules are used as a reference in
`crates/kannada_codec`; the converter implementation is independently written.
The source metadata credits its cross-checks to Looped Labs' Kannada converters,
Aravind Avk's ASCII-to-Unicode test files and converter, and Sanchaya's Kannada
Font Converter. Retain the attribution and license link when redistributing
this material.

## Sanchaya Kannada Font Converter

- **Project:** [sanchaya/kannada-font-converter](https://github.com/sanchaya/kannada-font-converter)
- **License:** [GPL-3.0](https://github.com/sanchaya/kannada-font-converter/blob/main/LICENSE)

Some Nudi/Baraha mapping behavior in the codec is adapted from this project.
The Mathadu Mallige project is licensed under GPL-3.0-or-later; retain this
upstream attribution and comply with the applicable GPL terms when distributing
derived material. See the relevant source comments for the mapping scope.

