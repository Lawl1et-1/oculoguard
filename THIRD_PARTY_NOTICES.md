# Third-party material

OculoGuard's own code is in this repository. The items below were made by others and are included under their own licences.

## Fonts (in `app/static/fonts/`)

Both are shipped **unmodified**, as published in the official Google Fonts repository (`github.com/google/fonts`, folders `ofl/archivo` and `ofl/atkinsonhyperlegible`, fetched 2026-12-09). Each comes with its licence text. Only the Archivo file was renamed, from `Archivo[wdth,wght].ttf` to `Archivo-Variable.ttf`; the font itself and its internal names are untouched.

| Font | Files | Copyright | Licence |
|---|---|---|---|
| Archivo (variable: weight 100–900, width 62–125) | `Archivo-Variable.ttf` | © 2020 The Archivo Project Authors (github.com/Omnibus-Type/Archivo) | SIL Open Font License 1.1, see `OFL-Archivo.txt` |
| Atkinson Hyperlegible (Regular, Bold, Italic) | `AtkinsonHyperlegible-*.ttf` | © 2020 Braille Institute of America, Inc. | SIL Open Font License 1.1, see `OFL-AtkinsonHyperlegible.txt` |

What the OFL means here:
- The fonts may be bundled and redistributed with software, if the copyright notice and licence go with them, which they do.
- They may not be sold on their own.
- No Reserved Font Name is declared, so even a modified version could keep the name. These copies are unmodified.

Neither font has the narrow no-break space (U+202F) used in French typography. Browsers take that single invisible character from a system font.
