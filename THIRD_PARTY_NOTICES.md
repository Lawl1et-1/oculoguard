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

## Fundus photos in the static preview (`docs/img/`)

The static preview contains 5 photos from the **Indian Diabetic Retinopathy Image Dataset (IDRiD)**, official test set of part B (Disease Grading), and images derived from them.

- Dataset: P. Porwal, S. Pachade, R. Kamble, M. Kokare, G. Deshmukh, V. Sahasrabuddhe, F. Meriaudeau, "Indian Diabetic Retinopathy Image Dataset (IDRiD)", IEEE DataPort, 2018. doi:10.21227/H25W98
- Paper: *Data* 3(3):25, 2018. doi:10.3390/data3030025
- Licence: **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), as stated on the IEEE DataPort page (checked 2026-12-09).
- **Changes:**
  - cropped to the retina and resized to 256 px;
  - altered by the simulated camera;
  - contrast-normalised ("What the models see");
  - overlaid with Grad-CAM ("Evidence").
- The image IDs are listed in `docs/ATTRIBUTION.md`, and the photos are credited on the page itself, in both languages. The dataset authors do not endorse this project.

The static preview contains **no** APTOS 2019 or EyePACS image.

**Correction (issue #42):** an earlier version of this file said no APTOS or EyePACS image was redistributed anywhere in the repository. That was wrong. Ten phase-1 figures in `figures/` are derived from APTOS 2019 and EyePACS test photos:
- `gradcam_*_aptos_test.png` (4)
- `gradcam_*_eyepacs_test.png` (4)
- `preprocessing_examples.png`
- `augmentation_examples.png`

They have been in the git history since phase 1. Both datasets come from Kaggle competitions whose terms restrict redistribution. The repository owner was told this and **chose to publish the repository as is** on 2026-12-09 (DECISIONS UI-22). The figures are low-resolution research illustrations, not the datasets. Anyone reusing them must check the APTOS 2019 and EyePACS competition terms. If a rights holder objects, the files will be removed.
