# Static preview: attribution and licences

This folder is a **static preview** of the OculoGuard Shift Lab: readings for 5 photos,
computed in advance by `scripts/build_static_preview.py` (2026-12-09, models `baseline_r50`,
5 seeds). It is a research prototype, not a medical device, and must not be used to
diagnose, screen or triage anyone. The live demo runs locally with `python app/demo.py`.

## Photos: IDRiD (CC BY 4.0)

All photos come from the **Indian Diabetic Retinopathy Image Dataset (IDRiD)**, official test set of
part B (Disease Grading): IDRiD_099_test (grade 0), IDRiD_085_test (grade 1), IDRiD_079_test (grade 2), IDRiD_064_test (grade 3), IDRiD_048_test (grade 4).

- Dataset: P. Porwal, S. Pachade, R. Kamble, M. Kokare, G. Deshmukh, V. Sahasrabuddhe, F. Meriaudeau,
  "Indian Diabetic Retinopathy Image Dataset (IDRiD)", IEEE DataPort, 2018. doi:10.21227/H25W98
- Paper: P. Porwal et al., "Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic
  Retinopathy Screening Research", *Data* 3(3):25, 2018. doi:10.3390/data3030025
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Changes made:**
  - every photo was cropped to the retina and resized to 256 px;
  - the variants were altered by the simulated camera (defocus, resolution, exposure, colour cast,
    noise, field-of-view cut);
  - the "What the models see" images are contrast-normalised (Ben Graham);
  - the "Evidence" images overlay a Grad-CAM heat map.
- The dataset authors do not endorse this project.

No APTOS or EyePACS image is included. Their competition terms do not allow redistribution. The
"how unusual" plots only use summary statistics (quantiles of model disagreement) computed on those
test sets, not images.

## Fonts

Archivo and Atkinson Hyperlegible, SIL Open Font License 1.1, unmodified. See `fonts/OFL-*.txt` and
`THIRD_PARTY_NOTICES.md` at the repository root.

## Not included

No model weights, no training data and no uploaded photos. Nothing is sent anywhere: the page
makes no request outside its own folder.
