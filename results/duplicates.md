Near-duplicate pairs (structure hash-256 Hamming <= 80, then high-pass 64x64 correlation >= 0.9).

| pair type | pairs | both labelled | same grade | grade differs |
|---|---|---|---|---|
| aptos ↔ aptos | 348 | 166 | 119 | 47 |
| aptos ↔ eyepacs_dg | 11 | 8 | 5 | 3 |
| aptos ↔ idrid_dg | 1 | 1 | 1 | 0 |
| eyepacs_dg ↔ eyepacs_dg | 183 | 183 | 117 | 66 |
| idrid_dg ↔ idrid_dg | 6 | 6 | 3 | 3 |

By tier: **near-exact** (correlation >= 0.98: visually identical copies) vs **candidate** (0.90-0.98: a visual check found mostly false positives on low-contrast or similarly framed images, especially EyePACS).

| pair type | near-exact pairs | near-exact, grade differs | candidate pairs |
|---|---|---|---|
| aptos ↔ aptos | 321 | 43 | 27 |
| aptos ↔ eyepacs_dg | 0 | 0 | 11 |
| aptos ↔ idrid_dg | 0 | 0 | 1 |
| eyepacs_dg ↔ eyepacs_dg | 8 | 0 | 175 |
| idrid_dg ↔ idrid_dg | 6 | 3 | 0 |

Near-exact pairs linking a training partition with a locked test image: **64** (aptos ↔ aptos: 60, eyepacs_dg ↔ eyepacs_dg: 3, idrid_dg ↔ idrid_dg: 1)

Pairs linking a training partition (train/val/unlabeled) with a **locked test** image (all tiers): **169**
- aptos ↔ aptos: 65
- aptos ↔ eyepacs_dg: 6
- eyepacs_dg ↔ eyepacs_dg: 97
- idrid_dg ↔ idrid_dg: 1

82 training-partition images matching a locked-test image at either tier are excluded from phase-2 training (`data/processed/exclude_train.csv`). This is conservative: excluding a false positive only costs training data.
