Near-duplicate pairs (structure hash-256 Hamming <= 80, then high-pass 64x64 correlation >= 0.9).

| pair type | pairs | both labelled | same grade | grade differs |
|---|---|---|---|---|
| aptos ↔ aptos | 389 | 198 | 147 | 51 |
| idrid_dg ↔ idrid_dg | 8 | 8 | 4 | 4 |

Pairs linking a training partition (train/val/unlabeled) with a **locked test** image: **74**
- aptos ↔ aptos: 72
- idrid_dg ↔ idrid_dg: 2

46 training-partition images are excluded from phase-2 training (`data/processed/exclude_train.csv`).
