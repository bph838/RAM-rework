# Video memory the model's own process needs (DirectML), per batch size

Measured 2026-12-21 on the RTX 2070 SUPER (8 GB) with `src/mem_limits.py`: each batch size in a fresh process, Windows per-process counter
`GPU Process Memory\Dedicated Usage`, peak while running (4+ calls). Raw: `mem_limits.csv`. This excludes other programs and the desktop.
The peak equals the level after the run (the memory is held, not released).

| Batch | fp16 (MB) | fp32 (MB) |
|---|---|---|
| 1 | 1,141 | 2,220 |
| 2 | 1,342 | 2,620 |
| 4 | 1,746 | 3,422 |
| 8 | 2,551 | 5,023 |
| 16 | 4,163 | not run |

Fit: fp16 about 900 MB for weights + 200 MB per photo; fp32 about 1,780 MB + 400 MB per photo.

## What fits on a 6 GB and a 4 GB card (calculated, NOT measured on those cards)

Assumes about 1.3 GB already used by Windows and other programs (what this PC shows). A busier machine has less.

| Card | fp16 | fp32 |
|---|---|---|
| 6 GB (about 4.8 GB free) | batch 8 fits easily (2.6 GB); batch 16 barely (4.2 GB) | batch 4 fits (3.4 GB); batch 8 does not (5.0 GB) |
| 4 GB (about 2.8 GB free) | batch 4 fits (1.7 GB); batch 8 only just (2.6 GB, ~0.25 GB spare) | batch 1-2 only (2.2-2.6 GB); batch 4 does not |

Recommendation for fp16: batch 8 on cards with 6 GB or more, batch 4 or 1 on a 4 GB card; the app should check free video memory before choosing and keep a smaller size to fall back to.

## Not done
- What happens when a batch does NOT fit (an error the app can catch, a very slow spill to system memory, or a driver reset) has not been tested: forcing it can freeze or crash other programs.
  Proposed probe: hold part of the card with a helper process, leaving about 4 GB, then run fp16 at batch 8 and 16.
- No real 6 GB or 4 GB card was available; the table is extrapolated from the linear fit above.
