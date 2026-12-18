# Scan-candidate callback and error audit

From the repository root, install the numerical dependencies in requirements.txt. Run these commands with Python 3.12. No instrument, vendor SDK, account, image download or network service is needed.

~~~bash
python sprint/callback.py
python sprint/audit.py
~~~

## Callback for a new field

~~~python
from sprint.callback import on_candidates

result = on_candidates([(t1, r1), (t2, r2)], pixel_nm=2.0)
print(result["selected"], result["warnings"])
for candidate in result["candidates"]:
    print(candidate["quality"], candidate["paired_residual"], candidate["lag_px"])
~~~

Pass finite square arrays of heights in nm for repeated scans of the same field, with retrace columns already in nominal trace order. Provide at least 128 pixels per side. Reference scans were 500 × 500 at 2 nm per pixel. The return value includes a warning outside this sampling regime. A flat, missing or duplicated pass raises ValueError. A single pair returns diagnostics without selecting a candidate. For a group, the selected index is zero-based and a tied maximum returns None. The diagnostic residual decreases with simulated broadening. It has no threshold calibrated to real tip wear.

For new inputs, the callback fits the paired ranker once per process from all four operators' included feature rows at training levels 2 and 4. The demo uses three synthetic pairs with a two-pixel lag and tests both tied candidates and duplicate passes. It gives a software check only. The published benchmark instead excludes the target operator when fitting the ranker, as implemented in [the offline benchmark](../revision/offline.py).

## Which artifact beats the original?

The audit independently rebuilds all 120 comparisons in Table 1, verifies their winners against [the recorded scores](../revision/records/blend.csv) and attributes each failed group to its highest-scoring corrupted candidate. Each scan contributes once per condition. Changes in the last two columns compare the combination with the original SNR-weighted score.

| Condition | Correct | Drift wins | Stripe wins | Ringing wins | Tip wins | Noise wins | Errors corrected | New errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, level 7 | 40/40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Intermediate, level 6 | 28/40 | 6 | 4 | 0 | 2 | 0 | 15 | 1 |
| Mild, level 8 | 21/40 | 7 | 5 | 4 | 3 | 0 | 11 | 1 |

The two component scores agree when their unique top-ranked candidates are identical. In the mild comparison they agree on 13 of 40 groups and both are correct in eight. A disagreement warning in the callback is descriptive. Agreement alone does not establish reliability. The artifact counts concern the winning corruption in a choice set, so they cannot be interpreted as independent per-artifact detection rates. All conditions share the same original scans.

