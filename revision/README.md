# Held-out AFM ranking and paired-pass tip diagnostic

The two endpoints use the same 40 pairs of silicon scans but ask different questions. The ranking experiment selects one candidate from a group. The diagnostic estimates discrimination between a control and simulated tip broadening. All of the additional images reuse the same acquisitions.

## Reproduce the revised paper

From the repository root, with Python 3.12, NumPy 2.3.5 and SciPy 1.16.3, run

~~~bash
python revision/offline.py
~~~

This command uses temporary storage. It refits the four ranking models, checks the archived parameters and per-scan wins, and recomputes the diagnostic AUCs from scalar observations. It checks normalization for 12 earlier neural fits and tests the lag estimator on a synthetic shifted pair. It uses the included measurements in records/, reference/ and extension/evidence/noise/. Regeneration from the original height maps is a separate step below.

### Table 1

Read levels 7, 6 and 8 in that order. The columns report strict wins for the signal-to-noise weighted quality score, the learned pairwise ranker and the combination. Ties with the unmodified scan count as failures.

| Level | Candidates | SNR | Learned | Combined |
| --- | --- | ---: | ---: | ---: |
| 7 | Original and six fixed degradations | 40 | 39 | 40 |
| 6 | Original and five intermediate degradations | 14 | 24 | 28 |
| 8 | Original and five mild degradations | 11 | 24 | 21 |

The ranker uses the other three operators' examples from severity levels 2 and 4. Each of 27 metrics is standardized against the clean partners and transformed with the inverse hyperbolic sine. Unit-length differences between matched examples train an L2-regularized logistic model. The combined score is the sum of the two within-set z scores. The index for the SNR term was initially derived from unlabeled scans in this collection. Refitting it with the target operator excluded preserved all 40 fixed-panel wins. See [ranking sensitivity](records/ranking.json).

We chose the combination after inspecting levels 1, 3, 5, 6 and 7. Level 8 uses a new noise draw and milder conditions, with no acquisition blur. The learned ranker alone won three more level-8 comparisons than the combination and lost one additional level-7 comparison. Both settings test synthetic changes on the same scans. In the earlier two-panel evaluation, 11 of 20 later scans had a shifted correlation above 0.5 with an earlier image. Excluding those left nine correct rankings in nine comparisons. [Panel checks](records/panels.json) use a translation search and cannot rule out every revisit.

### Figure 2

At 5 nm broadening and noise multiplier 1, AUC is computed separately per operator and averaged with equal weights. Larger negative residuals imply stronger broadening. The same noise realization is applied to a control and its positive partner in the matched test. The [scalar observations](records/diagnostics.json) and [independent implementation check](records/control_check.csv) cover 80 inputs.

| Operator | Acquisitions | Forward | Registered average |
| --- | ---: | ---: | ---: |
| Albert | 8 | 0.8594 | 0.9063 |
| Bob | 16 | 0.7617 | 0.8750 |
| Clara | 8 | 0.8594 | 0.8906 |
| Diana | 8 | 0.8281 | 0.9219 |

Three independent noise draws gave means of 0.826 for forward only, 0.896 for the registered average and 0.903 for averaging without registration. The paired sign-flip test over four operators gave p = 0.25 for the registered improvement. With correlated readout noise (0.6), the unregistered and registered averages gave 0.785 and 0.891. Without added noise the forward score was 1.000 and the registered score was 0.992. Morphological opening shares geometric assumptions with the simulated dilation. Validation on real tip wear and new materials remains open.

## Apply the methods

The [paired diagnostic](paired_control.py) accepts finite two-dimensional height maps in nm. Reverse the retrace into nominal trace order before calling it. It estimates an integer shift on alternating rows within five pixels, averages the row-leveled passes on their common crop and measures the normalized RMS residual of a 10 nm parabolic opening after Gaussian smoothing. The matched benchmark estimates lag after line leveling. The independent implementation estimates lag before leveling and checks agreement on all 80 matched examples.

~~~python
from revision.paired_control import paired_residual
residual, shift_pixels = paired_residual(trace_nm, retrace_nm, pixel_nm=2.0)
~~~

For candidate selection, use [pairwise_ranker.py](pairwise_ranker.py) with metric dictionaries from src/afmq/metrics.py. Train on other acquisitions only. The four model files named excluding-*.json refer to the held-out operator. The combined utility is relative to its candidate set.

~~~python
from revision.pairwise_ranker import fit, scores, combine
model = fit(clean_training_rows, matched_degraded_training_rows)
utility = scores(model, candidate_rows)
selection = combine(snr_weighted_quality, utility).argmax()
~~~

## Regenerate from the challenge inputs

In a fresh checkout, follow the [root instructions](../README.md) for run.sh. The following scripts read results/cache and regenerate the derived outputs under revision-output/. Start with an empty revision-output directory for a new dataset or parameter setting. Fixed baseline OOF features and model parameters are read from extension/evidence/noise/. The original learning pipeline is documented in [extension](../extension/README.md).

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python revision/audit.py
python revision/panel_check.py
python revision/relative.py matched fresh
python revision/verify_control.py
python revision/validate_pair.py
python revision/final_test.py
python revision/rank_audit.py
python revision/mild.py
python revision/confirm_rank.py
python revision/seven.py
python revision/extra_rank.py
python revision/blend.py
~~~

### Optional representation comparison

[Source and checkpoint](../SOURCES.md) details include the DINOv2 checksum. Frozen features were computed on the forward image only with an independent PyTorch implementation, using a native 140 × 140 center and a 448 × 448 center pooled to 224 × 224. The model provides CLS, patch mean and patch standard deviation at blocks 3 and 12. The held-out ridge readout standardizes on training operators only, with equal group weights and penalty 0.1. Under the matched 5 nm noisy condition, the best of the tested DINOv2 and handcrafted combinations reached 0.719. The original small network scored 0.810. Full per-operator results appear in [native](records/vit.json) and [wider crop](records/vit_wide.json).

For these optional comparisons only, install CPU PyTorch 2.11.0 and place the specified weight file in ~/.cache/torch/hub/checkpoints/. Run after the main commands.

~~~bash
python revision/extract.py
python revision/extract.py --full
python revision/eval_vit.py
python revision/final_test.py --wide
python revision/texture.py original fresh
python revision/eval_texture.py --fresh
~~~

