# Ranking AFM Scans and Learning to Detect Simulated Tip Broadening

Guangyao Chen and Wenhao Yuan · ML for Microscopy Hackathon 3 · Challenge 1.12

[Paper](https://gary23ai.github.io/mh3-112-afm-quality/Paper.pdf) · [Video with English captions](https://gary23ai.github.io/mh3-112-afm-quality/) · [Sources and data](SOURCES.md)

[Run the scan callback and failure audit](sprint/README.md) with **python sprint/callback.py** and **python sprint/audit.py**. The callback scores paired arrays offline. In the mild six-way test, the combined score corrected 11 earlier errors and introduced one. Drift won seven of the 19 failed comparisons.

## Results in the revised paper

Run **python revision/offline.py** with NumPy and SciPy to reconstruct Table 1 and the four operator comparisons in Figure 2. The check refits four ranking models from the included scalar measurements. It also verifies the original network normalizations against each training fold. No image downloads or pretrained models are needed for this check.

| Candidate set | SNR score | Learned ranker | Equal-weight combination |
| --- | ---: | ---: | ---: |
| Fixed, seven choices | 40/40 | 39/40 | 40/40 |
| Intermediate, six choices | 14/40 | 24/40 | 28/40 |
| Mild, six choices | 11/40 | 24/40 | 21/40 |

Use the SNR score to assess one scan. When comparing repeat candidates for the same field, the optional learned utility helps distinguish mild defects. The mild examples were generated after choosing the combination. All three comparisons reuse 40 silicon scans.

For a separate diagnostic, averaging registered forward and return passes before morphological opening raised mean operator-level ROC AUC from 0.827 to 0.898 for simulated 5 nm tip broadening with noise. This result concerns synthetic changes to the tip geometry. It does not estimate wear on an instrument.

[Revision methods, limitations and regeneration instructions](revision/README.md) · [Paired diagnostic](revision/paired_control.py) · [Ranker](revision/pairwise_ranker.py)

## Initial study

An AFM quality score based on repeatable spatial information

Smoothing a silicon scan can raise the correlation between passes while removing detail. A quality-weighted information score ranked the original first in 38 of 40 comparisons. Adding a signal-to-noise term corrected two drift errors. Both scores still missed geometric distortion.

## Check the reported results

Run "python check.py" in this directory with Python 3.12. This quick check uses only the standard library and the included measurement summaries in reference/. It recomputes endpoints without the original image files. The raw scans are distributed by the challenge providers.

## Run the analysis from data

[Challenge brief](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.12_Data%20quality/1.12_README.md) · [Data source](https://drive.google.com/drive/folders/1ALy8IA1uBxepjo69RjkSTxgJgrN24MXO?usp=drive_link)  
Nanosurf · Héctor Corte-León and Hans Gunstheimer

Place the 40 original .nhf files in one flat input directory. Use the supplied silicon scans only. The quality calculation in src/afmq/api.py takes aligned trace and retrace heights in nm. The ranking experiment in src/panels.py uses an operator-excluded reference. The first panel follows the original selection and the second uses the remaining scans in the same operator groups. In results/v5/paired.csv, reward is v3 and reward_v5 is the SNR-weighted variant. The supplied closed_loop.csv contains earlier team simulations needed only by an auxiliary bootstrap. No claim about instrument control depends on that table.

Use a fresh extraction on Linux with Bash, Python 3.12 and a CPU. The full workflow writes to results/ and leaves the compact reference untouched. From the directory containing this README, run

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh "/absolute/path/to/extracted/data"
~~~

The last step runs the analysis and checks the regenerated measurements. Use "python check.py results" to repeat the numeric checks. The full analysis uses local files only. No cloud account, instrument, access token or scoring service is needed to run the scripts. Tests on the same data do not measure generalization to new acquisitions.

## Provenance

We developed this project during the hackathon, 15–17 December 2026. The supplied measurements and the published methods cited here predate this analysis. The primary scoring and paired-pass methods use no external checkpoint. The additional frozen-feature comparison uses the DINOv2 ViT-S/14 checkpoint credited in [SOURCES.md](SOURCES.md).

Wenhao Yuan developed the main implementation. Guangyao Chen coordinated the independent replay and additional checks.

The analysis can be checked offline using the bundled results. Python dependencies appear in requirements.txt. Code and data credits are in SOURCES.md.

## Initial learning experiment

For a simulated 5 nm dilation with added readout noise, mean operator-held-out ROC AUC was 0.810 for the small shared network, 0.796 for logistic regression and 0.827 for a morphological opening residual. The residual reached 1.000 without added noise. We keep it as a diagnostic and retain the SNR-weighted score for ranking.

Run python check_learning.py for a quick check of the archived learning results, using only the standard library. See [the implementation, controls and limitations](extension/README.md). Run bash learn.sh with the same data path after the main analysis.
