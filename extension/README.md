# Learning experiment for problem 1.12

For a simulated 5 nm dilation with added readout noise, mean operator-held-out ROC AUC was 0.810 for the small shared network, 0.796 for logistic regression and 0.827 for a morphological opening residual. The residual reached 1.000 without added noise. We keep it as a diagnostic and retain the SNR-weighted score for ranking.

## Evaluation design

We predict simulated tip dilation among a clean scan and five classes of degradation. Training uses the original and levels 2 and 4 of every class. Evaluation uses the original and levels 1, 3 and 5. Every split leaves out a complete operator. In the stress experiment we add Gaussian readout noise after dilation. Matched examples with and without dilation share the noise draw. Training radii are 10 and 40 nm at noise multipliers 0.5 and 1.5. Evaluation radii are 5 and 20 nm at 0 and 1 times the noise estimated from the two passes. The corresponding images without dilation are controls. AUC is averaged over operators. The morphological control and the dilation generator are closely related. The four operator groups contain 8, 16, 8 and 8 original scans. A separate shape check applies the fitted models to an anisotropic tip and a rounded cone with fresh noise. Opening versus neural mean AUC was 0.882 versus 0.838 and 0.981 versus 0.882 respectively. These simulations cannot certify an actual worn tip.

The small neural comparison is inspired by [Gorishniy, Kotelnikov and Babenko, TabM, ICLR 2025](https://openreview.net/pdf/bebc365e6ad7a313ae48f559c61d88dcf595c492.pdf). Our NumPy implementation uses eight members with a shared 16-unit projection, trainable input and hidden gains, tanh nonlinearities and separate readouts. A one-member version and logistic regression serve as controls. Network probabilities are averaged across three random initializations. A finite-difference check exercises every type of trainable parameter. We trained from scratch without a published checkpoint.

## Reproduction

Use the CPU environment in the main README. Run the main analysis first. Then, in the same directory, run

~~~bash
bash learn.sh "/absolute/path/to/extracted/data"
~~~

Results go to results/extension/. The files under extension/evidence/ are the archived data products. Run python check_learning.py results/extension to repeat the numeric summary on the new results. These are comparisons on the same acquisitions, with repeated attempts. No external test score is available.
