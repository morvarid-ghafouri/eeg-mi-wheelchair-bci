# Results (v0.2–v0.4): modern decoders on BCI Competition IV 2a and three external datasets

All numbers below are produced by the scripts in this repository (see *Reproduce*). Tables are in
`reports/tables/`, figures in `reports/figures/`.

## Protocol

* **Data:** BCI Competition IV 2a (BNCI 2014-001), 9 subjects, 22 EEG channels, 250 Hz, 4 classes
  (left hand, right hand, feet, tongue), 288 trials in session T and 288 in session E. All trials are kept,
  including those the dataset marks as artefacts.
* **Split:** each model is trained on session T and tested **once** on session E. Session E is never used for
  model or hyper-parameter choice.
* **Hyper-parameters:** classical and Riemannian methods choose the analysis window (0.5–2.5, 0.5–3.5 or 0.5–4.0 s
  after the cue) and their own parameters (FBCSP: number of features k; LR/SVM: C) by stratified 5-fold CV
  on T only, with seed 0.
* **Deep networks:** these use a fixed recipe chosen before any run, with no tuning, because CV-tuning is too
  costly on CPU:
  * braindecode default architectures, AdamW and a cosine learning-rate schedule;
  * input from −0.5 to 4.0 s around the cue, band-pass 4–40 Hz;
  * EEGNet and ShallowConvNet: 300 epochs;
  * ATCNet: **capped at 150 epochs and run with EA input only** (CPU budget);
  * the model after the last epoch is the one tested;
  * single seed (0).
  * EEG-Conformer was implemented (`eegmi/modern/deep.py`) but **not run**, again because of the CPU budget.
* **Metrics:** accuracy and Cohen's kappa with chance p_e = 0.25.
* **Statistics:** each method is compared with FBCSP using a two-sided Wilcoxon signed-rank test on the 9
  per-subject kappas, with Holm correction across methods. With n = 9 the smallest possible p is 0.0039.
* **Alignment:**
  * EA (Euclidean alignment) is used for CSP and the deep nets; RA (Riemannian re-centering) is used for the
    Riemannian methods.
  * Each session is re-centred separately on its own mean covariance. No labels are used.
  * For session E this is *unsupervised transductive adaptation*: the reference comes from all E trials.

## Methods

| Name | Description |
|---|---|
| FBCSP (reference) | 9 bands of 4 Hz (4–40 Hz), one-vs-rest CSP with 2 pairs per band, mutual-information selection of k ∈ {8,16,32} features, shrinkage LDA |
| MDM | minimum distance to Riemannian mean, 8–30 Hz, OAS covariance |
| TS+LR / TS+SVM | tangent space at the Riemannian mean (8–30 Hz) + logistic regression / linear SVM |
| FB-TS+LR | tangent-space features of the 9 FBCSP bands, concatenated, + L2 logistic regression |
| +EA / +RA | the same model trained and tested on per-session aligned data |
| EEGNet, ShallowConvNet, ATCNet | braindecode implementations |

## Main table: kappa on session E (train T → test E)

`reports/tables/summary_vs_fbcsp.csv` and `kappa_per_subject.csv`

| Method | mean κ | SD | mean acc | Δκ vs FBCSP | subjects better | p (Wilcoxon) | p (Holm) |
|---|---|---|---|---|---|---|---|
| **FB-TS+LR+RA** | **0.659** | 0.182 | 0.744 | +0.054 | 8/9 | 0.008 | 0.094 |
| FBCSP+EA | 0.658 | 0.168 | 0.744 | +0.053 | 8/9 | 0.012 | 0.105 |
| FB-TS+LR | 0.619 | 0.187 | 0.715 | +0.014 | 7/9 | 0.359 | 1.000 |
| TS+LR+RA | 0.608 | 0.201 | 0.706 | +0.003 | 5/9 | 0.840 | 1.000 |
| ATCNet+EA (150 ep) | 0.607 | 0.207 | 0.705 | +0.002 | 6/9 | 0.742 | 1.000 |
| FBCSP (reference) | 0.605 | 0.195 | 0.704 | – | – | – | – |
| ShallowConvNet+EA | 0.594 | 0.157 | 0.696 | −0.011 | 4/9 | 0.734 | 1.000 |
| EEGNet+EA | 0.582 | 0.208 | 0.686 | −0.023 | 3/9 | 0.426 | 1.000 |
| TS+SVM+RA | 0.575 | 0.207 | 0.681 | −0.030 | 4/9 | 0.410 | 1.000 |
| TS+LR | 0.564 | 0.191 | 0.673 | −0.041 | 3/9 | 0.121 | 0.848 |
| TS+SVM | 0.530 | 0.210 | 0.647 | −0.075 | 2/9 | 0.070 | 0.562 |
| MDM+RA | 0.510 | 0.179 | 0.632 | −0.095 | 1/9 | 0.008 | 0.094 |
| EEGNet | 0.497 | 0.207 | 0.623 | −0.108 | 1/9 | 0.008 | 0.094 |
| ShallowConvNet | 0.478 | 0.162 | 0.609 | −0.127 | 0/9 | 0.004 | 0.055 |
| MDM | 0.454 | 0.171 | 0.590 | −0.151 | 0/9 | 0.004 | 0.055 |

The Holm correction in this table is applied over the 14 comparisons in `reports/tables/summary_vs_fbcsp.csv`
(n = 9, smallest attainable p = 0.0039), so no method reaches p_Holm < 0.05 against FBCSP. Table I of the
manuscript also lists the three *Improvements* rows (FB-TS+, ENS, ENS+) and applies Holm over all 17
comparisons; there the lowest values (MDM, ShallowConvNet, and the three improvement rows) are 0.066.

Per-subject kappa:

| Subject | FB-TS+LR+RA | FBCSP+EA | FB-TS+LR | TS+LR+RA | FBCSP | TS+LR | MDM+RA | EEGNet | ShallowConvNet |
|---|---|---|---|---|---|---|---|---|---|
| A01 | 0.824 | 0.778 | 0.838 | 0.782 | 0.787 | 0.796 | 0.644 | 0.625 | 0.574 |
| A02 | 0.389 | 0.435 | 0.329 | 0.407 | 0.394 | 0.380 | 0.426 | 0.366 | 0.296 |
| A03 | 0.829 | 0.847 | 0.708 | 0.829 | 0.796 | 0.778 | 0.681 | 0.815 | 0.718 |
| A04 | 0.569 | 0.569 | 0.574 | 0.514 | 0.565 | 0.458 | 0.444 | 0.454 | 0.431 |
| A05 | 0.546 | 0.588 | 0.463 | 0.287 | 0.398 | 0.287 | 0.245 | 0.190 | 0.282 |
| A06 | 0.421 | 0.389 | 0.394 | 0.421 | 0.301 | 0.389 | 0.241 | 0.231 | 0.278 |
| A07 | 0.861 | 0.801 | 0.801 | 0.708 | 0.755 | 0.588 | 0.625 | 0.505 | 0.593 |
| A08 | 0.778 | 0.773 | 0.764 | 0.764 | 0.759 | 0.704 | 0.699 | 0.644 | 0.560 |
| A09 | 0.713 | 0.745 | 0.704 | 0.759 | 0.690 | 0.699 | 0.583 | 0.644 | 0.574 |

### Findings

1. **Cross-session alignment is the most useful single change** (`alignment_effect.csv`,
   `reports/figures/alignment_effect.png`). It raised kappa for every decoder family:

   | Decoder → aligned | Δκ | subjects improved | p (Wilcoxon) | p (Holm, 7 pairs) |
   |---|---|---|---|---|
   | EEGNet → EEGNet+EA | +0.085 | 9/9 | 0.004 | **0.027** |
   | ShallowConvNet → ShallowConvNet+EA | +0.116 | 9/9 | 0.004 | **0.027** |
   | MDM → MDM+RA | +0.056 | 5/9 | 0.250 | 0.250 |
   | FBCSP → FBCSP+EA | +0.053 | 8/9 | 0.012 | 0.059 |
   | TS+SVM → TS+SVM+RA | +0.045 | 7/9 | 0.039 | 0.094 |
   | TS+LR → TS+LR+RA | +0.044 | 7/9 | 0.016 | 0.063 |
   | FB-TS+LR → FB-TS+LR+RA | +0.039 | 7/9 | 0.031 | 0.094 |

   The two deep networks improved in all 9 subjects, and these gains are significant after Holm
   correction (p_Holm = 0.027). The gains of the classical and Riemannian decoders are consistent in
   direction but not significant after Holm (smallest p_Holm = 0.059).
2. **Best single decoders** (the best overall is the ENS+ ensemble, κ = 0.713; see *Improvements* below):
   * FB-TS+LR+RA has the best mean (κ = 0.659); FBCSP+EA is practically identical (κ = 0.658).
   * Both beat FBCSP in 8/9 subjects (raw p ≈ 0.01). After Holm correction over the 14 comparisons the gain is
     not significant (p_Holm = 0.094 and 0.105).
   * Honest summary: about +0.05 kappa over FBCSP, consistent across subjects, but statistically
     inconclusive with nine subjects.
3. **The FBCSP reference here (κ = 0.605)** is above the competition winner's 0.57. This is due to the
   CV-selected window and the CV-selected number of features.
4. **Deep networks trained from scratch** on 288 trials, on CPU, with a fixed recipe and no alignment, were
   clearly worse than FBCSP:
   * EEGNet 0.497 and ShallowConvNet 0.478;
   * training accuracy reached 100% (over-fitting, no early stopping, no data augmentation).
   * With EA input they improved in every subject: EEGNet 0.497 → 0.582 (+0.085) and ShallowConvNet
     0.478 → 0.594 (+0.116), both p_Holm = 0.027 versus their unaligned versions. ATCNet (150 epochs, EA)
     reached 0.607, on par with FBCSP (0.605). Even with EA the deep networks do not beat FBCSP.
5. **The single-band Riemannian MDM was the weakest method.** Tangent-space models with a linear classifier,
   and especially their filter-bank version, are needed to match CSP.

### Optional 5-class variant (4 MI classes + rest)

`reports/tables/per_subject_5class_rest.csv` and `summary_5class_rest.csv`

* **Setup:** rest epochs are the 2-s fixation period before each cue, and MI epochs are 0.5–2.5 s after the
  cue. Chance is p_e = 0.2.
* **Caveat:** fixation is "idle but expecting a cue", which only approximates a true rest state.

| Method | acc | κ (p_e=0.2) | rest recall | MI trials called "rest" |
|---|---|---|---|---|
| FB-TS+LR+RA | 0.720 | 0.650 | 0.947 | 0.348 |
| FBCSP+EA | 0.700 | 0.625 | 0.860 | 0.247 |
| FB-TS+LR | 0.698 | 0.622 | 0.932 | 0.360 |
| TS+LR+RA | 0.693 | 0.617 | 0.895 | 0.337 |
| FBCSP | 0.686 | 0.607 | 0.852 | 0.256 |
| TS+LR | 0.668 | 0.585 | 0.878 | 0.349 |

Rest is recognised reliably. The main cost is that 25–35% of MI trials are classified as rest, so the
command rate drops; there are few false commands.

## Improvements (v0.2.1): model selection and ensembles, all chosen on T only

Script: `experiments/improve_2a.py`. Per-subject results: `reports/tables/per_subject_improve.csv`.
Paired tests: `reports/tables/improve_stats.csv`.

**FB-TS+ (auto).** Per subject, 5-fold CV on T chooses each of:
* the covariance estimator (OAS or Ledoit–Wolf);
* the window (0.5–3.5 s, 0.5–4.0 s, or two windows 0.5–2.5 + 2.0–4.0 s);
* an optional extra 8–30 Hz band added to the 9-band filter bank;
* C.

All models use per-session RA. The grid was reduced for the CPU budget: regularised sample covariance and the
0.5–2.5 s single window were not tried.

**ENS (auto).** Probability average of FB-TS+LR+RA and FBCSP+EA, each with the settings it selected on T. The
weight w ∈ {0, .25, .5, .75, 1} is chosen on out-of-fold T probabilities.

**ENS+ (auto).** The same ensemble with the FB-TS+ component.

| Method | mean κ | mean acc | vs FBCSP | vs FB-TS+LR+RA | vs FBCSP+EA |
|---|---|---|---|---|---|
| FB-TS+ (auto) | 0.677 | 0.758 | +0.073, 9/9, p=0.004 | +0.019, 7/9, p=0.047 | +0.019, 7/9, p=0.16 |
| ENS (auto) | 0.704 | 0.778 | +0.099, 9/9, p=0.004 | +0.045, 7/9, p=0.016 | +0.046, 9/9, p=0.004 |
| **ENS+ (auto)** | **0.713** | **0.785** | **+0.108, 9/9, p=0.004** | +0.054, 9/9, p=0.004 | +0.055, 9/9, p=0.004 |

Per-subject κ (ENS+): 0.87, 0.50, 0.89, 0.63, 0.61, 0.43, 0.88, 0.81, 0.79.

What CV on T chose:
* the 0.5–4.0 s window for 7/9 subjects;
* the extra 8–30 Hz band for 8/9;
* OAS for 8/9;
* an ensemble weight of 0.75 on the tangent-space component for 7/9.

Honest reading:
* Combining tangent-space and CSP probabilities is the clearest improvement found. ENS+ beats FBCSP **and**
  both single aligned models in **every** subject.
* p = 0.0039 is the smallest value attainable with n = 9. These comparisons were added after the first
  benchmark (exploratory), so they are not significant after a Holm correction over all methods in the table
  (with ≥ 13 comparisons no n = 9 Wilcoxon test can survive).
* They should be confirmed on another dataset, for example BNCI 2014-004 or 2015-001.
* ENS+ (κ = 0.713) is above the published FBCSP result (0.57) and comparable to strong recent results on 2a under
  a stricter protocol: no test-session tuning and no max-over-window kappa.

## Figures

* `reports/figures/kappa_per_subject.png`: per-subject kappa, all methods
* `reports/figures/kappa_box.png`: distribution over subjects, with the FBCSP mean shown
* `reports/figures/alignment_effect.png`: paired per-subject effect of EA/RA
* `reports/figures/confusion_best.png`: confusion matrix of the best method (pooled over subjects)

## In-house recordings and online decision layer

The in-house EEG recordings, their evaluation code and the online decision-layer simulation are not part of this
repository. Own data is available on request via morvarid.ghafouri@gmail.com (see *What is withheld* in the README).

## v0.3: external validation, corrected MATLAB code and new methods

### Datasets (public, downloaded by `scripts/fetch_external.py` / `scripts/fetch_physionet.sh` into `cache/`)

| Dataset | Subjects | Classes used | Split (one session per subject) | Licence / terms |
|---|---|---|---|---|
| **Weibo 2014** (Yi et al., *PLoS ONE* 2014; doi:10.7910/DVN/27306, via MOABB) | 10 | left hand, right hand, feet (+ rest) | chronological: earlier 2/3 of the trials train, last 1/3 test (MI and rest trials split separately, because the rest trials are a block at the end of each file) | Harvard Dataverse terms of use; cite paper and record |
| **PhysioNet EEGMMIDB** (Schalk et al. 2004; Goldberger et al. 2000) | 105 (88, 92, 100, 104 excluded: irregular sampling rate or annotations) | left fist, right fist (runs 4/8/12), both feet (runs 6/10/14) (+ rest = T0) | runs 4, 6, 8, 10 train; runs 12, 14 test | Open Data Commons Attribution License v1.0 |

The High-Gamma Dataset was planned but its server (gin.g-node.org) refused downloads (HTTP 403), so it was not used.
All three datasets (2a, Weibo, PhysioNet) use the same 22 channels (the 2a montage). Three-class kappa uses
p_e = 1/3; four-class (with rest) p_e = 1/4. Every choice (window, features, regularization, ensemble weights) is made
by cross-validation on the training block only; RA/EA reference matrices are estimated separately on the training
block and on the (unlabelled) test block. Wilcoxon signed-rank tests with Holm correction over all methods of a
dataset against FBCSP; the new methods form a second Holm family against FB-TS+LR+RA.

### Methods added in v0.3

* **Ported from the corrected MATLAB code** (`eegmi/modern/ported.py`, `matlab/`): FBCSP-DS (CSP on per-trial
  covariances shrunk to their diagonal, Schäfer–Strimmer intensity), FBCSP-FDR (Fisher-ratio feature ranking),
  FBCSP-vote (majority vote of shrinkage LDA, 5-NN and nearest centroid), SFFS with inner CV (available, not benchmarked).
* **New** (`eegmi/modern/novel.py`): XS-TS (cross-subject filter-bank tangent space after RA, trained only on other
  subjects, C = 0.01 fixed); CROP (2-s crops every 0.25 s in 0.5–4.0 s, crop-averaged probabilities, folds grouped by
  trial); ENS / ENS+XS / ENS-v3 (convex probability weights on a 0.25 grid, chosen on out-of-fold training
  probabilities; ENS-v3 = FB-TS+LR+RA, FBCSP+EA, XS-TS, CROP); EEGNet+EA+AUG (time shift ±0.25 s, channel dropout
  0.1, Gaussian noise 0.05, fixed recipe); confidence-gated rest/MI two-stage decoder vs a flat four-class model.

### Results (mean over subjects; test block)

#### Weibo2014

| Method | n | Acc | κ | Δκ vs FBCSP | wins | p_Holm vs FBCSP | Δκ vs FB-TS+LR+RA | p_Holm vs FB-TS+LR+RA |
|---|---|---|---|---|---|---|---|---|
| ENS-v3 | 10 | 0.779 | 0.669 | 0.066 | 9/10 | 0.059 | 0.083 | 0.078 |
| ENS | 10 | 0.770 | 0.655 | 0.051 | 9/10 | 0.211 | 0.069 | 0.082 |
| ENS+XS | 10 | 0.769 | 0.654 | 0.051 | 9/10 | 0.236 | 0.069 | 0.082 |
| FBCSP+EA | 10 | 0.763 | 0.645 | 0.042 | 9/10 | 0.449 |  |  |
| EEGNet+EA+AUG | 10 | 0.756 | 0.635 | 0.032 | 7/10 | 1.000 | 0.050 | 0.953 |
| FBCSP-vote | 10 | 0.747 | 0.621 | 0.018 | 6/10 | 1.000 | 0.035 | 0.859 |
| FBCSP | 10 | 0.735 | 0.603 |  |  |  |  |  |
| FB-TS+LR | 10 | 0.732 | 0.598 | -0.005 | 5/10 | 1.000 |  |  |
| FBCSP-FDR | 10 | 0.725 | 0.588 | -0.015 | 1/10 | 0.449 | 0.003 | 1.000 |
| FB-TS+LR+RA | 10 | 0.724 | 0.585 | -0.018 | 3/10 | 1.000 |  |  |
| CROP | 10 | 0.714 | 0.570 | -0.033 | 2/10 | 0.625 | -0.015 | 1.000 |
| TS+LR+RA | 10 | 0.702 | 0.552 | -0.051 | 2/10 | 0.625 |  |  |
| EEGNet+EA | 10 | 0.699 | 0.549 | -0.054 | 5/10 | 1.000 | -0.036 | 1.000 |
| TS+LR | 10 | 0.689 | 0.534 | -0.070 | 1/10 | 0.625 |  |  |
| MDM+RA | 10 | 0.620 | 0.430 | -0.173 | 1/10 | 0.127 |  |  |
| MDM | 10 | 0.592 | 0.388 | -0.215 | 1/10 | 0.059 |  |  |
| FBCSP-DS | 10 | 0.562 | 0.344 | -0.260 | 0/10 | 0.033 | -0.242 | 0.019 |
| XS-TS | 10 | 0.561 | 0.341 | -0.262 | 0/10 | 0.033 | -0.244 | 0.019 |

#### PhysioNet EEGMMIDB

| Method | n | Acc | κ | Δκ vs FBCSP | wins | p_Holm vs FBCSP | Δκ vs FB-TS+LR+RA | p_Holm vs FB-TS+LR+RA |
|---|---|---|---|---|---|---|---|---|
| TS+LR+RA | 105 | 0.535 | 0.302 | 0.123 | 68/105 | <0.001 |  |  |
| MDM+RA | 105 | 0.516 | 0.275 | 0.096 | 64/105 | 0.003 |  |  |
| ENS-v3 | 105 | 0.515 | 0.273 | 0.094 | 64/105 | <0.001 | 0.035 | 0.145 |
| TS+LR | 105 | 0.505 | 0.257 | 0.078 | 54/105 | 0.008 |  |  |
| ENS+XS | 105 | 0.502 | 0.253 | 0.074 | 58/105 | 0.001 | 0.015 | 1.000 |
| FB-TS+LR+RA | 105 | 0.492 | 0.238 | 0.059 | 63/105 | 0.085 |  |  |
| CROP | 105 | 0.484 | 0.227 | 0.048 | 55/105 | 0.341 | -0.011 | 1.000 |
| ENS | 105 | 0.481 | 0.221 | 0.042 | 54/105 | 0.053 | -0.017 | 1.000 |
| XS-TS | 105 | 0.478 | 0.218 | 0.039 | 52/105 | 0.911 | -0.020 | 1.000 |
| FBCSP-FDR | 105 | 0.469 | 0.204 | 0.025 | 47/105 | 1.000 | -0.034 | 0.747 |
| MDM | 105 | 0.465 | 0.198 | 0.019 | 48/105 | 1.000 |  |  |
| FBCSP+EA | 105 | 0.463 | 0.195 | 0.016 | 47/105 | 1.000 |  |  |
| FB-TS+LR | 105 | 0.454 | 0.181 | 0.003 | 50/105 | 1.000 |  |  |
| FBCSP-vote | 105 | 0.453 | 0.179 | 0.000 | 28/105 | 1.000 | -0.059 | 0.057 |
| FBCSP | 105 | 0.453 | 0.179 |  |  |  |  |  |
| FBCSP-DS | 105 | 0.417 | 0.126 | -0.053 | 40/105 | 0.586 | -0.112 | <0.001 |

#### PhysioNet deep subset

| Method | n | Acc | κ | Δκ vs FBCSP | wins | p_Holm vs FBCSP | Δκ vs FB-TS+LR+RA | p_Holm vs FB-TS+LR+RA |
|---|---|---|---|---|---|---|---|---|
| TS+LR+RA | 36 | 0.546 | 0.319 | 0.112 | 23/36 | 0.014 |  |  |
| ENS-v3 | 36 | 0.518 | 0.277 | 0.070 | 23/36 | 0.180 | 0.017 | 0.410 |
| FB-TS+LR+RA | 36 | 0.507 | 0.260 | 0.053 | 22/36 | 0.497 |  |  |
| FBCSP+EA | 36 | 0.484 | 0.226 | 0.019 | 17/36 | 0.723 |  |  |
| FBCSP | 36 | 0.471 | 0.207 |  |  |  |  |  |
| EEGNet+EA+AUG | 36 | 0.452 | 0.178 | -0.029 | 13/36 | 0.723 | -0.082 | 0.070 |
| EEGNet+EA | 36 | 0.440 | 0.160 | -0.047 | 12/36 | 0.723 | -0.100 | 0.070 |

#### BCI IV 2a (v0.3 methods)

| Method | n | Acc | κ | Δκ vs FBCSP | wins | p_Holm vs FBCSP | Δκ vs FB-TS+LR+RA | p_Holm vs FB-TS+LR+RA |
|---|---|---|---|---|---|---|---|---|
| ENS+ (auto) | 9 | 0.785 | 0.713 | 0.108 | 9/9 | 0.062 |  |  |
| ENS-v3 | 9 | 0.778 | 0.705 | 0.100 | 9/9 | 0.062 | 0.046 | 0.023 |
| ENS (auto) | 9 | 0.778 | 0.704 | 0.099 | 9/9 | 0.062 |  |  |
| ENS+XS | 9 | 0.772 | 0.696 | 0.090 | 9/9 | 0.062 | 0.036 | 0.078 |
| FB-TS+ (auto) | 9 | 0.758 | 0.677 | 0.072 | 9/9 | 0.062 |  |  |
| FB-TS+LR+RA | 9 | 0.744 | 0.659 | 0.054 | 8/9 | 0.070 |  |  |
| FBCSP+EA | 9 | 0.744 | 0.658 | 0.053 | 8/9 | 0.082 |  |  |
| CROP | 9 | 0.726 | 0.635 | 0.030 | 5/9 | 0.875 | -0.024 | 0.078 |
| FB-TS+LR | 9 | 0.715 | 0.619 | 0.014 | 7/9 | 1.000 |  |  |
| TS+LR+RA | 9 | 0.706 | 0.608 | 0.003 | 5/9 | 1.000 |  |  |
| FBCSP | 9 | 0.704 | 0.605 |  |  |  |  |  |
| TS+SVM+RA | 9 | 0.681 | 0.575 | -0.030 | 4/9 | 1.000 |  |  |
| TS+LR | 9 | 0.673 | 0.564 | -0.041 | 3/9 | 0.606 |  |  |
| TS+SVM | 9 | 0.647 | 0.530 | -0.075 | 2/9 | 0.422 |  |  |
| MDM+RA | 9 | 0.632 | 0.510 | -0.095 | 1/9 | 0.070 |  |  |
| MDM | 9 | 0.590 | 0.454 | -0.151 | 0/9 | 0.062 |  |  |
| XS-TS | 9 | 0.473 | 0.297 | -0.308 | 0/9 | 0.062 | -0.362 | 0.016 |

#### Rest gating, weibo (4 classes; mean over subjects)

| Decoder | Acc | κ | rest recall | false activation | MI→rest |
|---|---|---|---|---|---|
| FLAT | 0.673 | 0.564 | 0.711 | 0.289 | 0.049 |
| GATED | 0.640 | 0.520 | 0.548 | 0.452 | 0.027 |

#### Rest gating, physionet (4 classes; mean over subjects)

| Decoder | Acc | κ | rest recall | false activation | MI→rest |
|---|---|---|---|---|---|
| FLAT | 0.592 | 0.456 | 0.993 | 0.007 | 0.839 |
| GATED | 0.620 | 0.494 | 0.897 | 0.103 | 0.473 |

Notes: PhysioNet deep rows cover the first 36 subjects only (CPU budget; ~1–4 min per subject and variant on a shared
CPU); the paired tests in that table are on the same 36 subjects. On Weibo, augmentation raised EEGNet+EA from κ 0.549
to 0.635 (7/10 subjects, Wilcoxon p = 0.23); on the PhysioNet subset from 0.160 to 0.178 (p = 0.50). "false
activation" in the rest tables = rest trials classified as an MI class; "MI→rest" = MI trials classified as rest.
PhysioNet "rest" is the T0 inter-trial baseline and is the most frequent class.

### Corrected MATLAB code (Octave)

`matlab/run_bci2a_T2E.m` in GNU Octave 8 on 2a (T → E, fixed settings: 9 bands, 0.5–2.5 s, OVR-CSP m = 2, MI top-16,
shrinkage LDA): mean accuracy 0.631, mean κ 0.508 (`reports/octave_2a.txt`; Python FBCSP with CV-selected window and k:
0.605). The list of errors in the original code and their fixes is in `matlab/README.md`.

### What helped and what did not

* **Helped:** probability ensembles of complementary aligned models. ENS-v3 is the best method on Weibo (κ 0.669,
  9/10 better than FBCSP, p_Holm = 0.059), +0.046 over FB-TS+LR+RA on 2a (8/9, p_Holm = 0.023 in the new-method
  family; ENS+ of v0.2 remains best on 2a, 0.713), and 0.273 on PhysioNet (64/105 better than FBCSP, p_Holm < 0.001).
  On PhysioNet the single TS+LR+RA (0.302) is still better; it was not an ensemble member.
* **Helped only with many subjects:** XS-TS (no calibration data of the target subject): 0.218 on PhysioNet (≈84
  training subjects per fold), above subject-specific FBCSP (0.179) and close to FB-TS+LR+RA (0.238, n.s.); useless with
  9–10 subjects (2a 0.297, Weibo 0.341).
* **Did not help:** CROP (0.015–0.024 below FB-TS+LR+RA on all three datasets); FBCSP-DS (clearly worse: per-trial
  diagonal shrinkage removes the inter-channel correlations CSP needs); FBCSP-FDR and FBCSP-vote (within ±0.03 of
  FBCSP); EEGNet, even with augmentation, on small single-subject training sets.
* **Rest gating:** worse than a flat four-class model on Weibo; better on PhysioNet, where the flat model is biased
  towards the frequent rest class. It depends on class balance and on how rest is defined.
* The best baseline family depends on the dataset: FBCSP+EA on Weibo (≈53 training trials/class), narrow-band
  Riemannian models with RA on PhysioNet (≈15 training trials/class).

### Reproduce (v0.3)

```bash
export OMP_NUM_THREADS=1 MNE_DATA=$PWD/cache/mne_data
python scripts/fetch_external.py weibo      # Weibo 2014 via MOABB
bash scripts/fetch_physionet.sh             # PhysioNet EEGMMIDB EDF files (S3 mirror)
python -m experiments.external_benchmark weibo 3
python -m experiments.external_benchmark physionet 3
python -m experiments.improve_v3_2a         # v0.3 methods on BCI IV 2a (T -> E)
python -m experiments.rest_gating weibo 3
python -m experiments.rest_gating physionet 3
python -m experiments.external_deep weibo ea 0 1 2      # and: weibo aug 0 1 2
EEGMI_MAX_SUBJECTS=36 python -m experiments.external_deep physionet ea 0 2 1   # shards 0/1, variants ea/aug
python -m experiments.summarize_v3          # summary tables + reports/figures/external_kappa.png
python scripts/results_v3_md.py             # markdown tables of this section
BNCI2014_001_DIR=/path/to/A0xT.mat-files octave --eval "cd matlab; smoke_test; run_bci2a_T2E"   # corrected MATLAB code
```

## v0.4: run-aware multiscale fusion, BCI Competition III IIIa, deadline metrics, MATLAB release

### What is new
- **Run-aware multiscale fusion (MSF)** (`eegmi/modern/multiscale.py`, `experiments/multiscale_v4.py`), ported from a later
  revision of the author's analysis code. 24 views (8 bands: 4–8, 8–12, 12–16, 16–20, 20–28, 28–36, 8–16, 16–32 Hz ×
  3 cue-relative windows: 0.5–2.5, 0.2–1.7, 1.4–3.4 s). Per view two experts: tangent-space kernel ridge and OVO
  CSP(m=2)+shrinkage LDA. Expert weights by non-negative least squares on out-of-fold scores, where the folds are the
  training **runs** (2a: the 6 runs of session T; external datasets: 4 chronological blocks of the training part), with a
  penalty that grows with the run-to-run variability of each expert's loss. Nothing from the test block is used.
- **MSF+RA** (new here): the same model with every session/block re-centred per view (Riemannian alignment, as in
  FB-TS+LR+RA). Ablations: MSF-TS-1W (tangent experts, first window only), MSF-TS-EQ (tangent experts, equal weights),
  MSF-TS (tangent experts, learned weights).
- **BCI Competition III dataset IIIa** as a fourth dataset (3 subjects, 60 channels, 4 classes incl. tongue; official
  split: labelled trials = training, the 'unknown' trials with the published true labels = test; 180/120/120 test
  trials). `scripts/fetch_iiia.sh`, loader `iiia` in `eegmi/modern/external.py`. n = 3, so descriptive only.
- **Deadline metrics** (`eegmi/modern/deadline.py`): fraction of *all* trials correct by each deadline (late or
  rejected trials count as failures), crossings between two decoders' deadline curves, paired outcomes, early 3-vote.
  These are the generic metrics; the decision-deadline manuscript that uses them is a separate paper and its results
  are not reproduced here.
- **MATLAB**: the original thesis scripts in `matlab/original/` (including the revised `FBcsp_voting_edit_final.m`),
  with stubs in `matlab/withheld/` for parts that are not published (see `matlab/README.md`).

Statistics: two-sided Wilcoxon signed-rank on per-subject kappa, Holm over the five MSF variants separately for each
reference. Kappa chance level: 0.25 (2a, IIIa), 1/3 (Weibo, PhysioNet).

### BCI IV 2a (n = 9; train T → test E)
| Method | Acc | Kappa | Wins vs FBCSP | p_Holm | Δ vs FB-TS+LR+RA | p_Holm | Δ vs ENS-v3 | p_Holm |
|---|---|---|---|---|---|---|---|---|
| FBCSP | 0.704 | 0.605 |  |  |  |  |  |  |
| FB-TS+LR+RA | 0.744 | 0.659 |  |  |  |  |  |  |
| ENS-v3 | 0.778 | 0.705 |  |  |  |  |  |  |
| ENS+ (auto) | 0.785 | 0.713 |  |  |  |  |  |  |
| MSF-TS-1W | 0.698 | 0.598 | 4/9 | 0.945 | -0.061 | 0.019 | -0.107 | 0.019 |
| MSF-TS-EQ | 0.742 | 0.656 | 7/9 | 0.117 | -0.003 | 0.875 | -0.049 | 0.109 |
| MSF-TS | 0.755 | 0.673 | 8/9 | 0.031 | +0.014 | 0.875 | -0.031 | 0.562 |
| MSF | 0.758 | 0.677 | 8/9 | 0.047 | +0.018 | 0.703 | -0.027 | 0.758 |
| MSF+RA | 0.782 | 0.709 | 9/9 | 0.019 | +0.050 | 0.031 | +0.005 | 0.758 |

### Weibo2014 (n = 10; 3 classes)
| Method | Acc | Kappa | Wins vs FBCSP | p_Holm | Δ vs FB-TS+LR+RA | p_Holm | Δ vs ENS-v3 | p_Holm |
|---|---|---|---|---|---|---|---|---|
| FBCSP | 0.735 | 0.603 |  |  |  |  |  |  |
| FB-TS+LR+RA | 0.724 | 0.585 |  |  |  |  |  |  |
| ENS-v3 | 0.779 | 0.669 |  |  |  |  |  |  |
| MSF-TS-1W | 0.704 | 0.556 | 2/10 | 0.750 | -0.029 | 0.984 | -0.113 | 0.244 |
| MSF-TS-EQ | 0.725 | 0.588 | 5/10 | 0.750 | +0.002 | 0.984 | -0.081 | 0.547 |
| MSF-TS | 0.759 | 0.639 | 5/10 | 0.438 | +0.054 | 0.281 | -0.030 | 0.547 |
| MSF | 0.755 | 0.633 | 7/10 | 0.750 | +0.048 | 0.434 | -0.035 | 0.992 |
| MSF+RA | 0.776 | 0.664 | 8/10 | 0.176 | +0.079 | 0.049 | -0.005 | 0.992 |

### PhysioNet EEGMMIDB (n = 105; 3 classes)
| Method | Acc | Kappa | Wins vs FBCSP | p_Holm | Δ vs FB-TS+LR+RA | p_Holm | Δ vs ENS-v3 | p_Holm |
|---|---|---|---|---|---|---|---|---|
| FBCSP | 0.453 | 0.179 |  |  |  |  |  |  |
| FB-TS+LR+RA | 0.492 | 0.238 |  |  |  |  |  |  |
| ENS-v3 | 0.515 | 0.273 |  |  |  |  |  |  |
| MSF-TS-1W | 0.467 | 0.200 | 53/105 | 0.531 | -0.038 | 0.208 | -0.073 | 0.005 |
| MSF-TS-EQ | 0.469 | 0.204 | 55/105 | 0.531 | -0.033 | 0.221 | -0.068 | 0.022 |
| MSF-TS | 0.516 | 0.274 | 62/105 | <0.001 | +0.036 | 0.206 | +0.001 | 1.000 |
| MSF | 0.520 | 0.280 | 64/105 | <0.001 | +0.042 | 0.206 | +0.008 | 1.000 |
| MSF+RA | 0.558 | 0.337 | 71/105 | <0.001 | +0.099 | <0.001 | +0.064 | 0.009 |

### BCI Competition III IIIa (n = 3; 4 classes; descriptive)
| Method | Acc | Kappa |
|---|---|---|
| MSF-TS-1W | 0.769 | 0.693 |
| MSF-TS-EQ | 0.825 | 0.767 |
| MSF-TS | 0.844 | 0.793 |
| MSF | 0.832 | 0.775 |
| MSF+RA | 0.845 | 0.794 |

The v0.3 reference pipelines on IIIa (FBCSP, FB-TS+LR+RA, …) come from
`python -m experiments.external_benchmark iiia 1 0123`; this is slow on one core, and if the table above has no
reference rows they were not run for this release.

### Findings
- Re-centering helps MSF on every dataset: 2a +0.032 (8/9 subjects, p = 0.008), Weibo +0.031 (p = 0.031),
  PhysioNet +0.057 (p = 0.010); IIIa +0.019 (descriptive).
- **MSF+RA is the best decoder on PhysioNet** (κ 0.337 vs 0.302 for TS+LR+RA, the best v0.3 single model, uncorrected
  p = 0.083; +0.064 vs ENS-v3, p_Holm = 0.010) and level with the v0.3 ensembles on 2a (0.709 vs ENS-v3 0.705 /
  ENS+ 0.713) and Weibo (0.664 vs 0.669), as a single model.
- Ablation: most of the gain over a single-window tangent model comes from the extra windows and the learned,
  run-aware weights; the CSP experts add ≤ 0.006.
- The re-implementation agrees with the author's own run (2a: κ 0.677 here vs 0.659 reported; IIIa: 83.1% here vs
  82.1% for her causal variant).
- Caveats: MSF uses EEG up to 3.4 s after the cue (later decisions than the 0.5–2.5 s models), and its bands and windows
  were chosen in earlier analyses that had seen 2a session E, so Weibo, PhysioNet and IIIa are its independent tests.

### Not included in v0.4 (and why)
- The author's nested expert-**selection** method and the online/field decision layer: unpublished core contribution
  (stubs in `matlab/withheld/`).
- Analyses of in-house recordings (participant data; private).
- The decision-deadline manuscript and its numbers (separate paper; only the generic metrics are in `deadline.py`).

### Reproduce (v0.4)
```bash
export OMP_NUM_THREADS=1
bash scripts/fetch_iiia.sh                      # IIIa (BCI Competition III terms: cite Blankertz et al. 2006)
python -m experiments.multiscale_v4 2a 1        # also weibo, physionet, iiia -> reports/tables/v4/msf_<ds>.csv
python -m experiments.external_benchmark iiia 1 0123   # v0.3 references on IIIa (optional, slow)
python -m experiments.summarize_v4              # -> reports/tables/v4/summary_<ds>.csv
pytest -q
```

## Reproduce (v0.2)

```bash
export BNCI2014_001_DIR=data/bnci2014_001 && bash scripts/download_bnci2014_001.sh
python -m experiments.modern_2a 4
PYTHON=python bash scripts/run_deep_all.sh 3
python -m experiments.rest_5class 2
python -m experiments.summarize
python -m experiments.improve_2a 3
python -m pytest -q
```
Environment: Python 3.13, CPU only, package versions in `requirements-modern.txt`, all seeds 0.
