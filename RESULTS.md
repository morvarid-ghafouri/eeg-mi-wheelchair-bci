# Results (v0.2): modern decoders on BCI Competition IV 2a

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

## Reproduce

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
