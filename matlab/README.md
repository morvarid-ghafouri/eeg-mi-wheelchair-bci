# Corrected MATLAB implementation (v0.3)

This folder is a cleaned and corrected re-write of the MATLAB code of the M.Sc. thesis
(folders `code bcicompetition` and `codeonline.final`). It contains **only the algorithms**:
no third-party toolboxes (EEGLAB, BioSig, FieldTrip), no datasets, no participant recordings,
no patent material and no personal paths. It runs in MATLAB (Signal Processing Toolbox for
`butter`/`filtfilt`) and in GNU Octave with the `signal` package; no Statistics Toolbox is needed.

**Testing status.** `smoke_test.m` passes in GNU Octave 8 (synthetic data). `run_bci2a_T2E.m` was run
in Octave on BCI Competition IV 2a (BNCI release): train on session T, test once on session E,
fixed settings (9 bands, 0.5–2.5 s, OVR-CSP m = 2, MI top-16, shrinkage LDA):
**mean accuracy 0.631, mean kappa 0.508** (per-subject kappa A01–A09: 0.528, 0.319, 0.759, 0.486, 0.329, 0.269, 0.648, 0.718, 0.514; see `reports/octave_2a.txt`). The Python
FBCSP of this repository reaches κ = 0.605 because it also selects the window and the number of
features by cross-validation on T. The code has not been run in MATLAB itself.

## Files

| File | Purpose |
|---|---|
| `mi_filter_bank.m` | parallel zero-phase Butterworth filter bank on the continuous signal |
| `mi_epochs.m` | epochs from 0.5 to 2.5 s after the cue (any window) |
| `mi_cue_positions.m` | cue positions of a paced paradigm recorded as concatenated runs, with per-run offsets |
| `shrink_cov.m`, `trial_covs.m` | analytic shrinkage covariance (diagonal or identity target), trace-normalised trial covariances |
| `csp_train.m`, `csp_multiclass.m`, `csp_logvar.m` | two-class CSP, one-vs-rest / one-vs-one multi-class CSP (m pairs), log-variance features |
| `mi_feature_score.m`, `fdr_feature_score.m`, `sffs_select.m`, `cv_folds.m` | mutual-information and Fisher-ratio ranking; SFFS scored by inner CV on training data |
| `lda_train.m`, `lda_predict.m`, `knn_predict.m`, `majority_vote.m` | shrinkage LDA, kNN, majority vote (toolbox-free) |
| `fbcsp_train.m`, `fbcsp_predict.m` | complete FBCSP pipeline (options: shrinkage CSP, MI/FDR/SFFS selection, LDA or vote) |
| `online_decision.m` | sliding-window (100 ms step) decision layer with evidence accumulation and abstention |
| `run_bci2a_T2E.m`, `load_bnci2a_session.m` | honest T → E evaluation on BCI IV 2a |
| `smoke_test.m` | synthetic end-to-end test (MATLAB or Octave) |

## What was wrong in the thesis code and how it is fixed

| # | Problem in the original code | Effect | Fix (file) |
|---|---|---|---|
| 1 | Filter bank applied in cascade: `s_t = filtfilt(b,a,s_t)` inside the band loop overwrote the signal | band k contained the product of bands 1..k, i.e. almost nothing above band 2 | every band filtered from the original continuous signal (`mi_filter_bank.m`) |
| 2 | Epochs = whole event duration from the trial start | fixation and cue-evoked activity inside the MI epoch | window 0.5–2.5 s after the cue (`mi_epochs.m`) |
| 3 | `typ_pos.m`: the 48 cue positions of run 1 repeated for all six runs (no run offset) | runs 2–6 were copies of run 1; train/test shared identical epochs; the near-perfect within-session accuracy was leakage | per-run offsets (`mi_cue_positions.m`) and run-wise validation |
| 4 | Kappa with p_e = 0.2 for four classes | kappa inflated | p_e = 1/K (`kappa_score.m`) |
| 5 | Multi-class CSP hard-coded for four classes, m = 1 pair, eigenproblem (R_a, R_b) | fewer, less stable filters | OVR or OVO CSP with m = 2 pairs, eigenproblem (R_a, R_a + R_b) (`csp_*.m`) |
| 6 | SFFS (`mySFFS_C.m`, `*_MI_SFFS_impleation*.m`) scored each candidate feature subset on the **test** set; no floating step | test-set selection bias | SFFS with forward and floating backward steps scored by 5-fold CV on training data only (`sffs_select.m`) |
| 7 | Mutual information (`myMI.m`) histogrammed the class label into 15 bins as if it were continuous | biased MI ranking | discrete labels, bins from training data only (`mi_feature_score.m`) |
| 8 | k-fold scripts on the in-house data cut contiguous blocks of the epoch list as folds; with the duplicated runs (#3) copies of every test epoch were in the training folds | optimistic accuracy | stratified, seeded folds (`cv_folds.m`), validation across runs or sessions |
| 9 | Majority vote broke ties by the smallest class label | bias towards class 1 | ties broken by the first (most reliable) classifier (`majority_vote.m`) |
| 10 | Feature buffers (`temp1..4`) reused between training and test loops without clearing | stale columns when class counts differ | features computed per call (`csp_logvar.m`) |
| 11 | Shrinkage LDA (`DShRLDA_Train.m`) is a modified copy of the GPL-licensed RCSP toolbox (F. Lotte); the Touloumis-type diagonal shrinkage intensity (`OptDshrinkage_cov.m`) was used through it | GPL code cannot be redistributed under this repository's licence (not an accuracy bug) | clean re-implementation with the same diagonal target and the Schäfer–Strimmer closed-form intensity (`shrink_cov.m`, `lda_train.m`) |
| 12 | Online scripts issued the arg-max of every 100-ms window | many false commands during rest | posterior averaging over 5 windows with an abstention threshold (`online_decision.m`) |

## Algorithms ported to Python

The useful ideas of the thesis code were ported to `eegmi.modern` and benchmarked:

* shrinkage CSP on diagonal-target shrinkage covariances (`external.shrink_diag_cov`, method `FBCSP-DS`);
* Fisher-ratio feature ranking (`ported.fdr_score`, `FBCSP-FDR`);
* majority vote of LDA, kNN and nearest centroid (`ported.VoteClassifier`, `FBCSP-vote`);
* SFFS scored by inner CV (`ported.sffs`);
* 100-ms sliding windows → sliding-crop augmentation and crop-averaged inference (`novel.crop_offsets`, method `CROP`).

Results are in `RESULTS.md`.
