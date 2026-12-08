# Methods implemented in the public code

| Stage | Implementation | File |
|---|---|---|
| Data reader | Minimal GDF 2.x reader (events, physical units) | `eegmi/gdf.py` |
| Preprocessing | 9 non-overlapping 4-Hz sub-bands, 4-40 Hz, 3rd-order Butterworth, zero-phase (`sosfiltfilt`) | `eegmi/core.py` |
| Artefact removal (optional) | FastICA fitted on session 1 only; components with abs. correlation > 0.3 to an EOG channel are removed (max. 3) | `eegmi/ica.py` |
| Spatial filters | CSP via whitening + eigendecomposition; one-vs-one (6 problems) or one-vs-rest (4), `m` filters per side | `eegmi/core.py` |
| Covariance | Sample covariance, or per-trial shrinkage towards `diag(S)` with the Touloumis (2015) intensity (SVCSP idea of Edalati Sharbaf et al., 2017) | `eegmi/core.py` |
| Features | log10 of normalised variance of each projected signal | `eegmi/core.py` |
| Feature ranking | Histogram mutual information with the label, top-k (default 36) | `eegmi/core.py`, `eegmi/pipeline.py` |
| Classifiers | Linear SVM, LDA, KNN, decision tree, voting, stacking, bagging, AdaBoost (scikit-learn) | `eegmi/pipeline.py` |
| Evaluation | Train on session 1, test once on session 2; Cohen's kappa with `p_e = 0.25`; competition protocol (maximum over a sliding 2-s window) and a fixed 2.5-4.5 s window; Wilcoxon signed-rank test against a baseline | `eegmi/pipeline.py` |

`eegmi/cache.py` precomputes per-subject, per-band covariances once (about 275 MB per subject and
preprocessing mode, float32), so that experiments that only change the classifier or the selection
step run in minutes. Because CSP filters only need window covariances, features are computed as
`w' C w` instead of re-projecting the signals.

Anything that selects hyper-parameters (number of features, classifier, ...) must do so on session 1 only.
Session 2 is meant to be used once, for the final score.
