# Changelog

## 0.4.0 (2026-12-15)

Integrates the December 2026 revision of the analysis code by M. Ghafouri (her `python_pipeline`, the
revised MATLAB voting script and the "decision deadlines" replay study) into this repository.

### Added
- `eegmi/modern/multiscale.py`: run-aware **multiscale fusion (MSF)** — 8 bands x 3 cue-relative windows,
  tangent-space ridge and one-versus-one CSP + shrinkage-LDA experts per view, non-negative stacking weights
  learned from leave-one-run-out (or leave-one-block-out) scores on the training data, with a penalty on
  run-to-run instability. Port of her `step8_multiscale.py`; new in this release: the `MSF+RA` variant
  (per-session/block Riemannian re-centering).
- `experiments/multiscale_v4.py`, `experiments/summarize_v4.py`: MSF ablation (MSF-TS-1W, MSF-TS-EQ, MSF-TS,
  MSF, MSF+RA) on BCI IV 2a, Weibo 2014, PhysioNet EEGMMIDB and BCI III IIIa.
- **BCI Competition III dataset IIIa** (3 subjects, 4 classes incl. tongue, official split) in
  `eegmi.modern.external` (`dataset='iiia'`, GDF + released true labels; `scripts/fetch_iiia.sh`).
- `eegmi/modern/deadline.py`: deadline-based reporting of sequential decisions (fraction correct by a
  deadline with late and rejected trials as failures, ranking crossings, trial-paired outcomes, three-output
  vote with early release) following her replay study.
- `matlab/original/`: the original thesis MATLAB scripts and helpers (BCI IV 2a analyses), including her revised
  `FBcsp_voting_edit_final.m` (cascade filtering, window, true top-36 MI selection, linear-SVM voter,
  chance-corrected kappa); kept as written, see the bug list in `matlab/README.md`.
- `matlab/withheld/`: stubs for the code that is not published (they raise an error with a contact address).
- `tests/test_v4.py` (9 tests), `pytest.ini` (tests are collected from `tests/` only), `CHANGELOG.md`.

### Results (details in RESULTS.md)
- MSF+RA kappa: 2a 0.709, Weibo 0.664, PhysioNet 0.337 (best on PhysioNet), IIIa 0.794 (84.5% accuracy).
  Re-centering improved MSF on every dataset.

### Changed
- `matlab/README.md`: fixes #13 (the original "top-36" MI selection actually removed the 37 worst features and
  kept all others) and #14 (perceptron voter, non-cue epochs), and her step-by-step audit of the original script.
- Author name spelling "Saeid Rashidi" (as in her manuscripts).

### Not included (kept private in `withheld/`)
- Her nested expert-selection method (Python and the MATLAB SFFS wrapper) and the online wheelchair code:
  unpublished core contribution / hardware interface.
- In-house-data MATLAB scripts and third-party toolbox files (not ours to redistribute).
- Her analyses of the in-house recordings (archive replay, personal study, cue-timing and class-2 searches,
  field/online wheelchair summary) and all their results.
- Her separate manuscript on decision deadlines (Paper28) — an independent paper; only the generic metric
  code is ported.
- The v0.3 reference pipelines on IIIa were not run for this release (too slow on the build machine); the
  command is in RESULTS.md.

## 0.3.0 (2026-12-08)
External validation (Weibo 2014, PhysioNet EEGMMIDB), corrected toolbox-free MATLAB code, MATLAB ideas ported
to Python, new methods (XS-TS, CROP, ENS-v3, EEGNet+EA+AUG, rest gating).

## 0.2.x
Modern decoders on BCI IV 2a (Riemannian, deep networks, alignment), model selection and ensembles chosen on
session T only.
