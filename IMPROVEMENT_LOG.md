# Improvement log (daily-improvement runs)

One dated entry per run (newest at the bottom). Every run tries ONE idea in ONE pipeline block. Blocks rotate in
this order:
1. preprocessing / filter bank
2. spatial filtering (CSP / Riemannian)
3. feature selection
4. classifier
5. ensemble / stacking
6. alignment / transfer
7. deep model + augmentation
8. online decision layer

## Protocol
* **Tuning and acceptance use training data only.** The training data is
  * BCI IV 2a session T;
  * the earlier 2/3 of the Weibo2014 trials;
  * PhysioNet runs 4, 6, 8, 10.

  On these data: stratified 5-fold outer CV, with every hyper-parameter (window, C/k, ensemble weight, the new
  idea's parameters) chosen by inner 5-fold CV within each outer training fold.
* **The held-out sets are evaluated once, at the end, for the report.** They are 2a session E, the later 1/3 of
  Weibo2014 and PhysioNet runs 12/14. They are never used for tuning.
* **Acceptance rule.** All of these must hold:
  * mean CV kappa and accuracy both improve over the current best;
  * held-out kappa and accuracy do not get worse on 2a, on Weibo2014 and on a PhysioNet subset.
* **Statistics.** Per-subject two-sided Wilcoxon signed-rank tests, with Holm correction across datasets.
* `pytest tests/` must pass before a change is accepted. Accepted changes are committed here. A leak-checked
  tarball (`git archive HEAD`) goes to `/workspace/handoff/eeg-mi-daily.tar.gz`, with no withheld/, cache/,
  personal paths, patent material or own recordings.
