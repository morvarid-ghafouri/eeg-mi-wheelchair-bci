# EEG motor-imagery BCI for online wheelchair control

Reference code for **four-class EEG motor-imagery (MI) decoding** from a research project on
a brain-computer interface (BCI) that steers an electric wheelchair online. The public part of this
repository contains the offline analysis pipeline (preprocessing, spatial filtering, feature extraction,
evaluation utilities and figure scripts) that runs on the public
[BCI Competition IV dataset 2a](https://www.bbci.de/competition/iv/#dataset2a).

> **Status:** research code accompanying an unpublished manuscript. Parts of the project are
> intentionally **withheld** (see [What is withheld](#what-is-withheld)).
> **For access to the full code, data or the manuscript, please email Morvarid Ghafouri: morvarid.ghafouri@gmail.com**

## Overview

A BCI that reads imagined movements of the left hand, right hand, both feet and tongue can give a
person who cannot use a joystick four wheelchair commands (plus "rest" when nothing is imagined).
The difficulty is that motor-imagery EEG patterns are weak, overlap in space and differ between people
and sessions. The project studies, stage by stage, which choices matter for four-class decoding:

| Stage | Options in the public code |
|---|---|
| Preprocessing | Fixed-width filter bank (nine 4-Hz bands, 4-40 Hz); optional ICA ocular-artefact removal |
| Spatial filtering / features | Common spatial patterns (CSP), one-vs-one or one-vs-rest; shrinkage-covariance CSP (SVCSP); log-variance features |
| Feature selection | Mutual-information ranking |
| Classification | SVM, LDA, KNN, decision tree; voting, stacking, bagging, AdaBoost |
| Evaluation | Train on session 1, test on session 2, Cohen's kappa, Wilcoxon signed-rank tests |

**No performance numbers are quoted in this repository.** The manuscript results are under re-validation;
please run the scripts in `experiments/` to compute metrics yourself.

## Pipeline

```mermaid
flowchart LR
    A[Raw EEG<br/>22 channels, 250 Hz] --> B[Filter bank<br/>9 x 4 Hz, 4-40 Hz]
    A -.optional.-> I[ICA artefact removal<br/>EOG-correlated components]
    I -.-> B
    B --> C[Trial covariance<br/>sample or shrinkage]
    C --> D[One-vs-one CSP<br/>spatial filters per band]
    D --> E[Log-variance features]
    E --> F[Feature selection<br/>mutual information]
    F --> G[Classifier<br/>SVM / LDA / KNN / ensembles]
    G --> H[Kappa evaluation<br/>session 1 -> session 2]
    G -.withheld.-> W[Online decoder and<br/>wheelchair control]
    F -.withheld.-> X[Wrapper-based<br/>feature selection]
    style W stroke-dasharray: 5 5
    style X stroke-dasharray: 5 5
```

Dashed boxes are withheld.

![Filter bank](docs/filterbank.png)

## Repository structure

```
eeg-mi-wheelchair-bci/
├── eegmi/                     # the library
│   ├── gdf.py                 #   GDF 2.x reader
│   ├── core.py                #   filter bank, CSP, shrinkage covariance, MI ranking, kappa
│   ├── ica.py                 #   optional ICA ocular-artefact removal
│   ├── cache.py               #   per-subject covariance cache (speeds up experiments)
│   ├── pipeline.py            #   configurable train / evaluate pipeline and classifiers
│   └── wrapper_selection.py   #   STUB (withheld)
├── experiments/               # runnable analyses on BCI Competition IV 2a
│   ├── run_baseline.py
│   ├── csp_structure.py       #   OVR vs OVO, number of filters
│   ├── shrinkage_csp.py       #   CSP vs shrinkage-covariance CSP
│   ├── classifiers.py         #   single and ensemble classifiers
│   └── ica_preprocessing.py
├── scripts/                   # figure scripts
│   ├── plot_filterbank.py     #   filter-bank frequency response (no data needed)
│   └── plot_kappa_subjects.py #   per-subject kappa bar plot from saved results
├── tests/                     # synthetic-data smoke tests
├── docs/                      # methods summary and abstract of the related manuscript
├── online/                    # NOTE only (withheld)
├── hardware/                  # NOTE only (withheld)
├── requirements.txt  CITATION.cff  LICENSE  .gitignore
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/morvarid-ghafouri/eeg-mi-wheelchair-bci.git
cd eeg-mi-wheelchair-bci
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                      # synthetic smoke tests, no data needed
python scripts/plot_filterbank.py filterbank.png         # no data needed
```

## Running the experiments

1. Download BCI Competition IV dataset 2a (GDF files and the true labels of the evaluation sessions)
   from <https://www.bbci.de/competition/iv/#dataset2a> and accept its terms. Arrange it as
   ```
   data/BCICIV_2a/A01T.gdf ... A09E.gdf
   data/BCICIV_2a/true_labels/A01E.mat ... A09E.mat
   ```
   or point the environment variables `BCIC_IV_2A_DIR` and `BCIC_IV_2A_LABELS` to your copy.
2. Precompute the covariance cache (about 275 MB per subject and mode, set `EEGMI_CACHE_DIR` to change the location):
   ```bash
   python -m eegmi.cache fb 3          # 3 worker processes; add `python -m eegmi.cache ica_fb 3` for the ICA experiment
   ```
3. Run an experiment (results are saved to `results/`, or `EEGMI_RESULTS_DIR`):
   ```bash
   python -m experiments.run_baseline
   python -m experiments.shrinkage_csp
   python -m experiments.classifiers
   python -m experiments.csp_structure      # reads the GDF files directly, no cache
   python -m experiments.ica_preprocessing
   python scripts/plot_kappa_subjects.py results/classifiers.npy kappa_max kappa_classifiers.png
   ```

Evaluation protocol: models are trained on session 1 only and tested once on session 2. Kappa uses
chance level 0.25 (four balanced classes). Two numbers are reported per subject: the maximum over a
sliding 2-s window (the competition protocol) and the value at a fixed 2.5-4.5 s window. The maximum over
windows is an optimistic, competition-style score; use the fixed window if you want an unbiased estimate.

## What is withheld

Some parts of the project are unpublished and/or protected, and are deliberately **not** in this repository:

- the wrapper-based (classifier-in-the-loop) feature-selection module and the model-selection protocol built on it (`eegmi/wrapper_selection.py` is a stub that raises `NotImplementedError`);
- the real-time decoder, the output-smoothing strategy, and the mapping from decoded classes to wheelchair commands (`online/`);
- the wheelchair controller hardware design and firmware (`hardware/`);
- the in-house EEG recordings from volunteers (participant data) and trained models;
- the full manuscript text, figures and supplementary material (unpublished).

**For access to the full code, data or the manuscript, please email Morvarid Ghafouri: morvarid.ghafouri@gmail.com**

## Related manuscript

*Four-Class Motor Imagery Brain-Computer Interface for Online Wheelchair Control Using Shrinkage-Regularized
Spatial Filters and Ensemble Classifiers*: manuscript in preparation, not yet peer reviewed.
An abstract is in [`docs/abstract.md`](docs/abstract.md). The methods implemented in the public code are summarized in [`docs/METHODS.md`](docs/METHODS.md). Authors of the manuscript:
M. Ghafouri, A. Fallah (corresponding author), S. Rashidi and A. Roozbahani,
Amirkabir University of Technology, Tehran, Iran.

## Citation

Until the manuscript is published, please cite the software (see [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository" button):

> Ghafouri, M. (2026). *eeg-mi-wheelchair-bci: reference code for four-class EEG motor-imagery decoding* (v0.1.0).
> https://github.com/morvarid-ghafouri/eeg-mi-wheelchair-bci

A BibTeX entry for the article will be added here when it is available.

If you use BCI Competition IV dataset 2a, cite:
M. Tangermann et al., "Review of the BCI competition IV," *Front. Neurosci.*, vol. 6, p. 55, 2012.

### Methods this code builds on

- H. Ramoser, J. Müller-Gerking, G. Pfurtscheller, "Optimal spatial filtering of single trial EEG during imagined hand movement," *IEEE Trans. Rehabil. Eng.*, 2000 (CSP).
- K. K. Ang et al., "Filter bank common spatial pattern algorithm on BCI competition IV datasets 2a and 2b," *Front. Neurosci.*, 2012 (filter bank, MI selection).
- A. Touloumis, "Nonparametric Stein-type shrinkage covariance matrix estimators in high-dimensional settings," *Comput. Stat. Data Anal.*, 2015 (shrinkage intensity).
- M. Edalati Sharbaf, A. Fallah, S. Rashidi, "Shrinkage estimator based common spatial pattern for multiclass motor imagery classification by hybrid classifier," *IPRIA*, 2017 (SVCSP).

## Author

**Morvarid Ghafouri**: neuroscience researcher working on EEG brain-computer interfaces and assistive technology.
Website: <https://morvarid-ghafouri.github.io/> · Contact: morvarid.ghafouri@gmail.com

Co-authors of the related manuscript: Ali Fallah (corresponding author), Saeed Rashidi, Ali Roozbahani.

## License

- **Documentation** (this README, `docs/`): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **Code**: *source available for academic review*, not an open-source license. You may read, run and adapt it for
  non-commercial academic research and teaching, with attribution; any other use needs written permission.
- Withheld material is not covered by any permission.

Full text in [`LICENSE`](LICENSE).
