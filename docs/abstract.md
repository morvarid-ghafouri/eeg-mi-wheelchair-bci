# Related manuscript (in preparation)

**Working title:** Four-Class Motor Imagery Brain-Computer Interface for Online Wheelchair Control Using Shrinkage-Regularized Spatial Filters and Ensemble Classifiers

**Status:** unpublished, not peer reviewed. The full text is not distributed here
(see "What is withheld" in the main README). Citation: *to be added on acceptance*.

**Abstract (summary).** Motor imagery brain-computer interfaces (MI-BCIs) can give people with
severe motor impairment a hands-free way to drive a wheelchair, but four-class decoding is still
inaccurate, especially online. This work designs a four-class MI-BCI pipeline and validates it on a
real electric wheelchair. On BCI Competition IV dataset 2a (nine subjects), the pipeline stages are
compared one at a time: preprocessing (a fixed-width filter bank with and without independent
component analysis), feature extraction (common spatial patterns and shrinkage-estimator-based
variance CSP), feature selection (mutual information and wrapper-based selection) and single and
ensemble classifiers in a one-versus-one structure. The pipeline is then evaluated on 13-channel EEG
recorded from healthy volunteers, offline and semi-online, and used to drive a wheelchair online with
four imagery classes plus rest.

*Performance figures are intentionally not quoted in this repository; they are under re-validation.
Use the scripts in `experiments/` to compute metrics yourself on the public dataset.*
