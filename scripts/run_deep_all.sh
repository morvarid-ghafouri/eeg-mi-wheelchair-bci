#!/usr/bin/env bash
# All deep-learning jobs used for RESULTS.md (resumable; finished subjects are skipped).
# Usage: PYTHON=python bash scripts/run_deep_all.sh [threads]
# CPU budget: EEGNet and ShallowConvNet are run with and without Euclidean alignment (300 epochs);
# ATCNet only with EA and 150 epochs; EEG-Conformer was not run (see RESULTS.md).
T=${1:-3}
PY=${PYTHON:-python}
mkdir -p logs
( for a in none ea; do $PY -m experiments.deep_2a EEGNet $a 0 $T; done ) > logs/deep_chain1.log 2>&1 &
( for a in none ea; do $PY -m experiments.deep_2a ShallowConvNet $a 0 $T; done ) > logs/deep_chain3.log 2>&1 &
( $PY -m experiments.deep_2a ATCNet ea 0 $T ) > logs/deep_chain2.log 2>&1 &
wait
