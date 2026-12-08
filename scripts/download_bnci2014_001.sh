#!/usr/bin/env bash
# Download BCI Competition IV 2a in the BNCI-Horizon .mat format (labels of session E included).
# Please read and accept the dataset terms: https://www.bbci.de/competition/iv/
set -e
DIR=${BNCI2014_001_DIR:-data/bnci2014_001}
mkdir -p "$DIR"
for s in 1 2 3 4 5 6 7 8 9; do for k in T E; do
  f=A0${s}${k}.mat
  [ -s "$DIR/$f" ] || curl -fL -o "$DIR/$f" "https://bnci-horizon-2020.eu/database/data-sets/001-2014/$f"
done; done
ls -la "$DIR"
