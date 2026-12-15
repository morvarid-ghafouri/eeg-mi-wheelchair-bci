#!/usr/bin/env bash
# BCI Competition III dataset IIIa (Graz): GDF recordings and the released true test labels.
# Terms: free for research use; cite Blankertz et al., IEEE TNSRE 14:153-159, 2006.
set -euo pipefail
DIR=${IIIA_DIR:-cache/iiia}
mkdir -p "$DIR"
for s in k3b k6b l1b; do
  [ -s "$DIR/$s.gdf" ] || curl -fSL -o "$DIR/$s.gdf" "https://www.bbci.de/competition/download/competition_iii/graz/$s.gdf"
done
for s in k3 k6 l1; do
  [ -s "$DIR/true_label_$s.txt" ] || curl -fSL -o "$DIR/true_label_$s.txt" "https://www.bbci.de/competition/iii/results/graz_IIIa/true_label_$s.txt"
done
echo "IIIa files in $DIR"
