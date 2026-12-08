#!/usr/bin/env bash
# Download the motor-IMAGERY runs of PhysioNet EEGMMIDB (Schalk et al. 2004; Goldberger et al. 2000),
# license: Open Data Commons Attribution License v1.0. Runs 4/8/12: imagine left vs right fist;
# runs 6/10/14: imagine both fists vs both feet. Subjects 88, 92, 100, 104 are skipped (different
# sampling rate / run length, as in MOABB).
set -e
OUT=${PHYSIONET_DIR:-cache/physionet}
mkdir -p "$OUT"
for s in $(seq 1 109); do
  case $s in 88|92|100|104) continue;; esac
  S=$(printf "S%03d" $s)
  for r in 04 06 08 10 12 14; do
    f="$OUT/${S}R${r}.edf"
    [ -s "$f" ] && continue
    for try in 1 2 3 4 5; do
      curl -sfL --max-time 60 -o "$f.part" "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/$S/${S}R${r}.edf" && mv "$f.part" "$f" && break
      sleep 3
    done
  done
  echo "$S ok"
done
