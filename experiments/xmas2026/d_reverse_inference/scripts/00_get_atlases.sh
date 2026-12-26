#!/usr/bin/env bash
# Fetches the Harvard-Oxford and AAL label images (third-party, not redistributed here) into work/atlas/.
set -euo pipefail
A="$(cd "$(dirname "$0")/.." && pwd)/work/atlas"; mkdir -p "$A"; T="$(mktemp -d)"; C=5a5e7469671e65cb58087c47b69d0edb71dc2966
git clone -q --filter=blob:none --no-checkout https://github.com/neurodata/neuroparc.git "$T"
S=atlases/label/Human; X=space-MNI152NLin6_res-2x2x2.nii.gz
git -C "$T" show "$C:$S/AAL_$X" > "$A/AAL.nii.gz"
git -C "$T" show "$C:$S/HarvardOxfordcort-maxprob-thr25_$X" > "$A/HOcort.nii.gz"
git -C "$T" show "$C:$S/HarvardOxfordsub-maxprob-thr25_$X" > "$A/HOsub.nii.gz"
rm -rf "$T"; sha256sum "$A"/*.nii.gz
