#!/usr/bin/env bash
# Extract features for every model on every drive dataset, then run Experiments A/B/C on all of them.
# Features go to the dataset drive (~150 GB); results to results/analysis_all.json. Already-extracted files are
# skipped, so the script can be re-run after an interruption.
# SF-XL (2.8M database images) is left out by default: add it to DATASETS only with a plan for its size.
set -euo pipefail
cd "$(dirname "$0")/.."
export VPR_DRIVE=${VPR_DRIVE:-/media/parth/Drive}
export VPR_FEAT_DIR=${VPR_FEAT_DIR:-$VPR_DRIVE/vpr_features}
PY=.venv/bin/python
mkdir -p "$VPR_FEAT_DIR"

DATASETS="hawkins laurel_caverns nardo_air nardo_air_r mid_atlantic_ridge 17places oxford_robotcar gardens_point
          sped amstertime vpair baidu roxford5k rparis6k pitts30k msls_val svox eynsham_full nordland_full
          tokyo247 pitts250k"
MODELS="dinov2b megaloc salad dinov3b dinov3l ijepa lejepa visreg lejepa_proj visreg_proj lejepa_ep300
        visreg_ep300 dinov2g"

# the local subsampled st_lucia / nordland / eynsham features already exist in features/: reuse them
for f in features/{st_lucia,nordland,eynsham}_*.pt; do
  case "$f" in *_K.pt|*cov*|*hier*|*gram*) continue ;; esac
  cp -n "$f" "$VPR_FEAT_DIR/"
done

$PY -m anisotropy.extract --models $MODELS --datasets $DATASETS
$PY -m anisotropy.layer31 --datasets $DATASETS
$PY -m anisotropy.analysis_all --datasets st_lucia nordland eynsham $DATASETS
