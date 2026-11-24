#!/usr/bin/env bash
# Download public VPR test sets (standardized @-filename format) and model weights.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=rsync://vandaldata.polito.it/sf_xl/VPR-datasets-downloader
mkdir -p data weights

for d in st_lucia eynsham nordland; do
  echo "== $d"
  rsync -a --info=progress2 "$SRC/$d/" "data/$d/"
done

# DINOv2 ViT-G/14 is fetched by torch.hub on first use.
IJEPA=weights/IN1K-vit.h.14-300e.pth.tar
if [ ! -f weights/ijepa_vith14_target_encoder.pth ]; then
  curl -L -C - -o "$IJEPA" https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar
fi
echo done
