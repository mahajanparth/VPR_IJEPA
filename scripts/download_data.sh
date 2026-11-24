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

# ADE20K (SceneParsing, 150 classes) for the whitening -> segmentation probe.
if [ ! -d data/ade20k/ADEChallengeData2016 ]; then
  mkdir -p data/ade20k
  curl -L -C - -o data/ade20k/ADEChallengeData2016.zip \
    http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
  unzip -q data/ade20k/ADEChallengeData2016.zip -d data/ade20k
  rm data/ade20k/ADEChallengeData2016.zip
fi

# HPatches sequences for the whitening -> matching experiment. The original icvl.ee.ic.ac.uk host is gone;
# this is the author's (vbalnt) Hugging Face mirror of the same release.
if [ ! -d data/hpatches/hpatches-sequences-release ]; then
  mkdir -p data/hpatches
  curl -L -C - -o data/hpatches/hp.zip \
    https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip
  unzip -q data/hpatches/hp.zip -d data/hpatches
  rm data/hpatches/hp.zip
fi

# DINOv2 ViT-G/14 is fetched by torch.hub on first use.
IJEPA=weights/IN1K-vit.h.14-300e.pth.tar
if [ ! -f weights/ijepa_vith14_target_encoder.pth ]; then
  curl -L -C - -o "$IJEPA" https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar
fi
echo done
