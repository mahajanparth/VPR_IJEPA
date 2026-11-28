"""Extract and cache features: features/{dataset}_{model}.pt

Stored (fp16):
  globals[variant]  [N_db+N_q, D]   variants: dinov2g -> cls, mean, gem, anyloc ; ijepa -> mean, gem
  patches           [n_sub, 256, D] final-layer patch tokens of a fixed random subset of db images
  value             [n_sub, 256, D] (dinov2g only) AnyLoc layer-31 value facet for the same subset
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_image, decode_jpeg, read_file
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import rotate
from tqdm import tqdm

from anisotropy.data import load_dataset
from anisotropy.models import build, global_descriptors
from anisotropy.vlad import VLAD, fit_vocabulary

# VPR_FEAT_DIR puts the cache elsewhere (the large drive datasets need ~150 GB)
FEAT_DIR = Path(os.environ.get("VPR_FEAT_DIR", Path(__file__).resolve().parent.parent / "features"))
RES = 224
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda" if torch.cuda.is_available() else "cpu").view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda" if torch.cuda.is_available() else "cpu").view(1, 3, 1, 1)
N_PATCH_SUBSET = 256
VOCAB_IMAGES, VOCAB_PATCHES_PER_IMAGE = 600, 100


def _resize(img_u8, size):
    return F.interpolate(img_u8[None].float(), size=(size, size), mode="bilinear",
                         antialias=True, align_corners=False)[0]


def preprocess(imgs, angle=None, res=RES):
    """List of uint8 [3,H,W] cuda tensors -> normalized half batch [B,3,224,224].

    angle=None: squash-resize the full image to 224 (main pipeline).
    angle=a   : squash-resize to 224*sqrt(2), rotate by a degrees, center-crop 224. The crop is the
                inscribed square at 45 deg, so every angle (incl. 0) sees exactly the same content
                region and never sees black corners.
    """
    if angle is None:
        x = torch.stack([_resize(im, res) for im in imgs])
    else:
        big = math.ceil(res * math.sqrt(2))
        x = torch.stack([_resize(im, big) for im in imgs])
        if angle % 360:
            x = rotate(x, angle, interpolation=InterpolationMode.BILINEAR)
        o = (big - res) // 2
        x = x[..., o:o + res, o:o + res]
    x = (x / 255.0 - MEAN) / STD
    return x.half()


def image_batches(paths, bs=64, angle=None, desc=None, res=RES):
    for i in tqdm(range(0, len(paths), bs), desc=desc, leave=False):
        batch = paths[i:i + bs]
        if all(str(p).lower().endswith((".jpg", ".jpeg")) for p in batch):
            imgs = decode_jpeg([read_file(p) for p in batch], mode=ImageReadMode.RGB, device="cuda")
        else:  # PNG (AnyLoc datasets): nvjpeg can't decode it, so decode on the CPU
            imgs = [decode_image(read_file(p), mode=ImageReadMode.RGB).cuda() for p in batch]
        yield preprocess(imgs, angle, res)


def fit_anyloc_vocab(model, db_paths, seed=0):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(db_paths), min(VOCAB_IMAGES, len(db_paths)), replace=False)
    samples = []
    for x in image_batches([db_paths[i] for i in sel], desc="vocab"):
        v = model(x)["value"].float()
        idx = torch.stack([torch.randperm(v.shape[1], device="cuda")[:VOCAB_PATCHES_PER_IMAGE]
                           for _ in range(v.shape[0])])
        samples.append(torch.gather(v, 1, idx[..., None].expand(-1, -1, v.shape[-1])).flatten(0, 1).cpu())
    return fit_vocabulary(torch.cat(samples).numpy())


def describe(model, feats, vlad=None):
    g = global_descriptors(feats)
    if vlad is not None:
        g["anyloc"] = vlad(feats["value"])
    return g


@torch.no_grad()
def extract(dataset, model_name, model=None, seed=0):
    out_path = FEAT_DIR / f"{dataset}_{model_name}.pt"
    if out_path.exists():
        print("exists:", out_path)
        return out_path
    ds = load_dataset(dataset)
    model = model or build(model_name)
    paths = ds.db.paths + ds.q.paths
    vlad = None
    centers = None
    if model_name == "dinov2g":
        centers = fit_anyloc_vocab(model, ds.db.paths, seed)
        vlad = VLAD(centers)

    sub = set(np.random.default_rng(seed).choice(len(ds.db.paths), min(N_PATCH_SUBSET, len(ds.db.paths)),
                                                 replace=False).tolist())
    globals_, patches, values, sub_idx = {}, [], [], []
    bs = getattr(model, "bs", 64)  # 7B: smaller batches next to the other jobs on the GPU
    res = getattr(model, "res", RES)  # DINOv3 (patch 16) runs at 256 px for the same 16 x 16 grid
    for b, x in enumerate(image_batches(paths, bs, desc=f"{dataset}/{model_name}", res=res)):
        f = model(x)
        for k, v in describe(model, f, vlad).items():  # preallocated: no list + torch.cat copy (Pitts250k VLAD ~9 GB)
            if k not in globals_:
                globals_[k] = torch.empty(len(paths), v.shape[1], dtype=torch.half)
            globals_[k][b * bs:b * bs + v.shape[0]] = v.half().cpu()
        rows = [j for j in range(x.shape[0]) if b * bs + j in sub]
        if rows:
            sub_idx += [b * bs + j for j in rows]
            patches.append(f["patches"][rows].half().cpu())
            if "value" in f:
                values.append(f["value"][rows].half().cpu())

    FEAT_DIR.mkdir(exist_ok=True)
    blob = {"globals": globals_,
            "n_db": len(ds.db.paths), "patches": torch.cat(patches), "patch_idx": torch.tensor(sub_idx)}
    if values:
        blob["value"] = torch.cat(values)
        blob["vlad_centers"] = torch.from_numpy(centers)
    torch.save(blob, out_path)
    print("saved", out_path, {k: tuple(v.shape) for k, v in blob["globals"].items()})
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    ap.add_argument("--models", nargs="+", default=["dinov2g", "ijepa", "lejepa", "visreg", "salad", "megaloc", "dinov2b"])
    a = ap.parse_args()
    for m in a.models:
        model = build(m)
        for d in a.datasets:
            extract(d, m, model)
        del model
        torch.cuda.empty_cache()
