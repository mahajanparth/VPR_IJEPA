"""Experiment E: does PCA-whitening DINOv2 patch tokens destroy semantic (segmentation) information?

Linear segmentation probes on frozen DINOv2 ViT-G/14 final patch tokens, ADE20K (150 classes).
One head is trained per input transform, all in parallel on the same backbone pass:
  raw        x
  whiten     (x - mu) Z,  Z = P L^-1/2 P^T   ZCA form of the retrieval study's PCA-whitening (fitted on ADE
                                         train tokens): identity covariance, but kept in the original 1536 axes
                                         so a raw-trained head can be fed it. PCA vs ZCA differ by a rotation.
  whiten_l2  normalize((x - mu) Z)   (the retrieval transform; L2 norm is rotation-invariant)
  whiten512  (x - mu) W[:, :512]     (PCA-whitening + reduction to 512-d, as "whiten-512" in retrieval)
DINOv2 tokens come out of a LayerNorm, so centred tokens span only 1535 dims; the null direction is dropped.
Every head is then evaluated on every input transform of matching dimension. The diagonal measures
how much linearly decodable semantics each transform keeps; the off-diagonal measures train/test mismatch
(e.g. the raw-trained head fed whitened tokens).

Head = pure linear 1x1 conv (no BatchNorm, which would re-standardize inputs and mask the effect).
Input scales differ wildly between transforms, so every variant is trained at each lr in LRS (all heads in
parallel) and the best lr per variant is reported, as in the DINOv2 linear-probe protocol.
Labels are evaluated at the squash-resized res x res grid (not original resolution), so absolute mIoU
is below the DINOv2 paper's protocol; comparisons between cells are what matter.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_image, decode_jpeg, read_file
from tqdm import tqdm

from anisotropy.extract import MEAN, STD, _resize
from anisotropy.models import build
from anisotropy.retrieval import fit_whitening
from anisotropy.rotation import RES_DIR

ADE_ROOT = Path(__file__).resolve().parent.parent / "data" / "ade20k" / "ADEChallengeData2016"
N_CLASSES, IGNORE = 150, 255
VARIANTS = ("raw", "whiten", "whiten_l2", "whiten512")
# lr grid per variant: whiten_l2 tokens have unit norm (tiny logits) and need a much larger step.
LRS = {"raw": (1e-3, 1e-2), "whiten": (1e-3, 1e-2), "whiten_l2": (1e-2, 1e-1), "whiten512": (1e-3, 1e-2)}


def ade_split(split, limit=None):
    """split in {training, validation} -> (jpg paths, png paths), sorted and paired by stem."""
    imgs = sorted((ADE_ROOT / "images" / split).glob("*.jpg"))
    if limit:
        imgs = imgs[:: max(1, len(imgs) // limit)][:limit]
    anns = [ADE_ROOT / "annotations" / split / (p.stem + ".png") for p in imgs]
    return [str(p) for p in imgs], [str(p) for p in anns]


@torch.no_grad()
def load_labels(ann_paths, res):
    """Decode every label PNG once, nearest-resize to res x res, map 0 -> 255 and k -> k-1. uint8 [N,res,res]."""
    lut = torch.arange(256, dtype=torch.uint8) - 1  # uint8 wrap: 0 -> 255
    out = torch.empty(len(ann_paths), res, res, dtype=torch.uint8)
    for i, p in enumerate(tqdm(ann_paths, desc="labels", leave=False)):
        lab = decode_image(read_file(p), mode=ImageReadMode.GRAY)[None].cuda().float()
        out[i] = lut[F.interpolate(lab, size=(res, res), mode="nearest")[0, 0].byte().cpu().long()]
    return out


def load_images(paths, res, cpu=False):
    """List of jpg paths -> normalized half batch [B,3,res,res] (squash resize, as in extract.preprocess)."""
    if cpu:  # slow fallback, used only if batched GPU decoding produced a corrupt batch
        imgs = [decode_image(read_file(p), mode=ImageReadMode.RGB).cuda() for p in paths]
    else:
        imgs = decode_jpeg([read_file(p) for p in paths], mode=ImageReadMode.RGB, device="cuda")
    x = torch.stack([_resize(im, res) for im in imgs])
    return ((x / 255.0 - MEAN) / STD).half()


@torch.no_grad()
def tokens(model, paths, res, flip=None):
    """Final patch tokens [B,N,D]; retries with CPU decoding if the output is not finite. Returns (t, ok)."""
    for cpu in (False, True):
        x = load_images(paths, res, cpu)
        if flip is not None:
            x[flip] = x[flip].flip(-1)
        t = model(x)["patches"]
        if torch.isfinite(t).all():
            return t, True
        print(f"non-finite tokens (cpu decode={cpu}) in batch starting {paths[0]}")
    return t, False


@torch.no_grad()
def fit_patch_whitening(model, paths, res, n_images, per_image, seed=0):
    rng = np.random.default_rng(seed)
    sel = sorted(rng.choice(len(paths), min(n_images, len(paths)), replace=False).tolist())
    samples = []
    for i in tqdm(range(0, len(sel), 32), desc="whiten fit", leave=False):
        t = model(load_images([paths[j] for j in sel[i:i + 32]], res))["patches"]
        idx = torch.stack([torch.randperm(t.shape[1], device="cuda")[:per_image] for _ in range(t.shape[0])])
        samples.append(torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1])).flatten(0, 1).cpu())
    mu, W = fit_whitening(torch.cat(samples))   # W = P L^-1/2, [D,r]
    Z = W @ F.normalize(W, dim=0).T              # ZCA: P L^-1/2 P^T, [D,D]
    return mu, W, Z


def transforms(x, mu, W, Z):
    """x: [B,N,D] half -> {variant: [B,N,d] float32}."""
    x = x.float()
    w = (x - mu) @ Z
    return {"raw": x, "whiten": w, "whiten_l2": F.normalize(w, dim=-1), "whiten512": (x - mu) @ W[:, :512]}


def logits(head, z, grid, res):
    """Linear head on tokens [B,N,d] -> per-pixel logits [B,C,res,res] (bilinear upsampling)."""
    B = z.shape[0]
    y = head(z).transpose(1, 2).reshape(B, N_CLASSES, grid, grid)
    return F.interpolate(y, size=(res, res), mode="bilinear", align_corners=False)


def confusion_to_metrics(cm):
    cm = cm.double()
    tp, union = cm.diag(), cm.sum(0) + cm.sum(1) - cm.diag()
    present = union > 0
    return {"miou": (tp[present] / union[present]).mean().item() * 100, "acc": (tp.sum() / cm.sum()).item() * 100}


@torch.no_grad()
def evaluate(model, heads, mu, W, Z, paths, labels, res, bs):
    grid = res // 14
    cms = {}
    for i in tqdm(range(0, len(paths), bs), desc="eval", leave=False):
        t, ok = tokens(model, paths[i:i + bs], res)
        assert ok, "non-finite validation tokens"
        z = transforms(t, mu, W, Z)
        y = labels[i:i + bs].cuda().long()
        valid = y != IGNORE
        for h, head in heads.items():
            for v, zv in z.items():
                if zv.shape[-1] != head.in_features:
                    continue
                with torch.autocast("cuda", torch.bfloat16):
                    pred = logits(head, zv, grid, res).argmax(1)
                cm = torch.bincount(y[valid] * N_CLASSES + pred[valid], minlength=N_CLASSES ** 2)
                key = (h, v)
                cms[key] = cms.get(key, 0) + cm.view(N_CLASSES, N_CLASSES)
    out = {}
    for (h, v), cm in cms.items():
        out.setdefault(h, {})[v] = confusion_to_metrics(cm)
    return out


def train(a):
    torch.manual_seed(a.seed)
    tr_img, tr_ann = ade_split("training", a.limit)
    va_img, va_ann = ade_split("validation", a.limit and max(64, a.limit // 4))
    print(f"ADE20K train {len(tr_img)}  val {len(va_img)}  res {a.res}")
    model = build("dinov2g")

    mu, W, Z = fit_patch_whitening(model, tr_img, a.res, a.whiten_images, a.whiten_per_image, a.seed)
    print("whitening rank", W.shape[1])
    tr_lab, va_lab = load_labels(tr_ann, a.res), load_labels(va_ann, a.res)

    D, r = mu.shape[1], W.shape[1]
    dims = {"raw": D, "whiten": D, "whiten_l2": D, "whiten512": min(512, r)}
    heads = {f"{v}@{lr:g}": torch.nn.Linear(dims[v], N_CLASSES).cuda() for v in VARIANTS for lr in LRS[v]}
    opt = torch.optim.AdamW([{"params": h.parameters(), "lr": float(k.split("@")[1])} for k, h in heads.items()],
                            weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(tr_img) / a.bs)
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    grid = a.res // 14
    stride = a.res // a.loss_res  # train loss on a nearest-subsampled label grid (eval stays at full res)
    skipped = 0

    history = {k: [] for k in heads}
    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(tr_img)).tolist()
        run = {k: 0.0 for k in heads}
        bar = tqdm(range(0, len(perm), a.bs), desc=f"epoch {ep + 1}/{a.epochs}", leave=False)
        for i in bar:
            idx = perm[i:i + a.bs]
            y = tr_lab[idx][:, stride // 2::stride, stride // 2::stride].cuda().long()
            flip = torch.rand(len(idx), device="cuda") < 0.5
            y[flip] = y[flip].flip(-1)
            t, ok = tokens(model, [tr_img[j] for j in idx], a.res, flip)
            if not ok or (y != IGNORE).sum() == 0:
                skipped += 1
                continue
            with torch.no_grad():
                z = transforms(t, mu, W, Z)
            opt.zero_grad(set_to_none=True)
            for k, head in heads.items():  # heads are independent; backward one at a time to bound memory
                with torch.autocast("cuda", torch.bfloat16):
                    loss = F.cross_entropy(logits(head, z[k.split("@")[0]], grid, y.shape[-1]), y, ignore_index=IGNORE)
                loss.backward()
                run[k] += loss.detach() * len(idx)
            opt.step()
            sched.step()
        for k in heads:
            history[k].append(run[k].item() / len(perm))
        print(f"epoch {ep + 1}: " + "  ".join(f"{k} {history[k][-1]:.3f}" for k in heads)
              + f"  ({(time.time() - t0) / 60:.1f} min)")

    for h in heads.values():
        h.eval()
    full = evaluate(model, heads, mu, W, Z, va_img, va_lab, a.res, a.bs)
    best_lr = {v: max(LRS[v], key=lambda lr: full[f"{v}@{lr:g}"][v]["miou"]) for v in VARIANTS}
    matrix = {v: full[f"{v}@{best_lr[v]:g}"] for v in VARIANTS}  # head (trained on v, best lr) -> test input
    for h, row in matrix.items():
        print(f"head {h:10s} (lr {best_lr[h]:g}) " + "  ".join(f"{v}: {m['miou']:.1f}" for v, m in row.items()))

    tag = "" if a.limit is None else f"_limit{a.limit}"
    res = {"config": vars(a), "n_train": len(tr_img), "n_val": len(va_img), "whiten_rank": r, "skipped_batches": skipped,
           "train_loss": history, "best_lr": best_lr, "matrix": matrix, "all_heads": full, "minutes": (time.time() - t0) / 60}
    RES_DIR.mkdir(exist_ok=True)
    (RES_DIR / f"segmentation_dinov2g{tag}.json").write_text(json.dumps(res, indent=1))
    torch.save({"heads": {k: h.state_dict() for k, h in heads.items()}, "mu": mu.cpu(), "W": W.cpu(), "Z": Z.cpu()},
               RES_DIR / f"seg_heads_dinov2g{tag}.pt")
    print("saved", RES_DIR / f"segmentation_dinov2g{tag}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--loss-res", type=int, default=112)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--whiten-images", type=int, default=2000)
    ap.add_argument("--whiten-per-image", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="subsample train (val gets limit/4) for smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())
