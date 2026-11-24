"""Experiment D (rotation invariance) and the rotated control of Experiment B.

Synthetic in-plane rotation (st_lucia, nordland):
  database at 0 deg, queries rotated by each angle; everything goes through the same
  rotate + inscribed-crop pipeline (extract.preprocess(angle=...)).
  - self-cosine cos(f(R_a q), f(q)) and its baseline-normalized version
        (cos - cos_rand) / (1 - cos_rand)   (cos_rand = mean cosine of non-matching pairs)
    which corrects for anisotropy inflating raw cosines;
  - Recall@1/5/10 of rotated queries against the unrotated database.
  - spatial autocorrelation of patch tokens at 0 and 90 deg (Experiment B control).
Real yaw (eynsham, 5 panorama crops ~72 deg apart, main squash pipeline features):
  - query tile t vs database tile (t+k) mod 5 for k = 0,1,2 (0, 72, 144 deg): Recall@1/5/10
  - same-panorama cross-tile cosine (no time change) by yaw offset, vs non-matching baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, describe, image_batches
from anisotropy.metrics import directional_stats, mean_cosine, spatial_autocorr
from anisotropy.models import build
from anisotropy.retrieval import recall_at_k
from anisotropy.vlad import VLAD

RES_DIR = Path(__file__).resolve().parent.parent / "results"
ANGLES = [0, 15, 30, 45, 60, 90, 135, 180]
N_QUERIES = 1000
FAR_M = 100.0


def far_mask(utm):
    u = torch.from_numpy(utm)
    return lambda i, j: (u[i] - u[j]).norm(dim=1) < FAR_M


def rand_cos(X, utm, n=200_000, seed=0):
    return mean_cosine(X, n_pairs=n, exclude=far_mask(utm), seed=seed)


@torch.no_grad()
def encode(model, paths, angle, vlad, keep_patches=False):
    out, pt = {}, []
    for x in image_batches(paths, 64, angle=angle, desc=f"rot{angle}"):
        f = model(x)
        for k, v in describe(model, f, vlad).items():
            out.setdefault(k, []).append(v.half().cpu())
        if keep_patches:  # final-layer tokens, plus AnyLoc's layer-31 value facet when present
            pt.append({k: f[k].half().cpu() for k in ("patches", "value") if k in f})
    out = {k: torch.cat(v) for k, v in out.items()}
    return out, ({k: torch.cat([p[k] for p in pt]) for k in pt[0]} if keep_patches else None)


def spatial_control(model, sub_paths):
    """Spatial autocorrelation of each token type at 0 and 90 deg: {token: {angle: stats}}."""
    res = {}
    for a in (0, 90):
        _, toks = encode(model, sub_paths, a, None, keep_patches=True)
        for k, t in toks.items():
            C = spatial_autocorr(t)
            res.setdefault(k, {})[str(a)] = {"C": C.tolist(), **directional_stats(C.numpy())}
    return res


def synthetic(dataset, model_name, model):
    ds = load_dataset(dataset)
    blob = torch.load(FEAT_DIR / f"{dataset}_{model_name}.pt")
    vlad = VLAD(blob["vlad_centers"].numpy()) if "vlad_centers" in blob else None
    rng = np.random.default_rng(0)
    qi = np.sort(rng.choice(len(ds.q.paths), min(N_QUERIES, len(ds.q.paths)), replace=False))
    q_paths = [ds.q.paths[i] for i in qi]
    pos = [p for i, p in enumerate(ds.positives()) if i in set(qi.tolist())]
    sub_paths = [ds.db.paths[i] for i in blob["patch_idx"].tolist()]

    db, _ = encode(model, ds.db.paths, 0, vlad)
    base = {k: rand_cos(v, ds.db.utm) for k, v in db.items()}
    res = {"angles": ANGLES, "rand_cos": base, "self_cos": {}, "self_cos_norm": {}, "recall": {}, "spatial": {}}
    q0 = None
    for a in ANGLES:
        q, _ = encode(model, q_paths, a, vlad)
        if a == 0:
            q0 = q
        for k in q:
            c = (F.normalize(q[k].float(), dim=-1) * F.normalize(q0[k].float(), dim=-1)).sum(-1).mean().item()
            res["self_cos"].setdefault(k, []).append(c)
            res["self_cos_norm"].setdefault(k, []).append((c - base[k]) / (1 - base[k]))
            res["recall"].setdefault(k, []).append(recall_at_k(db[k], q[k], pos))
    res["spatial"] = spatial_control(model, sub_paths)
    return res


def yaw(model_name):
    ds = load_dataset("eynsham")
    blob = torch.load(FEAT_DIR / f"eynsham_{model_name}.pt")
    n = blob["n_db"]
    pos = ds.positives()
    res = {"recall": {}, "same_pano_cos": {}, "same_pano_cos_norm": {}, "rand_cos": {}}
    for k, X in blob["globals"].items():
        db, q = X[:n], X[n:]
        base = rand_cos(db, ds.db.utm)
        res["rand_cos"][k] = base
        # retrieval with a yaw shift between query tile and database tile
        for shift in (0, 1, 2):
            hits = []
            for t in range(5):
                qm = np.flatnonzero(ds.q.tile == t)
                dm = np.flatnonzero(ds.db.tile == (t + shift) % 5)
                remap = {d: i for i, d in enumerate(dm)}
                p = [np.array([remap[d] for d in pos[i] if d in remap]) for i in qm]
                hits.append((recall_at_k(db[dm], q[qm], p), len(qm)))
            res["recall"].setdefault(k, {})[str(shift * 72)] = {
                kk: sum(h[kk] * w for h, w in hits) / sum(w for _, w in hits) for kk in hits[0][0]}
        # same panorama (same instant), different camera tiles
        x = F.normalize(db.float(), dim=-1)
        panos = np.array(ds.db.pano)
        by = {}
        for pid in np.unique(panos):
            idx = np.flatnonzero(panos == pid)
            for a in idx:
                for b in idx:
                    if ds.db.tile[a] < ds.db.tile[b]:
                        d = int(ds.db.tile[b] - ds.db.tile[a])
                        by.setdefault(min(d, 5 - d) * 72, []).append((x[a] @ x[b]).item())
        for off, v in sorted(by.items()):
            res["same_pano_cos"].setdefault(k, {})[str(off)] = float(np.mean(v))
            res["same_pano_cos_norm"].setdefault(k, {})[str(off)] = float((np.mean(v) - base) / (1 - base))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland"])
    ap.add_argument("--models", nargs="+", default=["dinov2g", "ijepa", "lejepa", "visreg"])
    ap.add_argument("--spatial-only", action="store_true", help="recompute only the 0/90 deg spatial control")
    a = ap.parse_args()
    RES_DIR.mkdir(exist_ok=True)
    for m in a.models:
        if a.spatial_only:
            model = build(m)
            for d in a.datasets:
                path = RES_DIR / f"rotation_{d}_{m}.json"
                r = json.loads(path.read_text())
                blob = torch.load(FEAT_DIR / f"{d}_{m}.pt")
                sub = [load_dataset(d).db.paths[i] for i in blob["patch_idx"].tolist()]
                r["spatial"] = spatial_control(model, sub)
                path.write_text(json.dumps(r, indent=1))
                print(d, m, {k: {ang: round(v["h_over_v"], 2) for ang, v in s.items()} for k, s in r["spatial"].items()})
            del model
            torch.cuda.empty_cache()
            continue
        (RES_DIR / f"yaw_{m}.json").write_text(json.dumps(yaw(m), indent=1))
        model = build(m)
        for d in a.datasets:
            r = synthetic(d, m, model)
            (RES_DIR / f"rotation_{d}_{m}.json").write_text(json.dumps(r, indent=1))
            print(d, m, {k: [round(c, 2) for c in v] for k, v in r["self_cos_norm"].items()})
        del model
        torch.cuda.empty_cache()
