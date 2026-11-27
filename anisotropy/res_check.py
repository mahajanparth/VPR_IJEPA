"""SALAD and MegaLoc at their paper resolution (322 px, 23x23 patch grid) vs the 224 px used everywhere else
on the page. Retrieval only (raw Recall@1/5/10, cosine) for each model's descriptors. The 224 px numbers are
read from the cached features of the main pipeline (features/{dataset}_{model}.pt).
Writes results/res_check.json as {model: {descriptor: {dataset: {"224": recalls, "322": recalls}}}}.
Run: python -m anisotropy.res_check [--models salad megaloc]
"""
import argparse
import json

import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.models import build
from anisotropy.retrieval import recall_at_k
from anisotropy.rotation import RES_DIR

DATASETS = ["st_lucia", "nordland", "eynsham"]
KEYS = {"salad": ["salad", "salad_glob", "salad_clu", "cls"], "megaloc": ["megaloc", "megaloc_pre", "cls"]}
RES = 322


@torch.no_grad()
def encode(model, paths, keys):
    out = {k: [] for k in keys}
    for x in image_batches(paths, 32, res=RES, desc=f"{RES}px"):
        f = model(x)
        for k in keys:
            out[k].append(F.normalize(f[k].float(), dim=-1).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main(models):
    out = {}
    for m in models:
        model = build(m)
        for d in DATASETS:
            ds = load_dataset(d)
            pos, n = ds.positives(), len(ds.db.paths)
            hi = encode(model, ds.db.paths + ds.q.paths, KEYS[m])
            lo = torch.load(FEAT_DIR / f"{d}_{m}.pt", mmap=True)["globals"]
            for k in KEYS[m]:
                for res, X in (("224", lo[k].float()), (str(RES), hi[k])):
                    r = recall_at_k(X[:n], X[n:], pos)
                    out.setdefault(m, {}).setdefault(k, {}).setdefault(d, {})[res] = r
                    print(m, d, k, res, {kk: round(v, 1) for kk, v in r.items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    (RES_DIR / "res_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(KEYS))
    main(ap.parse_args().models)
