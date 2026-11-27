"""SALAD at its paper resolution (322 px, 23x23 patch grid) vs the 224 px used everywhere else on the page.
Retrieval only (raw Recall@1/5/10, cosine), on the full descriptor and its two parts. The 224 px numbers are
read from the cached features of the main pipeline (features/{dataset}_salad.pt).
Writes results/salad_res_check.json. Run: python -m anisotropy.salad_res_check
"""
import json

import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.models import build
from anisotropy.retrieval import recall_at_k
from anisotropy.rotation import RES_DIR

DATASETS = ["st_lucia", "nordland", "eynsham"]
KEYS = ["salad", "salad_glob", "salad_clu", "cls"]


@torch.no_grad()
def encode(model, paths, res):
    out = {k: [] for k in KEYS}
    for x in image_batches(paths, 32, res=res, desc=f"{res}px"):
        f = model(x)
        for k in KEYS:
            out[k].append(F.normalize(f[k].float(), dim=-1).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    model = build("salad")
    out = {}
    for d in DATASETS:
        ds = load_dataset(d)
        pos, n = ds.positives(), len(ds.db.paths)
        g322 = encode(model, ds.db.paths + ds.q.paths, 322)
        g224 = torch.load(FEAT_DIR / f"{d}_salad.pt", mmap=True)["globals"]
        for k in KEYS:
            for res, X in (("224", g224[k].float()), ("322", g322[k])):
                r = recall_at_k(X[:n], X[n:], pos)
                out.setdefault(k, {}).setdefault(d, {})[res] = r
                print(d, k, res, {kk: round(v, 1) for kk, v in r.items()}, flush=True)
    (RES_DIR / "salad_res_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
