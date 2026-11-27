"""Global descriptors from DINOv2 ViT-G layer 31, the layer AnyLoc's VLAD uses: features/{dataset}_dinov2g_l31.pt

globals (fp16, L2-normalized, [N_db+N_q, 1536]):
  gem   GeM (p=3) over the 256 patch tokens of the layer-31 value facet
  mean  mean over the same tokens (signed; GeM's clamp drops the facet's negative entries)
  vcls  CLS row of the layer-31 value facet
  cls   CLS token of the residual stream after block 31 (before the final norm)
"""
import argparse

import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.models import ANYLOC_LAYER, build, gem


@torch.no_grad()
def extract_l31(dataset, model):
    out_path = FEAT_DIR / f"{dataset}_dinov2g_l31.pt"
    if out_path.exists():
        print("exists:", out_path)
        return out_path
    ds = load_dataset(dataset)
    paths = ds.db.paths + ds.q.paths
    d = model.m.embed_dim
    box = {}
    hook = model.m.blocks[ANYLOC_LAYER].register_forward_hook(lambda mod, inp, out: box.update(cls=out[:, 0]))
    out = {"gem": [], "mean": [], "vcls": [], "cls": []}
    try:
        for x in image_batches(paths, 64, desc=f"{dataset}/l31"):
            v = model(x)["value"]                       # [B,256,1536], CLS already dropped
            g = {"gem": gem(v), "mean": v.float().mean(1),
                 "vcls": model._qkv[:, 0, 2 * d:].float(), "cls": box["cls"].float()}
            for k, t in g.items():
                out[k].append(F.normalize(t, dim=-1).half().cpu())
    finally:
        hook.remove()
    blob = {"globals": {k: torch.cat(v) for k, v in out.items()}, "n_db": len(ds.db.paths)}
    torch.save(blob, out_path)
    print("saved", out_path, {k: tuple(v.shape) for k, v in blob["globals"].items()})
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    a = ap.parse_args()
    model = build("dinov2g")
    for ds in a.datasets:
        extract_l31(ds, model)
