"""Isotropy of the LeJEPA (SIGReg) and VISReg encoders at each stage: backbone CLS, projector output as it
leaves the head (what both regularizers push towards N(0, I)), and projector output after L2 normalization.

Measured on each dataset's database and on a random sample of the training mix (all three databases pooled,
which is the distribution the regularizers were trained on). Per representation:
  isoscore (Rudman et al. 2022), effective rank (and as a fraction of the dimension), top-1 variance share,
  mean cosine of random pairs, and both regularizers' own Gaussianity tests applied to every model:
  SIGReg statistic (Epps-Pulley, ~1 for a Gaussian batch of 256) and VISReg loss (~0.014 for a Gaussian),
  and uniformity / uniformity gap (Wang & Isola 2020, t = 2, on L2-normalized vectors; see align_unif.py).
A 128-d standard Gaussian of the same size is the isotropic reference. Writes results/ssl_isotropy.json.
Run: python -m anisotropy.ssl_isotropy [--tags lejepa visreg]
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.align_unif import unif_and_gap
from anisotropy.data import DATA_ROOT, load_dataset
from anisotropy.extract import image_batches
from anisotropy.metrics import isoscore, mean_cosine
from anisotropy.ssl import DATASETS, GLOBAL, SIGReg, VISReg, Net, WEIGHTS

N_MIX = 6000


def stats(X, sig, vis, g):
    """X [n, d] float CPU. Isotropy metrics + both regularizers' tests (batches of 256, fixed seed)."""
    Xc = X.double() - X.double().mean(0)
    ev = torch.linalg.eigvalsh(Xc.T @ Xc / len(X)).flip(0).clamp(min=0).numpy()
    p = ev / ev.sum()
    nz = p[p > 0]
    torch.manual_seed(g)
    b = X[torch.randperm(len(X))[: len(X) // 256 * 256]].cuda().view(-1, 256, X.shape[1])
    with torch.no_grad():
        s = float(np.mean([sig(b[i:i + 1]).item() for i in range(len(b))]))
        v = float(np.mean([vis(b[i:i + 1]).item() for i in range(len(b))]))
    er = float(np.exp(-(nz * np.log(nz)).sum()))
    return {"dim": X.shape[1], "n": len(X), "isoscore": isoscore(ev, X.shape[1]), "eff_rank": er,
            "eff_rank_frac": er / X.shape[1], "var_top1": float(p[0]), "mean_cos": mean_cosine(X, n_pairs=100_000),
            "sigreg_stat": s, "visreg_loss": v, **unif_and_gap(F.normalize(X.float(), dim=-1))}


@torch.no_grad()
def encode(net, paths):
    E, P = [], []
    for x in image_batches(paths, 128):
        x = F.interpolate(x.float(), size=(GLOBAL, GLOBAL), mode="bilinear", antialias=True)
        e = net.backbone(x).float()
        E.append(e.cpu()); P.append(net.proj(e).cpu())
    return torch.cat(E), torch.cat(P)


def main(tags):
    sig, vis = SIGReg().cuda(), VISReg().cuda()
    mix = [str(p) for d in DATASETS for p in sorted((DATA_ROOT / d / "images/test/database").glob("*.jpg"))]
    mix = [mix[i] for i in sorted(np.random.default_rng(0).choice(len(mix), N_MIX, replace=False))]
    sets = {"training mix": mix, **{d: load_dataset(d).db.paths for d in DATASETS}}
    out = {"gaussian128": stats(torch.randn(N_MIX, 128, generator=torch.Generator().manual_seed(0)), sig, vis, 0)}
    print("gaussian128", {k: round(v, 3) for k, v in out["gaussian128"].items()})
    for t in tags:
        net = Net().cuda()
        net.load_state_dict(torch.load(WEIGHTS / f"ssl_{t}.pth", map_location="cuda")["net"])
        net.eval()
        for name, paths in sets.items():
            E, P = encode(net, paths)
            for stage, X in (("backbone CLS", E), ("projector", P), ("projector, L2-normalized", F.normalize(P, dim=-1))):
                r = stats(X, sig, vis, 0)
                out.setdefault(t, {}).setdefault(stage, {})[name] = r
                print(t, name, stage, {k: round(v, 3) for k, v in r.items()}, flush=True)
        del net
        torch.cuda.empty_cache()
    (DATA_ROOT.parent / "results" / "ssl_isotropy.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["lejepa", "visreg"])
    main(ap.parse_args().tags)
