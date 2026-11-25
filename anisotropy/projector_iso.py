"""Isotropy of the projector output (what SIGReg/VISReg regularize) for the trained ViT-S encoders,
per dataset database. Writes results/ssl_projector_iso.json. Run: python -m anisotropy.projector_iso"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.ssl import Net, GLOBAL
from anisotropy.extract import image_batches
from anisotropy.data import load_dataset
from anisotropy.metrics import anisotropy_report, gaussian_baseline
out = {}
for m in ["lejepa", "visreg"]:
    net = Net().cuda(); net.load_state_dict(torch.load(f"weights/ssl_{m}.pth", map_location="cuda")["net"]); net.eval()
    for d in ["st_lucia", "nordland", "eynsham"]:
        ds = load_dataset(d); E, P = [], []
        with torch.no_grad():
            for x in image_batches(ds.db.paths, 256):
                x = F.interpolate(x.float(), size=(GLOBAL, GLOBAL), mode="bilinear", antialias=True)
                e = net.backbone(x); E.append(e.float()); P.append(net.proj(e.float()))
        E, P = torch.cat(E).cpu(), torch.cat(P).cpu()
        for name, X, raw in (("cls", E, False), ("proj", P, False), ("proj_unnormed", P, True)):
            if raw:  # SIGReg/VISReg target: N(0, I) without L2 normalisation -> covariance spectrum of raw proj
                ev = torch.linalg.eigvalsh(torch.cov(X.T.double())).flip(0).clamp(min=0).cpu().numpy()
                p = ev / ev.sum()
                r = {"eff_rank": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())), "var_top1": float(p[0]),
                     "mean_norm_over_std": float(X.mean(0).norm() / X.std(0).norm()), "std_mean": float(X.std(0).mean())}
            else:
                r, _ = anisotropy_report(X)
                r = {k: r[k] for k in ("dim", "mean_cos", "eff_rank", "var_top10", "isoscore")}
            out.setdefault(m, {}).setdefault(name, {})[d] = r
            print(m, d, name, {k: round(v, 3) for k, v in r.items()})
g, _ = anisotropy_report(gaussian_baseline(5000, 128)); print("gaussian128", {k: round(g[k], 3) for k in ("mean_cos", "eff_rank", "isoscore")})
out["gaussian128"] = {k: g[k] for k in ("mean_cos", "eff_rank", "isoscore")}
json.dump(out, open("results/ssl_projector_iso.json", "w"), indent=1)
