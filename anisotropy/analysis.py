"""Experiments A (embedding anisotropy), B (patch-grid spatial anisotropy), C (retrieval vs whitening).
Writes results/analysis.json and results/spectra.npz."""
import json

import numpy as np
import torch

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR
from anisotropy.metrics import anisotropy_report, directional_stats, gaussian_baseline, spatial_autocorr
from anisotropy.retrieval import evaluate
from anisotropy.rotation import FAR_M, RES_DIR

DATASETS = ["st_lucia", "nordland", "eynsham"]
MODELS = ["dinov2g", "ijepa", "lejepa", "visreg", "lejepa_proj", "visreg_proj", "lejepa_ep300", "visreg_ep300",
          "dinov2g_l31", "salad", "megaloc", "dinov2b", "dinov3b", "dinov3l", "dinov3h", "dinov3_7b"]
N_TOKENS = 20_000
# descriptor name used in the write-up -> (model file, key)
GLOBAL_NAMES = {
    "DINOv2-CLS": ("dinov2g", "cls"), "DINOv2-GeM": ("dinov2g", "gem"), "DINOv2-mean": ("dinov2g", "mean"),
    "AnyLoc-VLAD": ("dinov2g", "anyloc"),
    # AnyLoc's layer 31 pooled simply (anisotropy/layer31.py): value-facet GeM / mean, value-facet CLS, block CLS
    "AnyLoc-L31-GeM": ("dinov2g_l31", "gem"), "AnyLoc-L31-mean": ("dinov2g_l31", "mean"),
    "DINOv2-L31-vCLS": ("dinov2g_l31", "vcls"), "DINOv2-L31-CLS": ("dinov2g_l31", "cls"),
    "IJEPA-mean": ("ijepa", "mean"), "IJEPA-GeM": ("ijepa", "gem"),
    "LeJEPA-CLS": ("lejepa", "cls"), "LeJEPA-mean": ("lejepa", "mean"),
    "VISReg-CLS": ("visreg", "cls"), "VISReg-mean": ("visreg", "mean"),
    "LeJEPA-proj": ("lejepa_proj", "cls"), "VISReg-proj": ("visreg_proj", "cls"),  # 128-d projector output
    "LeJEPA300-CLS": ("lejepa_ep300", "cls"), "LeJEPA300-mean": ("lejepa_ep300", "mean"),
    "VISReg300-CLS": ("visreg_ep300", "cls"), "VISReg300-mean": ("visreg_ep300", "mean"),
    # SALAD (DINOv2-B/14 fine-tuned for VPR + optimal-transport aggregation) and the plain DINOv2-B it starts from
    "SALAD": ("salad", "salad"), "SALAD-global": ("salad", "salad_glob"), "SALAD-clusters": ("salad", "salad_clu"),
    "SALAD-CLS": ("salad", "cls"), "DINOv2B-CLS": ("dinov2b", "cls"), "DINOv2B-mean": ("dinov2b", "mean"),
    # MegaLoc: SALAD-style aggregator trained on several VPR datasets; "pre" = 16,640-d before its linear layer
    "MegaLoc": ("megaloc", "megaloc"), "MegaLoc-pre": ("megaloc", "megaloc_pre"), "MegaLoc-CLS": ("megaloc", "cls"),
    # DINOv3 ViT-B/16, L/16, H+/16 and 7B/16 at 256 px (registers; anisotropy/models.DINOv3): CLS, mean / GeM of the patches,
    # CLS ⊕ mean (DINOv3's own global feature) and the mean of its 4 register tokens
    **{f"DINOv3{s}-{n}": (m, k) for s, m in (("B", "dinov3b"), ("L", "dinov3l"), ("H", "dinov3h"), ("7B", "dinov3_7b"))
       for n, k in (("CLS", "cls"), ("mean", "mean"), ("GeM", "gem"), ("CLS+mean", "cls_mean"), ("reg", "reg"))},
}
PATCH_NAMES = {
    "DINOv2-patch(final)": ("dinov2g", "patches"), "AnyLoc-patch(L31 value)": ("dinov2g", "value"),
    "IJEPA-patch(final)": ("ijepa", "patches"),
    "LeJEPA-patch(final)": ("lejepa", "patches"), "VISReg-patch(final)": ("visreg", "patches"),
    "LeJEPA300-patch(final)": ("lejepa_ep300", "patches"), "VISReg300-patch(final)": ("visreg_ep300", "patches"),
    "SALAD-patch(final)": ("salad", "patches"), "DINOv2B-patch(final)": ("dinov2b", "patches"),
    "MegaLoc-patch(final)": ("megaloc", "patches"),
    "DINOv3B-patch(final)": ("dinov3b", "patches"), "DINOv3L-patch(final)": ("dinov3l", "patches"),
    "DINOv3H-patch(final)": ("dinov3h", "patches"), "DINOv37B-patch(final)": ("dinov3_7b", "patches"),
}


def main():
    RES_DIR.mkdir(exist_ok=True)
    out, spectra = {"A_global": {}, "A_patch": {}, "A_gaussian": {}, "B_spatial": {}, "C_retrieval": {}}, {}
    for d in DATASETS:
        ds = load_dataset(d)
        utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
        near = lambda i, j: (utm[i] - utm[j]).norm(dim=1) < FAR_M  # noqa: E731
        pos = ds.positives()
        blobs = {m: torch.load(FEAT_DIR / f"{d}_{m}.pt") for m in MODELS if (FEAT_DIR / f"{d}_{m}.pt").exists()}
        for name, (m, key) in GLOBAL_NAMES.items():
            if m not in blobs:
                continue
            X = blobs[m]["globals"][key]
            rep, ev = anisotropy_report(X, exclude=near)
            out["A_global"].setdefault(name, {})[d] = rep
            spectra[f"{d}/{name}"] = ev
            n = blobs[m]["n_db"]
            out["C_retrieval"].setdefault(name, {})[d] = evaluate(X[:n], X[n:], pos)
            print(d, name, {k: round(float(v), 3) for k, v in rep.items()})
        g = torch.Generator().manual_seed(0)
        for name, (m, key) in PATCH_NAMES.items():
            if m not in blobs:
                continue
            P = blobs[m][key]
            tok = P.flatten(0, 1)
            tok = tok[torch.randperm(len(tok), generator=g)[:N_TOKENS]]
            rep, ev = anisotropy_report(tok)
            out["A_patch"].setdefault(name, {})[d] = rep
            spectra[f"{d}/{name}"] = ev
            C = spatial_autocorr(P)
            out["B_spatial"].setdefault(name, {})[d] = {"C": C.tolist(), **directional_stats(C.numpy())}
        for dim in sorted({blobs[m]["globals"][k].shape[1] for m, k in GLOBAL_NAMES.values() if m in blobs} | {1024}):
            if dim > 4 * len(utm):
                continue  # Gram-matrix regime; Gaussian reference is uninformative there
            rep, _ = anisotropy_report(gaussian_baseline(len(utm), dim))
            out["A_gaussian"].setdefault(str(dim), {})[d] = rep
    (RES_DIR / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez(RES_DIR / "spectra.npz", **spectra)


if __name__ == "__main__":
    main()
