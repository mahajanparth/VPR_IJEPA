"""Experiment I: intra-image token whitening as feature-level anisotropy removal, before pooling.

AnyLoc's features, DINOv2 ViT-G/14 layer-31 value facet (256 tokens x 1536-d per image at 224 px), are
transformed per image, using only that image's own 256 tokens X [256,1536]:
  raw          no change (baseline)
  center       X - mean_n(X)
  standardize  (X - mu) / sqrt(var + 1e-5), per channel over the image's tokens (instance norm, no affine)
  shrink-a     per-image shrinkage whitening Xc (C + s I)^(-1/2), C = Xc^T Xc / n, s = a * mean(eig C),
               a in {0.1, 1}. C is 1536x1536 but has rank <= 255, so it is never formed: with
               G = Xc Xc^T / n = U diag(l) U^T (256x256, fp64), C shares G's nonzero eigenvalues and
               Xc (C + s I)^(-1/2) = U diag((l + s)^(-1/2)) U^T Xc exactly. Directions outside the token span
               would only receive the shrinkage factor s^(-1/2), but no token has a component there.
Each variant is then pooled into a global descriptor and L2-normalized:
  mean   mean over tokens. Every centring variant (center, standardize, shrink-a) makes the token mean exactly
         zero by construction (for shrink-a: the all-ones vector is in G's null space), so the pooled vector
         is float round-off; these cells are recorded as degenerate and not evaluated.
  gem    GeM, p = 3 (anisotropy.models.gem). It clamps tokens to >= 1e-6 first, so on centred tokens it is
         a cubic mean of the positive part only (each channel's negative half is discarded).
  vlad   AnyLoc hard VLAD, 32 clusters, cosine assignment, intra + L2 norm. The vocabulary is refit per
         variant on that variant's tokens (600 db images x 100 tokens, seeded), since the transform moves
         the token distribution. `vlad_cachedvocab` (raw only) reuses the vocabulary stored in
         features/{d}_dinov2g.pt, to check the reproduction of AnyLoc-VLAD in results/analysis.json.
Measured per dataset, variant and pooling: Recall@1/5/10 raw and with database-fitted full PCA whitening;
the Experiment A metrics (anisotropy.metrics.anisotropy_report, far-pair exclusion at FAR_M); alignment,
uniformity and uniformity gap (anisotropy.align_unif) raw and whitened; and token-level anisotropy (report on
20k transformed db tokens) to show what the transform does to the tokens themselves.

Two GPU passes per dataset (vocabulary, then descriptors); tokens are never stored. The model is moved to the
CPU during evaluation to stay inside a shared GPU's memory.
Writes results/token_whiten.json and results/figures/I_token_whiten.png.
Run: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. .venv/bin/python -m anisotropy.token_whiten \
       [--datasets st_lucia nordland eynsham] [--plots-only]
"""
import argparse
import json
import math

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anisotropy.align_unif import alignment, unif_and_gap  # noqa: E402
from anisotropy.data import load_dataset  # noqa: E402
from anisotropy.extract import FEAT_DIR, VOCAB_IMAGES, VOCAB_PATCHES_PER_IMAGE, image_batches  # noqa: E402
from anisotropy.metrics import anisotropy_report  # noqa: E402
from anisotropy.models import build, gem  # noqa: E402
from anisotropy.retrieval import fit_whitening, recall_at_k, transform  # noqa: E402
from anisotropy.rotation import FAR_M, RES_DIR  # noqa: E402
from anisotropy.vlad import VLAD, fit_vocabulary  # noqa: E402

DATASETS = ["st_lucia", "nordland", "eynsham"]
TITLES = {"st_lucia": "St Lucia", "nordland": "Nordland", "eynsham": "Eynsham"}
VARIANTS = ["raw", "center", "standardize", "shrink-0.1", "shrink-1"]
POOLINGS = ["mean", "gem", "vlad"]
EPS_STD = 1e-5
N_TOK = 20_000
BS = 32
OUT = RES_DIR / "token_whiten.json"
FIG = RES_DIR / "figures" / "I_token_whiten.png"


def token_transform(v, variant):
    """v [B,N,D] float32 value tokens of B images -> transformed tokens, each image on its own."""
    if variant == "raw":
        return v
    xc = v - v.mean(1, keepdim=True)
    if variant == "center":
        return xc
    if variant == "standardize":
        return xc / torch.sqrt(xc.pow(2).mean(1, keepdim=True) + EPS_STD)
    alpha = float(variant.split("-")[1])
    n, d = v.shape[1], v.shape[2]
    x64 = xc.double()
    G = x64 @ x64.transpose(1, 2) / n                       # [B,N,N]
    lam, U = torch.linalg.eigh(G)
    lam = lam.clamp(min=0)
    s = alpha * lam.sum(-1, keepdim=True) / d               # alpha * mean eigenvalue of C (D of them, trace(G)=trace(C))
    M = (U * (lam + s).rsqrt()[:, None, :]) @ U.transpose(1, 2)  # U diag((l+s)^-1/2) U^T
    return (M @ x64).float()


def pool(t, vlad):
    return {"mean": t.mean(1), "gem": gem(t), "vlad": vlad(t)}


def sample_tokens(t, k, g):
    idx = torch.stack([torch.randperm(t.shape[1], generator=g)[:k] for _ in range(t.shape[0])]).to(t.device)
    return torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1])).flatten(0, 1)


@torch.no_grad()
def fit_vocabs(model, db_paths, seed=0):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(db_paths), min(VOCAB_IMAGES, len(db_paths)), replace=False)
    g = torch.Generator().manual_seed(seed)
    samples = {v: [] for v in VARIANTS}
    for x in image_batches([db_paths[i] for i in sel], BS, desc="vocab"):
        val = model(x)["value"].float()
        idx = torch.stack([torch.randperm(val.shape[1], generator=g)[:VOCAB_PATCHES_PER_IMAGE]
                           for _ in range(val.shape[0])]).cuda()
        for var in VARIANTS:
            t = token_transform(val, var)
            samples[var].append(torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1])).flatten(0, 1).cpu())
    return {var: VLAD(fit_vocabulary(torch.cat(s).numpy())) for var, s in samples.items()}


@torch.no_grad()
def extract(model, ds, vlads, cached_vlad, seed=0):
    """Globals (fp16, L2-normalized) per (variant, pooling), token samples from db images, mean-pool norm ratio."""
    paths, n_db = ds.db.paths + ds.q.paths, len(ds.db.paths)
    k_tok = math.ceil(N_TOK / n_db)
    g = torch.Generator().manual_seed(seed + 1)
    glob, toks, ratio = {}, {v: [] for v in VARIANTS}, {v: [] for v in VARIANTS}
    start = 0
    for x in image_batches(paths, BS, desc=ds.name):
        val = model(x)["value"].float()
        b = val.shape[0]
        n_in_db = max(0, min(b, n_db - start))
        for var in VARIANTS:
            t = token_transform(val, var)
            p = pool(t, vlads[var])
            if var == "raw":
                p["vlad_cachedvocab"] = cached_vlad(t)
            ratio[var].append((p["mean"].norm(dim=-1) / t.norm(dim=-1).mean(1)).cpu())
            for k, d in p.items():
                glob.setdefault((var, k), []).append(F.normalize(d, dim=-1).half().cpu())
            if n_in_db:
                toks[var].append(sample_tokens(t[:n_in_db], k_tok, g).half().cpu())
        start += b
    glob = {k: torch.cat(v) for k, v in glob.items()}
    toks = {v: torch.cat(t)[torch.randperm(sum(len(a) for a in t), generator=g)[:N_TOK]] for v, t in toks.items()}
    ratio = {v: float(torch.cat(r).median()) for v, r in ratio.items()}
    return glob, toks, ratio


def evaluate_one(X, n_db, pos, near):
    """Recall raw / PCA-whitened, Experiment A metrics, alignment-uniformity raw / whitened."""
    X = X.float()
    if not torch.isfinite(X).all():
        return {"error": "non-finite descriptors"}
    rep, _ = anisotropy_report(X, exclude=near)
    out = {"A": {k: rep[k] for k in ("dim", "mean_cos", "mean_norm", "var_top10", "eff_rank", "isoscore@1024")}}
    mu, W = fit_whitening(X[:n_db])
    Xw = torch.cat([transform(X[s:s + 2048], "w", mu, W).cpu() for s in range(0, len(X), 2048)])
    del mu, W
    torch.cuda.empty_cache()
    out["whiten_dim"] = int(Xw.shape[1])
    for name, Y in (("raw", F.normalize(X, dim=-1)), ("whiten", Xw)):
        r = recall_at_k(Y[:n_db], Y[n_db:], pos)
        a, _ = alignment(Y, n_db, pos)
        ug = unif_and_gap(Y)
        out[name] = {**{f"R@{k}": float(v) for k, v in r.items()}, "alignment": a,
                     "uniformity": ug["uniformity"], "uniformity_gap": ug["uniformity_gap"]}
        if not np.isfinite(list(out[name].values())).all():
            out[name]["warning"] = "non-finite value"
    return out


def run_dataset(model, d, seed=0):
    ds = load_dataset(d)
    n_db, pos = len(ds.db.paths), ds.positives()
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
    near = lambda i, j: (utm[i] - utm[j]).norm(dim=1) < FAR_M  # noqa: E731
    model.cuda()
    vlads = fit_vocabs(model, ds.db.paths, seed)
    cached = VLAD(torch.load(FEAT_DIR / f"{d}_dinov2g.pt", mmap=True)["vlad_centers"].numpy())
    glob, toks, ratio = extract(model, ds, vlads, cached, seed)
    model.cpu()  # free the GPU for the evaluation (whitening a 49k-d VLAD needs a few GB)
    del vlads, cached
    torch.cuda.empty_cache()
    res = {"n_db": n_db, "n_q": len(ds.q.paths), "token": {}, "global": {}}
    for var in VARIANTS:
        rep, _ = anisotropy_report(toks[var].float())
        res["token"][var] = {k: rep[k] for k in ("mean_cos", "mean_norm", "var_top10", "eff_rank", "isoscore@1024")}
        res["token"][var]["mean_pool_norm_ratio"] = ratio[var]  # median ||mean token|| / mean ||token||
        print(d, var, "token", {k: round(v, 4) for k, v in res["token"][var].items()}, flush=True)
    for (var, p), X in glob.items():
        if p == "mean" and var != "raw" and ratio[var] < 1e-4:
            r = {"degenerate": f"mean of per-image-centred tokens is 0 (median norm ratio {ratio[var]:.1e})"}
        else:
            r = evaluate_one(X, n_db, pos, near)
        res["global"].setdefault(var, {})[p] = r
        print(d, var, p, json.dumps(r, default=lambda v: round(v, 4))[:400], flush=True)
        del X
    return res


# ---------------------------------------------------------------- figure (style copied from anisotropy/report.py)
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, RULE = "#0b0b0b", "#52514e", "#c3c2b7"
POOL_COLOR = {"mean": BLUE, "gem": ORANGE, "vlad": AQUA}
POOL_LABEL = {"mean": "mean", "gem": "GeM (p=3)", "vlad": "VLAD (32)"}
VAR_LABEL = {"raw": "raw", "center": "center", "standardize": "standardize",
             "shrink-0.1": "shrink-whiten\nα=0.1", "shrink-1": "shrink-whiten\nα=1"}
RC = {
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "text.color": "#0b0b0b", "axes.grid": True, "grid.color": "#e7e6e1", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10,
    "legend.frameon": False,
}
ROWS = [(("raw", "R@1"), "Recall@1 (%), raw", "%.1f"), (("whiten", "R@1"), "Recall@1 (%), PCA-whitened", "%.1f"),
        (("A", "isoscore@1024"), "IsoScore@1024", "%.2f"), (("A", "eff_rank"), "effective rank", "%.0f")]


def figure(res):
    plt.rcParams.update(RC)
    ds = [d for d in DATASETS if d in res["datasets"]]
    fig, axs = plt.subplots(len(ROWS), len(ds), figsize=(5.4 * len(ds), 11), layout="constrained",
                            sharey="row", squeeze=False)
    w = 0.27
    for j, d in enumerate(ds):
        gl = res["datasets"][d]["global"]
        for i, ((grp, key), lab, fmt) in enumerate(ROWS):
            ax = axs[i, j]
            x = np.arange(len(VARIANTS))
            for k, p in enumerate(POOLINGS):
                xs = x + (k - 1) * w
                vals = [gl[v][p].get(grp, {}).get(key, np.nan) for v in VARIANTS]
                bars = ax.bar(xs, vals, w * 0.92, color=POOL_COLOR[p], label=POOL_LABEL[p])
                ax.bar_label(bars, labels=["" if np.isnan(v) else fmt % v for v in vals], fontsize=6,
                             color=INK2, padding=1.5, rotation=90)
                for xx, v in zip(xs, vals):
                    if np.isnan(v):
                        ax.text(xx, 0, " n/a (≡0)", rotation=90, ha="center", va="bottom", fontsize=6, color=GRAY)
            ax.set_xticks(x, [VAR_LABEL[v] for v in VARIANTS] if i == len(ROWS) - 1 else [""] * len(VARIANTS),
                          fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.margins(y=0.22)
            if i == 0:
                ax.set_title(TITLES[d], loc="left")
            if j == 0:
                ax.set_ylabel(lab)
    axs[0, 0].legend(loc="upper left", ncols=3, fontsize=8, bbox_to_anchor=(0, 1.02))
    fig.suptitle("Per-image token transforms of AnyLoc's features (DINOv2-G layer-31 value facet) before pooling. "
                 "n/a: mean pooling of per-image-centred tokens is identically zero.", x=0.01, ha="left", fontsize=10)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--plots-only", action="store_true")
    a = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {
        "config": {"variants": VARIANTS, "poolings": POOLINGS, "eps_std": EPS_STD, "n_tokens": N_TOK,
                   "vlad_k": 32, "far_m": FAR_M, "layer": 31, "facet": "value", "res": 224},
        "datasets": {}}
    if not a.plots_only:
        model = build("dinov2g")
        for d in a.datasets:
            res["datasets"][d] = run_dataset(model, d)
            OUT.write_text(json.dumps(res, indent=1))  # after every dataset, so a crash keeps finished ones
    figure(res)
    print("wrote", OUT, "and", FIG)
