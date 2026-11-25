"""Alignment and uniformity (Wang & Isola, ICML 2020) for every global descriptor, raw and PCA-whitened,
plus how they relate to the other embedding-quality metrics and to retrieval.

On L2-normalized embeddings f:
  alignment  = E_(x,y)~positive pairs ||f(x) - f(y)||^2     (alpha = 2), over every (query, database) pair
               within the 25 m / 10-frame ground truth                                              lower = better
  uniformity = log E_(x,y)~random pairs exp(-t ||f(x) - f(y)||^2), t = 2, over random pairs i != j of
               all database + query descriptors                                                     lower = better
  gap        = uniformity - uniformity of points drawn uniformly on the same sphere S^(d-1), with the
               same number of points and the same sampled pairs                                     lower = better
  relative alignment (added here) = alignment / mean ||f(x) - f(y)||^2 over the random pairs: below 1 means
               true matches are closer than random pairs. Absolute alignment rewards collapse (a cloud
               squeezed into a narrow cone has tiny distances for every pair); the ratio does not. lower = better
Whitened = full-rank PCA whitening fitted on the database only (anisotropy.retrieval), then L2-normalized.
Patch tokens (20k random tokens per model): uniformity and gap only (no positive pairs).

Writes results/align_unif.json and figures:
  results/figures/H_align_unif.png  alignment vs uniformity per dataset, coloured by Recall@1
  results/figures/H_bars.png        alignment / uniformity / gap per descriptor and dataset
  results/figures/H_corr.png        Spearman correlation between all metrics and Recall@K, per dataset
Run: python -m anisotropy.align_unif [--plots-only]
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from anisotropy.analysis import GLOBAL_NAMES, PATCH_NAMES  # noqa: E402
from anisotropy.data import load_dataset  # noqa: E402
from anisotropy.extract import FEAT_DIR  # noqa: E402
from anisotropy.report import STYLE  # noqa: E402
from anisotropy.retrieval import fit_whitening  # noqa: E402
from anisotropy.rotation import RES_DIR  # noqa: E402

DATASETS = ["st_lucia", "nordland", "eynsham"]
TITLES = {"st_lucia": "St Lucia", "nordland": "Nordland", "eynsham": "Eynsham"}
T, N_PAIRS, N_TOK = 2.0, 200_000, 20_000
OUT = RES_DIR / "align_unif.json"
FIG = RES_DIR / "figures"


def pair_sqdist(x, i, j):
    """Squared Euclidean distances between rows i and j of L2-normalized x (CPU), chunked on the GPU."""
    step = max(1, min(20_000, 50_000_000 // x.shape[1]))
    out = []
    for s in range(0, len(i), step):
        a, b = x[i[s:s + step]].cuda(), x[j[s:s + step]].cuda()
        out.append((2 - 2 * (a * b).sum(-1)).clamp(min=0).double().cpu())
    return torch.cat(out)


def random_pairs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    i, j = torch.randint(0, n, (N_PAIRS,), generator=g), torch.randint(0, n, (N_PAIRS,), generator=g)
    keep = i != j
    return i[keep], j[keep]


def uniformity(x, i, j, with_mean=False):
    d2 = pair_sqdist(x, i, j)
    u = float(torch.log(torch.exp(-T * d2).mean()))
    return (u, float(d2.mean())) if with_mean else u


def sphere(n, d, seed=0):
    return F.normalize(torch.randn(n, d, generator=torch.Generator().manual_seed(seed)), dim=-1)


def unif_and_gap(x, seed=0):
    i, j = random_pairs(len(x), seed)
    (u, m), ref = uniformity(x, i, j, with_mean=True), uniformity(sphere(*x.shape, seed=seed + 1), i, j)
    return {"uniformity": u, "uniformity_ref": ref, "uniformity_gap": u - ref, "random_sqdist": m}


def alignment(x, n_db, pos):
    qi = torch.cat([torch.full((len(p),), n_db + q, dtype=torch.long) for q, p in enumerate(pos)])
    di = torch.cat([torch.as_tensor(p, dtype=torch.long) for p in pos])
    return float(pair_sqdist(x, qi, di).mean()), len(qi)


def whiten_all(X, n_db):
    """Full-rank PCA whitening fitted on the database rows, applied to every row in chunks, L2-normalized."""
    mu, W = fit_whitening(X[:n_db])
    out = [F.normalize((X[s:s + 2048].float().cuda() - mu) @ W, dim=-1).cpu() for s in range(0, len(X), 2048)]
    del mu, W
    torch.cuda.empty_cache()
    return torch.cat(out)


def compute():
    an = json.loads((RES_DIR / "analysis.json").read_text())
    out = {"global": {}, "patch": {}, "config": {"t": T, "alpha": 2, "n_pairs": N_PAIRS, "n_tokens": N_TOK}}
    for d in DATASETS:
        ds = load_dataset(d)
        pos = ds.positives()
        blobs = {}
        for name, (m, k) in GLOBAL_NAMES.items():
            f = FEAT_DIR / f"{d}_{m}.pt"
            if not f.exists():
                continue
            if m not in blobs:
                blobs = {m: torch.load(f, mmap=True)}  # one model's features in memory at a time
            X, n_db = blobs[m]["globals"][k].float(), blobs[m]["n_db"]
            rec = an["C_retrieval"][name][d]
            for variant, Y in (("raw", F.normalize(X, dim=-1)), ("whiten", whiten_all(X, n_db))):
                a, n_pos = alignment(Y, n_db, pos)
                ug = unif_and_gap(Y)
                r = {"alignment": a, "alignment_rel": a / ug["random_sqdist"], "n_positive_pairs": n_pos, **ug,
                     "dim": int(Y.shape[1]),
                     **{f"R@{kk}": rec["raw" if variant == "raw" else "whiten"][kk] for kk in ("1", "5", "10")}}
                if variant == "raw":
                    a_ = an["A_global"][name][d]
                    r.update({kk: a_[kk] for kk in ("mean_cos", "eff_rank", "var_top10", "isoscore@1024")})
                out["global"].setdefault(name, {}).setdefault(d, {})[variant] = r
                print(d, name, variant, {kk: round(v, 3) for kk, v in r.items() if isinstance(v, float)}, flush=True)
        g = torch.Generator().manual_seed(0)
        blobs = {}
        for name, (m, k) in PATCH_NAMES.items():
            f = FEAT_DIR / f"{d}_{m}.pt"
            if not f.exists():
                continue
            P = torch.load(f, mmap=True)[k]
            tok = P.flatten(0, 1)
            tok = F.normalize(tok[torch.randperm(len(tok), generator=g)[:N_TOK]].float(), dim=-1)
            out["patch"].setdefault(name, {})[d] = {**unif_and_gap(tok), "dim": int(tok.shape[1])}
            print(d, name, "patch", out["patch"][name][d], flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- figures
INK, INK2, RULE = "#0b0b0b", "#52514e", "#c3c2b7"
SEQ = LinearSegmentedColormap.from_list("recall", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("corr", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a6a5", "#e34948", "#a8302f"])
METRICS = [("mean_cos", "mean cosine"), ("eff_rank", "effective rank"), ("var_top10", "top-10 variance"),
           ("isoscore@1024", "IsoScore@1024"), ("alignment", "alignment"), ("alignment_rel", "relative alignment*"),
           ("uniformity", "uniformity"),
           ("uniformity_gap", "uniformity gap"), ("R@1", "Recall@1"), ("R@5", "Recall@5"), ("R@10", "Recall@10")]


def short(name):
    return name.replace("DINOv2-", "DINOv2 ").replace("IJEPA-", "I-JEPA ").replace("AnyLoc-VLAD", "AnyLoc") \
        .replace("LeJEPA-", "LeJEPA ").replace("VISReg-", "VISReg ").replace("LeJEPA300-", "LeJEPA300 ") \
        .replace("VISReg300-", "VISReg300 ")


def fig_scatter(res):
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    for ax, d in zip(axs, DATASETS):
        rows = [(n, r[d]) for n, r in res["global"].items() if d in r]
        for n, r in rows:  # raw -> whitened arrow first, so points sit on top
            a, b = r["raw"], r["whiten"]
            ax.annotate("", xy=(b["alignment"], b["uniformity"]), xytext=(a["alignment"], a["uniformity"]),
                        arrowprops=dict(arrowstyle="-|>", color=RULE, lw=0.9, shrinkA=4, shrinkB=4))
        vmax = max(max(r["raw"]["R@1"], r["whiten"]["R@1"]) for _, r in rows)
        sc = None
        for variant, marker in (("whiten", "D"), ("raw", "o")):
            xs = [r[variant]["alignment"] for _, r in rows]
            ys = [r[variant]["uniformity"] for _, r in rows]
            cs = [r[variant]["R@1"] for _, r in rows]
            sc = ax.scatter(xs, ys, c=cs, cmap=SEQ, vmin=0, vmax=vmax, s=46 if variant == "raw" else 30,
                            marker=marker, edgecolors=INK2 if variant == "raw" else "#fcfcfb", linewidths=0.8, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(min(r["raw"]["alignment"] for _, r in rows) / 2.5, 3.2)
        placed = []  # (log x, y) of labels already placed; push a new label down until it clears them
        span = 4.3
        for n, r in sorted(rows, key=lambda t: t[1]["raw"]["uniformity"], reverse=True):
            x, y = r["raw"]["alignment"], r["raw"]["uniformity"]
            yy = y
            while any(abs(math.log10(x) - px) < 0.45 and abs(yy - py) < 0.05 * span for px, py in placed):
                yy -= 0.05 * span
            placed.append((math.log10(x), yy))
            ax.annotate(short(n), (x, y), xytext=(x * 1.12, yy), textcoords="data", fontsize=7, color=INK2,
                        ha="left", va="center", annotation_clip=True,
                        arrowprops=dict(arrowstyle="-", color=RULE, lw=0.5) if abs(yy - y) > 1e-9 else None,
                        bbox=dict(boxstyle="round,pad=0.1", fc="#fcfcfb", ec="none", alpha=0.75))
        ref = np.mean([r["raw"]["uniformity_ref"] for _, r in rows if r["raw"]["dim"] >= 384])
        ax.axhline(ref, color=RULE, lw=1, ls=":")
        ax.text(ax.get_xlim()[0], ref, " uniform sphere (≥384-d)", va="bottom", fontsize=7, color=INK2)
        ax.set_title(TITLES[d], loc="left")
        ax.set_xlabel("alignment ↓  (mean ‖f(x) − f(y)‖² over true-match pairs, log scale)")
        fig.colorbar(sc, ax=ax, shrink=0.8, label="Recall@1 (%)")
    axs[0].set_ylabel("uniformity ↓  (log E exp(−2‖f(x) − f(y)‖²))")
    fig.suptitle("Alignment vs uniformity (Wang & Isola 2020). ● raw descriptor, ◆ PCA-whitened, arrow = effect of "
                 "whitening. Lower-left is better.", x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "H_align_unif.png", dpi=150)
    plt.close(fig)


def fig_bars(res):
    names = list(res["global"])
    mets = [("alignment", "alignment ↓"), ("uniformity", "uniformity ↓"), ("uniformity_gap", "uniformity gap ↓"),
            ("alignment_rel", "relative alignment* ↓")]
    fig, axs = plt.subplots(len(mets), 3, figsize=(15, 12.5), layout="constrained", sharey="row")
    for i, (key, lab) in enumerate(mets):
        for j, d in enumerate(DATASETS):
            ax = axs[i, j]
            ns = [n for n in names if d in res["global"][n]]
            vals = [res["global"][n][d]["raw"][key] for n in ns]
            cols = [STYLE.get(n, ("#8a8984", "-"))[0] for n in ns]
            y = np.arange(len(ns))[::-1]
            bars = ax.barh(y, vals, color=cols, height=0.7)
            ax.bar_label(bars, fmt="%.2f", fontsize=6.5, color=INK2, padding=2)
            ax.set_yticks(y, [short(n) for n in ns], fontsize=7.5)
            ax.axvline(0, color=RULE, lw=0.8)
            ax.margins(x=0.15)
            if key == "alignment_rel":
                ax.axvline(1, color=INK2, lw=0.8, ls=":")
            ax.grid(axis="y", visible=False)
            if i == 0:
                ax.set_title(TITLES[d], loc="left")
            if j == 0:
                ax.set_ylabel(lab)
    fig.suptitle("Alignment, uniformity and uniformity gap of the raw descriptors (lower is better for all). "
                 "Colour = model family.\n*Relative alignment = alignment / mean random-pair distance (dotted line = 1, "
                 "true matches no closer than random pairs).", x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "H_bars.png", dpi=150)
    plt.close(fig)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def corr_matrices(res):
    out = {}
    for d in DATASETS:
        rows = [r[d]["raw"] for r in res["global"].values() if d in r]
        M = np.array([[r[k] for k, _ in METRICS] for r in rows], dtype=float)
        C = np.array([[spearman(M[:, a], M[:, b]) for b in range(len(METRICS))] for a in range(len(METRICS))])
        out[d] = {"n": len(rows), "C": C}
    return out


def fig_corr(res):
    cm = corr_matrices(res)
    labels = [lab for _, lab in METRICS]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.2), layout="constrained")
    for ax, d in zip(axs, DATASETS):
        C = cm[d]["C"]
        ax.grid(False)
        im = ax.imshow(C, cmap=DIV, vmin=-1, vmax=1)
        for a in range(len(labels)):
            for b in range(len(labels)):
                ax.text(b, a, f"{C[a, b]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="#fcfcfb" if abs(C[a, b]) > 0.65 else INK)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_title(f"{TITLES[d]} (n = {cm[d]['n']} descriptors)", loc="left")
    fig.colorbar(im, ax=axs, shrink=0.7, label="Spearman rank correlation")
    fig.suptitle("Correlation between embedding-quality metrics and retrieval, across descriptors (raw), per dataset. "
                 "*relative alignment = alignment / mean random-pair distance (added).", x=0.01, ha="left", fontsize=10)
    fig.savefig(FIG / "H_corr.png", dpi=150)
    plt.close(fig)
    return cm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots-only", action="store_true")
    a = ap.parse_args()
    res = json.loads(OUT.read_text()) if a.plots_only else compute()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_scatter(res)
    fig_bars(res)
    cm = fig_corr(res)
    res["spearman"] = {d: {"n": v["n"], "metrics": [k for k, _ in METRICS], "C": v["C"].round(3).tolist()}
                       for d, v in cm.items()}
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT, "and H_*.png")
