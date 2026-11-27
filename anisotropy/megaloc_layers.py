"""MegaLoc patch-token activations at every transformer layer, for individual images.

MegaLoc's backbone is DINOv2 ViT-B/14 (12 blocks, 768-d): blocks 1-7 are frozen DINOv2-B, blocks 8-12 were
fine-tuned for place recognition. The backbone forward (third_party/MegaLoc/megaloc_model.py DINOv2.forward)
is replicated here to keep the residual-stream tokens after the patch embedding (layer 0, incl. positional
encoding) and after every block (layers 1-12). Layer-12 tokens are taken before the final LayerNorm; the
aggregator panel uses the normed tokens, as MegaLoc does.

Per image (224 px squash-resize -> 16 x 16 patch grid), one column per layer, rows:
  1. token norm ||x|| per patch (per-layer colour scale; the panel's range is printed under it). High-norm
     artifact tokens (norm > 4 x the image's median; ~2 per image at layers 9-11, 20-50x the median) are
     ringed and excluded from the colour range, otherwise they wash out every other patch
  2. PCA -> RGB: the patch tokens projected on that image's own top-3 PCs at that layer, min-max to [0,1]
     (PCs and range fitted without the artifact tokens)
  3. cosine of each patch to that layer's CLS token (shared -1..1 scale)
plus, at the far right, the aggregator's Sinkhorn dustbin mass per patch (final layer only).

Images: per dataset, the first query (seeded permutation) that has a positive, and its nearest positive in the
database (Eynsham: camera-0 tiles only). Outputs
  results/figures/J_layers_{dataset}_{db|q}.png, results/figures/J_layers_overview.png,
  results/megaloc_layer_tokens.json (per-layer stats averaged over 200 random db images per dataset),
  results/figures/J_layer_stats.png

  PYTHONPATH=. .venv/bin/python -m anisotropy.megaloc_layers
"""
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from anisotropy.data import load_dataset
from anisotropy.extract import image_batches
from anisotropy.models import build
from anisotropy.rotation import RES_DIR

FIG_DIR = RES_DIR / "figures"
DATASETS = ("st_lucia", "nordland", "eynsham")
NICE = {"st_lucia": "St Lucia", "nordland": "Nordland", "eynsham": "Eynsham"}
N_LAYERS = 13          # 0 = patch embedding (+pos), 1..12 = blocks
FINETUNED = range(8, 13)
N_STATS, BS, SEED = 200, 32, 0
ARTIFACT_RATIO = 4.0  # artifact token: norm > 4 x median (outliers here sit at 20-50x)
GRID = 16

NORM_CMAP = "Blues"
DUST_CMAP = "Oranges"
COS_CMAP = LinearSegmentedColormap.from_list("bgr", ["#2a78d6", "#c8c8c8", "#e34948"])
SERIES = {"st_lucia": "#2a78d6", "nordland": "#eb6834", "eynsham": "#1baf7a"}
LAYER_NAMES = ["emb"] + [str(i) for i in range(1, 13)]


@torch.no_grad()
def layer_tokens(model, x):
    """x [B,3,H,W] -> tokens [B,13,1+N,768] (fp32, CLS first) and dustbin mass [B,N] of the OT aggregator."""
    bb = model.m.backbone
    b, _, h, w = x.shape
    t = bb.patch_embed(x)
    t = torch.cat((bb.cls_token.expand(b, -1, -1), t), dim=1)
    t = t + bb.interpolate_pos_encoding(t, h, w)
    out = [t.float()]
    for blk in bb.blocks:
        t = blk(t)
        out.append(t.float())
    t = bb.norm(t)
    fmap = t[:, 1:].reshape(b, h // 14, w // 14, -1).permute(0, 3, 1, 2).float()
    agg = model.m.aggregator.agg
    p = agg.score(fmap).flatten(2)                                      # [B,64,N]
    sinkhorn = type(agg).forward.__globals__["get_matching_probs"]  # module is loaded outside sys.modules
    P = torch.exp(sinkhorn(p, agg.dust_bin, 3))                         # [B,65,N]; row 64 = dustbin
    return torch.stack(out, 1), P[:, -1] / P.sum(1)


def artifacts(norm):
    """Boolean mask of high-norm artifact tokens: norm > ARTIFACT_RATIO x the image's median norm."""
    return norm > ARTIFACT_RATIO * norm.median(-1, keepdim=True).values


def pca_rgb(z, keep):
    """z [N,D] -> [N,3] in [0,1]: projection on the top-3 PCs, min-max per component. PCs and the min-max
    range are fitted on the `keep` tokens only, so a few artifact tokens cannot take over a component."""
    mu = z[keep].mean(0)
    _, _, v = torch.linalg.svd(z[keep] - mu, full_matrices=False)
    y = (z - mu) @ v[:3].T
    lo, hi = y[keep].min(0).values, y[keep].max(0).values
    return ((y - lo) / (hi - lo + 1e-8)).clamp(0, 1)


def image_stats(tok):
    """tok [B,13,1+N,D] -> dict of [B,13] per-image per-layer stats."""
    cls, pt = tok[:, :, 0], tok[:, :, 1:]
    n = pt.shape[2]
    norm = pt.norm(dim=-1)                                              # [B,L,N]
    med = norm.median(-1, keepdim=True).values
    mad = (norm - med).abs().median(-1, keepdim=True).values
    u = F.normalize(pt, dim=-1)
    s = u.sum(2).pow(2).sum(-1)                                         # ||sum u||^2
    return {"mean_norm": norm.mean(-1),
            "artifact_count": artifacts(norm).float().sum(-1),
            "outlier_frac": (norm > med + 3 * mad).float().mean(-1),
            "pairwise_cos": (s - n) / (n * (n - 1)),
            "cls_cos": (u * F.normalize(cls, dim=-1)[:, :, None]).sum(-1).mean(-1)}


def pick_pair(ds, seed=SEED):
    """First query (seeded order) with a positive; its nearest positive db image. Eynsham: camera-0 only."""
    pos = ds.positives()
    rng = np.random.default_rng(seed)
    for qi in rng.permutation(len(ds.q.paths)):
        if ds.name == "eynsham" and ds.q.tile[qi] != 0:
            continue
        cand = [j for j in pos[qi] if ds.name != "eynsham" or ds.db.tile[j] == 0]
        if cand:
            d = np.linalg.norm(ds.db.utm[cand] - ds.q.utm[qi], axis=1)
            return int(cand[int(np.argmin(d))]), int(qi), float(d.min())
    raise RuntimeError("no query with a positive")


def raw_image(path):
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR))


def _fmt(v):
    return f"{v:.0f}" if v >= 10 else f"{v:.2g}"


def _off(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _bracket(fig, axes, cols, label, color):
    """Bracket above the given layer columns of the top row (axes[0][col+1])."""
    a0, a1 = axes[0][cols[0] + 1].get_position(), axes[0][cols[-1] + 1].get_position()
    y = a0.y1 + 0.045
    fig.add_artist(plt.Line2D([a0.x0, a1.x1], [y, y], color=color, lw=1.2, transform=fig.transFigure))
    for xx in (a0.x0, a1.x1):
        fig.add_artist(plt.Line2D([xx, xx], [y, y - 0.012], color=color, lw=1.2, transform=fig.transFigure))
    fig.text((a0.x0 + a1.x1) / 2, y + 0.006, label, ha="center", va="bottom", fontsize=9, color=color)


def _shade_finetuned(axes_row):
    for c in FINETUNED:
        ax = axes_row[c + 1]
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#e34948")
            s.set_linewidth(1.2)


def plot_rows(fig, axes, row0, img, tok, rows, ylabel_prefix="", dust=None, show_titles=True):
    """Draw `rows` (subset of 'norm','pca','cls') starting at axes row `row0` for one image."""
    cls, pt = tok[:, 0], tok[:, 1:]
    labels = {"norm": "token norm", "pca": "PCA → RGB", "cls": "cos(patch, CLS)"}
    for r, kind in enumerate(rows):
        ra = axes[row0 + r]
        ra[0].imshow(img)
        _off(ra[0])
        ra[0].set_ylabel(ylabel_prefix + labels[kind], fontsize=9)
        for li in range(N_LAYERS):
            ax = ra[li + 1]
            _off(ax)
            z = pt[li]
            nrm = z.norm(dim=-1)
            art = artifacts(nrm)
            if kind == "norm":
                v = nrm.reshape(GRID, GRID).numpy()
                vmax = nrm[~art].max().item()
                ax.imshow(v, cmap=NORM_CMAP, vmin=v.min(), vmax=vmax)
                lab = f"{_fmt(v.min())}–{_fmt(vmax)}"
                if art.any():
                    lab += f"\n{int(art.sum())} art., max {v.max():.0f}"
                ax.set_xlabel(lab, fontsize=6.5, labelpad=2, linespacing=1.0)
            elif kind == "pca":
                ax.imshow(pca_rgb(z, ~art).reshape(GRID, GRID, 3).numpy())
            else:
                c = (F.normalize(z, dim=-1) @ F.normalize(cls[li], dim=0)).reshape(GRID, GRID).numpy()
                im_cos = ax.imshow(c, cmap=COS_CMAP, vmin=-1, vmax=1)
            if kind in ("norm", "pca") and art.any():
                yy, xx = np.divmod(np.flatnonzero(art.numpy()), GRID)
                ax.scatter(xx, yy, s=28, facecolors="none", edgecolors="#eb6834", linewidths=1.2)
            if show_titles and row0 + r == 0:
                ax.set_title(f"L{LAYER_NAMES[li]}" if li else "embed", fontsize=9)
        _shade_finetuned(ra)
        if dust is not None:
            ax = ra[-1]
            _off(ax)
            if kind == "pca":
                im_dust = ax.imshow(dust.reshape(GRID, GRID).numpy(), cmap=DUST_CMAP, vmin=0, vmax=1)
                ax.set_title("OT dustbin share\n(final layer)", fontsize=8)
                ax.set_xlabel(f"mean {dust.mean():.2f}", fontsize=7, labelpad=2)
            else:
                ax.axis("off")
    return (im_cos, im_dust) if "cls" in rows else None


def image_figure(img, tok, dust, title, path):
    ncol = N_LAYERS + 2
    fig, axes = plt.subplots(3, ncol, figsize=(1.18 * ncol, 4.6),
                             gridspec_kw=dict(width_ratios=[1.15] + [1] * N_LAYERS + [1]))
    fig.subplots_adjust(left=0.035, right=0.95, top=0.80, bottom=0.09, wspace=0.08, hspace=0.32)
    im_cos, im_dust = plot_rows(fig, axes, 0, img, tok, ("norm", "pca", "cls"), dust=dust)
    fig.suptitle(title, fontsize=11, y=0.985)
    _bracket(fig, axes, list(range(1, 8)), "frozen DINOv2-B", "#52514e")
    _bracket(fig, axes, list(FINETUNED), "fine-tuned for place recognition (red frame)", "#e34948")
    # colourbars: cosine (shared) and norm/dustbin (per-panel scales)
    p = axes[2][-2].get_position()
    cax = fig.add_axes([0.957, p.y0, 0.008, p.height])
    cb = fig.colorbar(im_cos, cax=cax, ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=7)
    p = axes[0][-2].get_position()
    cax = fig.add_axes([0.957, p.y0, 0.008, p.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=NORM_CMAP), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(["min", "max"], fontsize=7)
    p = axes[1][-1].get_position()
    cax = fig.add_axes([0.957, p.y0, 0.008, p.height])
    cb = fig.colorbar(im_dust, cax=cax, ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=7)
    fig.text(0.035, 0.012, "Row 1: ‖token‖, per-layer colour scale (range under each panel); orange rings = "
             f"high-norm artifact tokens (> {ARTIFACT_RATIO:g}× median), drawn at the scale maximum. Row 2: the "
             "layer's own top-3 PCs of the patch tokens (fitted without artifacts). Row 3: shared −1…1 scale.\n"
             "Rightmost: share of each patch's Sinkhorn mass sent to the dustbin by MegaLoc's aggregator "
             "(final normed tokens; 0–1).", fontsize=7, color="#52514e", linespacing=1.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overview_figure(items, path):
    """items: list of (dataset, img, tok) -> token-norm + PCA rows per dataset."""
    ncol = N_LAYERS + 1
    nrow = 2 * len(items)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.18 * ncol, 1.25 * nrow + 1.0),
                             gridspec_kw=dict(width_ratios=[1.15] + [1] * N_LAYERS))
    fig.subplots_adjust(left=0.06, right=0.975, top=0.86, bottom=0.04, wspace=0.08, hspace=0.30)
    for i, (d, img, tok) in enumerate(items):
        plot_rows(fig, axes, 2 * i, img, tok, ("norm", "pca"), ylabel_prefix=f"{NICE[d]}\n")
    fig.suptitle("MegaLoc patch tokens across layers (database images): token norm (per-layer scale) and "
                 "per-layer PCA → RGB", fontsize=11, y=0.985)
    _bracket(fig, axes, list(range(1, 8)), "frozen DINOv2-B", "#52514e")
    _bracket(fig, axes, list(FINETUNED), "fine-tuned (red frame)", "#e34948")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def stats_figure(stats, path):
    keys = [("mean_norm", "mean patch-token norm (log scale)"), ("outlier_frac", "high-norm outlier fraction\n"
                                                     "(norm > median + 3·MAD)"),
            ("artifact_count", f"artifact tokens per image\n(norm > {ARTIFACT_RATIO:g}× median)"),
            ("pairwise_cos", "mean pairwise patch cosine"), ("cls_cos", "mean cos(patch, CLS)")]
    fig, axes = plt.subplots(1, len(keys), figsize=(18, 3.8))
    x = np.arange(N_LAYERS)
    for ax, (k, lab) in zip(axes, keys):
        ax.axvspan(7.5, 12.5, color="#e34948", alpha=0.07, lw=0)
        for d in DATASETS:
            ax.plot(x, stats[d][k], color=SERIES[d], lw=2, marker="o", ms=3.5, label=NICE[d])
        ax.set_title(lab, fontsize=10)
        if k == "mean_norm":
            ax.set_yscale("log")
        ax.set_xticks(x, LAYER_NAMES, fontsize=8)
        ax.set_xlim(-0.5, 12.5)
        ax.set_xlabel("layer", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].text(10, 1.0, "fine-tuned", transform=axes[0].get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#e34948")
    axes[-1].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle(f"MegaLoc per-layer patch-token statistics ({N_STATS} random database images per dataset; "
                 "layers 8–12 fine-tuned, shaded)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model = build("megaloc")
    stats, overview, picks = {}, [], {}
    for d in DATASETS:
        ds = load_dataset(d)
        # per-layer summary stats over random db images
        rng = np.random.default_rng(SEED)
        sel = rng.choice(len(ds.db.paths), N_STATS, replace=False)
        acc = []
        for x in image_batches([ds.db.paths[i] for i in sel], BS, desc=f"{d} stats"):
            tok, _ = layer_tokens(model, x)
            acc.append({k: v.cpu() for k, v in image_stats(tok).items()})
        stats[d] = {k: torch.cat([a[k] for a in acc]).mean(0).tolist() for k in acc[0]}
        # the matched db/query pair
        dbi, qi, dist = pick_pair(ds)
        paths = {"db": ds.db.paths[dbi], "q": ds.q.paths[qi]}
        picks[d] = {"db_index": dbi, "q_index": qi, "distance_m": dist, **paths}
        x = next(image_batches([paths["db"], paths["q"]], 2))
        tok, dust = layer_tokens(model, x)
        tok, dust = tok.cpu(), dust.cpu()
        for i, which in enumerate(("db", "q")):
            img = raw_image(paths[which])
            name = "database" if which == "db" else "query"
            image_figure(img, tok[i], dust[i], f"MegaLoc patch tokens, every layer — {NICE[d]} {name} image "
                         f"(matched pair, {dist:.1f} m apart)", FIG_DIR / f"J_layers_{d}_{which}.png")
            if which == "db":
                overview.append((d, img, tok[i]))
        print(d, picks[d])
    overview_figure(overview, FIG_DIR / "J_layers_overview.png")
    stats_figure(stats, FIG_DIR / "J_layer_stats.png")
    out = {"layers": LAYER_NAMES, "finetuned_layers": list(FINETUNED), "n_images": N_STATS, "seed": SEED,
           "note": "residual-stream tokens after patch embedding (+pos) and after each block; layer 12 before "
                   "the final LayerNorm. Outlier: per-image norm > median + 3*MAD (unscaled MAD).",
           "stats": stats, "examples": picks}
    (RES_DIR / "megaloc_layer_tokens.json").write_text(json.dumps(out, indent=1))
    hdr = "layer " + " ".join(f"{n:>6}" for n in LAYER_NAMES)
    for d in DATASETS:
        print(f"\n{d}\n{hdr}")
        for k, v in stats[d].items():
            print(f"{k[:12]:<12}" + " ".join(f"{a:6.3f}" if abs(a) < 10 else f"{a:6.1f}" for a in v))


if __name__ == "__main__":
    main()
