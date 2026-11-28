"""DINOv3 tokens layer by layer: the DINOv3 counterpart of Experiment J (anisotropy/megaloc_layers.py).

Models: DINOv3 ViT-B/16 (12 blocks) and ViT-L/16 (24 blocks), LVD-1689M weights from the timm mirrors, at 256 px
(16 x 16 patch grid). Tokens are read from the residual stream (the input of block 1 = "embed", then every block's
output), before the final LayerNorm, so the growth of the activations stays visible. DINOv3 has 1 CLS + 4 register
tokens in front of the 256 patches.

1. Maps (pair 1 of Experiments J / K for each dataset; ViT-B every layer, ViT-L every second layer):
   token norm (scale shared by the database and query image at each layer), the patch tokens' top-3 principal
   components as RGB (fitted jointly on both images, artifact tokens excluded, so colours match across the pair),
   and the cosine of each patch to that layer's CLS token.
2. Statistics per layer over 200 random database images per dataset (same seed as Experiment J): mean patch norm,
   artifact tokens per image (norm > 4 x the image's median, as in J), mean register-token norm / mean patch norm,
   mean pairwise patch cosine and mean patch-to-CLS cosine. MegaLoc's curves from Experiment J are drawn for reference.
Writes results/figures/L_dinov3_{model}_{dataset}.png, results/figures/L_dinov3_layer_stats.png and
results/dinov3_layer_tokens.json.
Run: python -m anisotropy.dinov3_layers
"""
import json

import matplotlib
import numpy as np
import timm
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anisotropy.attention_maps import DATASETS, TITLES  # noqa: E402
from anisotropy.data import load_dataset  # noqa: E402
from anisotropy.megaloc_layers import COS_CMAP, N_STATS, SEED, artifacts, image_stats, pick_pair, raw_image  # noqa: E402
from anisotropy.rotation import RES_DIR  # noqa: E402

MODELS = [("ViT-B/16", "vit_base_patch16_dinov3.lvd1689m", 1), ("ViT-L/16", "vit_large_patch16_dinov3.lvd1689m", 2)]
NORM_CMAP = "Blues"
BS = 32
GRID, RES = 16, 256
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # falls back to the CPU (the GPU dropped out once)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(path):
    """CPU-decoded image -> normalized [1,3,256,256] on DEV (same resize as anisotropy.dinov3_maps)."""
    from torchvision.io import ImageReadMode, decode_jpeg, read_file
    img = decode_jpeg(read_file(path), mode=ImageReadMode.RGB)
    x = F.interpolate(img[None].float(), size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
    return ((x / 255.0 - MEAN) / STD).to(DEV)


@torch.no_grad()
def layer_tokens(model, x):
    """x [B,3,H,W] -> [B, depth+1, 5+N, D] fp32 residual-stream tokens (embed, block 1 .. block depth)."""
    out = []
    hs = [model.blocks[0].register_forward_pre_hook(lambda m, a: out.append(a[0].float()))]
    hs += [b.register_forward_hook(lambda m, a, o: out.append(o.float())) for b in model.blocks]
    try:
        model.forward_features(x)
    finally:
        for h in hs:
            h.remove()
    return torch.stack(out, 1)


def cls_and_patches(tok, npt):
    return torch.cat([tok[:, :, :1], tok[:, :, npt:]], 2)


def pca_pair(za, zb, keep_a, keep_b):
    z, keep = torch.cat([za, zb]), torch.cat([keep_a, keep_b])
    mu = z[keep].mean(0)
    _, _, v = torch.linalg.svd(z[keep] - mu, full_matrices=False)
    y = (z - mu) @ v[:3].T
    lo, hi = y[keep].min(0).values, y[keep].max(0).values
    y = ((y - lo) / (hi - lo + 1e-8)).clamp(0, 1)
    n = len(za)
    return y[:n].reshape(GRID, GRID, 3).numpy(), y[n:].reshape(GRID, GRID, 3).numpy()


def _off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_pair(d, label, tag, pair, toks, npt, step):
    depth = toks["db"].shape[0] - 1
    layers = list(range(0, depth + 1, step))
    rows = [("db", "norm"), ("db", "pca"), ("q", "norm"), ("q", "pca"), ("db", "cls"), ("q", "cls")]
    fig, axs = plt.subplots(len(rows), 1 + len(layers), figsize=(1.45 * (1 + len(layers)), 1.55 * len(rows) + 0.6))
    names = {"db": "database", "q": "query"}
    if d == "nordland":
        names = {"db": "database (summer)", "q": "query (winter)"}
    kinds = {"norm": "token norm", "pca": "PCA → RGB", "cls": "cos(patch, CLS)"}
    imgs = {r: raw_image(pair[r]) for r in ("db", "q")}
    for c, li in enumerate(layers):
        za, zb = toks["db"][li, npt:], toks["q"][li, npt:]
        na, nb = za.norm(dim=-1), zb.norm(dim=-1)
        aa, ab = artifacts(na), artifacts(nb)
        vmin = min(na.min(), nb.min()).item()
        vmax = max(na[~aa].max(), nb[~ab].max()).item()
        rgb = dict(zip(("db", "q"), pca_pair(za, zb, ~aa, ~ab)))
        nrm, art = {"db": na, "q": nb}, {"db": aa, "q": ab}
        for r, (role, kind) in enumerate(rows):
            ax = axs[r, c + 1]
            _off(ax)
            if kind == "norm":
                ax.imshow(nrm[role].reshape(GRID, GRID).numpy(), cmap=NORM_CMAP, vmin=vmin, vmax=vmax)
            elif kind == "pca":
                ax.imshow(rgb[role], interpolation="nearest")
            else:
                cl = toks[role][li, 0]
                cs = (F.normalize(toks[role][li, npt:], dim=-1) @ F.normalize(cl, dim=0)).reshape(GRID, GRID).numpy()
                ax.imshow(cs, cmap=COS_CMAP, vmin=-1, vmax=1)
            if kind in ("norm", "pca") and art[role].any():
                yy, xx = np.divmod(np.flatnonzero(art[role].numpy()), GRID)
                ax.scatter(xx, yy, s=22, facecolors="none", edgecolors="#eb6834", linewidths=1.1)
            if kind == "norm" and role == "db":
                ax.set_xlabel(f"{vmin:.2g}–{vmax:.2g}", fontsize=6.3, labelpad=1)
            if r == 0:
                ax.set_title("embed" if li == 0 else f"L{li}", fontsize=9)
    for r, (role, kind) in enumerate(rows):
        axs[r, 0].imshow(imgs[role])
        _off(axs[r, 0])
        axs[r, 0].set_ylabel(f"{names[role]}\n{kinds[kind]}", fontsize=8)
    fig.suptitle(f"{TITLES[d]} · DINOv3 {label}: patch tokens per layer (residual stream, before the final norm; "
                 f"{'every layer' if step == 1 else 'every second layer'}). Norm scale and PCA shared by the pair; "
                 "orange rings = artifact tokens (> 4× median norm)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = RES_DIR / "figures" / f"L_dinov3_{tag}_{d}.png"
    fig.savefig(path, dpi=120, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", path)


@torch.no_grad()
def layer_stats(model, ds, npt):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(ds.db.paths), min(N_STATS, len(ds.db.paths)), replace=False)
    acc = []
    for s in range(0, len(idx), BS):
        x = torch.cat([load(ds.db.paths[i]) for i in idx[s:s + BS]])
        tok = layer_tokens(model, x)
        st = image_stats(cls_and_patches(tok, npt))
        reg = tok[:, :, 1:npt].norm(dim=-1).mean(-1) / tok[:, :, npt:].norm(dim=-1).mean(-1)
        st["register_norm_ratio"] = reg
        acc.append({k: v.cpu() for k, v in st.items()})
    return {k: torch.cat([a[k] for a in acc]).mean(0).tolist() for k in acc[0]}


def plot_stats(stats):
    J = json.load(open(RES_DIR / "megaloc_layer_tokens.json"))["stats"]
    metrics = [("mean_norm", "mean patch-token norm", True), ("artifact_count", "artifact tokens per image", False),
               ("register_norm_ratio", "register norm / patch norm", False), ("pairwise_cos", "mean pairwise patch cosine", False),
               ("cls_cos", "mean cos(patch, CLS)", False)]
    series = [("DINOv3 ViT-B/16", "#2a78d6", "-"), ("DINOv3 ViT-L/16", "#1baf7a", "-"), ("MegaLoc (Exp. J)", "#8a8984", "--")]
    fig, axs = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.2))
    for ax, (key, title, log) in zip(axs, metrics):
        for name, col, ls in series:
            src = {d: (J[d] if name.startswith("MegaLoc") else stats[name][d]) for d in DATASETS}
            if key not in src[DATASETS[0]]:
                continue
            arr = np.array([src[d][key] for d in DATASETS])
            x = np.linspace(0, 1, arr.shape[1])
            ax.fill_between(x, arr.min(0), arr.max(0), color=col, alpha=0.15, lw=0)
            ax.plot(x, arr.mean(0), color=col, ls=ls, lw=2, label=name)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("relative depth (embed → last block)")
        if log:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Per-layer token statistics, 200 database images per dataset; line = mean over the three datasets, band = range",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = RES_DIR / "figures" / "L_dinov3_layer_stats.png"
    fig.savefig(path, dpi=140, facecolor="#fcfcfb")
    plt.close(fig)
    print("wrote", path)


def main():
    sets = {d: load_dataset(d) for d in DATASETS}
    pairs = {}
    for d, ds in sets.items():
        di, qi, dist = pick_pair(ds)
        pairs[d] = {"db": ds.db.paths[di], "q": ds.q.paths[qi], "dist_m": dist}
    stats = {}
    for label, name, step in MODELS:
        model = timm.create_model(name, pretrained=True).to(DEV).eval()
        npt = model.num_prefix_tokens
        key = f"DINOv3 {label}"
        stats[key] = {}
        for d, ds in sets.items():
            toks = {r: layer_tokens(model, load(pairs[d][r]))[0].cpu() for r in ("db", "q")}
            plot_pair(d, label, label.split("/")[0].lower().replace("-", ""), pairs[d], toks, npt, step)
            stats[key][d] = layer_stats(model, ds, npt)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()
    plot_stats(stats)
    (RES_DIR / "dinov3_layer_tokens.json").write_text(json.dumps({"pairs": pairs, "n_images": N_STATS, "seed": SEED,
                                                                   "stats": stats}, indent=1))


if __name__ == "__main__":
    main()
