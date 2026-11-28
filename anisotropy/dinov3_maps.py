"""DINOv3 attention and feature maps for the same database / query pairs as anisotropy.attention_maps.

Models: DINOv3 ViT-B/16 and ViT-L/16 (LVD-1689M, the timm mirrors timm/vit_{base,large}_patch16_dinov3.lvd1689m;
Meta's own Hugging Face repos are gated). Input 256 px, so the patch grid is 16 x 16 as for every other model here.
DINOv3 has 4 register tokens besides the CLS token (prefix = 5 tokens). Two views per model, final block:
  attention: CLS -> patch attention, averaged over heads. Taken from the block's own softmax (fused attention is
             switched off and the attention matrix is captured at attn_drop, so the RoPE position encoding is
             included exactly); the share of CLS attention that goes to the registers is reported too.
  features:  the image's final-layer patch tokens projected on the top-3 principal components as RGB. The PCA is
             fitted jointly on the database and query image of each pair, so colours mean the same in both.
Writes results/figures/K_dinov3_{dataset}.png and results/dinov3_maps.json.
Run: python -m anisotropy.dinov3_maps
"""
import json

import matplotlib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg, read_file

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anisotropy.attention_maps import DATASETS, SEEDS, TITLES, stats  # noqa: E402
from anisotropy.data import load_dataset  # noqa: E402
from anisotropy.megaloc_layers import pick_pair, raw_image  # noqa: E402
from anisotropy.rotation import RES_DIR  # noqa: E402

MODELS = [("DINOv3 ViT-B/16", "vit_base_patch16_dinov3.lvd1689m"), ("DINOv3 ViT-L/16", "vit_large_patch16_dinov3.lvd1689m")]
RES, GRID = 256, 16
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)


def load(path):
    img = decode_jpeg(read_file(path), mode=ImageReadMode.RGB).cuda()  # CPU decode, then GPU
    x = F.interpolate(img[None].float(), size=(RES, RES), mode="bilinear", antialias=True, align_corners=False)
    return ((x / 255.0 - MEAN) / STD)


@torch.no_grad()
def run_model(model, x):
    """-> CLS attention to [prefix..., patches] [N] (head-averaged) and final patch tokens [256, D]."""
    blk = model.blocks[-1]
    blk.attn.fused_attn = False
    box = {}
    h = blk.attn.attn_drop.register_forward_hook(lambda m, i, o: box.update(a=o))
    try:
        tok = model.forward_features(x)  # [1, 5 + 256, D], final norm applied
    finally:
        h.remove()
    a = box["a"][0, :, 0].float().mean(0)  # [N]: CLS row, averaged over heads
    return a, tok[0, model.num_prefix_tokens:].float()


def pca_rgb_pair(za, zb):
    z = torch.cat([za, zb])
    mu = z.mean(0)
    _, _, v = torch.linalg.svd(z - mu, full_matrices=False)
    y = (z - mu) @ v[:3].T
    lo, hi = y.quantile(0.01, dim=0), y.quantile(0.99, dim=0)
    y = ((y - lo) / (hi - lo + 1e-8)).clamp(0, 1)
    return y[:len(za)].reshape(GRID, GRID, 3).cpu().numpy(), y[len(za):].reshape(GRID, GRID, 3).cpu().numpy()


def main():
    pairs = {d: [] for d in DATASETS}
    for d in DATASETS:
        ds = load_dataset(d)
        for s in SEEDS:
            di, qi, dist = pick_pair(ds, seed=s)
            pairs[d].append({"db": ds.db.paths[di], "q": ds.q.paths[qi], "dist_m": dist})
    att, rgb, out = {}, {}, {}
    for mi, (label, name) in enumerate(MODELS):
        model = timm.create_model(name, pretrained=True).cuda().eval()
        npt = model.num_prefix_tokens
        for d in DATASETS:
            for pi, pr in enumerate(pairs[d]):
                toks = {}
                for role in ("db", "q"):
                    a, toks[role] = run_model(model, load(pr[role]))
                    patch = a[npt:]
                    att[(d, pi, role, mi)] = patch.reshape(GRID, GRID).cpu().numpy()
                    s = stats(patch)
                    s["register_share"] = float(a[1:npt].sum())
                    s["cls_self"] = float(a[0])
                    out.setdefault(d, {}).setdefault(f"pair{pi}_{role}", {})[label] = s
                rgb[(d, pi, "db", mi)], rgb[(d, pi, "q", mi)] = pca_rgb_pair(toks["db"], toks["q"])
        del model
        torch.cuda.empty_cache()
    fig_dir = RES_DIR / "figures"
    for d in DATASETS:
        rows = [(pi, role) for pi in range(len(SEEDS)) for role in ("db", "q")]
        ncol = 1 + 2 * len(MODELS)
        fig, axs = plt.subplots(len(rows), ncol, figsize=(2.3 * ncol, 2.35 * len(rows)))
        for r, (pi, role) in enumerate(rows):
            img = raw_image(pairs[d][pi][role])
            axs[r, 0].imshow(img)
            name = {"db": "database", "q": "query"}[role]
            if d == "nordland":
                name += " (summer)" if role == "db" else " (winter)"
            axs[r, 0].set_ylabel(f"pair {pi + 1} · {name}" + (f"\n{pairs[d][pi]['dist_m']:.1f} m apart" if role == "q" else ""), fontsize=8.5)
            for mi, (label, _) in enumerate(MODELS):
                a = att[(d, pi, role, mi)]
                up = F.interpolate(torch.from_numpy(a)[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
                ax = axs[r, 1 + 2 * mi]
                ax.imshow(img)
                ax.imshow(up, cmap="inferno", alpha=0.62, vmin=0, vmax=np.percentile(a, 99))
                st = out[d][f"pair{pi}_{role}"][label]
                ax.text(3, 220, f"top patch {100 * st['max_share']:.0f}% · regs {100 * st['register_share']:.0f}%", color="white",
                        fontsize=6.8, bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5, "edgecolor": "none"})
                axs[r, 2 + 2 * mi].imshow(rgb[(d, pi, role, mi)], interpolation="nearest")
                if r == 0:
                    ax.set_title(f"{label}\nCLS attention", fontsize=9)
                    axs[r, 2 + 2 * mi].set_title(f"{label}\npatch features, PCA → RGB", fontsize=9)
        axs[0, 0].set_title("image", fontsize=9)
        for ax in axs.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{TITLES[d]}: DINOv3 final layer, database / query pairs (PCA fitted jointly per pair)", x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / f"K_dinov3_{d}.png", dpi=130, facecolor="#fcfcfb")
        plt.close(fig)
        print("wrote", fig_dir / f"K_dinov3_{d}.png")
    (RES_DIR / "dinov3_maps.json").write_text(json.dumps({"pairs": pairs, "stats": out}, indent=1))


if __name__ == "__main__":
    main()
