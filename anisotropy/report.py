"""Figures + results/results.md from results/*.json (run after analysis.py and rotation.py)."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anisotropy.rotation import RES_DIR  # noqa: E402

FIG = RES_DIR / "figures"
DATASETS = ["st_lucia", "nordland", "eynsham"]
# Fixed categorical order (reference palette slots 1-5): colour = model family, dash = variant.
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
YELLOW, MAGENTA = "#eda100", "#e87ba4"  # slots 4-5: the ViT-S/8 trained here
VIOLET = "#6250d6"  # slot 6: SALAD (DINOv2-B fine-tuned for VPR)
GREEN = "#008300"  # slot 7: MegaLoc (SALAD-style, trained on several VPR datasets)
RED = "#ec4647"  # slot 8 (reference palette): DINOv3 ViT-B/16 and ViT-L/16
STYLE = {
    "DINOv2-CLS": (BLUE, "-"), "DINOv2-GeM": (BLUE, "--"), "DINOv2-mean": (BLUE, ":"),
    "AnyLoc-VLAD": (ORANGE, "-"), "AnyLoc-L31-GeM": (ORANGE, "--"), "AnyLoc-L31-mean": (ORANGE, ":"),
    "DINOv2-L31-vCLS": (BLUE, "-."), "DINOv2-L31-CLS": (BLUE, (0, (3, 1, 1, 1))),
    "IJEPA-mean": (AQUA, "-"), "IJEPA-GeM": (AQUA, "--"),
    "LeJEPA-CLS": (YELLOW, "-"), "LeJEPA-mean": (YELLOW, ":"), "VISReg-CLS": (MAGENTA, "-"), "VISReg-mean": (MAGENTA, ":"),
    "LeJEPA-proj": (YELLOW, "--"), "VISReg-proj": (MAGENTA, "--"),  # 128-d projector output (dashed)
    # same models after 300 epochs: same hue, dash-dot (CLS) / loose dots (mean)
    "LeJEPA300-CLS": (YELLOW, "-."), "LeJEPA300-mean": (YELLOW, (0, (1, 3))),
    "VISReg300-CLS": (MAGENTA, "-."), "VISReg300-mean": (MAGENTA, (0, (1, 3))),
    "SALAD": (VIOLET, "-"), "SALAD-global": (VIOLET, ":"), "SALAD-clusters": (VIOLET, "--"),
    "SALAD-CLS": (VIOLET, "-."),
    "MegaLoc": (GREEN, "-"), "MegaLoc-pre": (GREEN, "--"), "MegaLoc-CLS": (GREEN, "-."),
    # plain DINOv2-B/14 (SALAD's starting point): DINOv2 blue, long dashes
    "DINOv2B-CLS": (BLUE, (0, (8, 2))), "DINOv2B-mean": (BLUE, (0, (8, 2, 1, 2))),
    # DINOv3: red; ViT-B solid family of dashes, ViT-L the long-dash family
    "DINOv3B-CLS": (RED, "-"), "DINOv3B-mean": (RED, ":"), "DINOv3B-GeM": (RED, "--"), "DINOv3B-CLS+mean": (RED, "-."),
    "DINOv3B-reg": (RED, (0, (1, 3))),
    "DINOv3L-CLS": (RED, (0, (8, 2))), "DINOv3L-mean": (RED, (0, (8, 2, 1, 2))), "DINOv3L-GeM": (RED, (0, (12, 3))),
    "DINOv3L-CLS+mean": (RED, (0, (8, 2, 1, 2, 1, 2))), "DINOv3L-reg": (RED, (0, (2, 4))),
    # H+/16 and 7B/16: same hue, the dense-dot / dash-dot-dot families
    **{f"DINOv3{v}-{n}": (RED, ls) for v, base in (("H", (0, (4, 1))), ("7B", (0, (6, 1, 1, 1, 1, 1))))
       for n, ls in (("CLS", base), ("mean", (0, (1, 1))), ("GeM", (0, (3, 1, 1, 1))), ("CLS+mean", (0, (5, 1, 1, 1))),
                     ("reg", (0, (1, 2))))},
}
ROT_KEYS = {"dinov2g": {"cls": "DINOv2-CLS", "gem": "DINOv2-GeM", "anyloc": "AnyLoc-VLAD"},
            "ijepa": {"mean": "IJEPA-mean", "gem": "IJEPA-GeM"},
            "lejepa": {"cls": "LeJEPA-CLS", "mean": "LeJEPA-mean"},
            "visreg": {"cls": "VISReg-CLS", "mean": "VISReg-mean"},
            "lejepa_proj": {"cls": "LeJEPA-proj"}, "visreg_proj": {"cls": "VISReg-proj"},
            "lejepa_ep300": {"cls": "LeJEPA300-CLS", "mean": "LeJEPA300-mean"},
            "visreg_ep300": {"cls": "VISReg300-CLS", "mean": "VISReg300-mean"},
            "salad": {"salad": "SALAD", "salad_glob": "SALAD-global", "salad_clu": "SALAD-clusters", "cls": "SALAD-CLS"},
            "megaloc": {"megaloc": "MegaLoc", "megaloc_pre": "MegaLoc-pre", "cls": "MegaLoc-CLS"},
            "dinov2b": {"cls": "DINOv2B-CLS", "mean": "DINOv2B-mean"}}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "text.color": "#0b0b0b", "axes.grid": True, "grid.color": "#e7e6e1", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10,
    "legend.frameon": False,
})


def load(name):
    return json.loads((RES_DIR / name).read_text())


def fig_spectra(spectra):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, d in zip(axs, DATASETS):
        for name, (c, ls) in STYLE.items():
            if f"{d}/{name}" not in spectra:
                continue
            ev = spectra[f"{d}/{name}"]
            p = ev / ev.sum()
            ax.loglog(np.arange(1, len(p) + 1)[: 2000], p[:2000], color=c, ls=ls, label=name)
        ax.set_title(d.replace("_", " ").title(), loc="left")
        ax.set_xlabel("principal component rank")
        ax.set_ylim(1e-7, 1)  # below this is float round-off
    axs[0].set_ylabel("fraction of variance")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="center right", fontsize=8)
    fig.suptitle("Eigen-spectra of global descriptors (steeper = more anisotropic)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 0.87, 1))
    fig.savefig(FIG / "A_spectra.png", dpi=160)
    plt.close(fig)


def fig_rotation(rot):
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 7), sharex=True)
    for col, d in enumerate(["st_lucia", "nordland"]):
        for m, keys in ROT_KEYS.items():
            r = rot[(d, m)]
            for k, name in keys.items():
                c, ls = STYLE[name]
                axs[0, col].plot(r["angles"], r["self_cos_norm"][k], color=c, ls=ls, marker="o", ms=4, label=name)
                axs[1, col].plot(r["angles"], [x["1"] for x in r["recall"][k]], color=c, ls=ls, marker="o", ms=4)
        axs[0, col].set_title(d.replace("_", " ").title(), loc="left")
        axs[0, col].axhline(0, color=GRAY, lw=1)
        axs[1, col].set_xlabel("in-plane rotation of query (deg)")
        axs[1, col].set_xticks(r["angles"])
    axs[0, 0].set_ylabel("normalized self-similarity\n(cos - cos_rand) / (1 - cos_rand)")
    axs[1, 0].set_ylabel("Recall@1 (%)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="center right", fontsize=8)
    fig.suptitle("Rotation invariance (1 = invariant, 0 = as similar as an unrelated place)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 0.85, 1))
    fig.savefig(FIG / "D_rotation.png", dpi=160)
    plt.close(fig)


def fig_yaw(yaw):
    names, vals = [], []
    for m, keys in ROT_KEYS.items():
        for k, name in keys.items():
            names.append(name)
            vals.append([yaw[m]["recall"][k][s]["1"] for s in ("0", "72", "144")])
    vals = np.array(vals)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.26
    shades = ["#2a78d6", "#6da7ec", "#b7d3f6"]  # ordinal one-hue ramp: 0 / 72 / 144 deg
    for s in range(3):
        bars = ax.bar(np.arange(len(names)) + (s - 1) * (w + 0.02), vals[:, s], w, color=shades[s],
                      label=f"{[0, 72, 144][s]} deg yaw shift")
        ax.bar_label(bars, fmt="%.0f", fontsize=7, color="#52514e", padding=2)
    ax.set_xticks(np.arange(len(names)), names, rotation=30, ha="right")
    ax.set_ylabel("Recall@1 (%)")
    ax.legend(fontsize=8)
    ax.set_title("Eynsham: query camera vs database camera rotated in yaw", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "D_yaw.png", dpi=160)
    plt.close(fig)


def fig_spatial(an, rot):
    rows = [("DINOv2-patch(final)", "dinov2g", "patches"), ("AnyLoc-patch(L31 value)", "dinov2g", "value"),
            ("IJEPA-patch(final)", "ijepa", "patches"), ("LeJEPA-patch(final)", "lejepa", "patches"),
            ("VISReg-patch(final)", "visreg", "patches"), ("LeJEPA300-patch(final)", "lejepa_ep300", "patches"),
            ("VISReg300-patch(final)", "visreg_ep300", "patches"), ("SALAD-patch(final)", "salad", "patches"),
            ("MegaLoc-patch(final)", "megaloc", "patches"), ("DINOv2B-patch(final)", "dinov2b", "patches")]
    rows = [r for r in rows if ("st_lucia", r[1]) in rot and r[0] in an["B_spatial"]]
    fig, axs = plt.subplots(len(rows), 3, figsize=(10, 2.9 * len(rows)), layout="constrained")
    for i, (name, m, tok) in enumerate(rows):
        sp = rot[("st_lucia", m)]["spatial"][tok]
        maps = [("St Lucia, full frame", np.array(an["B_spatial"][name]["st_lucia"]["C"])),
                ("crop, 0 deg", np.array(sp["0"]["C"])), ("crop, rotated 90 deg", np.array(sp["90"]["C"]))]
        for j in range(3):
            ax = axs[i, j]
            ax.grid(False)
            if j >= len(maps):
                ax.axis("off")
                continue
            t, C = maps[j]
            im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1, extent=[-8.5, 8.5, 8.5, -8.5])
            ax.set_title(f"{name.split('(')[0]}: {t}", fontsize=8, loc="left")
            ax.set_xlabel("dx (patches)", fontsize=8)
            ax.set_ylabel("dy", fontsize=8)
    fig.colorbar(im, ax=axs, shrink=0.4, label="mean cosine (centred tokens)")
    fig.suptitle("Patch-token spatial autocorrelation", x=0.01, ha="left")
    fig.savefig(FIG / "B_spatial.png", dpi=160)
    plt.close(fig)


SEG_ROWS = ["raw", "whiten", "whiten_l2"]
SEG_STYLE = {"raw": (BLUE, "-"), "whiten": (ORANGE, "-"), "whiten_l2": (ORANGE, "--"), "whiten512": (ORANGE, ":")}


def fig_segmentation(seg):
    """Cross-eval mIoU heatmap (head trained on row, fed column) + train-loss curves of the chosen heads."""
    M = np.array([[seg["matrix"][h][v]["miou"] for v in SEG_ROWS] for h in SEG_ROWS])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    a0.grid(False)
    im = a0.imshow(M, cmap="Blues", vmin=0, vmax=max(M.max(), 1))
    for i in range(3):
        for j in range(3):
            a0.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=11,
                    color="#fcfcfb" if M[i, j] > 0.6 * M.max() else "#0b0b0b")
    a0.set_xticks(range(3), SEG_ROWS)
    a0.set_yticks(range(3), SEG_ROWS)
    a0.set_xlabel("input fed at test time")
    a0.set_ylabel("head trained on")
    a0.set_title("ADE20K val mIoU (%)", loc="left")
    fig.colorbar(im, ax=a0, shrink=0.8)
    ends = {}
    for v, (c, ls) in SEG_STYLE.items():
        y = seg["train_loss"][f"{v}@{seg['best_lr'][v]:g}"]
        x = np.arange(1, len(y) + 1)
        a1.plot(x, y, color=c, ls=ls, marker="o", ms=4, label=f"{v} (lr {seg['best_lr'][v]:g})")
        ends[v] = y[-1]
    gap = 0.05 * (a1.get_ylim()[1] - a1.get_ylim()[0])  # push apart end labels that would collide
    prev = -np.inf
    for v in sorted(ends, key=ends.get):
        prev = max(ends[v], prev + gap)
        a1.annotate(v, (x[-1], prev), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8,
                    color="#52514e")
    a1.set_xlabel("epoch")
    a1.set_ylabel("train cross-entropy")
    a1.set_xlim(0.7, len(y) + 1.2)
    a1.legend(fontsize=8)
    a1.set_title("Training loss of the selected heads", loc="left")
    fig.suptitle("Linear segmentation probe on DINOv2-G patch tokens: raw vs whitened", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "E_segmentation.png", dpi=160)
    plt.close(fig)


MATCH_FAMILY = {"raw": BLUE, "global": ORANGE, "pair": AQUA}


def best_pair_delta(res, kind):
    """Shrinkage for pair_{kind} chosen by homography accuracy @10px over all pairs (stated in the caption)."""
    ds = sorted({k.split("@")[1].split("_")[0] for k in res if k.startswith("pair@")}, key=float)
    return max(ds, key=lambda d: res[f"pair@{d}_{kind}"]["all"]["h_acc"]["10"])


def fig_matching(m):
    res = m["results"]
    de, dl = best_pair_delta(res, "whiten"), best_pair_delta(res, "whiten_l2")
    lines = [("grid_oracle", "grid oracle", GRAY, ":"), ("superpoint_lightglue", "SuperPoint+LightGlue", "#0b0b0b", "-"),
             ("raw", "raw (cos)", BLUE, "-"), ("global_whiten", "global whiten (euc)", ORANGE, "-"),
             ("global_whiten_l2", "global whiten+L2 (cos)", ORANGE, "--"),
             (f"pair@{de}_whiten", f"pair whiten δ={de} (euc)", AQUA, "-"),
             (f"pair@{dl}_whiten_l2", f"pair whiten+L2 δ={dl} (cos)", AQUA, "--")]
    ts = m["mma_thresholds_res_px"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, split, title in ((axs[0], "i", "Illumination"), (axs[1], "v", "Viewpoint")):
        for key, label, c, ls in lines:
            ax.plot(ts, [res[key][split]["mma"][f"{t:g}"] for t in ts], color=c, ls=ls, marker="o", ms=4, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ts, [f"{t:g}" for t in ts])
        ax.set_xlabel("threshold (px at 448², 14 = one patch)")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{title}: MMA", loc="left")
    axs[0].set_ylabel("mean matching accuracy")
    axs[1].legend(fontsize=7.5, loc="lower right")
    names = [k for k in res if k != "grid_oracle"]
    vals = [res[k]["all"]["n_correct"]["14"] for k in names]
    cols = ["#0b0b0b" if k == "superpoint_lightglue" else MATCH_FAMILY[k.split("_")[0].split("@")[0]] for k in names]
    y = np.arange(len(names))[::-1]
    bars = axs[2].barh(y, vals, color=cols, height=0.7)
    axs[2].bar_label(bars, fmt="%.0f", fontsize=7, color="#52514e", padding=2)
    axs[2].set_yticks(y, names, fontsize=8)
    axs[2].set_xlabel("correct matches per pair (≤ 14 px)")
    axs[2].set_title("Correct matches (recall side)", loc="left")
    axs[2].grid(axis="y", visible=False)
    axs[2].set_axisbelow(True)
    fig.suptitle("HPatches, DINOv2-G patch tokens, mutual-NN matching: raw vs whitened", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "F_matching.png", dpi=160)
    plt.close(fig)


def table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def f(x, n=3):
    return f"{x:.{n}f}"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    an = load("analysis.json")
    spectra = dict(np.load(RES_DIR / "spectra.npz"))
    for m in [m for m in ROT_KEYS if not (RES_DIR / f"yaw_{m}.json").exists()]:
        del ROT_KEYS[m]  # model not evaluated yet
    rot = {(d, m): load(f"rotation_{d}_{m}.json") for d in ["st_lucia", "nordland"] for m in ROT_KEYS}
    yaw = {m: load(f"yaw_{m}.json") for m in ROT_KEYS}
    fig_spectra(spectra)
    fig_rotation(rot)
    fig_yaw(yaw)
    fig_spatial(an, rot)

    md = ["# Results: anisotropy & rotation invariance (DINOv2-G vs AnyLoc vs I-JEPA-H vs LeJEPA / VISReg ViT-S)\n"]
    md.append("## A. Global-descriptor anisotropy\n")
    md.append("mean_cos = mean cosine of random pairs >100 m apart (0 = isotropic). "
              "IsoScore@1024 after a shared random projection to 1024-d (1 = isotropic). "
              "eff_rank = exp(spectral entropy).\n")
    au = load("align_unif.json") if (RES_DIR / "align_unif.json").exists() else {"global": {}, "patch": {}}
    hdr = ["descriptor", "dataset", "dim", "mean_cos", "‖mean‖", "var top1", "var top10", "eff_rank", "IsoScore", "IsoScore@1024",
           "align ↓", "rel. align ↓", "unif ↓", "unif gap ↓"]
    rows = []
    for name, per in an["A_global"].items():
        for d, r in per.items():
            u = au["global"].get(name, {}).get(d, {}).get("raw")
            rows.append([name, d, r["dim"], f(r["mean_cos"]), f(r["mean_norm"]), f(r["var_top1"]), f(r["var_top10"]),
                         f(r["eff_rank"], 1), f(r["isoscore"]), f(r["isoscore@1024"])]
                        + ([f(u["alignment"]), f(u["alignment_rel"]), f(u["uniformity"]), f(u["uniformity_gap"])]
                           if u else ["–"] * 4))
    for dim, per in an["A_gaussian"].items():
        for d, r in per.items():
            rows.append([f"Gaussian ref ({dim}-d)", d, r["dim"], f(r["mean_cos"]), f(r["mean_norm"]), f(r["var_top1"]),
                         f(r["var_top10"]), f(r["eff_rank"], 1), f(r["isoscore"]), f(r["isoscore@1024"])])
    md.append(table(hdr, rows))
    md.append("\n### Patch-token anisotropy (20k random tokens)\n")
    rows = [[name, d, f(r["mean_cos"]), f(r["mean_norm"]), f(r["var_top1"]), f(r["eff_rank"], 1), f(r["isoscore@1024"])]
            + ([f(u["uniformity"]), f(u["uniformity_gap"])] if (u := au["patch"].get(name, {}).get(d)) else ["–"] * 2)
            for name, per in an["A_patch"].items() for d, r in per.items()]
    md.append(table(["tokens", "dataset", "mean_cos", "‖mean‖", "var top1", "eff_rank", "IsoScore@1024", "unif ↓", "unif gap ↓"], rows))
    md.append("\n![spectra](figures/A_spectra.png)\n")

    md.append("\n## B. Spatial anisotropy of the patch grid\n")
    md.append("Mean cosine between (centred) tokens at offsets 1–6 along each direction; h/v > 1 = features "
              "vary more slowly horizontally.\n")
    rows = [[name, d, f(r["horiz"]), f(r["vert"]), f(r["diag45"]), f(r["diag135"]), f(r["h_over_v"], 2)]
            for name, per in an["B_spatial"].items() for d, r in per.items()]
    tok_name = {("dinov2g", "patches"): "DINOv2-patch(final)", ("dinov2g", "value"): "AnyLoc-patch(L31 value)",
                ("ijepa", "patches"): "IJEPA-patch(final)", ("lejepa", "patches"): "LeJEPA-patch(final)",
                ("visreg", "patches"): "VISReg-patch(final)", ("lejepa_ep300", "patches"): "LeJEPA300-patch(final)",
                ("visreg_ep300", "patches"): "VISReg300-patch(final)", ("salad", "patches"): "SALAD-patch(final)",
                ("dinov2b", "patches"): "DINOv2B-patch(final)", ("megaloc", "patches"): "MegaLoc-patch(final)"}
    for (d, m), r in rot.items():
        for tok, per in r["spatial"].items():
            if (m, tok) not in tok_name:  # *_proj models share the backbone's patch tokens: already listed
                continue
            for a in ("0", "90"):
                s = per[a]
                rows.append([f"{tok_name[(m, tok)]} crop rot{a}", d, f(s["horiz"]), f(s["vert"]), f(s["diag45"]),
                             f(s["diag135"]), f(s["h_over_v"], 2)])
    md.append(table(["tokens", "dataset", "horiz", "vert", "45°", "135°", "h/v"], rows))
    md.append("\n![spatial](figures/B_spatial.png)\n")

    md.append("\n## C. Does removing anisotropy help retrieval? (Recall@1)\n")
    modes = ["raw", "center", "whiten", "whiten-1024", "whiten-512"]
    rows = []
    for name, per in an["C_retrieval"].items():
        for d, r in per.items():
            rows.append([name, d] + [f(r[mm]["1"], 1) if mm in r else "–" for mm in modes])
    md.append(table(["descriptor", "dataset"] + modes, rows))
    if au["global"]:
        md.append("\n### Alignment & uniformity vs retrieval (Wang & Isola 2020; raw → PCA-whitened, lower is better)\n")
        rows = []
        for name, per in au["global"].items():
            for d, v in per.items():
                r, w = v["raw"], v["whiten"]
                rows.append([name, d, r["dim"]] + [f"{f(r[k])} → {f(w[k])}" for k in ("alignment", "alignment_rel", "uniformity", "uniformity_gap")]
                            + [f"{f(r[k], 1)} → {f(w[k], 1)}" for k in ("R@1", "R@5", "R@10")])
        md.append("relative alignment = alignment / mean squared distance of random pairs (< 1: true matches are closer "
                  "than random pairs).\n")
        md.append(table(["descriptor", "dataset", "dim", "alignment", "relative alignment", "uniformity", "uniformity gap",
                         "R@1", "R@5", "R@10"], rows))
        md.append("\n![alignment vs uniformity](figures/H_align_unif.png)\n\n![bars](figures/H_bars.png)\n\n"
                  "![correlations](figures/H_corr.png)\n")

    md.append("\n## D. Rotation invariance\n### In-plane rotation (normalized self-similarity / R@1)\n")
    angles = rot[("st_lucia", "dinov2g")]["angles"]
    rows = []
    for (d, m), r in rot.items():
        for k, name in ROT_KEYS[m].items():
            rows.append([name, d] + [f"{c:.2f} / {x['1']:.0f}" for c, x in zip(r["self_cos_norm"][k], r["recall"][k])])
    md.append(table(["descriptor", "dataset"] + [f"{a}°" for a in angles], rows))
    md.append("\n![rotation](figures/D_rotation.png)\n")
    md.append("\n### Real yaw (Eynsham, 5 cameras ≈72° apart)\n")
    rows = []
    for m, keys in ROT_KEYS.items():
        for k, name in keys.items():
            y = yaw[m]
            rows.append([name] + [f(y["recall"][k][s]["1"], 1) for s in ("0", "72", "144")]
                        + [f(y["same_pano_cos_norm"][k].get(s, float("nan")), 2) for s in ("72", "144")])
    md.append(table(["descriptor", "R@1 0°", "R@1 72°", "R@1 144°", "same-pano norm-cos 72°", "same-pano norm-cos 144°"], rows))
    md.append("\n![yaw](figures/D_yaw.png)\n")
    seg_path = RES_DIR / "segmentation_dinov2g.json"
    if seg_path.exists():
        seg = load(seg_path.name)
        fig_segmentation(seg)
        c = seg["config"]
        md.append("\n## E. Does whitening destroy semantic information? (linear segmentation probe)\n")
        md.append(f"Frozen DINOv2-G final patch tokens at {c['res']}x{c['res']} (squash), ADE20K "
                  f"({seg['n_train']} train / {seg['n_val']} val, 150 classes). One linear 1x1 head (no BN) per "
                  f"input transform, {c['epochs']} epochs, best lr per transform from a small grid. Whitening "
                  f"(ZCA form, rank {seg['whiten_rank']}: LayerNorm tokens span one dim less) is fitted on "
                  f"{c['whiten_images']}x{c['whiten_per_image']} train tokens. mIoU at the {c['res']}^2 label "
                  "grid, not original resolution. Diagonal = information kept; off-diagonal = train/test "
                  "mismatch.\n")
        rows = [[f"{h} (lr {seg['best_lr'][h]:g})"] + [f(seg["matrix"][h][v]["miou"], 1) for v in SEG_ROWS]
                + [f(seg["matrix"][h][h]["acc"], 1)] for h in SEG_ROWS]
        md.append(table(["head trained on \\ test input"] + SEG_ROWS + ["pixel acc (own input)"], rows))
        w5 = seg["matrix"]["whiten512"]["whiten512"]
        md.append(f"\nwhiten512 (PCA-whitened, top 512 dims, lr {seg['best_lr']['whiten512']:g}): "
                  f"{f(w5['miou'], 1)} mIoU / {f(w5['acc'], 1)} pixel acc on its own input.\n")
        md.append("\n![segmentation](figures/E_segmentation.png)\n")
    match_path = RES_DIR / "matching_hpatches.json"
    if match_path.exists():
        mt = load(match_path.name)
        fig_matching(mt)
        c, res = mt["config"], mt["results"]
        md.append("\n## F. Does whitening help correspondence matching? (HPatches, mutual NN)\n")
        md.append(f"DINOv2-G final patch tokens at {c['res']}² (one keypoint per patch centre), {mt['n_sequences']} "
                  "sequences (D2-Net split), 5 pairs each, mutual nearest neighbour, no ratio test. *global*: μ, W "
                  f"fitted on {c['global_per_image']} tokens from every HPatches image (rank {mt['global_whiten_rank']}). "
                  "*pair*: fitted on the pair's own 2×1024 tokens with shrinkage W = P(Λ + δ·mean λ)^-½. euc = "
                  "Euclidean in whitened space (Mahalanobis); cos = after L2-normalization. MMA thresholds are px in "
                  "the 448² frame of image 2 (14 = one patch). H acc = fraction of pairs whose MAGSAC homography "
                  "has mean corner error below t px (original resolution); RANSAC threshold is half a patch for "
                  "DINO, 3 px for SuperPoint+LightGlue. Grid oracle = best possible patch-level matcher. "
                  f"Figure uses each pair variant's best δ by H<10 (euc δ={best_pair_delta(res, 'whiten')}, "
                  f"L2 δ={best_pair_delta(res, 'whiten_l2')}).\n")
        hdr = ["variant", "MMA@7 i", "MMA@7 v", "MMA@14 i", "MMA@14 v", "#matches", "#correct@14", "H<10 i", "H<10 v", "H<10", "H<20"]
        rows = []
        for k, r in res.items():
            al = r["all"]
            h = ["–"] * 4 if k == "grid_oracle" else [f(r["i"]["h_acc"]["10"], 2), f(r["v"]["h_acc"]["10"], 2)] + [
                f(al["h_acc"][t], 2) for t in ("10", "20")]
            rows.append([k, f(r["i"]["mma"]["7"]), f(r["v"]["mma"]["7"]), f(r["i"]["mma"]["14"]),
                         f(r["v"]["mma"]["14"]), f(al["n_matches"], 0), f(al["n_correct"]["14"], 0)] + h)
        md.append(table(hdr, rows))
        md.append("\n![matching](figures/F_matching.png)\n")
    (RES_DIR / "results.md").write_text("\n".join(md))
    print("wrote", RES_DIR / "results.md")


if __name__ == "__main__":
    main()
