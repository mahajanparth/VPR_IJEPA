"""Figures + results/results.md from results/*.json (run after analysis.py and rotation.py)."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from anisotropy.rotation import RES_DIR  # noqa: E402

FIG = RES_DIR / "figures"
DATASETS = ["st_lucia", "nordland", "eynsham"]
# Fixed categorical order (reference palette slots 1-3): colour = model family, dash = variant.
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
STYLE = {
    "DINOv2-CLS": (BLUE, "-"), "DINOv2-GeM": (BLUE, "--"), "DINOv2-mean": (BLUE, ":"),
    "AnyLoc-VLAD": (ORANGE, "-"), "IJEPA-mean": (AQUA, "-"), "IJEPA-GeM": (AQUA, "--"),
}
ROT_KEYS = {"dinov2g": {"cls": "DINOv2-CLS", "gem": "DINOv2-GeM", "anyloc": "AnyLoc-VLAD"},
            "ijepa": {"mean": "IJEPA-mean", "gem": "IJEPA-GeM"}}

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
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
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
    axs[0, 1].legend(fontsize=8)
    fig.suptitle("Rotation invariance (1 = invariant, 0 = as similar as an unrelated place)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "D_rotation.png", dpi=160)
    plt.close(fig)


def fig_yaw(yaw):
    names, vals = [], []
    for m, keys in ROT_KEYS.items():
        for k, name in keys.items():
            names.append(name)
            vals.append([yaw[m]["recall"][k][s]["1"] for s in ("0", "72", "144")])
    vals = np.array(vals)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.26
    shades = ["#2a78d6", "#6da7ec", "#b7d3f6"]  # ordinal one-hue ramp: 0 / 72 / 144 deg
    for s in range(3):
        bars = ax.bar(np.arange(len(names)) + (s - 1) * (w + 0.02), vals[:, s], w, color=shades[s],
                      label=f"{[0, 72, 144][s]} deg yaw shift")
        ax.bar_label(bars, fmt="%.0f", fontsize=7, color="#52514e", padding=2)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylabel("Recall@1 (%)")
    ax.legend(fontsize=8)
    ax.set_title("Eynsham: query camera vs database camera rotated in yaw", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "D_yaw.png", dpi=160)
    plt.close(fig)


def fig_spatial(an, rot):
    rows = [("DINOv2-patch(final)", "dinov2g", "patches"), ("AnyLoc-patch(L31 value)", "dinov2g", "value"),
            ("IJEPA-patch(final)", "ijepa", "patches")]
    fig, axs = plt.subplots(len(rows), 3, figsize=(9, 8.5))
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
    fig.colorbar(im, ax=axs, shrink=0.6, label="mean cosine (centred tokens)")
    fig.suptitle("Patch-token spatial autocorrelation", x=0.01, ha="left")
    fig.savefig(FIG / "B_spatial.png", dpi=160, bbox_inches="tight")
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
    rot = {(d, m): load(f"rotation_{d}_{m}.json") for d in ["st_lucia", "nordland"] for m in ROT_KEYS}
    yaw = {m: load(f"yaw_{m}.json") for m in ROT_KEYS}
    fig_spectra(spectra)
    fig_rotation(rot)
    fig_yaw(yaw)
    fig_spatial(an, rot)

    md = ["# Results: anisotropy & rotation invariance (DINOv2-G vs AnyLoc vs I-JEPA-H)\n"]
    md.append("## A. Global-descriptor anisotropy\n")
    md.append("mean_cos = mean cosine of random pairs >100 m apart (0 = isotropic). "
              "IsoScore@1024 after a shared random projection to 1024-d (1 = isotropic). "
              "eff_rank = exp(spectral entropy).\n")
    hdr = ["descriptor", "dataset", "dim", "mean_cos", "‖mean‖", "var top1", "var top10", "eff_rank", "IsoScore", "IsoScore@1024"]
    rows = []
    for name, per in an["A_global"].items():
        for d, r in per.items():
            rows.append([name, d, r["dim"], f(r["mean_cos"]), f(r["mean_norm"]), f(r["var_top1"]), f(r["var_top10"]),
                         f(r["eff_rank"], 1), f(r["isoscore"]), f(r["isoscore@1024"])])
    for dim, per in an["A_gaussian"].items():
        for d, r in per.items():
            rows.append([f"Gaussian ref ({dim}-d)", d, r["dim"], f(r["mean_cos"]), f(r["mean_norm"]), f(r["var_top1"]),
                         f(r["var_top10"]), f(r["eff_rank"], 1), f(r["isoscore"]), f(r["isoscore@1024"])])
    md.append(table(hdr, rows))
    md.append("\n### Patch-token anisotropy (20k random tokens)\n")
    rows = [[name, d, f(r["mean_cos"]), f(r["mean_norm"]), f(r["var_top1"]), f(r["eff_rank"], 1), f(r["isoscore@1024"])]
            for name, per in an["A_patch"].items() for d, r in per.items()]
    md.append(table(["tokens", "dataset", "mean_cos", "‖mean‖", "var top1", "eff_rank", "IsoScore@1024"], rows))
    md.append("\n![spectra](figures/A_spectra.png)\n")

    md.append("\n## B. Spatial anisotropy of the patch grid\n")
    md.append("Mean cosine between (centred) tokens at offsets 1–6 along each direction; h/v > 1 = features "
              "vary more slowly horizontally.\n")
    rows = [[name, d, f(r["horiz"]), f(r["vert"]), f(r["diag45"]), f(r["diag135"]), f(r["h_over_v"], 2)]
            for name, per in an["B_spatial"].items() for d, r in per.items()]
    tok_name = {("dinov2g", "patches"): "DINOv2-patch(final)", ("dinov2g", "value"): "AnyLoc-patch(L31 value)",
                ("ijepa", "patches"): "IJEPA-patch(final)"}
    for (d, m), r in rot.items():
        for tok, per in r["spatial"].items():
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
    (RES_DIR / "results.md").write_text("\n".join(md))
    print("wrote", RES_DIR / "results.md")


if __name__ == "__main__":
    main()
