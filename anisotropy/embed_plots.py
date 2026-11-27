"""PCA and t-SNE views of each model's global descriptors, one figure per dataset.

Rows = descriptors (one per model). Columns:
  PCA (PC1 vs PC2) coloured by position along the route,
  t-SNE coloured by position along the route,
  t-SNE coloured by database vs query (Nordland: summer vs winter),
  Eynsham only: t-SNE coloured by camera (5 crops ~72 deg apart).
Descriptors are L2-normalized (the geometry retrieval uses). The same random 1500 database +
1500 query images are used for every model. t-SNE runs on the top-50 PCs (perplexity 30, PCA init).
Embeddings are cached in results/embeddings.npz; figures go to results/figures/G_embed_{dataset}.png.
--3d additionally computes 3-component PCA and 3-D t-SNE and exports results/embed3d.json (points rounded
to 3 decimals, plus per-image route position / split / camera) for the interactive page.
CPU only (reads cached features), so it can run while the GPU trains.
"""
import json
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from anisotropy.data import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEAT_DIR, RES_DIR = ROOT / "features", ROOT / "results"
FIG = RES_DIR / "figures"
CACHE = RES_DIR / "embeddings.npz"
DATASETS = ["st_lucia", "nordland", "eynsham"]
DESCRIPTORS = [  # (label, feature file, key)
    ("DINOv2 CLS", "dinov2g", "cls"), ("AnyLoc VLAD", "dinov2g", "anyloc"), ("I-JEPA mean", "ijepa", "mean"),
    ("LeJEPA CLS", "lejepa", "cls"), ("VISReg CLS", "visreg", "cls"),
    ("LeJEPA projector", "lejepa_proj", "cls"), ("VISReg projector", "visreg_proj", "cls"),
    ("LeJEPA CLS, 300 ep", "lejepa_ep300", "cls"), ("VISReg CLS, 300 ep", "visreg_ep300", "cls"),
    ("SALAD", "salad", "salad"), ("MegaLoc", "megaloc", "megaloc"), ("DINOv2-B CLS", "dinov2b", "cls"),
]
N_PER_SPLIT = 1500
SEQ = LinearSegmentedColormap.from_list("route", ["#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DB_C, Q_C = "#2a78d6", "#eb6834"
CAM_C = ["#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300"]  # slots 3-7: no clash with db/query
SPLIT_NAMES = {"nordland": ("database (summer)", "query (winter)")}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e", "text.color": "#0b0b0b",
    "font.size": 9, "legend.frameon": False,
})


def route_position(ds):
    """Position along the database drive in [0, 1] (time order); queries take their nearest db image's."""
    if ds.name == "nordland":
        key = ds.db.utm[:, 1]                                       # frame position along the line
    elif ds.name == "st_lucia":
        key = np.array([int(p.split("_")[-1]) for p in ds.db.pano])  # frame counter of the drive
    else:
        key = np.array([int(p) for p in ds.db.pano])                 # panorama id (time order)
    r = np.argsort(np.argsort(key, kind="stable"), kind="stable")
    pos_db = r / max(1, len(r) - 1)
    d = torch.cdist(torch.from_numpy(ds.q.utm), torch.from_numpy(ds.db.utm))
    return pos_db, pos_db[d.argmin(1).numpy()]


def sample(ds, seed=0):
    g = np.random.default_rng(seed)
    nd, nq = len(ds.db.paths), len(ds.q.paths)
    return (np.sort(g.choice(nd, min(N_PER_SPLIT, nd), replace=False)),
            np.sort(g.choice(nq, min(N_PER_SPLIT, nq), replace=False)))


def embed(X, seed=0, dims=2, tsne=True):
    """X [n, D] -> (top-`dims` PCs [n,dims], their variance ratios, t-SNE [n,dims] or None)."""
    X = F.normalize(X.float(), dim=-1)
    Xc = X - X.mean(0, keepdim=True)
    total = Xc.pow(2).sum()
    U, S, V = torch.pca_lowrank(Xc, q=min(50, *Xc.shape), center=False, niter=4)
    pcs = (Xc @ V).numpy()
    var = (S[:dims] ** 2 / total).numpy()
    ts = TSNE(dims, perplexity=30, init="pca", random_state=seed, max_iter=1000).fit_transform(pcs) if tsne else None
    return pcs[:, :dims], var, ts


def compute(force=False, dims=2, tsne=True):
    sfx = "" if dims == 2 else str(dims)
    cache = dict(np.load(CACHE)) if CACHE.exists() and not force else {}
    for d in DATASETS:
        ds = load_dataset(d)
        di, qi = sample(ds)
        blobs = {}
        for _, m, k in DESCRIPTORS:
            if f"{d}/{m}/{k}/{'tsne' if tsne else 'pca'}{sfx}" in cache or not (FEAT_DIR / f"{d}_{m}.pt").exists():
                continue
            if m not in blobs:
                blobs[m] = torch.load(FEAT_DIR / f"{d}_{m}.pt", mmap=True)
            G, n = blobs[m]["globals"][k], blobs[m]["n_db"]
            X = torch.cat([G[torch.from_numpy(di)], G[n + torch.from_numpy(qi)]])
            pca, var, ts = embed(X, dims=dims, tsne=tsne)
            for name, v in (("pca", pca), ("var", var), ("tsne", ts)):
                if v is not None:
                    cache[f"{d}/{m}/{k}/{name}{sfx}"] = v
            print("embedded", d, m, k, f"{dims}-D, PC var", np.round(var, 3), flush=True)
            np.savez(CACHE, **cache)
    return cache


def figure(d, cache):
    ds = load_dataset(d)
    di, qi = sample(ds)
    pos_db, pos_q = route_position(ds)
    pos = np.concatenate([pos_db[di], pos_q[qi]])
    split = np.r_[np.zeros(len(di)), np.ones(len(qi))]
    cam = np.concatenate([ds.db.tile[di], ds.q.tile[qi]]) if d == "eynsham" else None
    order = np.random.default_rng(1).permutation(len(pos))  # no split/camera drawn entirely on top
    rows = [(lab, m, k) for lab, m, k in DESCRIPTORS if f"{d}/{m}/{k}/tsne" in cache]
    cols = ["PCA · route position", "t-SNE · route position", "t-SNE · database vs query"]
    if cam is not None:
        cols.append("t-SNE · camera")
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(3.1 * len(cols), 2.9 * len(rows)),
                            layout="constrained", squeeze=False)
    sc_route = None
    for i, (lab, m, k) in enumerate(rows):
        pca, var, ts = (cache[f"{d}/{m}/{k}/{x}"] for x in ("pca", "var", "tsne"))
        for j, col in enumerate(cols):
            ax = axs[i, j]
            Y = pca if j == 0 else ts
            if j < 2:
                sc_route = ax.scatter(Y[order, 0], Y[order, 1], c=pos[order], cmap=SEQ, vmin=0, vmax=1,
                                      s=3, linewidths=0, alpha=0.8, rasterized=True)
            elif j == 2:
                ax.scatter(Y[order, 0], Y[order, 1], c=np.where(split[order] == 0, DB_C, Q_C), s=3,
                           linewidths=0, alpha=0.6, rasterized=True)
            else:
                ax.scatter(Y[order, 0], Y[order, 1], c=[CAM_C[t] for t in cam[order]], s=3,
                           linewidths=0, alpha=0.6, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_xlabel(f"PC1 ({100 * var[0]:.0f}% var)", fontsize=8)
                ax.set_ylabel(f"{lab}\n\nPC2 ({100 * var[1]:.0f}% var)", fontsize=8)
            if i == 0:
                ax.set_title(col, loc="left", fontsize=9)
    fig.colorbar(sc_route, ax=axs[:, :2], location="bottom", shrink=0.5, aspect=40,
                 label="position along the route (start → end; queries take their nearest database image's)")
    names = SPLIT_NAMES.get(d, ("database", "query"))
    handles = [Line2D([], [], ls="", marker="o", color=DB_C, label=names[0]),
               Line2D([], [], ls="", marker="o", color=Q_C, label=names[1])]
    if cam is not None:
        handles += [Line2D([], [], ls="", marker="o", color=CAM_C[t], label=f"camera {t} (~{72 * t}°)")
                    for t in range(5)]
    fig.legend(handles=handles, loc="outside lower right", ncol=len(handles), fontsize=8)
    title = {"st_lucia": "St Lucia", "nordland": "Nordland", "eynsham": "Eynsham"}[d]
    fig.suptitle(f"{title}: global descriptors in 2-D ({len(di)} database + {len(qi)} query images)",
                 x=0.01, ha="left")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"G_embed_{d}.png", dpi=130)
    plt.close(fig)
    print("wrote", FIG / f"G_embed_{d}.png")


def top1_in_subset(G, n_db, di, qi):
    """Top-1 cosine match of each sampled query among the sampled database images (indices into di)."""
    db = F.normalize(G[torch.from_numpy(di)].float(), dim=-1)
    q = F.normalize(G[n_db + torch.from_numpy(qi)].float(), dim=-1)
    return torch.cat([(q[s:s + 256] @ db.T).argmax(1) for s in range(0, len(q), 256)]).numpy()


def export3d(cache):
    """results/embed3d.json: {dataset: {route, split, camera, gt, models: {label: {pca, var, tsne, nn, ok}}}}.
    Matches are restricted to the plotted images so both ends of a line are drawn: `nn` = each query's top-1
    database image by the model's descriptor (index into the plotted database), `ok` = whether it is a true
    match; `gt` = the geographically nearest true match among the plotted database images (-1 if none)."""
    out = {}
    for d in DATASETS:
        ds = load_dataset(d)
        di, qi = sample(ds)
        pos_db, pos_q = route_position(ds)
        pos = ds.positives()
        local = {int(g): j for j, g in enumerate(di)}
        dist = torch.cdist(torch.from_numpy(ds.q.utm[qi]), torch.from_numpy(ds.db.utm[di])).numpy()
        truth = [{local[g] for g in pos[i] if int(g) in local} for i in qi]
        gt = [min(t, key=lambda j: dist[r, j]) if t else -1 for r, t in enumerate(truth)]
        e = {"route": np.round(np.concatenate([pos_db[di], pos_q[qi]]), 3).tolist(),
             "split": [0] * len(di) + [1] * len(qi),
             "camera": np.concatenate([ds.db.tile[di], ds.q.tile[qi]]).tolist() if d == "eynsham" else None,
             "gt": gt, "models": {}}
        blobs = {}
        for lab, m, k in DESCRIPTORS:
            if f"{d}/{m}/{k}/pca3" not in cache:
                continue
            ts = cache.get(f"{d}/{m}/{k}/tsne3")
            if m not in blobs:
                blobs[m] = torch.load(FEAT_DIR / f"{d}_{m}.pt", mmap=True)
            nn = top1_in_subset(blobs[m]["globals"][k], blobs[m]["n_db"], di, qi)
            e["models"][lab] = {
                "pca": np.round(cache[f"{d}/{m}/{k}/pca3"], 3).tolist(),
                "var": np.round(cache[f"{d}/{m}/{k}/var3"], 4).tolist(),
                "tsne": None if ts is None else np.round(ts, 2).tolist(),
                "nn": nn.tolist(), "ok": [int(int(j) in t) for j, t in zip(nn, truth)]}
            print(d, lab, "top-1 within plotted subset:", round(100 * np.mean(e["models"][lab]["ok"]), 1), "%",
                  flush=True)
        out[d] = e
    path = RES_DIR / "embed3d.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="recompute cached embeddings")
    ap.add_argument("--3d", dest="three", action="store_true", help="also compute 3-D PCA / t-SNE and export JSON")
    ap.add_argument("--export-only", action="store_true", help="only rewrite embed3d.json from the cache")
    a = ap.parse_args()
    if a.export_only:
        export3d(dict(np.load(CACHE)))
        raise SystemExit
    cache = compute(a.force)
    for d in DATASETS:
        figure(d, cache)
    if a.three:  # PCA for every model first (seconds), export, then the slow 3-D t-SNE, export again
        export3d(compute(False, dims=3, tsne=False))
        export3d(compute(False, dims=3))
