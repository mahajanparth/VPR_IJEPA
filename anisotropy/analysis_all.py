"""Experiments A (anisotropy), B (patch-grid spatial anisotropy), C (retrieval vs whitening) on every dataset.

Same descriptors and metrics as analysis.py, made to scale to the large drive datasets:
  * A: datasets with more than N_STATS descriptors use a fixed random subset of N_STATS of them (seeded, the same
    rows for every descriptor). Every dataset analysed so far is smaller, so their numbers are unchanged.
  * C: recall is computed with the database in chunks on the GPU; the whitening is fitted on the database, or on a
    random N_STATS subset of it when it is larger. Recall is reported per query set (svox conditions, sf_xl
    v1/v2/night/occlusion, msls_val 740 vs all queries).
  * one feature file is held in memory at a time (memory-mapped).
Writes results/analysis_all.json (+ spectra_all.npz); results/analysis.json is left alone.

  python -m anisotropy.analysis_all --datasets pitts30k tokyo247 ...      (default: every dataset with features)
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.analysis import GLOBAL_NAMES, MODELS, N_TOKENS, PATCH_NAMES
from anisotropy.data import ALL_DATASETS, SUBSAMPLE, load_dataset
from anisotropy.extract import FEAT_DIR
from anisotropy.metrics import anisotropy_report, directional_stats, gaussian_baseline, spatial_autocorr
from anisotropy.retrieval import KS, fit_whitening
from anisotropy.rotation import FAR_M, RES_DIR

N_STATS = 20_000
DB_CHUNK = 50_000


def _topk(q, db, k, chunk=DB_CHUNK, qchunk=1024):
    """Indices of the k most similar db rows for every q row; db is streamed to the GPU in chunks."""
    best_s = torch.full((len(q), k), -float("inf"))
    best_i = torch.zeros((len(q), k), dtype=torch.long)
    for s in range(0, len(db), chunk):
        d = db[s:s + chunk].cuda()
        d = d.float()
        for i in range(0, len(q), qchunk):
            sim = q[i:i + qchunk].cuda().float() @ d.T
            v, j = sim.topk(min(k, sim.shape[1]), dim=1)
            v = torch.cat([best_s[i:i + qchunk].cuda(), v], 1)
            j = torch.cat([best_i[i:i + qchunk].cuda(), j + s], 1)
            vv, o = v.topk(k, dim=1)
            best_s[i:i + qchunk], best_i[i:i + qchunk] = vv.cpu(), torch.gather(j, 1, o).cpu()
        del d
    return best_i.numpy()


def _recall(top, positives, idx, ks=KS):
    valid = [i for i in idx if len(positives[i])]
    return {k: float(np.mean([np.isin(top[i, :k], positives[i]).any() for i in valid]) * 100) for k in ks}


def _apply(x, mode, mu=None, W=None, chunk=DB_CHUNK, max_fp32_bytes=6e9):
    """Centred / whitened, L2-normalized copy of x [N,D], computed in GPU chunks. Kept in fp32 (exactly as
    retrieval.evaluate) unless that would take more than max_fp32_bytes of RAM, then fp16."""
    if mode == "raw":
        return x
    d_out = x.shape[1] if mode == "center" else W.shape[1]
    dtype = torch.float32 if len(x) * d_out * 4 <= max_fp32_bytes else torch.float16
    out = []
    for s in range(0, len(x), chunk):
        y = x[s:s + chunk].cuda().float() - mu
        out.append(F.normalize(y if mode == "center" else y @ W, dim=-1).to(dtype).cpu())
    return torch.cat(out)


def evaluate_sets(db, q, positives, q_sets, dims=(None, 1024, 512), seed=0):
    """retrieval.evaluate() for each query set; whitening fitted on the database (or an N_STATS subset of it)."""
    k = max(KS)  # db, q stay in their stored dtype (fp16) on the CPU; chunks are cast to fp32 on the GPU
    res = {}

    def run(mode, mu=None, W=None):
        top = _topk(_apply(q, mode, mu, W), _apply(db, mode, mu, W), k)
        for name, idx in q_sets.items():
            res.setdefault(name, {})[mode_name] = _recall(top, positives, idx)

    mode_name = "raw"
    run("raw")
    mu = sum(db[s:s + DB_CHUNK].cuda().float().sum(0, keepdim=True) for s in range(0, len(db), DB_CHUNK)) / len(db)
    mode_name = "center"
    run("center", mu)
    fit = db
    if len(db) > N_STATS:
        fit = db[torch.from_numpy(np.sort(np.random.default_rng(seed).choice(len(db), N_STATS, replace=False)))]
    for dim in dims:
        if dim is not None and dim >= min(fit.shape):
            continue
        mu_w, W = fit_whitening(fit, dim)
        mode_name = f"whiten{'' if dim is None else '-' + str(dim)}"
        run("w", mu_w, W)
    return res


def main(datasets, models=MODELS, out_name="analysis_all"):
    RES_DIR.mkdir(exist_ok=True)
    out = {"A_global": {}, "A_patch": {}, "A_gaussian": {}, "B_spatial": {}, "C_retrieval": {}, "meta": {}}
    spectra = {}
    for d in datasets:
        avail = [m for m in models if (FEAT_DIR / f"{d}_{m}.pt").exists()]
        if not avail:
            print("no features for", d, "in", FEAT_DIR)
            continue
        ds = load_dataset(d)
        n_all = len(ds.db.paths) + len(ds.q.paths)
        utm_all = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
        sub = np.arange(n_all)
        if n_all > N_STATS:
            sub = np.sort(np.random.default_rng(0).choice(n_all, N_STATS, replace=False))
        sub_t = torch.from_numpy(sub)
        utm = utm_all[sub_t]
        near = lambda i, j: (utm[i] - utm[j]).norm(dim=1) < FAR_M  # noqa: E731
        pos = ds.positives()
        out["meta"][d] = {"n_db": len(ds.db.paths), "n_q": len(ds.q.paths), "n_stats": len(sub),
                          "q_sets": {k: len(v) for k, v in ds.q_sets.items()}, "models": avail}
        dims_seen = {1024}
        g = torch.Generator().manual_seed(0)
        for m in avail:
            blob = torch.load(FEAT_DIR / f"{d}_{m}.pt", mmap=True, weights_only=False)
            assert blob["n_db"] == len(ds.db.paths), (d, m, blob["n_db"], len(ds.db.paths))
            n = blob["n_db"]
            for name, (mm, key) in GLOBAL_NAMES.items():
                if mm != m or key not in blob["globals"]:
                    continue
                X = blob["globals"][key]
                dims_seen.add(X.shape[1])
                rep, ev = anisotropy_report(X[sub_t] if len(sub) < n_all else X, exclude=near)
                out["A_global"].setdefault(name, {})[d] = rep
                spectra[f"{d}/{name}"] = ev
                out["C_retrieval"].setdefault(name, {})[d] = evaluate_sets(X[:n], X[n:], pos, ds.q_sets)
                print(d, name, {k: round(float(v), 3) for k, v in rep.items()},
                      {s: round(r["raw"][1], 1) for s, r in out["C_retrieval"][name][d].items()}, flush=True)
            for name, (mm, key) in PATCH_NAMES.items():
                if mm != m or key not in blob:
                    continue
                P = blob[key]
                tok = P.flatten(0, 1)
                tok = tok[torch.randperm(len(tok), generator=g)[:N_TOKENS]]
                rep, ev = anisotropy_report(tok)
                out["A_patch"].setdefault(name, {})[d] = rep
                spectra[f"{d}/{name}"] = ev
                C = spatial_autocorr(P)
                out["B_spatial"].setdefault(name, {})[d] = {"C": C.tolist(), **directional_stats(C.numpy())}
            del blob
            torch.cuda.empty_cache()
        for dim in sorted(dims_seen):
            if dim > 4 * len(sub):
                continue  # Gram-matrix regime; Gaussian reference is uninformative there
            rep, _ = anisotropy_report(gaussian_baseline(len(sub), dim))
            out["A_gaussian"].setdefault(str(dim), {})[d] = rep
        (RES_DIR / f"{out_name}.json").write_text(json.dumps(out, indent=1, default=float))  # after each dataset
    np.savez(RES_DIR / f"spectra_{out_name.removeprefix('analysis_')}.npz", **spectra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SUBSAMPLE) + ALL_DATASETS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--out", default="analysis_all")
    a = ap.parse_args()
    main(a.datasets, a.models, a.out)
