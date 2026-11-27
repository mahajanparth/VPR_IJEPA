"""Full-size second-order descriptor from DINOv2 ViT-G layer-31 value features, on a small retrieval subset.

Descriptor: per image, centre the 256 value-facet tokens Z [256,1536], take the covariance C = Z^T Z / 256 and its
matrix square root sqrt(C) = V diag(S/16) V^T (from the SVD Z = U S V^T); flatten all 1536 x 1536 entries and
L2-normalize (2,359,296-d). Too big to compute for every image, so this runs on a subset per dataset:
  queries : n_query random queries that have a true match
  database: each query's nearest true match, then random database images up to n_query in total
  fit set : n_fit other random database images, used only to fit centering / PCA-whitening (for every descriptor)
Existing descriptors are scored on the same subset for comparison. Writes results/l31_cov_subset.json.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.metrics import mean_cosine, spectrum
from anisotropy.models import build
from anisotropy.retrieval import fit_whitening, recall_at_k, transform
from anisotropy.rotation import FAR_M, RES_DIR

COMPARE = {"AnyLoc-VLAD": ("dinov2g", "anyloc"), "DINOv2-CLS": ("dinov2g", "cls"), "DINOv2-GeM": ("dinov2g", "gem"),
           "AnyLoc-L31-GeM": ("dinov2g_l31", "gem"), "DINOv2-L31-CLS": ("dinov2g_l31", "cls")}


def sqrt_cov(v):
    """v [B,N,D] tokens -> flattened, L2-normalized sqrt of the per-image covariance [B, D*D] (fp16)."""
    z = v.float()
    z = z - z.mean(1, keepdim=True)
    _, s, vh = torch.linalg.svd(z, full_matrices=False)          # s [B,N], vh [B,N,D]
    root = vh.transpose(1, 2) @ torch.diag_embed(s / z.shape[1] ** 0.5) @ vh
    return F.normalize(root.flatten(1), dim=-1).half()


def check_sqrt(v):
    """Compare the SVD route with an eigh-based sqrtm of the covariance for a few images."""
    z = v.float() - v.float().mean(1, keepdim=True)
    C = z.transpose(1, 2) @ z / z.shape[1]
    e, U = torch.linalg.eigh(C.double())
    ref = (U @ torch.diag_embed(e.clamp(min=0).sqrt()) @ U.transpose(1, 2)).float()
    _, s, vh = torch.linalg.svd(z, full_matrices=False)
    root = vh.transpose(1, 2) @ torch.diag_embed(s / z.shape[1] ** 0.5) @ vh
    return {"max_abs_diff_vs_eigh": (root - ref).abs().max().item(), "ref_max": ref.abs().max().item(),
            "rel_err_square": ((root @ root - C).norm() / C.norm()).item()}


def pick_subset(ds, n_query, n_fit, seed=0):
    rng = np.random.default_rng(seed)
    pos = ds.positives()
    qs = rng.choice([i for i, p in enumerate(pos) if len(p)], n_query, replace=False)
    db = []
    for qi in qs:
        p = pos[qi]
        near = p[np.argmin(np.linalg.norm(ds.db.utm[p] - ds.q.utm[qi], axis=1))]
        if near not in db:
            db.append(int(near))
    rest = rng.permutation([i for i in range(len(ds.db.paths)) if i not in set(db)])
    n_fill = n_query - len(db)
    db += [int(i) for i in rest[:n_fill]]
    fit = [int(i) for i in rest[n_fill:n_fill + n_fit]]
    sub_pos = [np.flatnonzero(np.isin(db, pos[qi])) for qi in qs]
    return [int(q) for q in qs], db, fit, sub_pos


def score(db, q, fit, positives):
    """Raw / centred / whitened Recall@1,5 with centre and whitening fitted on `fit` only."""
    ks = (1, 5)
    out = {"raw": recall_at_k(db, q, positives, ks)}
    mu = fit.float().cuda().mean(0, keepdim=True)
    out["center"] = recall_at_k(transform(db, "center", mu), transform(q, "center", mu), positives, ks)
    mu, W = fit_whitening(fit)
    out["whiten"] = recall_at_k(transform(db, "w", mu, W), transform(q, "w", mu, W), positives, ks)
    del mu, W
    torch.cuda.empty_cache()
    return {m: {str(k): float(v) for k, v in r.items()} for m, r in out.items()}


def describe(X, utm):
    ev = spectrum(X)
    p = ev / ev.sum()
    nz = p[p > 0]
    near = lambda i, j: (utm[i] - utm[j]).norm(dim=1) < FAR_M  # noqa: E731
    return {"dim": X.shape[1], "n": X.shape[0], "eff_rank": float(np.exp(-(nz * np.log(nz)).sum())),
            "var_top1": float(p[0]), "var_top10": float(p[:10].sum()), "mean_cos": mean_cosine(X, exclude=near)}


@torch.no_grad()
def run(dataset, model, n_query, n_fit):
    t0 = time.time()
    ds = load_dataset(dataset)
    qs, db, fit, sub_pos = pick_subset(ds, n_query, n_fit)
    n_db = len(ds.db.paths)
    order = db + fit + [n_db + q for q in qs]                   # indices into db+q (the cached-globals order)
    paths = (ds.db.paths + ds.q.paths)
    descs, check = [], None
    for x in image_batches([paths[i] for i in order], 32, desc=f"{dataset}/l31cov"):
        v = model(x)["value"]
        if check is None:
            check = check_sqrt(v[:3])
        descs.append(sqrt_cov(v))
    X = torch.cat(descs)                                         # [n_db_sub + n_fit + n_q, D*D] fp16, on GPU
    del descs
    a, b = len(db), len(db) + len(fit)
    res = {"subset": {"n_query": len(qs), "n_db": len(db), "n_fit": len(fit),
                      "mean_true_matches_per_query": float(np.mean([len(p) for p in sub_pos]))},
           "sqrt_check": check, "retrieval": {}, "spectrum": {}}
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm])[order])
    res["retrieval"]["L31-cov-sqrt"] = score(X[:a], X[b:], X[a:b], sub_pos)
    res["spectrum"]["L31-cov-sqrt"] = describe(X, utm)
    del X
    torch.cuda.empty_cache()
    blobs = {}
    for name, (m, key) in COMPARE.items():
        if m not in blobs:
            blobs[m] = torch.load(FEAT_DIR / f"{dataset}_{m}.pt", map_location="cpu", mmap=True)["globals"]
        G = blobs[m][key][order].float()
        res["retrieval"][name] = score(G[:a], G[b:], G[a:b], sub_pos)
        res["spectrum"][name] = describe(G, utm)
    res["seconds"] = time.time() - t0
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return res


# ---------------------------------------------------------------------------------------------------------------
# Full benchmark without storing the 2.36M-d vectors (--full). Every quantity in evaluate() / anisotropy_report()
# that we report depends on the descriptors only through dot products, so we compute the N x N kernel
# K_ab = <sqrt(C_a), sqrt(C_b)>_F from a rank-256 factor per image: sqrt(C) / ||sqrt(C)||_F = L L^T,
# L = V diag(sqrt(sigma / ||sigma||)), sigma = S / 16, so each descriptor has unit norm exactly.
# ---------------------------------------------------------------------------------------------------------------
def cov_factor(v):
    """v [B,N,D] tokens -> L [B,D,N] (fp16) with L L^T = sqrt(cov) / ||sqrt(cov)||_F."""
    z = v.float()
    z = z - z.mean(1, keepdim=True)
    _, s, vh = torch.linalg.svd(z, full_matrices=False)
    sig = s / z.shape[1] ** 0.5
    sig = sig / sig.norm(dim=1, keepdim=True)
    return (vh.transpose(1, 2) * sig.sqrt()[:, None, :]).half()


def kernel(L, block=256):
    """L [N,D,r] factors -> K [N,N] fp32 cosine kernel, built block by block from materialized sqrt(C)."""
    n = L.shape[0]
    K = torch.empty(n, n, device="cuda")
    mat = lambda s: torch.bmm(L[s].float(), L[s].float().transpose(1, 2)).flatten(1)  # noqa: E731
    for i in range(0, n, block):
        A = mat(slice(i, i + block))
        for j in range(i, n, block):
            B = A if j == i else mat(slice(j, j + block))
            K[i:i + block, j:j + block] = A @ B.T
            K[j:j + block, i:i + block] = K[i:i + block, j:j + block].T
            del B
        del A
    return K


def topk_recall(S, positives, ks=(1, 5, 10)):
    """Same rule as retrieval.recall_at_k, from a [Nq, Ndb] similarity matrix."""
    top = S.topk(max(ks), dim=1).indices.cpu().numpy()
    valid = [i for i, p in enumerate(positives) if len(p)]
    return {str(k): float(np.mean([np.isin(top[i, :k], positives[i]).any() for i in valid]) * 100) for k in ks}


def kernel_evaluate(K, n_db, positives, dims=(None, 1024, 512), eps=1e-6, return_sims=False):
    """retrieval.evaluate() (raw / centre / PCA-whiten fitted on the database) computed from the kernel alone."""
    Kd = K[:, :n_db].double()                                   # [N, n_db]
    r = Kd.mean(1)                                              # <x, mu_db>
    m = Kd[:n_db].mean()                                        # <mu_db, mu_db>
    Kc = Kd - r[:, None] - r[None, :n_db] + m                   # <x - mu, d - mu>
    nrm = (torch.diagonal(K).double() - 2 * r + m).clamp(min=1e-12).sqrt()
    res = {"raw": topk_recall(K[n_db:, :n_db], positives),
           "center": topk_recall((Kc[n_db:] / nrm[n_db:, None] / nrm[None, :n_db]).float(), positives)}
    evals, u = torch.linalg.eigh(Kc[:n_db] / n_db)              # fit_whitening's Gram branch (D > N)
    evals, u = evals.flip(0).clamp(min=0), u.flip(1)
    keep = evals > eps * evals[0]
    evals, u = evals[keep], u[:, keep]
    for dim in dims:
        if dim is not None and dim >= n_db:
            continue
        e, uu = (evals, u) if dim is None else (evals[:dim], u[:, :dim])
        Y = F.normalize((Kc @ uu) / (torch.sqrt(e * n_db) * torch.sqrt(e + eps))[None], dim=-1)
        if return_sims:
            return (Y[n_db:] @ Y[:n_db].T).float()
        res[f"whiten{'' if dim is None else '-' + str(dim)}"] = topk_recall((Y[n_db:] @ Y[:n_db].T).float(), positives)
    return res


def kernel_whitened_gram(K, n_db, eps=1e-6):
    """Gram matrix of the full-rank PCA-whitened, L2-normalized descriptors (align_unif.whiten_all), and its rank."""
    Kd = K[:, :n_db].double()
    r = Kd.mean(1)
    Kc = Kd - r[:, None] - r[None, :n_db] + Kd[:n_db].mean()
    evals, u = torch.linalg.eigh(Kc[:n_db] / n_db)
    evals, u = evals.flip(0).clamp(min=0), u.flip(1)
    keep = evals > eps * evals[0]
    evals, u = evals[keep], u[:, keep]
    Y = F.normalize((Kc @ u) / (torch.sqrt(evals * n_db) * torch.sqrt(evals + eps))[None], dim=-1)
    return (Y @ Y.T).float(), int(keep.sum())


def sphere_uniformity(d, n_pairs, seed=1, t=2.0):
    """Uniformity of random pairs of points uniform on S^(d-1): their cosine is exactly 2*Beta((d-1)/2, (d-1)/2) - 1,
    so it can be sampled without drawing d-dimensional points (align_unif.sphere at d = 2.36M would need ~28 GB)."""
    a = torch.tensor((d - 1) / 2.0, dtype=torch.float64)
    torch.manual_seed(seed)
    cos = 2 * torch.distributions.Beta(a, a).sample((n_pairs,)) - 1
    return float(torch.log(torch.exp(-t * (2 - 2 * cos)).mean()))


def kernel_align_unif(K, n_db, positives, dim, seed=0):
    """align_unif.py's alignment / uniformity / gap / relative alignment from a cosine Gram matrix."""
    from anisotropy.align_unif import random_pairs
    i, j = random_pairs(K.shape[0], seed)
    d2 = (2 - 2 * K[i.cuda(), j.cuda()].double()).clamp(min=0)
    u, m = float(torch.log(torch.exp(-2.0 * d2).mean())), float(d2.mean())
    qi = torch.cat([torch.full((len(p),), n_db + q, dtype=torch.long) for q, p in enumerate(positives)])
    di = torch.cat([torch.as_tensor(p, dtype=torch.long) for p in positives])
    a = float((2 - 2 * K[qi.cuda(), di.cuda()].double()).clamp(min=0).mean())
    ref = sphere_uniformity(dim, len(i), seed + 1)
    return {"alignment": a, "alignment_rel": a / m, "uniformity": u, "uniformity_ref": ref,
            "uniformity_gap": u - ref, "random_sqdist": m, "n_positive_pairs": len(qi), "dim": dim}


def main_align(datasets):
    out_path = RES_DIR / "l31_cov_full.json"
    out = json.loads(out_path.read_text())
    for d in datasets:
        ds = load_dataset(d)
        blob = torch.load(FEAT_DIR / f"{d}_dinov2g_l31cov_K.pt")
        K, n_db, pos = blob["K"].cuda(), blob["n_db"], ds.positives()
        res = {"raw": kernel_align_unif(K, n_db, pos, 1536 * 1536)}
        Gw, rank = kernel_whitened_gram(K, n_db)
        del K
        res["whiten"] = kernel_align_unif(Gw, n_db, pos, rank)
        del Gw
        torch.cuda.empty_cache()
        out[d]["align_unif"] = res
        out_path.write_text(json.dumps(out, indent=1))
        print(d, {v: {k: round(x, 4) for k, x in r.items() if isinstance(x, float)} for v, r in res.items()}, flush=True)


def kernel_report(K, utm, n_pairs=200_000, seed=0):
    """Spectrum and mean-cosine parts of metrics.anisotropy_report from the kernel (no IsoScore@1024)."""
    n = K.shape[0]
    Kd = K.double()
    rm = Kd.mean(1)
    Kc = Kd - rm[:, None] - rm[None, :] + Kd.mean()
    ev = torch.linalg.eigvalsh(Kc / n).flip(0).clamp(min=0).cpu().numpy()
    p = ev / ev.sum()
    nz = p[p > 0]
    g = torch.Generator().manual_seed(seed)                     # the same pair sampling as metrics.mean_cosine
    i = torch.randint(0, n, (n_pairs,), generator=g)
    j = torch.randint(0, n, (n_pairs,), generator=g)
    keep = (i != j) & ~((utm[i] - utm[j]).norm(dim=1) < FAR_M)
    i, j = i[keep], j[keep]
    return {"dim": 1536 * 1536, "n": n, "mean_cos": K[i.cuda(), j.cuda()].mean().item(),
            "mean_norm": float(Kd.mean().clamp(min=0).sqrt()), "var_top1": float(p[0]), "var_top10": float(p[:10].sum()),
            "eff_rank": float(np.exp(-(nz * np.log(nz)).sum())), "part_ratio": float(ev.sum() ** 2 / (ev ** 2).sum())}, ev


@torch.no_grad()
def factors_for(paths, model, desc):
    out = []
    for x in image_batches(paths, 32, desc=desc):
        out.append(cov_factor(model(x)["value"]))
    return torch.cat(out)                                       # stays on the GPU


@torch.no_grad()
def verify(model, n_db=200, n_q=100):
    """Kernel route vs explicit 2.36M-d vectors on a small St Lucia slice."""
    from anisotropy.retrieval import evaluate
    ds = load_dataset("st_lucia")
    paths = ds.db.paths[:n_db] + ds.q.paths[:n_q]
    X, L = [], []
    for x in image_batches(paths, 32, desc="verify"):
        v = model(x)["value"]
        X.append(sqrt_cov(v))
        L.append(cov_factor(v))
    X, L = torch.cat(X), torch.cat(L)
    K = kernel(L, block=64)
    Kx = X.float() @ X.float().T
    pos = [p[p < n_db] for p in ds.positives()[:n_q]]
    utm = torch.from_numpy(np.concatenate([ds.db.utm[:n_db], ds.q.utm[:n_q]]))
    rk, rx = kernel_evaluate(K, n_db, pos, dims=(None, 64)), evaluate(X[:n_db], X[n_db:], pos, dims=(None, 64))
    near = lambda i, j: (utm[i] - utm[j]).norm(dim=1) < FAR_M  # noqa: E731
    sk = kernel_report(K, utm)[0]
    ev = spectrum(X)                                            # the parts of anisotropy_report we reproduce
    p = ev / ev.sum()
    nz = p[p > 0]
    sx = {"eff_rank": float(np.exp(-(nz * np.log(nz)).sum())), "var_top1": float(p[0]), "var_top10": float(p[:10].sum()),
          "mean_cos": mean_cosine(X, exclude=near), "mean_norm": X.float().mean(0).norm().item()}
    print("\nmax |K - X X^T|", (K - Kx).abs().max().item())
    mu, W = fit_whitening(X[:n_db])
    Sx = transform(X[n_db:], "w", mu, W) @ transform(X[:n_db], "w", mu, W).T
    del mu, W
    Sk = kernel_evaluate(K, n_db, pos, dims=(None,), return_sims=True)
    print("whitened similarities: max |kernel - explicit|", (Sk - Sx).abs().max().item(),
          "| top-1 agreement", (Sk.argmax(1) == Sx.argmax(1)).float().mean().item())
    for mode in rx:
        print(f"  {mode:12s} kernel {rk[mode]}  explicit { {str(k): round(float(v), 2) for k, v in rx[mode].items()} }")
    for k in ("eff_rank", "var_top1", "var_top10", "mean_cos", "mean_norm"):
        print(f"  {k:10s} kernel {sk[k]:.4f} explicit {sx[k]:.4f}")


def run_full(dataset, model):
    t0 = time.time()
    ds = load_dataset(dataset)
    n_db = len(ds.db.paths)
    k_path = FEAT_DIR / f"{dataset}_dinov2g_l31cov_K.pt"
    if k_path.exists():
        K = torch.load(k_path)["K"].cuda()
    else:
        L = factors_for(ds.db.paths + ds.q.paths, model, f"{dataset}/l31cov-factors")
        t1 = time.time()
        K = kernel(L)
        print(f"{dataset}: factors {t1 - t0:.0f}s, kernel {time.time() - t1:.0f}s, factors {L.numel() * 2 / 2 ** 30:.1f} GB")
        del L
        torch.cuda.empty_cache()
        torch.save({"K": K.cpu(), "n_db": n_db}, k_path)
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
    rep, ev = kernel_report(K, utm)
    res = {"retrieval": kernel_evaluate(K, n_db, ds.positives()), "spectrum": rep,
           "seconds": time.time() - t0, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30}
    np.save(RES_DIR / f"l31_cov_spectrum_{dataset}.npy", ev)
    del K
    torch.cuda.empty_cache()
    return res


def main_full(datasets, model):
    out_path = RES_DIR / "l31_cov_full.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for d in datasets:
        out[d] = run_full(d, model)
        out_path.write_text(json.dumps(out, indent=1))
        r = out[d]
        print(d, {m: v["1"] for m, v in r["retrieval"].items()}, "R@5 raw", r["retrieval"]["raw"]["5"],
              {k: round(r["spectrum"][k], 3) for k in ("eff_rank", "mean_cos", "var_top10")},
              f"{r['seconds']:.0f}s peak {r['peak_gpu_gb']:.1f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    ap.add_argument("--n-query", type=int, default=100)
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--full", action="store_true", help="whole benchmark via the kernel (results/l31_cov_full.json)")
    ap.add_argument("--verify", action="store_true", help="check the kernel route against explicit vectors")
    ap.add_argument("--align", action="store_true", help="alignment / uniformity from the saved kernels (--full first)")
    a = ap.parse_args()
    if a.align:
        main_align(a.datasets)
        raise SystemExit
    model = build("dinov2g")
    if a.verify:
        verify(model)
        raise SystemExit
    if a.full:
        main_full(a.datasets, model)
        raise SystemExit
    out_path = RES_DIR / "l31_cov_subset.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for d in a.datasets:
        out[d] = run(d, model, a.n_query, a.n_fit)
        out_path.write_text(json.dumps(out, indent=1))
        r = out[d]
        print(d, r["subset"], r["sqrt_check"], f"{r['seconds']:.0f}s peak {r['peak_gpu_gb']:.1f} GB")
        for name, s in r["retrieval"].items():
            sp = r["spectrum"][name]
            print(f"  {name:16s} R@1 raw {s['raw']['1']:5.1f} cen {s['center']['1']:5.1f} wh {s['whiten']['1']:5.1f} | "
                  f"R@5 raw {s['raw']['5']:5.1f} wh {s['whiten']['5']:5.1f} | erank {sp['eff_rank']:6.1f} "
                  f"mcos {sp['mean_cos']:.3f}")
