"""Second-order (covariance square-root) pooling of MegaLoc's backbone tokens, scored on the full benchmarks.

Repeats the layer-31 value-covariance experiment (anisotropy/layer31_cov.py) on MegaLoc's fine-tuned
DINOv2-B/14 tokens. Every descriptor is a flattened, L2-normalized 768 x 768 matrix (589,824-d), so it is never
stored: each image gets a low-rank factor L with L L^T = descriptor, and everything is computed from the
N x N cosine kernel. Variants:
  megaloc_patch_cov     sqrt of the centred covariance of the 256 patch tokens
  megaloc_patch_m2      sqrt of the uncentred second moment Z^T Z / 256 of the patch tokens
  megaloc_cls_gram      t t^T of the L2-normalized CLS token (kernel = cos^2; sanity check against MegaLoc-CLS)
  megaloc_clspatch_cov  sqrt of the centred covariance of CLS + 256 patch tokens (257 tokens)
  dinov2b_patch_cov     sqrt of the centred patch covariance of plain DINOv2-B/14 (control)

Kernels are cached in features/{dataset}_{variant}_K.pt, spectra go to results/megaloc_cov_spectrum_*.npy and
all numbers to results/megaloc_cov_full.json.

  PYTHONPATH=. python -m anisotropy.megaloc_cov [--variants ...] [--datasets ...]
  PYTHONPATH=. python -m anisotropy.megaloc_cov --verify     # kernel route vs explicit vectors on a St Lucia slice
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.layer31_cov import (cov_factor, kernel, kernel_align_unif, kernel_evaluate, kernel_report,
                                    kernel_whitened_gram)
from anisotropy.models import build
from anisotropy.rotation import RES_DIR

DIM = 768 * 768


def m2_factor(v):
    """v [B,N,D] tokens -> L [B,D,N] (fp16) with L L^T = sqrt(M) / ||sqrt(M)||_F, M = Z^T Z / N (no centring)."""
    z = v.float() / v.shape[1] ** 0.5
    _, s, vh = torch.linalg.svd(z, full_matrices=False)
    sig = s / s.norm(dim=1, keepdim=True)
    return (vh.transpose(1, 2) * sig.sqrt()[:, None, :]).half()


def cls_factor(t):
    """t [B,D] -> L [B,D,1] with L L^T = t t^T / ||t||^2 (unit Frobenius norm)."""
    return F.normalize(t.float(), dim=-1)[:, :, None].half()


VARIANTS = {  # name -> (model, tokens from the model output, factor)
    "megaloc_patch_cov": ("megaloc", lambda o: o["patches"], cov_factor),
    "megaloc_patch_m2": ("megaloc", lambda o: o["patches"], m2_factor),
    "megaloc_cls_gram": ("megaloc", lambda o: o["cls"], cls_factor),
    "megaloc_clspatch_cov": ("megaloc", lambda o: torch.cat([o["cls"][:, None], o["patches"]], 1), cov_factor),
    "dinov2b_patch_cov": ("dinov2b", lambda o: o["patches"], cov_factor),
}


@torch.no_grad()
def factors_for(paths, model, variant, desc):
    _, tok, fac = VARIANTS[variant]
    return torch.cat([fac(tok(model(x))) for x in image_batches(paths, 32, desc=desc)])  # stays on the GPU


def kernel_of(L):
    """Cosine kernel from factors; the rank-1 CLS factor gives (T T^T)^2 directly."""
    if L.shape[2] == 1:
        T = L[:, :, 0].float()
        return (T @ T.T) ** 2
    return kernel(L)


@torch.no_grad()
def run(variant, dataset, models):
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    ds = load_dataset(dataset)
    n_db = len(ds.db.paths)
    k_path = FEAT_DIR / f"{dataset}_{variant}_K.pt"
    if k_path.exists():
        K = torch.load(k_path)["K"].cuda()
    else:
        L = factors_for(ds.db.paths + ds.q.paths, models(VARIANTS[variant][0]), variant, f"{dataset}/{variant}")
        K = kernel_of(L)
        del L
        torch.cuda.empty_cache()
        torch.save({"K": K.cpu(), "n_db": n_db}, k_path)
    pos = ds.positives()
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
    rep, ev = kernel_report(K, utm)
    rep["dim"] = DIM
    res = {"retrieval": kernel_evaluate(K, n_db, pos), "spectrum": rep,
           "align_unif": {"raw": kernel_align_unif(K, n_db, pos, DIM)}}
    Gw, rank = kernel_whitened_gram(K, n_db)
    del K
    torch.cuda.empty_cache()
    res["align_unif"]["whiten"] = kernel_align_unif(Gw, n_db, pos, rank)
    del Gw
    torch.cuda.empty_cache()
    np.save(RES_DIR / f"megaloc_cov_spectrum_{variant}_{dataset}.npy", ev)
    res["seconds"] = time.time() - t0
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return res


def main(variants, datasets):
    out_path = RES_DIR / "megaloc_cov_full.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    cache = {}

    def models(name):
        if name not in cache:
            cache[name] = build(name)
        return cache[name]

    for d in datasets:
        for v in variants:
            r = run(v, d, models)
            out.setdefault(v, {})[d] = r
            out_path.write_text(json.dumps(out, indent=1))
            torch.cuda.empty_cache()
            print(d, v, {m: x["1"] for m, x in r["retrieval"].items()}, "R@5 raw", r["retrieval"]["raw"]["5"],
                  {k: round(r["spectrum"][k], 3) for k in ("eff_rank", "mean_cos", "var_top10")},
                  {k: round(r["align_unif"]["raw"][k], 3) for k in ("alignment", "alignment_rel", "uniformity_gap")},
                  f"{r['seconds']:.0f}s peak {r['peak_gpu_gb']:.1f} GB", flush=True)


@torch.no_grad()
def verify(n_db=200, n_q=100):
    """Kernel route vs explicit 589,824-d vectors on St Lucia db[:200] + q[:100]."""
    from anisotropy.layer31_cov import sqrt_cov
    from anisotropy.retrieval import evaluate, fit_whitening, transform
    model = build("megaloc")
    ds = load_dataset("st_lucia")
    paths = ds.db.paths[:n_db] + ds.q.paths[:n_q]
    pos = [p[p < n_db] for p in ds.positives()[:n_q]]
    X, L, Lm, T, m2_err = [], [], [], [], None
    for x in image_batches(paths, 32, desc="verify"):
        o = model(x)
        X.append(sqrt_cov(o["patches"]))
        L.append(cov_factor(o["patches"]))
        Lm.append(m2_factor(o["patches"]))
        T.append(o["cls"])
        if m2_err is None:                                       # m2 factor vs eigh sqrtm, 4 images
            z = o["patches"][:4].double()
            M = z.transpose(1, 2) @ z / z.shape[1]
            e, U = torch.linalg.eigh(M)
            R = U @ torch.diag_embed(e.clamp(min=0).sqrt()) @ U.transpose(1, 2)
            R = R / R.flatten(1).norm(dim=1)[:, None, None]
            lm = Lm[-1][:4].double()
            m2_err = ((lm @ lm.transpose(1, 2) - R).abs().max().item(), R.abs().max().item())
    X, L, T = torch.cat(X), torch.cat(L), torch.cat(T)
    print(f"\n[m2] max |L L^T - sqrtm(M)/||.||_F| = {m2_err[0]:.2e} (entries up to {m2_err[1]:.3f})")

    K = kernel(L, block=64)
    Kx = X.float() @ X.float().T
    print(f"[patch_cov] max |K - X X^T| = {(K - Kx).abs().max().item():.2e}")
    mu, W = fit_whitening(X[:n_db])
    Sx = transform(X[n_db:], "w", mu, W) @ transform(X[:n_db], "w", mu, W).T
    del mu, W
    Sk = kernel_evaluate(K, n_db, pos, dims=(None,), return_sims=True)
    print(f"[patch_cov] whitened sims max |kernel - explicit| = {(Sk - Sx).abs().max().item():.2e}, "
          f"top-1 agreement {(Sk.argmax(1) == Sx.argmax(1)).float().mean().item():.3f}")
    rk, rx = kernel_evaluate(K, n_db, pos, dims=(None, 64)), evaluate(X[:n_db], X[n_db:], pos, dims=(None, 64))
    for mode in rx:
        print(f"  {mode:10s} kernel {rk[mode]}  explicit { {str(k): round(float(v), 2) for k, v in rx[mode].items()} }")

    Kc = kernel_of(cls_factor(T))
    tn = F.normalize(T.float(), dim=-1)
    Xc = (tn[:, :, None] * tn[:, None, :]).flatten(1)
    print(f"[cls_gram] max |K - X X^T| = {(Kc - Xc @ Xc.T).abs().max().item():.2e}, "
          f"max |K - cos^2| = {(Kc - (tn @ tn.T) ** 2).abs().max().item():.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    ap.add_argument("--verify", action="store_true", help="check the kernel route against explicit vectors")
    a = ap.parse_args()
    if a.verify:
        verify()
    else:
        main(a.variants, a.datasets)
