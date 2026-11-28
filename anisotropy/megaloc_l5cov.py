"""Second-order pooling of MegaLoc's layer-5 patch tokens (the depth with the lowest mean pairwise patch cosine).

MegaLoc's blocks 0-6 are frozen DINOv2-B/14 blocks, so layer 5 (output of block index 4) is plain DINOv2-B; the
tokens go through the backbone's final LayerNorm, as in anisotropy/megaloc_hier.py. Per image, with Z the 256 patch
tokens (centred or not) and M = Z^T Z / 256, the descriptor is M^p / ||M^p||_F flattened (589,824-d). It is never
stored: the factor L = V sqrt(lam^p / ||lam^p||_2) (Z = U S V^T, lam = S^2 / 256) gives L L^T = descriptor, and all
numbers come from the N x N cosine kernel. Variants:
  megaloc_l5_cov        layer 5, centred covariance, p = 1/2
  megaloc_l5_cov_p025   layer 5, centred covariance, p = 1/4
  megaloc_l5_gram       layer 5, uncentred second moment, p = 1/2
  megaloc_l4_cov        layer 4, centred, p = 1/2
  megaloc_l6_cov        layer 6, centred, p = 1/2
  megaloc_l5l12_cat     [x_l5_cov, x_l12_cov] / sqrt(2): K = (K_l5 + K_l12) / 2, K_l12 = megaloc_patch_cov's kernel
Kernels are cached in features/{dataset}_{variant}_K.pt, spectra go to results/megaloc_l5cov_spectrum_*.npy and all
numbers to results/megaloc_l5cov_full.json.

  PYTHONPATH=. python -m anisotropy.megaloc_l5cov [--variants ...] [--datasets ...]
  PYTHONPATH=. python -m anisotropy.megaloc_l5cov --verify   # kernel vs explicit vectors, MegaLoc L5 == DINOv2-B L5
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR
from anisotropy.layer31_cov import kernel_align_unif, kernel_evaluate, kernel_report, kernel_whitened_gram
from anisotropy.megaloc_hier import Factors, gpu_free_gb, hier_tokens, image_batches, retry_oom
from anisotropy.models import build
from anisotropy.rotation import RES_DIR

DIM = 768 * 768
FACTOR_BUDGET_GB = 10                                           # factors held on the GPU at once (shared GPU)
VARIANTS = {  # name -> (layer, centred, power)
    "megaloc_l5_cov": (5, True, 0.5),
    "megaloc_l5_cov_p025": (5, True, 0.25),
    "megaloc_l5_gram": (5, False, 0.5),
    "megaloc_l4_cov": (4, True, 0.5),
    "megaloc_l6_cov": (6, True, 0.5),
}
CAT = "megaloc_l5l12_cat"                                       # (K_l5_cov + K_l12_cov) / 2
L12_REF = "megaloc_patch_cov"


def power_factor(v, centred, p, rtol=1e-12):
    """v [B,N,D] tokens -> L [B,D,N] (fp16) with L L^T = M^p / ||M^p||_F, M = Z^T Z / N (Z centred if asked).
    Eigenvalues below rtol * max (fp32 SVD noise, e.g. the null direction left by centring) are dropped."""
    z = v.float()
    if centred:
        z = z - z.mean(1, keepdim=True)
    _, s, vh = torch.linalg.svd(z / z.shape[1] ** 0.5, full_matrices=False)
    lam = s ** 2
    w = torch.where(lam > rtol * lam[:, :1], lam.clamp(min=1e-30) ** p, torch.zeros_like(lam))
    w = w / w.norm(dim=1, keepdim=True)
    return (vh.transpose(1, 2) * w.sqrt()[:, None, :]).half()


def explicit(v, centred, p, rtol=1e-12):
    """Reference descriptor [B, D*D] fp32 from an fp64 eigendecomposition of M (independent of the SVD route)."""
    z = v.double()
    if centred:
        z = z - z.mean(1, keepdim=True)
    e, U = torch.linalg.eigh(z.transpose(1, 2) @ z / z.shape[1])
    e = torch.where(e > rtol * e[:, -1:], e.clamp(min=1e-300) ** p, torch.zeros_like(e))
    R = U @ torch.diag_embed(e) @ U.transpose(1, 2)
    return F.normalize(R.flatten(1), dim=-1).float()


@torch.no_grad()
def compute_factors(paths, model, specs, store, desc):
    levels = sorted({lay for lay, _, _ in specs})
    i = 0
    for x in image_batches(paths, 32, desc=desc):
        tok = hier_tokens(model, x, levels, final_norm=True)
        store.put(i, torch.stack([power_factor(tok[lay], c, p) for lay, c, p in specs]))
        i += x.shape[0]


@torch.no_grad()
def kernels(store, n, block=128, chunk=None):
    """Per-variant cosine kernels [n_var, n, n] from factors materialized block by block (chunked from a memmap)."""
    n_var = store.data.shape[0]
    chunk = chunk or n
    K = torch.empty(n_var, n, n, device="cuda")
    mats = lambda Fc, s: torch.matmul(Fc[:, s].float(), Fc[:, s].float().transpose(2, 3)).flatten(2)  # noqa: E731
    for ci in range(0, n, chunk):
        Fa = store.get(slice(ci, ci + chunk))
        for cj in range(ci, n, chunk):
            Fb = Fa if cj == ci else store.get(slice(cj, cj + chunk))
            for i in range(0, Fa.shape[1], block):
                A = mats(Fa, slice(i, i + block))
                gi = slice(ci + i, ci + i + A.shape[1])
                for j in range(i if cj == ci else 0, Fb.shape[1], block):
                    B = A if cj == ci and j == i else mats(Fb, slice(j, j + block))
                    gj = slice(cj + j, cj + j + B.shape[1])
                    for v in range(n_var):
                        K[v, gi, gj] = A[v] @ B[v].T
                        K[v, gj, gi] = K[v, gi, gj].T
                    del B
                del A
            del Fb
        del Fa
        torch.cuda.empty_cache()
    return K


@torch.no_grad()
def build_group(dataset, model, names, force_memmap=False):
    """Factors + kernels for a group of variants in one pass over the images; kernels are saved to features/."""
    ds = load_dataset(dataset)
    n_db = len(ds.db.paths)
    allp = ds.db.paths + ds.q.paths
    n = len(allp)
    need = len(names) * n * 768 * 256 * 2 / 2 ** 30
    free = gpu_free_gb()
    on_gpu = not force_memmap and need <= FACTOR_BUDGET_GB and free >= need + 6
    print(f"{dataset}: {names} n={n}, factors {need:.1f} GB, GPU free {free:.1f} GB -> "
          f"{'GPU' if on_gpu else 'memmap'}", flush=True)
    store = Factors(len(names), n, None if on_gpu else FEAT_DIR / f"{dataset}_megaloc_l5cov_factors.tmp.npy")
    t0 = time.time()
    try:
        compute_factors(allp, model, [VARIANTS[nm] for nm in names], store, f"{dataset}/factors")
        t1 = time.time()
        K = kernels(store, n, chunk=None if on_gpu else 1024)
    finally:
        store.close()
    print(f"{dataset}: factors {t1 - t0:.0f}s, kernels {time.time() - t1:.0f}s", flush=True)
    for i, nm in enumerate(names):
        lay, c, p = VARIANTS[nm]
        torch.save({"K": K[i].cpu(), "n_db": n_db, "layer": lay, "centred": c, "power": p, "final_norm": True},
                   FEAT_DIR / f"{dataset}_{nm}_K.pt")
    del K
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_kernel(K, dataset, name, dim):
    """Same numbers as megaloc_cov.run / megaloc_hier.evaluate_kernel."""
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    ds = load_dataset(dataset)
    n_db = len(ds.db.paths)
    K = K.cuda()
    pos = ds.positives()
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
    rep, ev = kernel_report(K, utm)
    rep["dim"] = dim
    res = {"retrieval": kernel_evaluate(K, n_db, pos), "spectrum": rep,
           "align_unif": {"raw": kernel_align_unif(K, n_db, pos, dim)}}
    Gw, rank = kernel_whitened_gram(K, n_db)
    del K
    torch.cuda.empty_cache()
    res["align_unif"]["whiten"] = kernel_align_unif(Gw, n_db, pos, rank)
    del Gw
    torch.cuda.empty_cache()
    np.save(RES_DIR / f"megaloc_l5cov_spectrum_{name.removeprefix('megaloc_')}_{dataset}.npy", ev)
    res["seconds"] = time.time() - t0
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return res


def main(variants, datasets, force_memmap=False):
    out_path = RES_DIR / "megaloc_l5cov_full.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    base = [v for v in variants if v != CAT]
    if CAT in variants and "megaloc_l5_cov" not in base:
        base.append("megaloc_l5_cov")
    model = None
    for d in datasets:
        todo = [v for v in base if not (FEAT_DIR / f"{d}_{v}_K.pt").exists()]
        if todo:
            model = model or build("megaloc")
            n = sum(len(s.paths) for s in (load_dataset(d).db, load_dataset(d).q))
            per = max(1, int(FACTOR_BUDGET_GB // (n * 768 * 256 * 2 / 2 ** 30)))
            groups = [todo[i:i + per] for i in range(0, len(todo), per)]
            for g in groups:
                retry_oom(lambda m: build_group(d, model, g, force_memmap or m))
        for nm in variants:
            if nm == CAT:
                K = (torch.load(FEAT_DIR / f"{d}_megaloc_l5_cov_K.pt")["K"]
                     + torch.load(FEAT_DIR / f"{d}_{L12_REF}_K.pt")["K"]) / 2
                if not (FEAT_DIR / f"{d}_{CAT}_K.pt").exists():
                    torch.save({"K": K, "n_db": len(load_dataset(d).db.paths), "parts": ["megaloc_l5_cov", L12_REF]},
                               FEAT_DIR / f"{d}_{CAT}_K.pt")
                dim = 2 * DIM
            else:
                K, dim = torch.load(FEAT_DIR / f"{d}_{nm}_K.pt")["K"], DIM
            r = retry_oom(lambda _: evaluate_kernel(K, d, nm, dim))
            del K
            out.setdefault(nm, {})[d] = r
            out_path.write_text(json.dumps(out, indent=1))
            print(d, nm, {m: round(x["1"], 2) for m, x in r["retrieval"].items()}, "R@5 raw",
                  round(r["retrieval"]["raw"]["5"], 2),
                  {k: round(r["spectrum"][k], 3) for k in ("eff_rank", "mean_cos", "var_top10")},
                  {k: round(r["align_unif"]["raw"][k], 3) for k in ("alignment", "alignment_rel", "uniformity_gap")},
                  f"{r['seconds']:.0f}s peak {r['peak_gpu_gb']:.1f} GB", flush=True)
        torch.cuda.empty_cache()


@torch.no_grad()
def dinov2b_tokens(m, x, layer):
    """Plain DINOv2-B/14 (torch hub) patch tokens after `layer` blocks: (residual stream, through its final norm)."""
    t = m.prepare_tokens_with_masks(x)
    for blk in m.blocks[:layer]:
        t = blk(t)
    return t[:, 1:], m.norm(t)[:, 1:]


@torch.no_grad()
def verify(n_db=200, n_q=100):
    """(1) MegaLoc L5 == DINOv2-B L5, (2) kernel route == explicit fp32 vectors (l5 cov at p = 1/2 and 1/4, l5 gram),
    GPU and memmap stores, (3) layer-12 path == the cached megaloc_patch_cov kernel on the same images."""
    from anisotropy.megaloc_cov import m2_factor
    from anisotropy.retrieval import fit_whitening, transform
    model = build("megaloc")
    ds = load_dataset("st_lucia")
    paths = ds.db.paths[:n_db] + ds.q.paths[:n_q]
    n = len(paths)

    # (1) frozen blocks: weights and tokens
    ref = build("dinov2b").m
    bb = model.m.backbone
    wd = {f"block{i}": max((a.float() - b.float()).abs().max().item() for a, b in
                           zip(bb.blocks[i].parameters(), ref.blocks[i].parameters())) for i in range(12)}
    wd["norm"] = max((a.float() - b.float()).abs().max().item() for a, b in zip(bb.norm.parameters(), ref.norm.parameters()))
    wd["patch_embed"] = max((a.float() - b.float()).abs().max().item()
                            for a, b in zip(bb.patch_embed.parameters(), ref.patch_embed.parameters()))
    print("[weights] max |MegaLoc - DINOv2-B| per module:", {k: f"{v:.1e}" for k, v in wd.items()})
    x = next(image_batches(paths[:32], 32))
    t_m = hier_tokens(model, x, [5], final_norm=False)[5]
    n_m = hier_tokens(model, x, [5], final_norm=True)[5]
    t_d, n_d = dinov2b_tokens(ref, x, 5)
    print(f"[L5 tokens, 32 images] max |MegaLoc - DINOv2-B| residual {(t_m.float() - t_d.float()).abs().max():.2e} "
          f"(max |token| {t_d.float().abs().max():.1f}), through each model's final norm "
          f"{(n_m.float() - n_d.float()).abs().max():.2e} (max {n_d.float().abs().max():.1f})")
    del ref
    torch.cuda.empty_cache()

    # (2) kernel route vs explicit vectors
    names = ["megaloc_l5_cov", "megaloc_l5_cov_p025", "megaloc_l5_gram"]
    X = {nm: [] for nm in names}
    m2_err = 0.0
    for x in image_batches(paths, 32, desc="verify"):
        tok = hier_tokens(model, x, [5], final_norm=True)[5]
        for nm in names:
            X[nm].append(explicit(tok, *VARIANTS[nm][1:]))
        m2_err = max(m2_err, (power_factor(tok, False, 0.5).float() - m2_factor(tok).float()).abs().max().item())
    X = {nm: torch.cat(v) for nm, v in X.items()}
    print(f"[gram] max |power_factor(uncentred, 1/2) - megaloc_cov.m2_factor| = {m2_err:.2e}")
    st = Factors(len(names), n)
    compute_factors(paths, model, [VARIANTS[nm] for nm in names], st, "verify-factors")
    Kg = kernels(st, n, block=64)
    st_mm = Factors(len(names), n, FEAT_DIR / "st_lucia_megaloc_l5cov_verify.tmp.npy")
    st_mm.put(0, st.data)
    st.close()
    Km = kernels(st_mm, n, block=64, chunk=128)
    st_mm.close()
    print(f"[memmap] max |K gpu - K memmap| = {(Kg - Km).abs().max():.2e}")
    pos = [p[p < n_db] for p in ds.positives()[:n_q]]
    for i, nm in enumerate(names):
        Xe, K = X[nm], Kg[i]
        Kx = Xe @ Xe.T
        mu, W = fit_whitening(Xe[:n_db])
        Sx = transform(Xe[n_db:], "w", mu, W) @ transform(Xe[:n_db], "w", mu, W).T
        del mu, W
        torch.cuda.empty_cache()
        Sk = kernel_evaluate(K, n_db, pos, dims=(None,), return_sims=True)
        print(f"[{nm}] max |K - X X^T| = {(K - Kx).abs().max():.2e}, raw top-1 agreement "
              f"{(K[n_db:, :n_db].argmax(1) == Kx[n_db:, :n_db].argmax(1)).float().mean():.3f}; whitened sims max "
              f"err {(Sk - Sx).abs().max():.2e}, top-1 agreement {(Sk.argmax(1) == Sx.argmax(1)).float().mean():.3f}")
        print(f"   kernel {kernel_evaluate(K, n_db, pos, dims=(None, 64))}")
    del X, Kg, Km
    torch.cuda.empty_cache()

    # (3) layer-12 path vs the cached full-benchmark kernel, on the same 300 images
    st = Factors(1, n)
    compute_factors(paths, model, [(12, True, 0.5)], st, "verify-L12")
    K12 = kernels(st, n, block=64)[0].cpu()
    st.close()
    full = torch.load(FEAT_DIR / f"st_lucia_{L12_REF}_K.pt")["K"]
    idx = torch.cat([torch.arange(n_db), len(ds.db.paths) + torch.arange(n_q)])
    print(f"[L12] max |K (this path) - cached {L12_REF} K| on the slice = {(K12 - full[idx][:, idx]).abs().max():.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=[*VARIANTS, CAT], choices=[*VARIANTS, CAT])
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    ap.add_argument("--verify", action="store_true", help="kernel route and MegaLoc == DINOv2-B checks on St Lucia")
    ap.add_argument("--memmap", action="store_true", help="keep factors in a disk memmap even if the GPU has room")
    a = ap.parse_args()
    if a.verify:
        verify()
    else:
        main(a.variants, a.datasets, a.memmap)
