"""Ablations of the covariance descriptor (anisotropy/layer31_cov.py), full benchmark, via the kernel route.

1. Power: the descriptor is C^p / ||C^p||_F for the per-image covariance C of the layer-31 value tokens.
   p = 1 raw covariance, 0.5 matrix square root (the main descriptor), 0.25, and 0 = the projector onto the
   span of the image's centred tokens (every non-zero direction weighted equally: only the subspace remains).
   All powers come from one SVD per image: with Z = U S V^T, C^p = V diag((S^2/N)^p) V^T.
2. Layer: p = 0.5 on DINOv2-G's final-layer (normalized) patch tokens instead of the layer-31 value facet.

Writes results/cov_ablation.json and features/{d}_covabl_{variant}_K.pt.
Run: python -m anisotropy.cov_ablation [--datasets ...]
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.layer31_cov import kernel_align_unif, kernel_evaluate, kernel_report, kernel_whitened_gram
from anisotropy.models import build
from anisotropy.rotation import FAR_M, RES_DIR  # noqa: F401  (FAR_M used by kernel_report)

POWERS = {"l31_cov_p1": 1.0, "l31_cov_p0.5": 0.5, "l31_cov_p0.25": 0.25, "l31_cov_p0": 0.0}
REL_ZERO = 1e-4  # singular values below this fraction of the largest are the centring null space


@torch.no_grad()
def svd_factors(paths, model, key, desc):
    """Per image: V [D, r] (fp16) and the covariance eigenvalues lam = S^2 / N [r] (fp32), on the GPU."""
    V = lams = None  # preallocated on the first batch, filled in place (no torch.cat copy of ~9 GB)
    i = 0
    for x in image_batches(paths, 32, desc=desc):
        z = model(x)[key].float()
        z = z - z.mean(1, keepdim=True)
        _, s, vh = torch.linalg.svd(z, full_matrices=False)
        lam = s ** 2 / z.shape[1]
        lam = torch.where(lam > (REL_ZERO * s[:, :1]) ** 2 / z.shape[1], lam, torch.zeros_like(lam))
        if V is None:
            V = torch.empty(len(paths), vh.shape[2], vh.shape[1], dtype=torch.half, device="cuda")
            lams = torch.empty(len(paths), lam.shape[1], device="cuda")
        V[i:i + len(z)] = vh.transpose(1, 2).half()
        lams[i:i + len(z)] = lam
        i += len(z)
        del z, s, vh, lam
    return V, lams


def power_weights(lam, p):
    """sqrt of the normalized eigenvalues of C^p, so that L = V * w gives L L^T = C^p / ||C^p||_F."""
    lp = torch.where(lam > 0, lam.clamp(min=1e-30) ** p, torch.zeros_like(lam))
    lp = lp / lp.norm(dim=1, keepdim=True)
    return lp.sqrt()


@torch.no_grad()
def kernel_from(V, w, block=128):
    n = V.shape[0]
    K = torch.empty(n, n, device="cuda")

    def mat(s):
        L = V[s].to(w.device).float() * w[s][:, None, :]  # V may live on the CPU (7B factors)
        return torch.bmm(L, L.transpose(1, 2)).flatten(1)

    for i in range(0, n, block):
        A = mat(slice(i, i + block))
        for j in range(i, n, block):
            B = A if j == i else mat(slice(j, j + block))
            K[i:i + block, j:j + block] = A @ B.T
            if j != i:  # the diagonal block is A A^T already (and transposing onto itself aliases)
                K[j:j + block, i:i + block] = K[i:i + block, j:j + block].T
            del B
        del A
    return K


def evaluate(K, n_db, ds):
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
    pos = ds.positives()
    rep, _ = kernel_report(K, utm)
    res = {"retrieval": kernel_evaluate(K, n_db, pos), "spectrum": rep,
           "align_unif": {"raw": kernel_align_unif(K, n_db, pos, 1536 * 1536)}}
    Gw, rank = kernel_whitened_gram(K, n_db)
    res["align_unif"]["whiten"] = kernel_align_unif(Gw, n_db, pos, rank)
    del Gw
    return res


def run(dataset, model, out, out_path):
    ds = load_dataset(dataset)
    n_db, paths = len(ds.db.paths), ds.db.paths + ds.q.paths
    for key, variants in (("value", POWERS), ("patches", {"final_cov_p0.5": 0.5})):
        todo = [v for v in variants if v not in out.get(dataset, {})]
        if not todo:
            continue
        t0 = time.time()
        model.cuda()
        V, lam = svd_factors(paths, model, key, f"{dataset}/{key}")
        model.cpu()  # free ~2.5 GB of GPU for the kernel blocks while the ViT is idle
        torch.cuda.empty_cache()
        print(f"{dataset} {key}: factors {time.time() - t0:.0f}s, {V.numel() * 2 / 2 ** 30:.1f} GB", flush=True)
        for v in todo:
            t1 = time.time()
            K = kernel_from(V, power_weights(lam, variants[v]))
            torch.save({"K": K.cpu(), "n_db": n_db}, FEAT_DIR / f"{dataset}_covabl_{v}_K.pt")
            res = evaluate(K, n_db, ds)
            del K
            torch.cuda.empty_cache()
            res["seconds"] = time.time() - t1
            out.setdefault(dataset, {})[v] = res
            out_path.write_text(json.dumps(out, indent=1))
            r = res["retrieval"]
            print(f"  {v:15s} R@1 raw {r['raw']['1']:5.1f} cen {r['center']['1']:5.1f} wh {r['whiten']['1']:5.1f} "
                  f"wh1024 {r.get('whiten-1024', {}).get('1', float('nan')):5.1f} wh512 {r['whiten-512']['1']:5.1f} | "
                  f"erank {res['spectrum']['eff_rank']:7.1f} mcos {res['spectrum']['mean_cos']:.3f} ({res['seconds']:.0f}s)",
                  flush=True)
        del V, lam
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    a = ap.parse_args()
    out_path = RES_DIR / "cov_ablation.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    model = build("dinov2g")
    for d in a.datasets:
        run(d, model, out, out_path)
