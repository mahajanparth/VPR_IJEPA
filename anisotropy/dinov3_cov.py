"""Second-order pooling of DINOv3 tokens (ViT-B/16, ViT-L/16), scored on the full benchmarks via the kernel route.

Same construction as the ViT-G layer-31 (anisotropy/layer31_cov.py) and MegaLoc (anisotropy/megaloc_cov.py)
covariance descriptors. Each image's 256 tokens Z (after the final norm) give C = Z^T Z / 256 (uncentred: the
Gram / second moment) or the same after removing the image's mean token (covariance); the descriptor is C^p,
flattened and L2-normalized (D^2 dims: 589,824 for ViT-B, 1,048,576 for ViT-L). It is never stored: one SVD per
image gives V, lambda, and the N x N cosine kernel is built from the factors (anisotropy/cov_ablation.kernel_from).
Variants per model m in {dinov3b, dinov3l}:
  {m}_patch_gram     final-layer patch tokens, uncentred second moment, p = 1/2
  {m}_patch_cov      final-layer patch tokens, centred covariance, p = 1/2
  {m}_patch_cov_p025 the same covariance, p = 1/4 (the best power in the ViT-G ablation)
  {m}_mid_cov        block 2/3 * depth patch tokens (through the final norm), centred covariance, p = 1/2
ViT-H+/16 (D = 1280) runs at full size. ViT-7B/16 (D = 4096, 16.7M-dim descriptors) does not fit: its tokens are
first projected onto the top PROJ_DIM = 1024 principal directions of 600 random database images' tokens (fitted
per dataset and token source), so its rows are 1,048,576-d like ViT-L's; the result records the variance kept.
Kernels: features/{dataset}_{variant}_K.pt; results: results/dinov3_cov_full.json.

  python -m anisotropy.dinov3_cov [--models dinov3b dinov3l] [--datasets ...]
  python -m anisotropy.dinov3_cov --verify     # kernel route vs explicit vectors on a 300-image St Lucia slice
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.cov_ablation import REL_ZERO, kernel_from, power_weights
from anisotropy.data import load_dataset
from anisotropy.extract import FEAT_DIR, image_batches
from anisotropy.layer31_cov import kernel_align_unif, kernel_evaluate, kernel_report, kernel_whitened_gram
from anisotropy.models import build
from anisotropy.rotation import RES_DIR

PASSES = {  # (token key, centred?) -> {variant suffix: power}
    ("patches", False): {"patch_gram": 0.5},
    ("patches", True): {"patch_cov": 0.5, "patch_cov_p025": 0.25},
    ("mid", True): {"mid_cov": 0.5},
}
MAX_FULL_DIM = 1536   # above this the D^2 factors are too large; tokens are PCA-projected first
PROJ_DIM = 1024       # = ViT-L's width, so the 7B rows compare with ViT-L at the same descriptor size
PCA_IMAGES = 600      # database images (x 256 tokens) the per-dataset PCA basis is fitted on
SPILL_DIR = Path("/media/parth/Drive/vpr_features/dinov3_cov_spill")  # 7B factor memmaps (deleted after use)


@torch.no_grad()
def svd_factors(paths, model, key, centre, desc, proj=None, device="cuda", bs=32):
    """Per image V [D,r] (fp16) and eigenvalues lam = S^2 / N of the (centred) second moment, preallocated on
    `device`. proj [D_model, D]: tokens are first projected onto a PCA basis (ViT-7B, see PROJ_DIM)."""
    V = lams = None
    i = 0
    for x in image_batches(paths, bs, desc=desc, res=model.res):
        z = model(x)[key].float()
        if proj is not None:
            z = z @ proj
        if centre:
            z = z - z.mean(1, keepdim=True)
        _, s, vh = torch.linalg.svd(z, full_matrices=False)
        lam = s ** 2 / z.shape[1]
        lam = torch.where(lam > (REL_ZERO * s[:, :1]) ** 2 / z.shape[1], lam, torch.zeros_like(lam))
        if V is None:
            V = torch.empty(len(paths), vh.shape[2], vh.shape[1], dtype=torch.half, device=device)
            lams = torch.empty(len(paths), lam.shape[1], device="cuda")
        V[i:i + len(z)] = vh.transpose(1, 2).half().to(device)
        lams[i:i + len(z)] = lam
        i += len(z)
        del z, s, vh, lam
    return V, lams


def evaluate(K, n_db, ds, dim):
    utm = torch.from_numpy(np.concatenate([ds.db.utm, ds.q.utm]))
    pos = ds.positives()
    rep, _ = kernel_report(K, utm)
    rep["dim"] = dim
    res = {"retrieval": kernel_evaluate(K, n_db, pos), "spectrum": rep,
           "align_unif": {"raw": kernel_align_unif(K, n_db, pos, dim)}}
    Gw, rank = kernel_whitened_gram(K, n_db)
    res["align_unif"]["whiten"] = kernel_align_unif(Gw, n_db, pos, rank)
    del Gw
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def pca_bases(model, db_paths, keys, k=None, n_img=PCA_IMAGES, seed=0):
    """Per token source: top-k principal directions [D_model, k] of the tokens of n_img random database images,
    and the fraction of variance they keep. The projection is linear, so per-image centring commutes with it."""
    k = k or PROJ_DIM
    sel = np.random.default_rng(seed).choice(len(db_paths), min(n_img, len(db_paths)), replace=False)
    C, mu, n = {}, {}, 0
    for x in image_batches([db_paths[i] for i in sel], model.bs, desc="pca", res=model.res):
        f = model(x)
        for key in keys:
            z = f[key].double().flatten(0, 1)
            C[key] = C.get(key, 0) + z.T @ z
            mu[key] = mu.get(key, 0) + z.sum(0)
        n += len(x) * f[keys[0]].shape[1]
    out = {}
    for key in keys:
        m = mu[key] / n
        e, U = torch.linalg.eigh(C[key] / n - torch.outer(m, m))
        out[key] = (U.flip(1)[:, :k].float().contiguous(), (e.flip(0)[:k].sum() / e.sum()).item())
    return out


@torch.no_grad()
def big_factors(paths, model, bases, spill):
    """All PASSES in one forward pass (ViT-7B is slow): tokens projected onto `bases`, per-pass SVD factors written
    to fp16 memmaps under `spill` (Eynsham: 3 x 6.3 GB, too much for RAM at once), eigenvalues kept in memory."""
    spill.mkdir(parents=True, exist_ok=True)
    n, r = len(paths), 256
    mm = {pc: np.lib.format.open_memmap(spill / f"{pc[0]}_{int(pc[1])}.npy", "w+", np.float16, (n, PROJ_DIM, r))
          for pc in PASSES}
    lams = {pc: torch.zeros(n, r) for pc in PASSES}
    i = 0
    for x in image_batches(paths, model.bs, desc=f"factors/{len(paths)}", res=model.res):
        f = model(x)
        for key, centre in PASSES:
            z = f[key].float() @ bases[key][0]
            if centre:
                z = z - z.mean(1, keepdim=True)
            _, sv, vh = torch.linalg.svd(z, full_matrices=False)
            lam = sv ** 2 / z.shape[1]
            lam = torch.where(lam > (REL_ZERO * sv[:, :1]) ** 2 / z.shape[1], lam, torch.zeros_like(lam))
            mm[key, centre][i:i + len(z)] = vh.transpose(1, 2).half().cpu().numpy()
            lams[key, centre][i:i + len(z)] = lam.cpu()
        i += len(x)
    for m in mm.values():
        m.flush()
    del mm
    return lams


def run_big(mname, model, dataset, out, out_path):
    """ViT-7B: PCA-1024 projected tokens, one model pass for all variants, factors spilled to SPILL_DIR."""
    ds = load_dataset(dataset)
    n_db, paths = len(ds.db.paths), ds.db.paths + ds.q.paths
    todo = {pc: [s for s in v if f"{mname}_{s}" not in out.get(dataset, {})] for pc, v in PASSES.items()}
    if not any(todo.values()):
        return
    t0 = time.time()
    bases = pca_bases(model, ds.db.paths, sorted({k for k, _ in PASSES}))
    spill = SPILL_DIR / f"{dataset}_{mname}"
    lams = big_factors(paths, model, bases, spill)
    print(f"{dataset} {mname}: PCA + factors {time.time() - t0:.0f}s; variance kept "
          + ", ".join(f"{k} {v[1]:.3f}" for k, v in bases.items()), flush=True)
    model.cpu()  # free the GPU for the kernels (and the other jobs); moved back at the end
    torch.cuda.empty_cache()
    for (key, centre), variants in PASSES.items():
        if not todo[key, centre]:
            continue
        V = torch.from_numpy(np.load(spill / f"{key}_{int(centre)}.npy", mmap_mode="r"))  # page-cached, streamed to the GPU
        lam = lams[key, centre].cuda()
        for s in todo[key, centre]:
            v = f"{mname}_{s}"
            t1 = time.time()
            K = kernel_from(V, power_weights(lam, variants[s]))
            torch.save({"K": K.cpu(), "n_db": n_db}, FEAT_DIR / f"{dataset}_{v}_K.pt")
            res = evaluate(K, n_db, ds, PROJ_DIM ** 2)
            del K
            torch.cuda.empty_cache()
            res["seconds"] = time.time() - t1
            res["pca"] = {"dim": PROJ_DIM, "images": PCA_IMAGES, "variance_kept": bases[key][1]}
            out.setdefault(dataset, {})[v] = res
            out_path.write_text(json.dumps(out, indent=1))
            r = res["retrieval"]
            print(f"  {v:24s} R@1 raw {r['raw']['1']:5.1f} cen {r['center']['1']:5.1f} wh {r['whiten']['1']:5.1f} "
                  f"wh512 {r['whiten-512']['1']:5.1f} | erank {res['spectrum']['eff_rank']:7.1f} "
                  f"mcos {res['spectrum']['mean_cos']:.3f} ({res['seconds']:.0f}s)", flush=True)
        del V, lam
    for f in spill.glob("*.npy"):
        f.unlink()
    model.cuda()


def run(mname, model, dataset, out, out_path):
    ds = load_dataset(dataset)
    n_db, paths = len(ds.db.paths), ds.db.paths + ds.q.paths
    if model.m.embed_dim > MAX_FULL_DIM:  # 7B: 4096^2-dim factors (~24 GB on Eynsham) do not fit -> PCA-1024
        return run_big(mname, model, dataset, out, out_path)
    dim = model.m.embed_dim ** 2
    for (key, centre), variants in PASSES.items():
        todo = [s for s in variants if f"{mname}_{s}" not in out.get(dataset, {})]
        if not todo:
            continue
        t0 = time.time()
        V, lam = svd_factors(paths, model, key, centre, f"{dataset}/{mname}/{key}{'/c' if centre else ''}")
        print(f"{dataset} {mname} {key} centre={centre}: factors {time.time() - t0:.0f}s, {V.numel() * 2 / 2 ** 30:.1f} GB",
              flush=True)
        for s in todo:
            v = f"{mname}_{s}"
            t1 = time.time()
            K = kernel_from(V, power_weights(lam, variants[s]))
            torch.save({"K": K.cpu(), "n_db": n_db}, FEAT_DIR / f"{dataset}_{v}_K.pt")
            res = evaluate(K, n_db, ds, dim)
            del K
            torch.cuda.empty_cache()
            res["seconds"] = time.time() - t1
            out.setdefault(dataset, {})[v] = res
            out_path.write_text(json.dumps(out, indent=1))
            r = res["retrieval"]
            print(f"  {v:24s} R@1 raw {r['raw']['1']:5.1f} cen {r['center']['1']:5.1f} wh {r['whiten']['1']:5.1f} "
                  f"wh512 {r['whiten-512']['1']:5.1f} | erank {res['spectrum']['eff_rank']:7.1f} "
                  f"mcos {res['spectrum']['mean_cos']:.3f} ({res['seconds']:.0f}s)", flush=True)
        del V, lam
        torch.cuda.empty_cache()


@torch.no_grad()
def verify(model, n_db=200, n_q=100):
    """Explicit flattened C^p vectors vs the factor kernel, for the Gram and covariance passes."""
    ds = load_dataset("st_lucia")
    paths = ds.db.paths[:n_db] + ds.q.paths[:n_q]
    for (key, centre), variants in PASSES.items():
        V, lam = svd_factors(paths, model, key, centre, "verify")
        X = []
        for x in image_batches(paths, 16, res=model.res):
            z = model(x)[key].float()
            if centre:
                z = z - z.mean(1, keepdim=True)
            C = z.transpose(1, 2) @ z / z.shape[1]
            e, U = torch.linalg.eigh(C.double())
            X.append((e, U))
        for s, p in variants.items():
            E = []
            for e, U in X:
                ep = torch.where(e > REL_ZERO ** 2 * e[:, -1:], e.clamp(min=0) ** p, torch.zeros_like(e))  # same null-space cut as svd_factors
                E.append(F.normalize((U @ torch.diag_embed(ep) @ U.transpose(1, 2)).flatten(1), dim=-1).float())
            E = torch.cat(E)
            Kx = E @ E.T
            K = kernel_from(V, power_weights(lam, p))
            print(f"verify {key} centre={centre} {s}: max |K - explicit| = {(K - Kx).abs().max().item():.2e}, "
                  f"top-1 agreement {(K[n_db:, :n_db].argmax(1) == Kx[n_db:, :n_db].argmax(1)).float().mean().item():.3f}")
            del E, Kx, K
        del V, lam, X
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["dinov3b", "dinov3l", "dinov3h", "dinov3_7b"])
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    out_path = RES_DIR / "dinov3_cov_full.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for mname in a.models:
        model = build(mname)
        if a.verify:
            verify(model)
            break
        for d in a.datasets:
            run(mname, model, d, out, out_path)
        del model
        torch.cuda.empty_cache()
