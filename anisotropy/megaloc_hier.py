"""Multi-level (hierarchical) MegaLoc descriptor: per-level patch covariance sqrt at several backbone depths.

Levels are the outputs of transformer layers 8, 10 and 12 of MegaLoc's fine-tuned DINOv2-B/14 (block indices 7, 9,
11), each passed through the backbone's final LayerNorm (as the layer-12 tokens already are; --no-final-norm skips
it). Per level, x_l = flattened, L2-normalized sqrt of the centred 768 x 768 patch covariance (589,824-d), exactly
the megaloc_patch_cov descriptor of anisotropy/megaloc_cov.py. Combinations:
  concat  [x_8, x_10, x_12] / sqrt(3)              kernel (K_8 + K_10 + K_12) / 3
  sum     (x_8 + x_10 + x_12), L2-normalized       needs the cross-level terms, so the summed sqrt(C) is
                                                    materialized per block of images, in the same pass as the K_l
Kernels are cached in features/{dataset}_megaloc_hier_{L8,L10,L12,concat,sum}_K.pt, spectra go to
results/megaloc_hier_spectrum_*.npy and all numbers to results/megaloc_hier_full.json.

  PYTHONPATH=. python -m anisotropy.megaloc_hier [--levels 8 10 12] [--datasets ...] [--no-final-norm]
  PYTHONPATH=. python -m anisotropy.megaloc_hier --verify   # tokens, kernel route vs explicit vectors, L12 vs cache
"""
import argparse
import json
import time
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

from anisotropy.data import load_dataset
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from tqdm import tqdm

from anisotropy.extract import FEAT_DIR, preprocess
from anisotropy.layer31_cov import cov_factor, kernel_align_unif, kernel_evaluate, kernel_report, kernel_whitened_gram
from anisotropy.models import build
from anisotropy.rotation import RES_DIR

DIM = 768 * 768
GPU_MIN_FREE_GB = 20


N_REPAIRED = 0


def image_batches(paths, bs=32, desc=None):
    """extract.image_batches with a guard: the GPU decode + preprocess occasionally returns a corrupted image (seen:
    the top rows of a batch's first image, after large allocations), so every batch is decoded twice and any image
    on which the two disagree is taken from whichever copy is closer to a CPU decode."""
    global N_REPAIRED
    dec = lambda data: preprocess(decode_jpeg(data, mode=ImageReadMode.RGB, device="cuda"))  # noqa: E731
    for i in tqdm(range(0, len(paths), bs), desc=desc, leave=False):
        data = [read_file(p) for p in paths[i:i + bs]]
        x, y = dec(data), dec(data)
        for k in (x != y).flatten(1).any(1).nonzero().flatten().tolist():
            ref = preprocess([decode_jpeg(data[k], mode=ImageReadMode.RGB).cuda()]).float()[0]
            if (y[k].float() - ref).abs().max() < (x[k].float() - ref).abs().max():
                x[k] = y[k]
            N_REPAIRED += 1
            print(f"[decode guard] {paths[i + k]}: GPU decodes disagreed, kept the one closer to the CPU decode",
                  flush=True)
        yield x


@torch.no_grad()
def hier_tokens(model, x, levels, final_norm=True):
    """MegaLoc backbone forward (third_party/MegaLoc DINOv2.forward) -> {level: patch tokens [B,256,768]}."""
    bb = model.m.backbone
    B, _, H, W = x.shape
    t = torch.cat((bb.cls_token.expand(B, -1, -1), bb.patch_embed(x)), dim=1)
    t = t + bb.interpolate_pos_encoding(t, H, W)
    out = {}
    for i, block in enumerate(bb.blocks):
        t = block(t)
        if i + 1 in levels:
            out[i + 1] = (bb.norm(t) if final_norm else t)[:, 1:]
        if i + 1 >= max(levels):
            break
    return out


class Factors:
    """Per-level cov factors [n_lev, N, 768, 256] fp16, on the GPU or in a disk memmap streamed in chunks."""

    def __init__(self, n_lev, n, path=None):
        self.path = path
        shape = (n_lev, n, 768, 256)
        if path is None:
            self.data = torch.empty(shape, dtype=torch.float16, device="cuda")
        else:
            self.mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
            self.data = torch.from_numpy(self.mm)

    def put(self, i, L):                                        # L [n_lev, b, 768, 256]
        if self.path is None:
            self.data[:, i:i + L.shape[1]] = L
        else:
            self.mm[:, i:i + L.shape[1]] = L.cpu().numpy()

    def get(self, s):
        return self.data[:, s].cuda(non_blocking=True)

    def close(self):
        if self.path is not None:
            self.mm.flush()
            del self.data, self.mm
            self.path.unlink()
        else:
            del self.data
        torch.cuda.empty_cache()


@torch.no_grad()
def compute_factors(paths, model, levels, final_norm, store, desc):
    i = 0
    for x in image_batches(paths, 32, desc=desc):
        tok = hier_tokens(model, x, levels, final_norm)
        store.put(i, torch.stack([cov_factor(tok[l]) for l in levels]))
        i += x.shape[0]


@torch.no_grad()
def hier_kernels(store, n, block=256, chunk=None):
    """One pass over block pairs -> per-level kernels K_l, the summed-vector kernel K_sum, and per-image cross-level
    inner products <x_l, x_m>. chunk: images per factor chunk held on the GPU (None = all, factors already there)."""
    n_lev = store.data.shape[0]
    chunk = chunk or n
    K = torch.empty(n_lev, n, n, device="cuda")
    G = torch.empty(n, n, device="cuda")                        # <s_a, s_b>, s = sum_l x_l (unnormalized)
    pairs = list(combinations(range(n_lev), 2))
    cross = torch.empty(len(pairs), n, device="cuda")

    def mats(Fc, s):                                            # [n_lev, b, D*D] fp32 and their sum
        f = Fc[:, s].float()
        A = torch.matmul(f, f.transpose(2, 3)).flatten(2)
        return A, A.sum(0)

    for ci in range(0, n, chunk):
        Fa = store.get(slice(ci, ci + chunk))
        na = Fa.shape[1]
        for cj in range(ci, n, chunk):
            Fb = Fa if cj == ci else store.get(slice(cj, cj + chunk))
            nb = Fb.shape[1]
            for i in range(0, na, block):
                A, As = mats(Fa, slice(i, i + block))
                gi = slice(ci + i, ci + i + A.shape[1])
                for j in range(i if cj == ci else 0, nb, block):
                    if cj == ci and j == i:
                        Bm, Bs = A, As
                        for p, (l, m) in enumerate(pairs):
                            cross[p, gi] = (A[l] * A[m]).sum(1)
                    else:
                        Bm, Bs = mats(Fb, slice(j, j + block))
                    gj = slice(cj + j, cj + j + Bm.shape[1])
                    for l in range(n_lev):
                        K[l, gi, gj] = A[l] @ Bm[l].T
                        K[l, gj, gi] = K[l, gi, gj].T
                    G[gi, gj] = As @ Bs.T
                    G[gj, gi] = G[gi, gj].T
                    del Bm, Bs
                del A, As
            del Fb
        del Fa
        torch.cuda.empty_cache()
    nrm = torch.diagonal(G).clamp(min=1e-12).sqrt()
    G /= nrm[:, None]
    G /= nrm[None, :]
    return K, G, cross                                          # cross rows follow combinations(levels, 2)


def names_for(levels, final_norm):
    sfx = "" if final_norm else "_nonorm"
    return [f"megaloc_hier_L{l}{sfx}" for l in levels] + [f"megaloc_hier_concat{sfx}", f"megaloc_hier_sum{sfx}"]


def gpu_free_gb():
    free, _ = torch.cuda.mem_get_info()
    return free / 2 ** 30


@torch.no_grad()
def build_kernels(dataset, model, levels, final_norm, force_memmap=False):
    """Compute (or load) the kernels of every descriptor; returns {name: K (cpu)}, n_db, cross-level stats."""
    ds = load_dataset(dataset)
    n_db = len(ds.db.paths)
    names = names_for(levels, final_norm)
    paths = {nm: FEAT_DIR / f"{dataset}_{nm}_K.pt" for nm in names}
    if all(p.exists() for p in paths.values()):
        blobs = {nm: torch.load(p) for nm, p in paths.items()}
        return {nm: b["K"] for nm, b in blobs.items()}, n_db, blobs[names[-1]].get("cross")
    allp = ds.db.paths + ds.q.paths
    n = len(allp)
    need = len(levels) * n * 768 * 256 * 2 / 2 ** 30
    free = gpu_free_gb()
    on_gpu = free >= max(GPU_MIN_FREE_GB, need + 6) and not force_memmap
    print(f"{dataset}: n={n}, factors {need:.1f} GB, GPU free {free:.1f} GB -> {'GPU' if on_gpu else 'memmap'}",
          flush=True)
    store = Factors(len(levels), n, None if on_gpu else FEAT_DIR / f"{dataset}_megaloc_hier_factors.tmp.npy")
    t0 = time.time()
    try:
        compute_factors(allp, model, levels, final_norm, store, f"{dataset}/hier-factors")
        t1 = time.time()
        Ks, Gs, cross = hier_kernels(store, n, block=128, chunk=None if on_gpu else 1024)
    finally:
        store.close()
    print(f"{dataset}: factors {t1 - t0:.0f}s, kernels {time.time() - t1:.0f}s, decode repairs so far {N_REPAIRED}",
          flush=True)
    cross = {f"L{a}-L{b}": {"mean": c.mean().item(), "std": c.std().item(), "min": c.min().item(),
                            "max": c.max().item()} for (a, b), c in zip(combinations(levels, 2), cross)}
    Kcat = Ks.mean(0)
    out = {nm: Ks[i].cpu() for i, nm in enumerate(names[:len(levels)])}
    out[names[-2]], out[names[-1]] = Kcat.cpu(), Gs.cpu()
    del Ks, Gs, Kcat
    torch.cuda.empty_cache()
    for nm, K in out.items():
        torch.save({"K": K, "n_db": n_db, "levels": levels, "final_norm": final_norm,
                    **({"cross": cross} if nm == names[-1] else {})}, paths[nm])
    return out, n_db, cross


@torch.no_grad()
def evaluate_kernel(K, dataset, name, dim):
    """Same numbers as megaloc_cov.run."""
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
    np.save(RES_DIR / f"megaloc_hier_spectrum_{name.removeprefix('megaloc_hier_')}_{dataset}.npy", ev)
    res["seconds"] = time.time() - t0
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return res


def retry_oom(fn, tries=20, wait=60):
    """The GPU is shared: on OOM free everything, wait and retry; after the first OOM fn(True) asks for the memmap."""
    import gc
    for t in range(tries):
        try:
            return fn(t > 0)
        except torch.OutOfMemoryError as e:
            msg = str(e).splitlines()[0]
        gc.collect()                                            # outside the except: the traceback is gone
        torch.cuda.empty_cache()
        print(f"[OOM] attempt {t + 1}: {msg}; GPU free {gpu_free_gb():.1f} GB, retrying in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError("out of GPU memory after retries")


def main(levels, datasets, final_norm, force_memmap=False):
    out_path = RES_DIR / "megaloc_hier_full.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    model = None
    names = names_for(levels, final_norm)
    for d in datasets:
        if model is None and not all((FEAT_DIR / f"{d}_{nm}_K.pt").exists() for nm in names):
            model = build("megaloc")
        Ks, _, cross = retry_oom(lambda m: build_kernels(d, model, levels, final_norm, force_memmap or m))
        out.setdefault("cross_level" + ("" if final_norm else "_nonorm"), {})[d] = cross
        print(d, "cross-level <x_l, x_m>", {k: round(v["mean"], 4) for k, v in (cross or {}).items()}, flush=True)
        for nm in names:
            dim = DIM * len(levels) if "concat" in nm else DIM
            K = Ks.pop(nm)
            r = retry_oom(lambda _: evaluate_kernel(K, d, nm, dim))
            out.setdefault(nm, {})[d] = r
            out_path.write_text(json.dumps(out, indent=1))
            print(d, nm, {m: round(x["1"], 2) for m, x in r["retrieval"].items()}, "R@5 raw",
                  round(r["retrieval"]["raw"]["5"], 2),
                  {k: round(r["spectrum"][k], 3) for k in ("eff_rank", "mean_cos", "var_top10")},
                  {k: round(r["align_unif"]["raw"][k], 3) for k in ("alignment", "alignment_rel", "uniformity_gap")},
                  f"{r['seconds']:.0f}s peak {r['peak_gpu_gb']:.1f} GB", flush=True)
        torch.cuda.empty_cache()


def sqrt_cov32(v):
    """layer31_cov.sqrt_cov kept in fp32 (its fp16 output alone costs ~1e-2 in the cosines)."""
    z = v.float()
    z = z - z.mean(1, keepdim=True)
    _, s, vh = torch.linalg.svd(z, full_matrices=False)
    return F.normalize((vh.transpose(1, 2) @ torch.diag_embed(s / z.shape[1] ** 0.5) @ vh).flatten(1), dim=-1)


@torch.no_grad()
def verify(levels, final_norm, n_db=200, n_q=100):
    """(1) layer-12 tokens == model output, (2) kernel route == explicit vectors on a St Lucia slice (GPU and memmap
    stores), (3) the full St Lucia L12 kernel == the cached megaloc_patch_cov kernel."""
    from anisotropy.retrieval import fit_whitening, transform
    model = build("megaloc")
    ds = load_dataset("st_lucia")
    paths = ds.db.paths[:n_db] + ds.q.paths[:n_q]
    n = len(paths)

    x = next(image_batches(paths[:32], 32))
    tok = hier_tokens(model, x, levels, final_norm)
    if 12 in levels and final_norm:
        print(f"[tokens] max |hier L12 - model patches| = {(tok[12].float() - model(x)['patches'].float()).abs().max():.2e}")

    X = {l: [] for l in levels}
    for x in image_batches(paths, 32, desc="verify"):
        tok = hier_tokens(model, x, levels, final_norm)
        for l in levels:
            X[l].append(sqrt_cov32(tok[l]))
    X = {l: torch.cat(v) for l, v in X.items()}
    Xcat = torch.cat([X[l] for l in levels], 1) / len(levels) ** 0.5
    Xsum = F.normalize(sum(X.values()), dim=-1)

    st_gpu = Factors(len(levels), n)
    compute_factors(paths, model, levels, final_norm, st_gpu, "verify-factors")
    Kg, Gg, crossg = hier_kernels(st_gpu, n, block=64)
    st_mm = Factors(len(levels), n, FEAT_DIR / "st_lucia_megaloc_hier_verify.tmp.npy")
    st_mm.put(0, st_gpu.data)
    st_gpu.close()
    Km, Gm, _ = hier_kernels(st_mm, n, block=64, chunk=128)
    st_mm.close()
    print(f"[memmap] max |K_l gpu - memmap| = {(Kg - Km).abs().max():.2e}, sum {(Gg - Gm).abs().max():.2e}")
    pos = [p[p < n_db] for p in ds.positives()[:n_q]]
    for i, l in enumerate(levels):
        print(f"[L{l}] max |K - X X^T| = {(Kg[i] - X[l] @ X[l].T).abs().max():.2e}")
    for (a, b), c in zip(combinations(levels, 2), crossg):
        print(f"[cross {a}-{b}] max |kernel - explicit| = {(c - (X[a] * X[b]).sum(1)).abs().max():.2e}, "
              f"mean {c.mean():.4f}")
    for name, K, Xe in (("concat", Kg.mean(0), Xcat), ("sum", Gg, Xsum)):
        Kx = Xe @ Xe.T
        top_raw = (K[n_db:, :n_db].argmax(1) == Kx[n_db:, :n_db].argmax(1)).float().mean().item()
        mu, W = fit_whitening(Xe[:n_db])
        Sx = transform(Xe[n_db:], "w", mu, W) @ transform(Xe[:n_db], "w", mu, W).T
        del mu, W
        torch.cuda.empty_cache()
        Sk = kernel_evaluate(K, n_db, pos, dims=(None,), return_sims=True)
        print(f"[{name}] dim {Xe.shape[1]}: max |K - X X^T| = {(K - Kx).abs().max():.2e}, raw top-1 agreement "
              f"{top_raw:.3f}; whitened sims max err {(Sk - Sx).abs().max():.2e}, top-1 agreement "
              f"{(Sk.argmax(1) == Sx.argmax(1)).float().mean().item():.3f}")
        print(f"   kernel {kernel_evaluate(K, n_db, pos, dims=(None, 64))}")
    del X, Xcat, Xsum, Kg, Gg, Km, Gm
    torch.cuda.empty_cache()

    if 12 in levels and final_norm:                             # full St Lucia (cached for the main run)
        Ks, n_full_db, _ = build_kernels("st_lucia", model, levels, final_norm)
        K12 = Ks["megaloc_hier_L12"]
        ref = torch.load(FEAT_DIR / "st_lucia_megaloc_patch_cov_K.pt")["K"]
        print(f"[full L12] max |K - megaloc_patch_cov K| = {(K12 - ref).abs().max():.2e}")
        r = kernel_evaluate(K12.cuda(), n_full_db, ds.positives())
        print("[full L12] R@1", {m: round(v["1"], 2) for m, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, default=[8, 10, 12])
    ap.add_argument("--datasets", nargs="+", default=["st_lucia", "nordland", "eynsham"])
    ap.add_argument("--verify", action="store_true", help="check tokens and the kernel route on St Lucia")
    ap.add_argument("--no-final-norm", action="store_true", help="raw intermediate tokens (no final LayerNorm)")
    ap.add_argument("--memmap", action="store_true", help="keep factors in a disk memmap even if the GPU has room")
    a = ap.parse_args()
    lv = sorted(a.levels)
    if a.verify:
        verify(lv, not a.no_final_norm)
    else:
        main(lv, a.datasets, not a.no_final_norm, a.memmap)
