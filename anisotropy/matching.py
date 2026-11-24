"""Experiment F: does whitening DINOv2 patch tokens help brute-force correspondence matching? (HPatches)

DINOv2 ViT-G/14 final patch tokens, one keypoint per patch centre (squash-resize to res x res).
Descriptors are matched by mutual nearest neighbour (no ratio test) under:
  raw                 normalize(x), cosine
  {global,pair}_center      normalize(x - mu), cosine            (anisotropy removal only)
  {global,pair}_whiten      (x - mu) W, -euclidean               (= Mahalanobis distance in raw space)
  {global,pair}_whiten_l2   normalize((x - mu) W), cosine
global = mu, W fitted once on tokens from all benchmark images (unsupervised, uses test images).
pair   = mu, W fitted on the 2 x N tokens of the pair itself, with covariance shrinkage
         W = P (L + d mean(L))^-1/2 for each d in --shrink (2048 samples vs 1535 dims is too noisy otherwise).
SuperPoint + LightGlue at original resolution is an off-the-shelf reference.

Metrics (overall / illumination / viewpoint, mean over pairs):
  MMA@t : fraction of matches whose GT-projected kp1 lies within t px of kp2, t in the res x res frame of
          image 2 (14 px = one patch), so DINO and LightGlue are scored on the same scale.
  oracle: MMA of the ideal patch-level matcher (each patch -> patch centre nearest its GT projection).
  H acc : fraction of pairs whose RANSAC (MAGSAC) homography has mean corner error < t px (original pixels).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from anisotropy.extract import MEAN, STD, _resize
from anisotropy.models import build
from anisotropy.retrieval import fit_whitening
from anisotropy.rotation import RES_DIR

HP_ROOT = Path(__file__).resolve().parent.parent / "data" / "hpatches" / "hpatches-sequences-release"
# D2-Net protocol: drop the 8 sequences with very large images.
EXCLUDE = {"i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding",
           "v_artisans", "v_astronautis", "v_talent"}
MMA_T = (3.5, 7.0, 14.0, 28.0)      # res-frame px: 1/4, 1/2, 1, 2 patches
H_T = (3, 5, 10, 20)                # original px, mean corner error
PATCH = 14


def sequences(limit=None):
    seqs = sorted(p for p in HP_ROOT.iterdir() if p.is_dir() and p.name not in EXCLUDE)
    if limit:  # balanced subset for smoke tests
        seqs = [s for s in seqs if s.name[0] == "i"][:limit] + [s for s in seqs if s.name[0] == "v"][:limit]
    return seqs


def read(path):
    return torch.from_numpy(np.ascontiguousarray(cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1])).permute(2, 0, 1)


def patch_centres(res):
    g = res // PATCH
    c = (torch.arange(g, dtype=torch.float64) + 0.5) * PATCH
    yy, xx = torch.meshgrid(c, c, indexing="ij")    # DINOv2 tokens are row-major over the grid
    return torch.stack([xx.flatten(), yy.flatten()], 1).numpy()   # [N,2] (x, y) in res frame


def to_orig(kp_res, hw, res):
    return kp_res * np.array([hw[1] / res, hw[0] / res])


def to_res(kp_orig, hw, res):
    return kp_orig * np.array([res / hw[1], res / hw[0]])


def project(H, kp):
    p = np.concatenate([kp, np.ones((len(kp), 1))], 1) @ H.T
    return p[:, :2] / p[:, 2:3]


@torch.no_grad()
def encode_all(model, seqs, res):
    """{seq: [(tokens [N,D] half cuda, (H,W)) for the 6 images]}"""
    out = {}
    for s in tqdm(seqs, desc="encode", leave=False):
        items = []
        for k in range(1, 7):
            img = read(s / f"{k}.ppm")
            x = ((_resize(img.cuda(), res)[None] / 255.0 - MEAN) / STD).half()
            items.append((model(x)["patches"][0], tuple(img.shape[1:])))
        out[s.name] = items
    return out


def mnn(d1, d2, metric):
    """Mutual nearest neighbours: returns (i1, i2) index arrays."""
    S = d1 @ d2.T if metric == "cos" else -torch.cdist(d1, d2)
    nn12, nn21 = S.argmax(1), S.argmax(0)
    i1 = torch.arange(len(d1), device=d1.device)
    keep = nn21[nn12] == i1
    return i1[keep].cpu().numpy(), nn12[keep].cpu().numpy()


def variants(t1, t2, glob, shrinks):
    """All descriptor variants for one pair: {name: (desc1, desc2, metric)}."""
    x1, x2 = t1.float(), t2.float()
    out = {"raw": (F.normalize(x1, dim=-1), F.normalize(x2, dim=-1), "cos")}

    def add(prefix, mu, W):
        c1, c2 = x1 - mu, x2 - mu
        w1, w2 = c1 @ W, c2 @ W
        out[f"{prefix}_whiten"] = (w1, w2, "euc")
        out[f"{prefix}_whiten_l2"] = (F.normalize(w1, dim=-1), F.normalize(w2, dim=-1), "cos")
        return c1, c2

    c1, c2 = add("global", *glob)
    out["global_center"] = (F.normalize(c1, dim=-1), F.normalize(c2, dim=-1), "cos")
    both = torch.cat([x1, x2])
    mu_p = both.mean(0, keepdim=True)
    out["pair_center"] = (F.normalize(x1 - mu_p, dim=-1), F.normalize(x2 - mu_p, dim=-1), "cos")
    for d in shrinks:
        add(f"pair@{d:g}", *fit_whitening(both, shrink=d))
    return out


def corner_error(H_est, H_gt, hw):
    if H_est is None:
        return np.inf
    h, w = hw
    c = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float64)
    return float(np.linalg.norm(project(H_est, c) - project(H_gt, c), axis=1).mean())


def score_pair(kp1, kp2, H_gt, hw2, res, ransac_px):
    """kp1, kp2: matched keypoints [M,2] in ORIGINAL pixels. Returns MMA list, corner error, #matches."""
    if len(kp1) == 0:
        return [0.0] * len(MMA_T), np.inf, 0
    err = np.linalg.norm(to_res(project(H_gt, kp1), hw2, res) - to_res(kp2, hw2, res), axis=1)
    mma = [float((err <= t).mean()) for t in MMA_T]
    H_est = None
    if len(kp1) >= 4:
        H_est, _ = cv2.findHomography(kp1, kp2, cv2.USAC_MAGSAC, ransac_px, maxIters=10000, confidence=0.9999)
    return mma, None if H_est is None else H_est, len(kp1)


def oracle_mma(H_gt, hw1, hw2, res):
    """Best achievable patch-level MMA: every patch of image 1 that lands inside image 2 is matched to
    the patch centre nearest its GT projection."""
    kp = patch_centres(res)
    proj = to_res(project(H_gt, to_orig(kp, hw1, res)), hw2, res)
    inside = (proj >= 0).all(1) & (proj < res).all(1)
    nearest = (np.floor(proj[inside] / PATCH) + 0.5) * PATCH
    err = np.linalg.norm(proj[inside] - nearest, axis=1)
    return [float((err <= t).mean()) for t in MMA_T]


class Accumulator:
    def __init__(self):
        self.rows = {}   # name -> list of (split, mma[], corner_err, n)

    def add(self, name, split, mma, cerr, n):
        self.rows.setdefault(name, []).append((split, mma, cerr, n))

    def summary(self):
        out = {}
        for name, rows in self.rows.items():
            out[name] = {}
            for split in ("all", "i", "v"):
                r = [x for x in rows if split == "all" or x[0] == split]
                if not r:
                    continue
                per_pair = np.array([x[1] for x in r])
                mma = per_pair.mean(0)
                correct = (per_pair * np.array([x[3] for x in r])[:, None]).mean(0)  # recall-side view
                ce = np.array([x[2] for x in r])
                out[name][split] = {"mma": {f"{t:g}": float(m) for t, m in zip(MMA_T, mma)},
                                    "n_correct": {f"{t:g}": float(c) for t, c in zip(MMA_T, correct)},
                                    "h_acc": {str(t): float((ce < t).mean()) for t in H_T},
                                    "n_matches": float(np.mean([x[3] for x in r])), "n_pairs": len(r)}
        return out


def run_lightglue(seqs, acc, res):
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import rbd
    ext = SuperPoint(max_num_keypoints=2048).eval().cuda()
    lg = LightGlue(features="superpoint").eval().cuda()
    for s in tqdm(seqs, desc="lightglue", leave=False):
        im = [read(s / f"{k}.ppm").cuda().float() / 255.0 for k in range(1, 7)]
        with torch.no_grad():
            f1 = ext.extract(im[0], resize=1024)
            for k in range(2, 7):
                fk = ext.extract(im[k - 1], resize=1024)
                m = rbd(lg({"image0": f1, "image1": fk}))["matches"].cpu().numpy()
                kp1 = rbd(f1)["keypoints"].cpu().numpy()[m[:, 0]].astype(np.float64)
                kp2 = rbd(fk)["keypoints"].cpu().numpy()[m[:, 1]].astype(np.float64)
                H_gt = np.loadtxt(s / f"H_1_{k}")
                hw2 = tuple(im[k - 1].shape[1:])
                mma, H_est, n = score_pair(kp1, kp2, H_gt, hw2, res, ransac_px=3.0)
                acc.add("superpoint_lightglue", s.name[0], mma,
                        corner_error(H_est, H_gt, tuple(im[0].shape[1:])), n)


def main(a):
    torch.manual_seed(a.seed)
    seqs = sequences(a.limit)
    print(f"HPatches: {len(seqs)} sequences ({sum(s.name[0] == 'i' for s in seqs)} illum), res {a.res}")
    t0 = time.time()
    model = build("dinov2g")
    tok = encode_all(model, seqs, a.res)
    del model
    torch.cuda.empty_cache()

    rng = torch.Generator(device="cuda").manual_seed(a.seed)
    sample = torch.cat([t[torch.randperm(len(t), generator=rng, device="cuda")[:a.global_per_image]]
                        for items in tok.values() for t, _ in items])
    mu_g, W_g = fit_whitening(sample)
    print("global whitening on", tuple(sample.shape), "rank", W_g.shape[1])

    kp_res = patch_centres(a.res)
    acc = Accumulator()
    for s in tqdm(seqs, desc="match", leave=False):
        t1, hw1 = tok[s.name][0]
        kp1_all = to_orig(kp_res, hw1, a.res)
        # RANSAC threshold for patch-quantized matches: half a patch, in original pixels of image 2
        for k in range(2, 7):
            t2, hw2 = tok[s.name][k - 1]
            H_gt = np.loadtxt(s / f"H_1_{k}")
            kp2_all = to_orig(kp_res, hw2, a.res)
            ransac_px = 0.5 * PATCH * max(hw2) / a.res
            acc.add("grid_oracle", s.name[0], oracle_mma(H_gt, hw1, hw2, a.res), np.nan, len(kp_res))
            for name, (d1, d2, metric) in variants(t1, t2, (mu_g, W_g), a.shrink).items():
                i1, i2 = mnn(d1, d2, metric)
                mma, H_est, n = score_pair(kp1_all[i1], kp2_all[i2], H_gt, hw2, a.res, ransac_px)
                acc.add(name, s.name[0], mma, corner_error(H_est, H_gt, hw1), n)
    if not a.skip_lightglue:
        run_lightglue(seqs, acc, a.res)

    summ = acc.summary()
    print(f"{'variant':24s} " + " ".join(f"MMA@{t:g}" for t in MMA_T) + "  " + " ".join(f"H<{t}" for t in H_T)
          + "   #m  #ok@14")
    for name, r in summ.items():
        x = r["all"]
        print(f"{name:24s} " + " ".join(f"{x['mma'][f'{t:g}']:7.3f}" for t in MMA_T) + "  "
              + " ".join(f"{x['h_acc'][str(t)]:4.2f}" for t in H_T) + f"  {x['n_matches']:5.0f}"
              + f"  {x['n_correct']['14']:5.0f}")
    tag = "" if a.limit is None else f"_limit{a.limit}"
    RES_DIR.mkdir(exist_ok=True)
    out = RES_DIR / f"matching_hpatches{tag}.json"
    out.write_text(json.dumps({"config": vars(a), "mma_thresholds_res_px": MMA_T, "h_thresholds_px": H_T,
                               "n_sequences": len(seqs), "global_whiten_rank": W_g.shape[1],
                               "results": summ, "minutes": (time.time() - t0) / 60}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--shrink", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    ap.add_argument("--global-per-image", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="first N illumination + N viewpoint sequences")
    ap.add_argument("--skip-lightglue", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
