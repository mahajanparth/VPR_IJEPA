"""Anisotropy metrics for a point cloud X [N,D] (rows L2-normalized descriptors), and the
spatial autocorrelation of patch-token grids."""
import math

import numpy as np
import torch
import torch.nn.functional as F


def spectrum(X):
    """Eigenvalues (descending) of the covariance of X; uses the Gram matrix when D > N."""
    X = X.float()
    mu = X.mean(0, keepdim=True)
    n, d = X.shape
    if d > n:  # Gram matrix from column blocks: only ~n*4096 floats of X on the GPU at a time (VLAD is 49k-d)
        c = torch.zeros(n, n, device="cuda", dtype=torch.float64)
        for s in range(0, d, 4096):
            xb = (X[:, s:s + 4096] - mu[:, s:s + 4096]).cuda()
            c += (xb @ xb.T).double()
            del xb
    else:
        x = (X - mu).cuda()
        c = (x.T @ x).double()
        del x
    if c.shape[0] > 4096:  # the GPU eigensolver needs ~4 GB of workspace here; the CPU needs no GPU memory
        c = c.cpu()
        torch.cuda.empty_cache()
    ev = torch.linalg.eigvalsh(c / n).flip(0).clamp(min=0)
    return ev.cpu().numpy()


def isoscore(ev, dim):
    """IsoScore (Rudman et al., 2022) from the PCA variance vector. 1 = isotropic, 0 = one direction.
    `dim` is the ambient dimension; eigenvalues beyond len(ev) are zero."""
    s = np.zeros(dim)
    s[: min(len(ev), dim)] = ev[:dim]
    n = dim
    s_hat = math.sqrt(n) * s / np.linalg.norm(s)
    delta = np.linalg.norm(s_hat - 1) / math.sqrt(2 * (n - math.sqrt(n)))
    k = (n - delta ** 2 * (n - math.sqrt(n))) ** 2 / n ** 2
    return (n * k - 1) / (n - 1)


def mean_cosine(X, n_pairs=200_000, exclude=None, seed=0):
    """Average cosine of random pairs. `exclude(i,j)->bool mask` drops true matches."""
    g = torch.Generator().manual_seed(seed)
    i = torch.randint(0, X.shape[0], (n_pairs,), generator=g)
    j = torch.randint(0, X.shape[0], (n_pairs,), generator=g)
    keep = i != j
    if exclude is not None:
        keep &= ~exclude(i, j)
    i, j = i[keep], j[keep]
    x = F.normalize(X.float(), dim=-1)
    tot = 0.0
    step = max(1, min(10_000, 50_000_000 // x.shape[1]))  # ~200 MB per operand; VLAD is 49k-d
    for s in range(0, len(i), step):
        tot += (x[i[s:s + step]].cuda() * x[j[s:s + step]].cuda()).sum(-1).sum().item()
    return tot / len(i)


def random_project(X, dim=1024, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = torch.randn(X.shape[1], dim, generator=g) / math.sqrt(dim)
    return F.normalize(X.float() @ R, dim=-1)


def anisotropy_report(X, exclude=None, proj_dim=1024):
    """Everything in Experiment A for one descriptor set."""
    X = F.normalize(X.float(), dim=-1)
    ev = spectrum(X)
    p = ev / ev.sum()
    nz = p[p > 0]
    rep = {
        "dim": X.shape[1],
        "n": X.shape[0],
        "mean_cos": mean_cosine(X, exclude=exclude),
        "mean_norm": X.mean(0).norm().item(),            # 0 = centred cloud, 1 = all identical
        "var_top1": float(p[0]),
        "var_top10": float(p[:10].sum()),
        "eff_rank": float(np.exp(-(nz * np.log(nz)).sum())),
        "part_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
        "isoscore": isoscore(ev, X.shape[1]),
    }
    Xp = random_project(X, proj_dim)
    evp = spectrum(Xp)
    rep[f"isoscore@{proj_dim}"] = isoscore(evp, proj_dim)
    rep[f"mean_cos@{proj_dim}"] = mean_cosine(Xp, exclude=exclude)
    return rep, ev


def gaussian_baseline(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g)


@torch.no_grad()
def spatial_autocorr(patches, grid=16, max_off=8, center=True):
    """patches [n, grid*grid, D] -> C [2*max_off+1, 2*max_off+1]: mean cosine between tokens at
    offset (dy, dx). Tokens are centred by the dataset-mean token first, so the shared
    (anisotropic) component does not inflate every correlation."""
    x = patches.float().cuda()
    if center:
        x = x - x.mean((0, 1), keepdim=True)
    x = F.normalize(x, dim=-1).view(x.shape[0], grid, grid, -1)
    size = 2 * max_off + 1
    C = torch.zeros(size, size)
    for dy in range(-max_off, max_off + 1):
        for dx in range(-max_off, max_off + 1):
            a = x[:, max(0, -dy):grid - max(0, dy), max(0, -dx):grid - max(0, dx)]
            b = x[:, max(0, dy):grid + min(0, dy), max(0, dx):grid + min(0, dx)]
            C[dy + max_off, dx + max_off] = (a * b).sum(-1).mean().item()
    return C


def directional_stats(C, max_d=6):
    """Integral correlation length along 0 (horizontal), 90 (vertical), 45, 135 degrees, using
    offsets d=1..max_d (diagonals at true distance d*sqrt(2), reported as-is)."""
    m = C.shape[0] // 2
    h = np.mean([C[m, m + d] for d in range(1, max_d + 1)] + [C[m, m - d] for d in range(1, max_d + 1)])
    v = np.mean([C[m + d, m] for d in range(1, max_d + 1)] + [C[m - d, m] for d in range(1, max_d + 1)])
    d45 = np.mean([C[m - d, m + d] for d in range(1, max_d // 2 + 1)] + [C[m + d, m - d] for d in range(1, max_d // 2 + 1)])
    d135 = np.mean([C[m + d, m + d] for d in range(1, max_d // 2 + 1)] + [C[m - d, m - d] for d in range(1, max_d // 2 + 1)])
    return {"horiz": float(h), "vert": float(v), "diag45": float(d45), "diag135": float(d135),
            "h_over_v": float(h / v)}
