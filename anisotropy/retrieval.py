"""Recall@K with optional centering / PCA-whitening fitted on the database only."""
import numpy as np
import torch
import torch.nn.functional as F

KS = (1, 5, 10)


def recall_at_k(db, q, positives, ks=KS):
    """db [Nd,D], q [Nq,D] torch (L2-normalized). Queries with no positives are skipped."""
    db, q = db.float().cuda(), q.float().cuda()
    top = []
    for i in range(0, q.shape[0], 1024):
        top.append((q[i:i + 1024] @ db.T).topk(max(ks), dim=1).indices.cpu())
    top = torch.cat(top).numpy()
    valid = [i for i, p in enumerate(positives) if len(p)]
    hits = {k: np.mean([np.isin(top[i, :k], positives[i]).any() for i in valid]) * 100 for k in ks}
    return hits


def fit_whitening(db, dim=None, eps=1e-6, shrink=0.0):
    """PCA-whitening on db [N,D]. Uses the Gram matrix when D > N (e.g. 49k-d VLAD).

    shrink > 0 regularizes a noisy covariance: W = P (Λ + shrink·mean(λ))^-1/2, so shrink -> inf
    approaches plain centering (up to a global scale)."""
    x = db.float().cuda()
    mu = x.mean(0, keepdim=True)
    xc = x - mu
    n, d = xc.shape
    if d > n:
        evals, u = torch.linalg.eigh(xc @ xc.T / n)          # [n], [n,n]
        evals, u = evals.flip(0).clamp(min=0), u.flip(1)
        keep = evals > eps * evals[0]
        evals, u = evals[keep], u[:, keep]
        P = (xc.T @ u) / torch.sqrt(evals * n)[None]          # principal directions [D,r]
    else:
        evals, P = torch.linalg.eigh(xc.T @ xc / n)
        evals, P = evals.flip(0).clamp(min=0), P.flip(1)
        keep = evals > eps * evals[0]
        evals, P = evals[keep], P[:, keep]
    if dim is not None:
        evals, P = evals[:dim], P[:, :dim]
    W = P / torch.sqrt(evals + shrink * evals.mean() + eps)[None]  # [D,r]
    return mu, W


def transform(x, mode, mu=None, W=None):
    x = x.float().cuda()
    if mode == "raw":
        return x
    if mode == "center":
        return F.normalize(x - mu, dim=-1)
    return F.normalize((x - mu) @ W, dim=-1)


def evaluate(db, q, positives, dims=(None, 1024, 512)):
    """Recall for raw / centered / whitened (full and reduced) descriptors."""
    res = {"raw": recall_at_k(db, q, positives)}
    mu = db.float().cuda().mean(0, keepdim=True)
    res["center"] = recall_at_k(transform(db, "center", mu), transform(q, "center", mu), positives)
    for dim in dims:
        if dim is not None and dim >= min(db.shape):
            continue
        mu, W = fit_whitening(db, dim)
        res[f"whiten{'' if dim is None else '-' + str(dim)}"] = recall_at_k(
            transform(db, "w", mu, W), transform(q, "w", mu, W), positives)
    return res
