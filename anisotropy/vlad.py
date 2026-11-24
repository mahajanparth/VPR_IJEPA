"""Hard-assignment VLAD as in AnyLoc (cosine assignment, intra-normalization, final L2)."""
import faiss
import numpy as np
import torch
import torch.nn.functional as F


def fit_vocabulary(sample_descs: np.ndarray, k=32, iters=100, seed=0) -> np.ndarray:
    """Spherical k-means on L2-normalized patch descriptors [M,D] -> centers [k,D]."""
    x = np.ascontiguousarray(sample_descs, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    km = faiss.Kmeans(x.shape[1], k, niter=iters, spherical=True, seed=seed, verbose=False)
    km.train(x)
    return km.centroids


class VLAD:
    def __init__(self, centers: np.ndarray, device="cuda"):
        self.c = F.normalize(torch.from_numpy(centers).float().to(device), dim=-1)  # [K,D]

    @torch.no_grad()
    def __call__(self, descs: torch.Tensor) -> torch.Tensor:
        """descs [B,N,D] -> VLAD [B,K*D] (float32, L2-normalized)."""
        x = F.normalize(descs.float(), dim=-1)
        assign = (x @ self.c.T).argmax(-1)                     # [B,N]
        onehot = F.one_hot(assign, self.c.shape[0]).float()     # [B,N,K]
        # sum_n a_nk (x_n - c_k) = (A^T X)_k - (sum_n a_nk) c_k
        v = onehot.transpose(1, 2) @ x - onehot.sum(1)[..., None] * self.c[None]
        v = F.normalize(v, dim=-1)                              # intra-normalization
        return F.normalize(v.flatten(1), dim=-1)
