"""Train small ViTs from scratch with LeJEPA (SIGReg) or VISReg on the VPR database images.

Controlled comparison: both methods share the backbone, data, views, invariance term, optimizer
and schedule. Only the distribution regularizer (and its weight lambda) differs:
  lejepa : SIGReg, Epps-Pulley test on random 1-D projections vs N(0,1)
           (verbatim from galilai-group/lejepa MINIMAL.md), lambda = 0.02
  visreg : VISReg (Wu, Balestriero, Levine 2026, Alg. 1): variance (scale) + sliced 2-Wasserstein
           to Gaussian quantiles on std-normalized embeddings (shape) + mean (center), lambda = 0.6
           (the paper's value for small datasets)
Loss = (1 - lambda) * invariance + lambda * regularizer, invariance = ||z_view - mean(z_global)||^2.

Data: every database image of st_lucia, nordland and eynsham (~53k); queries are never seen.
Images are decoded once on the GPU, squash-resized to 160 px and kept as uint8 on the GPU; all
augmentations run on the GPU (the machine has one CPU core).
Backbone: ViT-S/8 at 128 px -> 16x16 patch grid, the same grid as the 224 px / patch-14 models.
"""
import argparse
import math
import time
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.ops import roi_align
from tqdm import tqdm

from anisotropy.data import DATA_ROOT

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
DATASETS = ["st_lucia", "nordland", "eynsham"]
STORE, GLOBAL, LOCAL = 160, 128, 64
N_GLOBAL, N_LOCAL = 2, 4
LAMBDA = {"lejepa": 0.02, "visreg": 0.6}
MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)


# ---------------------------------------------------------------- data
@torch.no_grad()
def load_train_images(bs=256):
    paths = [str(p) for d in DATASETS for p in sorted((DATA_ROOT / d / "images/test/database").glob("*.jpg"))]
    out = torch.empty(len(paths), 3, STORE, STORE, dtype=torch.uint8, device="cuda")
    for i in tqdm(range(0, len(paths), bs), desc="decode"):
        imgs = decode_jpeg([read_file(p) for p in paths[i:i + bs]], mode=ImageReadMode.RGB, device="cuda")
        out[i:i + len(imgs)] = torch.stack([
            F.interpolate(im[None].float(), size=(STORE, STORE), mode="bilinear", antialias=True)[0]
            for im in imgs]).round().clamp(0, 255).byte()
    return out


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]


def _blur(x, sigma, k=7):
    """Per-sample Gaussian blur via one grouped conv. x [B,3,H,W], sigma [B]."""
    b = x.shape[0]
    r = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-r[None] ** 2 / (2 * sigma[:, None] ** 2))
    g = g / g.sum(1, keepdim=True)                                       # [B,k]
    w = (g[:, :, None] * g[:, None, :]).repeat_interleave(3, 0)[:, None]  # [3B,1,k,k]
    y = F.conv2d(F.pad(x.reshape(1, 3 * b, *x.shape[2:]), [k // 2] * 4, mode="reflect"), w, groups=3 * b)
    return y.view_as(x)


@torch.no_grad()
def augment(imgs, size, scale):
    """SimCLR/DINO-style views on the GPU: RandomResizedCrop, flip, colour jitter (p=.8),
    grayscale (p=.2), blur (p=.5), solarize (p=.2), ImageNet normalization. imgs uint8 [B,3,S,S]."""
    b, dev, S = imgs.shape[0], imgs.device, imgs.shape[-1]
    u = lambda *s: torch.rand(*s, device=dev)  # noqa: E731
    area = (scale[0] + (scale[1] - scale[0]) * u(b)) * S * S
    ratio = torch.exp(math.log(3 / 4) + (math.log(4 / 3) - math.log(3 / 4)) * u(b))
    w = (area * ratio).sqrt().clamp(max=S)
    h = (area / ratio).sqrt().clamp(max=S)
    x0, y0 = u(b) * (S - w), u(b) * (S - h)
    boxes = torch.stack([torch.arange(b, device=dev, dtype=torch.float), x0, y0, x0 + w, y0 + h], 1)
    x = roi_align(imgs.float() / 255, boxes, (size, size), aligned=True, sampling_ratio=2)

    flip = u(b) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    cj = (u(b) < 0.8)[:, None, None, None]
    y = x * (0.2 + 1.6 * u(b, 1, 1, 1))                                               # brightness .8
    m = _gray(y).mean((2, 3), keepdim=True)
    y = (m + (y - m) * (0.2 + 1.6 * u(b, 1, 1, 1))).clamp(0, 1)                       # contrast .8
    y = (_gray(y) + (y - _gray(y)) * (0.2 + 1.6 * u(b, 1, 1, 1))).clamp(0, 1)         # saturation .8
    th = (u(b) - 0.5) * 0.4 * 2 * math.pi                                             # hue .2 (YIQ rotation)
    yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    q = torch.einsum("ij,bjhw->bihw", yiq, y)
    c, s = th.cos()[:, None, None], th.sin()[:, None, None]
    q = torch.stack([q[:, 0], c * q[:, 1] - s * q[:, 2], s * q[:, 1] + c * q[:, 2]], 1)
    y = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(yiq), q).clamp(0, 1)
    x = torch.where(cj, y, x)
    x = torch.where((u(b) < 0.2)[:, None, None, None], _gray(x).expand_as(x), x)
    x = torch.where((u(b) < 0.5)[:, None, None, None], _blur(x, 0.1 + 1.9 * u(b)), x)
    x = torch.where(((u(b) < 0.2)[:, None, None, None]) & (x >= 0.5), 1 - x, x)
    return (x - MEAN) / STD


# ---------------------------------------------------------------- regularizers
class SIGReg(nn.Module):
    """Verbatim from galilai-group/lejepa MINIMAL.md (proj: [V, N, D])."""

    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class VISReg(nn.Module):
    """VISReg Algorithm 1 (scale + shape + center, weights 1/1/1), averaged over views. proj: [V, N, D]."""

    def __init__(self, n_slices=4096, eps=1e-6):
        super().__init__()
        self.k, self.eps = n_slices, eps

    def forward(self, proj):
        v, n, d = proj.shape
        mu = proj.mean(1, keepdim=True)
        l_center = mu.square().mean()
        zc = proj - mu
        std = zc.std(1, unbiased=False, keepdim=True)
        l_scale = (1 - std).square().mean()
        zn = zc / (std.detach() + self.eps)
        W = torch.randn(d, self.k, device=proj.device)
        W = W / W.norm(dim=0, keepdim=True)
        p = torch.sort(zn @ W, dim=1).values                                    # [V, N, K]
        q = torch.distributions.Normal(0.0, 1.0).icdf(
            torch.arange(1, n + 1, device=proj.device, dtype=torch.float32) / (n + 1))
        l_shape = (p - q[None, :, None]).square().mean()
        return l_scale + l_shape + l_center


# ---------------------------------------------------------------- model
def backbone():
    return timm.create_model("vit_small_patch8_224", pretrained=False, img_size=GLOBAL, dynamic_img_size=True,
                             drop_path_rate=0.1, num_classes=0)


class Net(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = backbone()
        self.backbone.set_grad_checkpointing(True)  # 256 imgs x 6 views does not fit in 32 GB otherwise
        d =self.backbone.num_features
        self.proj = nn.Sequential(
            nn.Linear(d, 2048), nn.BatchNorm1d(2048), nn.GELU(),
            nn.Linear(2048, 2048), nn.BatchNorm1d(2048), nn.GELU(),
            nn.Linear(2048, proj_dim))

    def forward(self, views):
        """views: list of [N,3,s,s] (global first). Returns embeddings [V,N,d], projections [V,N,p]."""
        embs = [self.backbone(v) for v in views]  # CLS token after final norm
        e = torch.stack(embs)
        return e, self.proj(e.flatten(0, 1).float()).view(len(views), e.shape[1], -1)


def eff_rank(x):
    s = torch.linalg.svdvals((x - x.mean(0)).float())
    p = s ** 2 / (s ** 2).sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


# ---------------------------------------------------------------- train
def lr_factor(step, seg):
    """One schedule segment: linear warmup to `peak`, then cosine down to 1e-3 * peak."""
    s0, s1, peak, wu = seg
    t = step - s0
    if t < wu:
        return peak * (t + 1) / wu
    return peak * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * (t - wu) / max(1, s1 - s0 - wu))))


@torch.no_grad()
def eval_ranks(net, probe):
    """Effective rank of CLS embeddings / projections on a fixed, un-augmented image set."""
    net.eval()
    e = []
    for i in range(0, probe.shape[0], 512):
        x = F.interpolate(probe[i:i + 512].float() / 255, size=(GLOBAL, GLOBAL), mode="bilinear", antialias=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e.append(net.backbone((x - MEAN) / STD).float())
    e = torch.cat(e)
    net.train()
    return eff_rank(e), eff_rank(net.proj(e))


def train(method, epochs, bs=256, lr=1e-3, wd=0.05, warmup=5, proj_dim=128, seed=0,
          target=None, extend=50, restart_lr=3e-4, n_probe=4096, tag="", cls_reg=0.0):
    """Train for `epochs` (one warmup + cosine schedule), then add warm-restart rounds of `extend`
    epochs (peak lr `restart_lr`) until `target` epochs. The probe-set effective ranks are recorded
    at the end of every round in ckpt["rounds"]. cls_reg > 0 also applies the regularizer to the
    backbone CLS embeddings (the retrieval descriptor): reg = reg(proj) + cls_reg * reg(cls)."""
    target = target or epochs
    torch.manual_seed(seed)
    ckpt = WEIGHTS / f"ssl_{method}{'_' + tag if tag else ''}.pth"
    imgs = load_train_images()
    n = imgs.shape[0]
    probe = imgs[torch.randperm(n, generator=torch.Generator().manual_seed(1))[:n_probe].cuda()]
    spe = n // bs
    net = Net(proj_dim).cuda()
    reg = (SIGReg() if method == "lejepa" else VISReg()).cuda()
    lam = LAMBDA[method]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    segs = [(0, epochs * spe, lr, warmup * spe)]
    start, log, rounds = 0, [], []
    if ckpt.exists():
        st = torch.load(ckpt, map_location="cuda")
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        start, log = st["epoch"], st["log"]
        segs, rounds = st.get("segs", segs), st.get("rounds", [])
        segs = [g for g in segs if g[0] < max(target, start) * spe]  # drop planned rounds past target
        print(f"resumed {method} at epoch {start}")

    def save(ep):
        WEIGHTS.mkdir(exist_ok=True)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "segs": segs, "rounds": rounds,
                    "epoch": ep, "log": log, "method": method, "lambda": lam}, ckpt)

    def end_round(ep):
        """Score the finished segment; return True if another round should be added."""
        if not rounds or rounds[-1]["epoch"] < ep:
            re, rp = eval_ranks(net, probe)
            rounds.append({"epoch": ep, "rank_emb": re, "rank_proj": rp, "loss": log[-1]["loss"] if log else None})
            print({"round_end": ep, "rank_emb": round(re, 2), "rank_proj": round(rp, 2)}, flush=True)
        return ep < target

    ep = start
    while True:
        end_ep = segs[-1][1] // spe
        if ep >= end_ep:
            if end_round(ep):
                segs.append((ep * spe, (ep + extend) * spe, restart_lr, 2 * spe))
                print(f"extending {method} to epoch {ep + extend} (restart lr {restart_lr})", flush=True)
                save(ep)
                continue
            save(ep)
            break
        net.train()
        perm = torch.randperm(n, device="cuda")
        t0, agg = time.time(), torch.zeros(4, device="cuda")
        for it in range(spe):
            cur = lr_factor(ep * spe + it, segs[-1])
            for g in opt.param_groups:
                g["lr"] = cur
            x = imgs[perm[it * bs:(it + 1) * bs]]
            views = [augment(x, GLOBAL, (0.3, 1.0)) for _ in range(N_GLOBAL)] + \
                    [augment(x, LOCAL, (0.05, 0.3)) for _ in range(N_LOCAL)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, proj = net(views)
            proj = proj.float()
            inv = (proj - proj[:N_GLOBAL].mean(0, keepdim=True)).square().mean()
            r_cls = reg(emb.float()) if cls_reg else torch.zeros((), device="cuda")
            r = reg(proj) + cls_reg * r_cls
            loss = (1 - lam) * inv + lam * r
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            agg += torch.stack([loss.detach(), inv.detach(), r.detach(), r_cls.detach()])
        ep += 1
        agg = (agg / spe).tolist()
        rec = {"epoch": ep, "loss": agg[0], "inv": agg[1], "reg": agg[2], "reg_cls": agg[3],
               "eff_rank_emb": eff_rank(emb[0].detach()), "eff_rank_proj": eff_rank(proj[0].detach()),
               "lr": cur, "sec": time.time() - t0}
        if ep % 5 == 0:
            rec["probe_rank_emb"], rec["probe_rank_proj"] = eval_ranks(net, probe)
        log.append(rec)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        if not math.isfinite(agg[0]):
            raise RuntimeError("loss diverged")
        save(ep)
    return ckpt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lejepa", "visreg"], required=True)
    ap.add_argument("--epochs", type=int, default=100, help="length of the first warmup + cosine schedule")
    ap.add_argument("--target", type=int, default=None,
                    help="continue past --epochs with warm-restart rounds of --extend epochs up to this epoch")
    ap.add_argument("--extend", type=int, default=50)
    ap.add_argument("--restart-lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--tag", default="", help="checkpoint weights/ssl_<method>_<tag>.pth")
    ap.add_argument("--cls-reg", type=float, default=0.0,
                    help="weight of the same regularizer on the backbone CLS embedding (0 = projector only)")
    a = ap.parse_args()
    train(a.method, a.epochs, a.bs, target=a.target, extend=a.extend, restart_lr=a.restart_lr, tag=a.tag, cls_reg=a.cls_reg)
