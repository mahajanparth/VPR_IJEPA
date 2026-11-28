# Project state: VPR descriptor geometry (saved 2026-11-27, 20:15)

A snapshot for resuming the project in a fresh Claude Code session. It records what exists, where it is, and what's still open.

## How to resume
- **Resume this exact conversation:** run `claude --resume` in `/home/parth/Desktop/VPR_IJEPA` and pick the session, or use `/resume` inside Claude Code. The full transcript is saved at
  `~/.claude/projects/-home-parth-Desktop-VPR-IJEPA/c554207c-c0be-44b5-b23c-8a3fdaa614d7.jsonl` (about 47 MB).
- **Start fresh:** in a new session, say "read PROJECT_STATE.md and continue". The memory index points here.

## Published report
- **Artifact:** "VPR Descriptor Geometry", https://claude.ai/artifact/Wp1u41XsyjfhN9zMFQpRgD
- **Version:** 32 at the time of saving. The other session published v31 (cov ablation) and v32 (Experiment K, collapsible sections).
- **Editing:** two Claude sessions edit it: this one, and "vpr-ijepa-12".
  - The protocol: claim the page by message, read the live version fully, build on it, publish, then release.
- **Sections:**
  - verdicts H1–H5, colour key, setup, datasets;
  - Experiments A–K: A anisotropy, B spatial, C whitening (with follow-ups: L31 without VLAD, L31 cov √, cov ablation, MegaLoc cov √, multi-level MegaLoc), D rotation/yaw, E PCA/t-SNE + 3-D viewer, F alignment/uniformity, G 100→300 epochs, H place-trained models, I per-image token whitening, J MegaLoc layers, K attention;
  - reliability, reproduce.
- **Highlighting rule:** green/red = best/worst per column per dataset. In Experiment C only, green/red = whitening (or the alternative) changed recall by at least ±1 point.

## Code (repo `anisotropy/`, branch `main`)
- **Local commits:** the newest is `8265e93`. The local `origin/main` ref is at `80a5c31`, so `fe23db6`, `f57a97c` and `8265e93` are not on GitHub yet. No commit has Claude attribution (checked).
- **Commit rules** (user's small-commits skill): very small single-purpose commits, the user's git identity, NO Co-Authored-By / "Generated with Claude", never commit data, weights, results or logs, and check before pushing.
- **Uncommitted, from the other session:**
  - modified `anisotropy/extract.py` (MEAN/STD fall back to the CPU when CUDA is unavailable);
  - untracked `attention_maps.py`, `cov_ablation.py`, `dinov3_layers.py`, `dinov3_maps.py`.
  - Leave these for that session or the user.
- **Main modules:**
  - `data.py`, `models.py` (dinov2g, dinov2b, ijepa, salad, megaloc, lejepa/visreg[_ep300][_proj]), `extract.py`, `metrics.py`, `retrieval.py`;
  - `analysis.py`, `rotation.py`, `report.py`, `align_unif.py`, `embed_plots.py`, `ssl.py`, `ssl_isotropy.py`, `res_check.py`;
  - `layer31.py`, `layer31_cov.py` (kernel-route covariance pooling);
  - `megaloc_cov.py`, `megaloc_hier.py`, `megaloc_layers.py`, `token_whiten.py`.
- **Third-party** (gitignored, cloned): `third_party/salad` (GPL-3), `third_party/MegaLoc` (MIT).
- **Weights** (gitignored): `weights/` holds the I-JEPA encoder and the ssl_{lejepa,visreg}[_ep300].pth checkpoints. Hub caches are in `~/.cache/torch/hub` and HF (MegaLoc).

## Data and results (gitignored, so NOT backed up by git)
- `data/`: St Lucia, Nordland (every 5th frame, queries aligned with the database), Eynsham.
- `features/` (~26 GB): per-model features, and the kernel matrices `*_K.pt` for the cov experiments.
- `results/` (~73 MB): all JSON results and `results/figures/*.png`. **Back up `results/` if you want the numbers to survive.** The features can be regenerated.

## Headline findings so far
- **Anisotropy:** DINOv2 and I-JEPA are anisotropic. AnyLoc is only relatively isotropic. LeJEPA/VISReg (trained here) stay anisotropic, even at 300 epochs.
- **Place-trained models:** SALAD and MegaLoc are the most isotropic and the best retrievers. MegaLoc's mean cosine is ~0.04 and its R@1 is 100 / 86.6 / 86.5 at 224 px on St Lucia / Nordland / Eynsham; at 322 px Nordland is 91.8.
- **Whitening:** helps only anisotropic descriptors, and hurts on Nordland (summer/winter mismatch).
- **Covariance √ of MegaLoc's patch tokens:** matches MegaLoc raw and beats it whitened (Nordland 90.7 vs 66.3). The same pooling on DINOv2-B tokens gets only 35.5, so the fine-tuned tokens matter.
- **Multi-level MegaLoc (L8/L10/L12, concat or sum):** no real gain over L12 alone. Sum is worse than concat.
- **Per-image token whitening:** raises isotropy but costs 14–52 points of R@1.
- **Overall:** isotropy alone does not decide retrieval. Effective rank and IsoScore predict recall far better than alignment/uniformity across non-place-trained descriptors.

## Open items when saved
1. **GPU (RTX 5090) is flapping:** `nvidia-smi` intermittently says "No devices were found", and CUDA init fails ("CUDA unknown error"). It needs the user to check `sudo dmesg | grep -i -E "nvrm|xid|fallen off|pcie"`, then reboot or reload the driver. No CUDA work until it's stable; re-run a short load test after the reboot.
2. **Possible decode bug** in `extract.image_batches` (GPU `decode_jpeg`). One agent saw a corrupted top-7-row image once. It's not independently confirmed. Proposed check: decode each dataset repeatedly and compare with a CPU decode, then compare against the cached features. Awaiting the user's go-ahead.
3. **Two crowded figures:** `A_spectra` and `H_align_unif` on the page are older versions, because the regenerated ones are too crowded (29 descriptors). Fixing them needs small multiples in `report.py` / `align_unif.py`.
4. **MegaLoc mean/GeM reference rows** in the MegaLoc cov follow-up were computed in a scratch script. They aren't saved in a repo results file.
5. **Unpushed commits:** 3 local commits are not pushed. Push only when the user asks, after the attribution check.
