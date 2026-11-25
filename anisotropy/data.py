"""Dataset listing for VPR-datasets-downloader formatted sets.

Filenames: @UTM_east@UTM_north@zone@letter@lat@lon@pano_id@tile_num@heading@pitch@roll@height@timestamp@note@.jpg
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
POS_THRESH_M = 25.0

# Subsampling to keep the analysis tractable on one GPU / one CPU core.
#   nordland: every 5th frame, the same frames for database (summer) and queries (winter), so each query's
#             exact frame is in the database (standard protocol); 5 positives per query at 10 frames / 25 m
#   eynsham: every 4th panorama, all 5 tiles kept (needed for the yaw experiment)
SUBSAMPLE = {"st_lucia": 1, "nordland": 5, "eynsham": 4}


@dataclass
class Split:
    paths: list
    utm: np.ndarray          # [N, 2]
    pano: list               # pano id (eynsham) or None
    tile: np.ndarray         # camera tile index (eynsham) or -1


@dataclass
class VPRDataset:
    name: str
    db: Split
    q: Split

    def positives(self, thresh=POS_THRESH_M):
        """List of arrays: database indices within `thresh` metres of each query."""
        d = torch.cdist(torch.from_numpy(self.q.utm), torch.from_numpy(self.db.utm)).numpy()
        return [np.flatnonzero(row <= thresh) for row in d]


def _parse(p: Path):
    f = p.name.split("@")
    return float(f[1]), float(f[2]), (f[7] or None), (int(f[8]) if f[8] else -1)


def _list_split(folder: Path, name: str, which: str) -> Split:
    paths = sorted(folder.glob("*.jpg"))
    rows = [_parse(p) for p in paths]
    step = SUBSAMPLE[name]
    if step > 1:
        if name == "nordland":
            # sort by frame position; db and queries both keep frames 0,5,10.. (aligned across seasons)
            order = np.argsort([r[1] for r in rows])
            keep = order[::step]
        else:  # eynsham: keep every `step`-th panorama, all its tiles
            panos = sorted({r[2] for r in rows}, key=lambda x: int(x))
            kept = set(panos[::step])
            keep = [i for i, r in enumerate(rows) if r[2] in kept]
        keep = sorted(keep)
        paths = [paths[i] for i in keep]
        rows = [rows[i] for i in keep]
    utm = np.array([[r[0], r[1]] for r in rows], dtype=np.float64)
    return Split([str(p) for p in paths], utm, [r[2] for r in rows], np.array([r[3] for r in rows]))


def load_dataset(name: str) -> VPRDataset:
    root = DATA_ROOT / name / "images" / "test"
    return VPRDataset(name, _list_split(root / "database", name, "db"),
                      _list_split(root / "queries", name, "q"))
