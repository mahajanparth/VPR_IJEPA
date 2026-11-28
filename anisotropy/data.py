"""Dataset listing.

Standard sets use the VPR-datasets-downloader layout and filenames
  @UTM_east@UTM_north@zone@letter@lat@lon@pano_id@tile_num@heading@pitch@roll@height@timestamp@note@.jpg
and positives = database images within POS_THRESH_M of the query.

`st_lucia`, `nordland`, `eynsham` are the local subsampled copies in data/ used so far (unchanged).
All other names read the external drive (VPR_DRIVE, default /media/parth/Drive; see its README.md):
  standard layout : pitts30k pitts250k tokyo247 baidu msls_val sf_xl nordland_full eynsham_full
                    svox amstertime sped gardens_point
  AnyLoc layout   : hawkins laurel_caverns nardo_air nardo_air_r mid_atlantic_ridge 17places vpair oxford_robotcar
  landmarks       : roxford5k rparis6k (revisitop gnd; positives = easy + hard; full, uncropped query images)
Datasets with several query sets sharing one database (svox, sf_xl, msls_val) load every query set into `q`
and list each set's query indices in `q_sets`.
AnyLoc-layout and landmark sets have no metric positions: their positives come from the dataset's own ground truth
(`gt`, as in AnyLoc's loaders), and `utm` holds mock positions (database k at north = k*1000 m; a query sits on its
first positive) so the analysis' near-pair exclusion only drops a query and its first true match.
"""
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.spatial import cKDTree

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
DRIVE = Path(os.environ.get("VPR_DRIVE", "/media/parth/Drive"))
POS_THRESH_M = 25.0
IMG_EXT = (".jpg", ".jpeg", ".png")

# Subsampling of the local copies to keep the analysis tractable on one GPU / one CPU core.
#   nordland: every 5th frame, the same frames for database (summer) and queries (winter), so each query's
#             exact frame is in the database (standard protocol); 5 positives per query at 10 frames / 25 m
#   eynsham: every 4th panorama, all 5 tiles kept (needed for the yaw experiment)
SUBSAMPLE = {"st_lucia": 1, "nordland": 5, "eynsham": 4}

_ID, _OD = "in_distribution", "out_of_distribution"
# name -> (folder under the drive, {query-set name: query folder})
STANDARD = {
    "pitts30k": (f"{_ID}/pitts30k", {"queries": "queries"}),
    "pitts250k": (f"{_ID}/pitts250k", {"queries": "queries"}),
    "tokyo247": (f"{_ID}/tokyo247", {"queries": "queries"}),
    "baidu": (f"{_ID}/baidu", {"queries": "queries"}),
    "msls_val": (f"{_ID}/msls_val", {"queries_all": "queries_all"}),  # + the 740-query standard subset, below
    "sf_xl": (f"{_ID}/sf_xl", {s: f"queries_{s}" for s in ("v1", "v2", "night", "occlusion")}),
    "nordland_full": (f"{_OD}/nordland", {"queries": "queries"}),
    "eynsham_full": (f"{_OD}/eynsham", {"queries": "queries"}),
    "svox": (f"{_OD}/svox", {"queries": "queries", **{c: f"queries_{c}" for c in
                                                      ("night", "overcast", "rain", "snow", "sun")}}),
    "amstertime": (f"{_OD}/amstertime", {"queries": "queries"}),
    "sped": (f"{_OD}/sped", {"queries": "queries"}),
    "gardens_point": (f"{_OD}/gardens_point", {"queries": "queries"}),
}
ANYLOC = ["hawkins", "laurel_caverns", "nardo_air", "nardo_air_r", "mid_atlantic_ridge", "17places", "vpair",
          "oxford_robotcar"]
LANDMARKS = ["roxford5k", "rparis6k"]
ALL_DATASETS = list(STANDARD) + ANYLOC + LANDMARKS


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
    q_sets: dict = field(default_factory=dict)   # query-set name -> indices into q; empty = one set, all of q
    gt: list = None                              # explicit positives per query (overrides the distance rule)

    def __post_init__(self):
        if not self.q_sets:
            self.q_sets = {"queries": np.arange(len(self.q.paths))}

    def positives(self, thresh=POS_THRESH_M):
        """List of arrays: database indices that are positives of each query (within `thresh` metres)."""
        if self.gt is not None:
            return self.gt
        hits = cKDTree(self.db.utm).query_ball_point(self.q.utm, r=thresh)
        return [np.array(sorted(h), dtype=np.int64) for h in hits]


def _parse(p: Path):
    f = p.name.split("@")
    pano = f[7] if len(f) > 8 and f[7] else None
    tile = int(f[8]) if len(f) > 9 and f[8].isdigit() else -1
    return float(f[1]), float(f[2]), pano, tile


def _files(folder: Path):
    """Image files directly in `folder` and in its sub-folders (SF-XL splits its database by latitude)."""
    out = []
    with os.scandir(folder) as it:
        for e in it:
            if e.is_dir():
                out += _files(Path(e.path))
            elif e.name.lower().endswith(IMG_EXT):
                out.append(Path(e.path))
    return out


def _split_from_paths(paths) -> Split:
    rows = [_parse(p) for p in paths]
    utm = np.array([[r[0], r[1]] for r in rows], dtype=np.float64).reshape(-1, 2)
    return Split([str(p) for p in paths], utm, [r[2] for r in rows], np.array([r[3] for r in rows]))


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


def _standard(name: str) -> VPRDataset:
    folder, sets = STANDARD[name]
    root = DRIVE / folder / "images" / "test"
    listing = root / "database_images_paths.txt"            # SF-XL ships its 2.8M database paths; much faster
    if listing.exists():
        db_paths = sorted(root / "database" / line.strip() for line in listing.open() if line.strip())
    else:
        db_paths = sorted(_files(root / "database"))
    q_paths, q_sets = [], {}
    for s, sub in sets.items():
        ps = sorted(_files(root / sub))
        q_sets[s] = np.arange(len(q_paths), len(q_paths) + len(ps))
        q_paths += ps
    if name == "msls_val":                                   # the 740-query split of EigenPlaces / MegaLoc
        std = set(os.listdir(root / "queries"))
        q_sets["queries"] = np.array([i for i, p in enumerate(q_paths) if p.name in std])
    return VPRDataset(name, _split_from_paths(db_paths), _split_from_paths(q_paths), q_sets)


def _mock_split(paths, utm) -> Split:
    return Split([str(p) for p in paths], np.asarray(utm, dtype=np.float64).reshape(-1, 2), [None] * len(paths),
                 -np.ones(len(paths), dtype=int))


def _with_gt(name, db_paths, q_paths, gt) -> VPRDataset:
    """Dataset with explicit positives and mock positions (see module docstring)."""
    gt = [np.array(sorted(set(int(i) for i in g)), dtype=np.int64) for g in gt]
    assert len(gt) == len(q_paths), (name, len(gt), len(q_paths))
    db_utm = np.stack([np.zeros(len(db_paths)), np.arange(len(db_paths)) * 1000.0], 1)
    q_utm = np.stack([np.where([len(g) > 0 for g in gt], 0.0, 1e9),
                      [db_utm[g[0], 1] if len(g) else j * 1000.0 for j, g in enumerate(gt)]], 1)
    return VPRDataset(name, _mock_split(db_paths, db_utm), _mock_split(q_paths, q_utm), gt=gt)


def _natsorted(folder: Path):
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT),
                  key=lambda p: (int(p.stem) if p.stem.isdigit() else float("inf"), p.name))


def _radius_gt(db_xy, q_xy, r):
    return [np.array(sorted(h)) for h in cKDTree(db_xy).query_ball_point(q_xy, r=r)]


def _anyloc(name: str) -> VPRDataset:
    A = DRIVE / _OD / "anyloc"
    if name in ("hawkins", "laurel_caverns"):  # AnyLoc: poses from pose_topic_list rows, positives within 8 m
        d = A / ("hawkins_long_corridor" if name == "hawkins" else "laurel_caverns")
        db, q = _natsorted(d / "db_images"), _natsorted(d / "q_images")
        pose = np.load(d / "pose_topic_list.npy", allow_pickle=True)
        qs = slice(127, 245) if name == "hawkins" else slice(229, 341)
        return _with_gt(name, db, q, _radius_gt(pose[:len(db), :2], pose[qs, :2], 8))
    if name in ("nardo_air", "nardo_air_r"):   # AnyLoc: the top-5 reference matches in gt_matches.csv
        d = A / ("test_40_midref_rot0" if name == "nardo_air" else "test_40_midref_rot90")
        g = pd.read_csv(d / "gt_matches.csv")
        gt = [[g[f"top_{k}_ref_ind"][i] for k in range(1, 6)] for i in range(len(g))]
        return _with_gt(name, _natsorted(d / "reference_images"), _natsorted(d / "query_images"), gt)
    if name == "mid_atlantic_ridge":           # AnyLoc: eiffel_gt.npy[101:], row i = [query i, positives]
        d = A / "eiffel"
        gt = [row[1] for row in np.load(d / "eiffel_gt.npy", allow_pickle=True)[101:]]
        gt = [np.atleast_1d(g) for g in gt]
        return _with_gt(name, _natsorted(d / "db_images"), _natsorted(d / "q_images"), gt)
    if name == "17places":                     # VPR-Bench ground truth: row i = [query i, positives]
        d = A / "17places"
        gt = [row[1] for row in np.load(d / "ground_truth_new.npy", allow_pickle=True)]
        return _with_gt(name, _natsorted(d / "ref"), _natsorted(d / "query"), gt)
    if name == "vpair":                        # AnyLoc: vpair_gt.npy row i = [query id, positives]; no distractors
        d = A / "VPAir"
        gt = [row[1] for row in np.load(d / "vpair_gt.npy", allow_pickle=True)]
        return _with_gt(name, _natsorted(d / "reference_views"), _natsorted(d / "queries"), gt)
    if name == "oxford_robotcar":              # AnyLoc: oxdatapart.mat dbStruct, positives within posDistThr (16 m)
        d = A / "Oxford_Robotcar"
        m = loadmat(d / "oxdatapart.mat")["dbStruct"][0]
        db = [d / "oxDataPart" / str(p).replace(" ", "") for p in m[0]]
        q = [d / "oxDataPart" / str(p).replace(" ", "") for p in m[2]]
        return _with_gt(name, db, q, _radius_gt(m[1], m[3], float(m[6].item())))
    raise KeyError(name)


def _landmarks(name: str) -> VPRDataset:
    d = DRIVE / _ID / name
    g = pickle.load(open(d / f"gnd_{name}.pkl", "rb"))
    db = [d / "jpg" / f"{n}.jpg" for n in g["imlist"]]
    q = [d / "jpg" / f"{n}.jpg" for n in g["qimlist"]]
    gt = [np.concatenate([np.asarray(x["easy"], int), np.asarray(x["hard"], int)]) for x in g["gnd"]]
    return _with_gt(name, db, q, gt)


def load_dataset(name: str) -> VPRDataset:
    if name in SUBSAMPLE:
        root = DATA_ROOT / name / "images" / "test"
        return VPRDataset(name, _list_split(root / "database", name, "db"),
                          _list_split(root / "queries", name, "q"))
    if not DRIVE.is_dir():
        raise FileNotFoundError(f"{DRIVE} is not mounted (set VPR_DRIVE or mount the dataset drive)")
    if name in STANDARD:
        return _standard(name)
    if name in ANYLOC:
        return _anyloc(name)
    if name in LANDMARKS:
        return _landmarks(name)
    raise KeyError(f"unknown dataset {name!r}; known: {sorted(SUBSAMPLE) + ALL_DATASETS}")
