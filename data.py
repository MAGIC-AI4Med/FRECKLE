"""Measured spots and expression targets from the public benchmark archive."""
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold


DATASETS = {"stnet": ("stnet", 68), "her2st": ("her2st", 36), "scc": ("skin", 12)}
SEED = 3927


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_digest(items):
    data = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(data.encode()).hexdigest()


def single_column(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows or any(len(row) != 1 or not row[0] for row in rows):
        raise ValueError(f"Expected one nonempty field per row in {path}")
    return [row[0] for row in rows]


def slide_names(root, dataset):
    directory, size = DATASETS[dataset]
    names = sorted(p.stem for p in (Path(root) / directory / "barcodes").glob("*.csv"))
    if len(names) != size:
        raise ValueError(f"Expected {size} slides for {dataset} in {root}, found {len(names)}")
    return names


def fold_split(root, dataset, fold):
    if fold not in range(8):
        raise ValueError("Fold must be in [0, 7]")
    names = np.asarray(slide_names(root, dataset))
    train, held = list(KFold(8, shuffle=True, random_state=SEED).split(names))[fold]
    return names[train].tolist(), names[held].tolist()


@dataclass
class Slide:
    dataset: str
    name: str
    image: Path
    barcodes: list
    ids: np.ndarray
    pixel_xy: np.ndarray
    array_rc: np.ndarray
    genes: list
    targets: np.ndarray


def read_slide(root, dataset, name):
    folder = Path(root) / DATASETS[dataset][0]
    if not name or Path(name).name != name:
        raise ValueError("Invalid slide name")
    barcode = single_column(folder / "barcodes" / f"{name}.csv")
    genes = single_column(folder / "features" / f"{name}.csv")
    if len(set(genes)) != 250 or len(genes) != 250 or len(set(barcode)) != len(barcode):
        raise ValueError(f"Invalid gene panel or duplicate barcode in {name}")
    with (folder / "tissue_positions" / f"{name}.csv").open(newline="") as stream:
        positions = list(csv.DictReader(stream))
    included = [p for p in positions if int(p["in_tissue"]) == 1]
    positions_by_id = {p["0"]: p for p in included}
    if len(included) != len(positions_by_id) or set(positions_by_id) != set(barcode):
        raise ValueError(f"Measured spot and position IDs differ in {name}")
    ordered = [positions_by_id[c] for c in barcode]
    rc = np.asarray([(float(p["array_row"]), float(p["array_col"])) for p in ordered], dtype=np.float32)
    xy = np.asarray([(float(p["pxl_col_in_fullres"]), float(p["pxl_row_in_fullres"])) for p in ordered], dtype=np.float64)
    ids = np.asarray(["spot-v1-" + text_digest(dict(schema="mindst.stable_spot_id.v1",
        benchmark=dataset, slide_id=name, spot_id=c)) for c in barcode])
    target = np.load(folder / "counts_spcs_to_8n" / f"{name}.npy", allow_pickle=False).astype(np.float32)
    if target.shape != (len(ids), 250) or not all(np.isfinite(z).all() for z in (xy, rc, target)):
        raise ValueError(f"Invalid coordinates or target matrix in {name}")
    return Slide(dataset, name, folder / "wsi" / f"{name}.jpg", barcode, ids, xy, rc, genes, target)


def load_features(root, slide):
    path = Path(root) / slide.dataset / slide.name
    meta = json.loads((path / "manifest.json").read_text())
    if meta.get("schema") != 1 or meta.get("dataset") != slide.dataset or meta.get("slide") != slide.name:
        raise ValueError(f"Feature identity mismatch in {path}")
    arrays = {}
    for key, shape, dt in [("cls", (len(slide.ids), 1536), np.float32),
                           ("regions", (len(slide.ids), 4, 1536), np.float32),
                           ("coordinates", slide.array_rc.shape, np.float32),
                           ("ids", slide.ids.shape, np.dtype("<U74"))]:
        source = path / f"{key}.npy"
        if file_hash(source) != meta["outputs"][source.name]:
            raise ValueError(f"Feature checksum mismatch at {source}")
        x = np.load(source, allow_pickle=False)
        if x.shape != shape or x.dtype != dt or (key != "ids" and not np.isfinite(x).all()):
            raise ValueError(f"Invalid {key} at {path}")
        arrays[key] = x
    if not np.array_equal(arrays["ids"], slide.ids) or not np.array_equal(arrays["coordinates"], slide.array_rc):
        raise ValueError(f"Feature and target spot records differ in {path}")
    return arrays["cls"], arrays["regions"]
