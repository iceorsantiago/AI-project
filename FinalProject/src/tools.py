"""Tools (R8): plain Python functions the agent calls.

- read_shots: EXIF capture time of every JPG in a folder
- split_series / discover_series: split a specimen into focus series
- exif_stats / focus_stats / motion_stats: per-series measurements
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 36867    # capture time (Exif sub-IFD)
EXIF_DATETIME = 306          # file DateTime, fallback
GAP_SECONDS = 20             # a pause longer than this starts a new series
JPG_EXTS = {".jpg", ".jpeg"}
SKIP_DIRS = {"apiladas", "stacked", "stacks"}


def _capture_time(p: Path) -> datetime | None:
    try:
        ex = Image.open(p).getexif()
        raw = ex.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or ex.get(EXIF_DATETIME)
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S") if raw else None
    except Exception:
        return None


def read_shots(folder: str) -> list[dict]:
    """Return [{'file', 'time'}] for every top-level JPG, sorted by capture time then name."""
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in JPG_EXTS)
    shots = [{"file": str(p), "time": _capture_time(p)} for p in files]
    shots.sort(key=lambda s: (s["time"] or datetime.min, s["file"]))
    return shots


def split_series(shots: list[dict], gap: int = GAP_SECONDS) -> list[list[dict]]:
    """Cut the sequence wherever two consecutive shots are more than `gap` s apart."""
    series, current = [], []
    for s in shots:
        if current and s["time"] and current[-1]["time"] and \
                (s["time"] - current[-1]["time"]).total_seconds() > gap:
            series.append(current)
            current = []
        current.append(s)
    if current:
        series.append(current)
    return series


def discover_series(specimen: str, min_shots: int = 3) -> list[tuple[str, list[dict]]]:
    """[(series_id, shots)]: one per sub-folder with JPGs, else split the top-level JPGs by time."""
    root = Path(specimen)
    out = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower() not in SKIP_DIRS):
        shots = read_shots(str(sub))
        if len(shots) >= min_shots:
            out.append((sub.name, shots))
    if not out:
        for i, s in enumerate(split_series(read_shots(str(root)))):
            if len(s) >= min_shots:
                out.append((f"S{i + 1:02d}", s))
    return out


def _gray_small(path: str) -> np.ndarray | None:
    # decode at 1/8 resolution: fast and enough for sharpness maps
    return cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)


def exif_stats(series: list[dict]) -> dict:
    times = [s["time"] for s in series if s["time"]]
    span = (max(times) - min(times)).total_seconds() if len(times) > 1 else 0
    return {"n_shots": len(series), "duration_s": span}


def focus_stats(series: list[dict], grid: int = 8) -> dict:
    """Sharpness per shot and how much of the subject is sharp in at least one shot.

    coverage = share of grid tiles whose best sharpness (over all shots) reaches 25% of the
    sharpest tile. Background that is never in focus stays below, so a series that skips part
    of the body gets a low value.
    """
    per_shot, tile_max = [], None
    for s in series:
        g = _gray_small(s["file"])
        if g is None:
            continue
        lap = cv2.Laplacian(g, cv2.CV_32F)
        per_shot.append(float(lap.var()))
        a = np.abs(lap)
        h, w = a.shape
        tiles = a[: h - h % grid, : w - w % grid].reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3))
        tile_max = tiles if tile_max is None else np.maximum(tile_max, tiles)
    if not per_shot:
        return {"sharp_shots": 0, "blurry_shots": 0, "max_sharpness": 0.0, "coverage": 0.0}
    thr = 0.35 * max(per_shot)
    covered = float((tile_max >= 0.25 * tile_max.max()).mean())
    return {
        "sharp_shots": int(sum(v >= thr for v in per_shot)),
        "blurry_shots": int(sum(v < thr for v in per_shot)),
        "max_sharpness": round(max(per_shot), 1),
        "coverage": round(covered, 2),
    }


def motion_stats(series: list[dict]) -> dict:
    """Large jumps between consecutive frames suggest the specimen moved or two views were mixed."""
    diffs, prev = [], None
    for s in series:
        g = _gray_small(s["file"])
        if g is None:
            continue
        g = cv2.resize(g, (160, 106)).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    if not diffs:
        return {"max_jump": 0.0, "jumps": 0}
    med = float(np.median(diffs))
    return {"max_jump": round(max(diffs), 1), "jumps": int(sum(d > 3 * med + 5 for d in diffs))}
