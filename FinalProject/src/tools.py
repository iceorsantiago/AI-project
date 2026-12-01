"""Tools (R8): plain Python functions the agent calls.

- read_shots: EXIF capture time of every JPG in a specimen folder
- split_series: split the shot sequence into series using time gaps
- exif_stats / focus_stats / motion_stats: per-series measurements
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

EXIF_DATETIME = 306          # DateTime tag
GAP_SECONDS = 20             # a pause longer than this starts a new series


def read_shots(folder: str) -> list[dict]:
    """Return [{'file', 'time'}] for every top-level JPG, sorted by capture time."""
    shots = []
    for p in sorted(Path(folder).glob("*.JPG")) + sorted(Path(folder).glob("*.jpg")):
        try:
            raw = Image.open(p).getexif().get(EXIF_DATETIME)
            t = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S") if raw else None
        except Exception:
            t = None
        shots.append({"file": str(p), "time": t})
    shots = list({s["file"]: s for s in shots}.values())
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


def _gray_small(path: str) -> np.ndarray:
    # decode at 1/8 resolution: fast and enough for sharpness maps
    return cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)


def exif_stats(series: list[dict]) -> dict:
    times = [s["time"] for s in series if s["time"]]
    span = (max(times) - min(times)).total_seconds() if len(times) > 1 else 0
    return {"n_shots": len(series), "duration_s": span}


def focus_stats(series: list[dict], grid: int = 8) -> dict:
    """Sharpness per shot and how much of the frame is sharp in at least one shot."""
    per_shot, tile_max = [], None
    for s in series:
        g = _gray_small(s["file"])
        if g is None:
            continue
        lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))
        per_shot.append(float(lap.var()))
        h, w = lap.shape
        tiles = lap[: h - h % grid, : w - w % grid].reshape(grid, h // grid, grid, w // grid).mean(axis=(1, 3))
        tile_max = tiles if tile_max is None else np.maximum(tile_max, tiles)
    if not per_shot:
        return {"sharp_shots": 0, "blurry_shots": 0, "coverage": 0.0}
    thr = 0.35 * max(per_shot)
    covered = float((tile_max > np.percentile(tile_max, 50) * 0.8).mean()) if tile_max is not None else 0.0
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
        g = cv2.resize(g, (160, 106))
        if prev is not None:
            diffs.append(float(np.abs(g.astype(np.float32) - prev).mean()))
        prev = g.astype(np.float32)
    if not diffs:
        return {"max_jump": 0.0, "jumps": 0}
    med = float(np.median(diffs))
    return {"max_jump": round(max(diffs), 1), "jumps": int(sum(d > 3 * med + 5 for d in diffs))}
