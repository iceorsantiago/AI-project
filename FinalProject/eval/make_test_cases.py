"""Build the test set (>= 15 cases covering every route) from real specimen folders.

For every real series:
  real     the series as shot                          expected: label (default 'stack')
  partial  only its first few frames (sweep stopped)   expected: 'reshoot'
  mixed    first half + second half of ANOTHER series  expected: 'ask' (two views mixed)

Labels: optional data/labels.csv with columns specimen,series_id,expected (stack/ask/reshoot);
series not listed are assumed 'stack' (the biologist kept and stacked them).

The cases of the first real series are held out as few-shot examples (eval/fewshot.json) and are
NOT in the test set. Measurements are computed once and cached in the test set.

  python eval/make_test_cases.py <data folder with specimen sub-folders>
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import tools  # noqa: E402
from graph import analyze_series  # noqa: E402

EVAL = ROOT / "eval"


def load_labels(data: Path) -> dict:
    p = data / "labels.csv"
    if not p.exists():
        return {}
    with p.open(newline="", encoding="utf-8") as fh:
        return {(r["specimen"], r["series_id"]): r["expected"].strip().lower() for r in csv.DictReader(fh)}


def main(data: Path) -> None:
    labels = load_labels(data)
    specimens = [p for p in sorted(data.iterdir()) if p.is_dir() and not p.name.startswith(("_", "."))]
    real = []
    for sp in specimens:
        for sid, shots in tools.discover_series(str(sp)):
            real.append({"specimen": sp.name, "series_id": sid, "shots": shots,
                         "expected": labels.get((sp.name, sid), "stack")})
    print(f"{len(specimens)} specimens, {len(real)} real series")
    if len(real) < 2:
        sys.exit("Need at least 2 series to build mixed cases.")

    cases = []
    for k, r in enumerate(real):
        files = [s["file"] for s in r["shots"]]
        other = [s["file"] for s in real[(k + 1) % len(real)]["shots"]]
        n_part = max(3, min(6, len(files) // 6))
        base = f"{r['specimen']}/{r['series_id']}"
        cases.append({"id": f"{base}#real", "kind": "real", "expected": r["expected"], "files": files, "group": k})
        if len(files) >= 10:
            cases.append({"id": f"{base}#partial", "kind": "partial", "expected": "reshoot",
                          "files": files[:n_part], "group": k})
        cases.append({"id": f"{base}#mixed", "kind": "mixed", "expected": "ask",
                      "files": files[: len(files) // 2] + other[len(other) // 2:], "group": k})

    print(f"measuring {len(cases)} cases ...")
    feats = analyze_series.batch([[{"file": f, "time": None} for f in c["files"]] for c in cases])
    for c, f in zip(cases, feats):
        c["features"] = f
        print(f"  {c['id']:<50} {c['expected']:<8} {f}")

    # hold out the first full, good series (and its derived cases) as few-shot examples
    hold = next(k for k, r in enumerate(real) if r["expected"] == "stack" and len(r["shots"]) >= 10)
    held = [c for c in cases if c["group"] == hold]
    test = [c for c in cases if c["group"] != hold]
    fewshot = [{"input": {k: c["features"][k] for k in ("n_shots", "sharp_shots", "blurry_shots", "coverage", "jumps")},
                "output": {"route": c["expected"], "confidence": 0.9,
                           "reasons": [{"real": "full sweep, steady, most of the body sharp",
                                        "partial": "sweep stopped early: too few shots, much never in focus",
                                        "mixed": "large jump mid-series: specimen moved or two views mixed"}[c["kind"]]]}}
               for c in held]
    EVAL.mkdir(exist_ok=True)
    (EVAL / "fewshot.json").write_text(json.dumps(fewshot, indent=1))
    (EVAL / "test_cases.json").write_text(json.dumps(test, indent=1))
    routes = {r: sum(c["expected"] == r for c in test) for r in ("stack", "ask", "reshoot")}
    print(f"\nfew-shot examples: {len(fewshot)} (held out)   test cases: {len(test)} {routes}")
    if len(test) < 15:
        print("WARNING: fewer than 15 test cases; add more series.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
