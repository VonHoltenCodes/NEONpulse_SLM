#!/usr/bin/env python3
"""Pool whole-tape scores from several runs into one headline.

Each run is scored on its own held-out tapes (eval_tapes.py score writes
runs/<name>/tapes_metrics.json). With bench v2 and the four family folds every
usable tape is scored by a model that never saw it or its sibling discs; this
combines those rows (spots pooled, 90% bootstrap) and writes the result.

  python3 train/pool_tapes.py runs/tapes-splicer-v2 runs/tapes-fold0 ... --out runs/pooled.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_tapes as E


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders holding tapes_metrics.json")
    ap.add_argument("--out", default="runs/pooled_metrics.json")
    a = ap.parse_args()
    rows, seen = [], set()
    for run in a.runs:
        for r in json.loads((Path(run) / "tapes_metrics.json").read_text())["tapes"]:
            if r["tape"] in seen:
                sys.exit(f"{r['tape']} is scored by more than one run")
            seen.add(r["tape"])
            rows.append({**r, "run": Path(run).name})
    out = {"runs": [Path(r).name for r in a.runs], "tapes": len(rows)}
    for who in ("model", "heuristic", "fused"):
        if all(who in r for r in rows if r["scored"]):
            out[who] = E.headline(rows, who)
            print("POOLED", who, json.dumps(out[who]))
    Path(a.out).write_text(json.dumps({"summary": out, "tapes": rows}, indent=2))


if __name__ == "__main__":
    main()
