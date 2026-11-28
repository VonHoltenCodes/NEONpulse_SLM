#!/usr/bin/env python3
"""Chroma layer for every dataset tape, from keyframes (npslm.layers).

Writes layers/<tape>.chroma.json (gitignored), one reader per drive so the
reads run in parallel without competing for one disk. Tapes already done are
skipped, so it can be stopped and restarted. The tape folders themselves are
never written to (they carry checksum manifests).
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from npslm.layers import chroma_keyframes

ROOT = Path(__file__).resolve().parent.parent
EXTS = (".mkv", ".mpg", ".mp4", ".ts", ".vob")


def video_for(grab):
    d = Path(os.path.realpath(grab)).parent
    if (d / "tape.mkv").exists():
        return d / "tape.mkv"
    vids = (
        sorted(p for p in d.iterdir() if p.suffix.lower() in EXTS) if d.is_dir() else []
    )
    return vids[0] if vids else None


def drive(path):
    return os.stat(path).st_dev


def run_drive(jobs, out):
    for tape, video in jobs:
        dest = out / f"{tape}.chroma.json"
        if dest.exists():
            continue
        try:
            c = chroma_keyframes(video)
        except RuntimeError as e:
            print(f"FAIL {tape}: {str(e)[-200:]}", flush=True)
            continue
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(c))
        tmp.rename(dest)
        print(f"ok {tape} {len(c['sat'])} samples", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "layers"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    by_drive = {}
    with open(a.tapes) as fh:
        for t in map(json.loads, fh):
            v = video_for(t["path"])
            if v is None:
                print(f"no video {t['tape']}", flush=True)
                continue
            by_drive.setdefault(drive(v), []).append((t["tape"], v))
    print(
        f"{sum(map(len, by_drive.values()))} tapes on {len(by_drive)} drives",
        flush=True,
    )
    with ThreadPoolExecutor(len(by_drive)) as ex:
        list(ex.map(lambda j: run_drive(j, out), by_drive.values()))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
