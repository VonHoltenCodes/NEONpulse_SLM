#!/usr/bin/env python3
"""Pull still frames from commercial spots for the on-screen text (OCR) layer.

For each spot in the frozen notes benchmark (train/bench_ids.txt), grab frames at
15%, 50% and 90% of its length (the late frame usually catches the end card with
the phone number, price or store). Frames are deinterlaced and scaled to 640x480
JPEG. Runs at idle CPU/IO priority so it can share a box with a capture.

Writes ocr/frames/<spot_key>_<n>.jpg and ocr/frames/frames.jsonl.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POINTS = (0.15, 0.50, 0.90)


def spot_key(spot_id):
    tape, start = spot_id.split("|")
    return f"{tape}_{start.replace('.', 'p')}"


def video_for(grab_dir):
    """The video a .grab folder belongs to: <stem>.mkv beside it."""
    g = Path(grab_dir)
    v = g.with_suffix(".mkv")
    return v if v.exists() else None


def grab(video, t, out):
    cmd = [
        "nice", "-n", "19", "ionice", "-c", "3",
        "ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
        "-frames:v", "1", "-vf", "yadif,scale=640:480", "-q:v", "3", str(out),
    ]  # fmt: skip
    return subprocess.run(cmd, check=False).returncode == 0 and out.exists()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ids", default=str(ROOT / "train/bench_ids.txt"))
    ap.add_argument("--segments", default=str(ROOT / "dataset/segments.jsonl"))
    ap.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "ocr/frames"))
    a = ap.parse_args()

    ids = set(Path(a.ids).read_text().split("\n")) - {""}
    with open(a.tapes) as fh:
        grabs = {t["tape"]: os.path.realpath(t["path"]) for t in map(json.loads, fh)}
    spots = []
    with open(a.segments) as fh:
        for r in map(json.loads, fh):
            if f"{r['tape']}|{r['start']}" in ids:
                spots.append(r)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_ok = n_fail = 0
    with open(out / "frames.jsonl", "w") as f:
        for r in sorted(spots, key=lambda s: (s["tape"], s["start"])):
            sid = f"{r['tape']}|{r['start']}"
            video = video_for(grabs.get(r["tape"], ""))
            frames = []
            for i, p in enumerate(POINTS):
                t = r["start"] + min(
                    max(r["duration"] * p, 0.3), max(r["duration"] - 0.3, 0)
                )
                jpg = out / f"{spot_key(sid)}_{i}.jpg"
                if video and (jpg.exists() or grab(video, t, jpg)):
                    frames.append({"file": jpg.name, "t": round(t - r["start"], 2)})
            n_ok += len(frames) == len(POINTS)
            n_fail += len(frames) < len(POINTS)
            f.write(
                json.dumps(
                    {
                        "id": sid,
                        "duration": r["duration"],
                        "video": str(video),
                        "frames": frames,
                    }
                )
                + "\n"
            )
    print(f"spots {len(spots)}  complete {n_ok}  incomplete {n_fail}  -> {out}")


if __name__ == "__main__":
    main()
