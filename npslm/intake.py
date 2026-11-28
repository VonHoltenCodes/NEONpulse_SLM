"""Intake check: can this file be processed, and how well?

Runs in seconds, before any real work. The verdict is one of

  ok      everything the pipeline uses is there
  warn    it will run, but a layer is missing or off-spec (said up front)
  repair  a container problem that can be fixed losslessly first (fix given)
  reject  it can't be processed; the reason says what file to come back with

The pipeline reads a digitized broadcast recording: video plus its soundtrack.
Before any layer is made, the master gets the production quality checks
(quality.py): picture/sound drift and loudness. Either one is a repair, listed
in the order to apply it (retime first, then boost).

Line 21 captions are the most valuable optional layer and survive only in some
files (MPEG-2 captures off a DVD recorder; some H.264 files keep them as A53
side data). A file without them is processed with a warning, not rejected.
"""

import json
import subprocess
from pathlib import Path

from . import quality
from .doctor import diagnose

MIN_SECONDS = 60
CC_SAMPLES = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)
CC_WINDOW = 30


def _run(cmd, timeout=120):
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )


def probe(video):
    p = _run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            ("format=duration,format_name:stream=index,codec_type,codec_name,"
            "width,height,avg_frame_rate,field_order,channels"),
            "-of", "json", str(video),
        ]
    )  # fmt: skip
    if p.returncode != 0:
        return None
    return json.loads(p.stdout)


def decodes(video, at, seconds=5):
    """True if video and audio decode cleanly for a few seconds at `at`."""
    p = _run(
        [
            "nice", "-n", "19", "ffmpeg", "-v", "error", "-xerror",
            "-ss", f"{at:.1f}", "-i", str(video), "-t", str(seconds),
            "-f", "null", "-",
        ]
    )  # fmt: skip
    return p.returncode == 0


def has_captions(video, duration):
    """Look for line 21 / A53 captions in a few windows through the file.

    Each window is stream-copied out first (fast seek; captions ride in the
    video bitstream, so a copy keeps them) and searched there: seeking inside
    lavfi movie= decodes from the start of the file.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "w.mkv"
        for frac in CC_SAMPLES:
            at = max(0.0, duration * frac - CC_WINDOW / 2)
            cut = _run(
                [
                    "nice", "-n", "19", "ffmpeg", "-v", "error", "-y",
                    "-ss", f"{at:.1f}", "-i", str(video), "-t", str(CC_WINDOW),
                    "-map", "0:v:0", "-c", "copy", str(clip),
                ]
            )  # fmt: skip
            if cut.returncode != 0:
                continue
            p = _run(
                [
                    "nice", "-n", "19", "ffmpeg", "-hide_banner", "-v", "error",
                    "-f", "lavfi", "-i", f"movie='{clip}'[out0+subcc]",
                    "-map", "0:s:0", "-c:s", "srt", "-f", "srt", "-",
                ]
            )  # fmt: skip
            if p.returncode == 0 and "-->" in p.stdout:
                return True
    return False


def check(video):
    video = Path(video)
    v = {"file": str(video), "status": "ok", "reasons": [], "warnings": []}
    v["repairs"] = []

    def reject(msg):
        v["status"] = "reject"
        v["reasons"].append(msg)
        return v

    if not video.is_file():
        return reject("File not found.")
    info = probe(video)
    if not info:
        return reject(
            "Not a readable video file. Give a digitized recording "
            "(MKV, MP4, MPG/VOB, TS, AVI...) that ffmpeg can open."
        )
    streams = info.get("streams", [])
    vs = [s for s in streams if s.get("codec_type") == "video"]
    aus = [s for s in streams if s.get("codec_type") == "audio"]
    if not vs:
        return reject("No video stream: this is an audio file. Give the video.")
    if not aus:
        return reject(
            "No audio track. Breaks are found from picture AND sound (silence, "
            "speech), so the recording must keep its soundtrack."
        )
    dur = float(info.get("format", {}).get("duration") or 0)
    if dur < MIN_SECONDS:
        return reject(
            f"Only {dur:.0f} s long. Give the full recording; the pipeline finds "
            "and cuts the commercials itself."
        )
    v0 = vs[0]
    v["info"] = {
        "duration": round(dur, 1),
        "container": info["format"].get("format_name"),
        "video": f"{v0.get('codec_name')} {v0.get('width')}x{v0.get('height')} "
        f"{v0.get('avg_frame_rate')} {v0.get('field_order') or ''}".strip(),
        "audio": f"{aus[0].get('codec_name')} {aus[0].get('channels')}ch",
    }

    for frac in (0.02, 0.5, 0.98):
        at = max(0.0, dur * frac - 5)
        if not decodes(video, at):
            return reject(
                f"The file doesn't decode cleanly around {at / 60:.0f} min "
                "(corrupt or truncated). Re-export or re-capture it, then try again."
            )

    for p in diagnose(video):
        if p.startswith(("Bogus container duration", "Fragmented container")):
            v["repairs"].append(p)
        else:
            v["warnings"].append(p)

    q = quality.check(video, dur)
    v["quality"] = {"drift_s": q["drift"], "mean_db": q["mean_db"]}
    v["repairs"] += q["fixes"]

    num, _, den = (v0.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    if fps and abs(fps - 29.97) > 0.5 and abs(fps - 59.94) > 0.5:
        v["warnings"].append(
            f"Frame rate {fps:.2f} fps: the models learned from NTSC (29.97) US "
            "broadcasts; a PAL or re-timed file will run, but expect weaker results."
        )

    v["captions"] = has_captions(video, dur)
    if not v["captions"]:
        v["warnings"].append(
            "No line 21 closed captions found. Processing without them: brand "
            "names and spot text rely on speech and on-screen text alone, so "
            "results will be weaker. The original capture (an MPEG-2 file off a "
            "DVD recorder, or a file that kept its A53 captions) would do better."
        )

    if v["repairs"]:
        v["status"] = "repair"
    elif v["warnings"]:
        v["status"] = "warn"
    return v


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Intake check for one recording")
    ap.add_argument("video")
    a = ap.parse_args()
    print(json.dumps(check(a.video), indent=2))


if __name__ == "__main__":
    main()
