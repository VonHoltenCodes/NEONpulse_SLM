"""Signal layers from one decode pass: black frames, silence and chroma.

Extends ffdetect.scan (black + silence) with chroma: the average colour
saturation (signalstats SATAVG) sampled at --chroma-fps. Spots and programmes
differ in colour grading; black-and-white stretches, colour bars and sudden
saturation jumps mark cuts the black detector misses (hard cuts with no fade).

Output (scan.json) keeps ffdetect's keys and adds
  "chroma": {"fps": 2, "sat": [s0, s1, ...]}   one value per 1/fps seconds
"""

import re
import subprocess
import tempfile
from pathlib import Path

from .ffdetect import BLACK_RE, SILENCE_END_RE, SILENCE_START_RE

PTS_RE = re.compile(r"pts_time:([\d.]+)")
SAT_RE = re.compile(r"lavfi\.signalstats\.SATAVG=([\d.]+)")


def scan(
    video,
    black_min_dur=0.05,
    black_pix_th=0.10,
    silence_db=-35.0,
    silence_min_dur=0.3,
    chroma_fps=2,
):
    video = Path(video)
    with tempfile.TemporaryDirectory() as tmp:
        sat_file = Path(tmp) / "sat.txt"
        graph = (
            f"[0:v]split=2[a][b];"
            f"[a]blackdetect=d={black_min_dur}:pix_th={black_pix_th}[vout];"
            f"[b]fps={chroma_fps},scale=320:-2,signalstats,"
            f"metadata=print:key=lavfi.signalstats.SATAVG:file='{sat_file}',nullsink;"
            f"[0:a]silencedetect=n={silence_db}dB:d={silence_min_dur}[aout]"
        )
        cmd = [
            "nice", "-n", "19", "ionice", "-c", "3",
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(video),
            "-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
            "-f", "null", "-",
        ]  # fmt: skip
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg scan failed:\n{proc.stderr[-2000:]}")
        sat = []
        for line in sat_file.read_text().splitlines():
            m = SAT_RE.search(line)
            if m:
                sat.append(round(float(m.group(1)), 1))

    blacks, silences, pending = [], [], None
    for line in proc.stderr.splitlines():
        m = BLACK_RE.search(line)
        if m:
            blacks.append(
                {
                    "start": float(m["start"]),
                    "end": float(m["end"]),
                    "duration": float(m["dur"]),
                }
            )
            continue
        m = SILENCE_START_RE.search(line)
        if m:
            pending = float(m["start"])
            continue
        m = SILENCE_END_RE.search(line)
        if m and pending is not None:
            silences.append(
                {"start": pending, "end": float(m["end"]), "duration": float(m["dur"])}
            )
            pending = None
    return {
        "params": {
            "black_min_dur": black_min_dur,
            "black_pix_th": black_pix_th,
            "silence_db": silence_db,
            "silence_min_dur": silence_min_dur,
            "chroma_fps": chroma_fps,
        },
        "black": blacks,
        "silence": silences,
        "chroma": {"fps": chroma_fps, "sat": sat},
    }


def chroma_events(chroma, jump=12.0, mono=4.0, min_mono=2.0):
    """Saturation jumps (likely hard cuts) and near-monochrome stretches."""
    fps, sat = chroma["fps"], chroma["sat"]
    ev = []
    for i in range(1, len(sat)):
        if abs(sat[i] - sat[i - 1]) >= jump:
            ev.append({"type": "jump", "t": round(i / fps, 2), "from": sat[i - 1]})
            ev[-1]["to"] = sat[i]
    run = None
    for i, s in enumerate(sat + [99.0]):
        if s < mono and run is None:
            run = i
        elif s >= mono and run is not None:
            if (i - run) / fps >= min_mono:
                ev.append(
                    {
                        "type": "mono",
                        "start": round(run / fps, 2),
                        "end": round(i / fps, 2),
                    }
                )
            run = None
    return sorted(ev, key=lambda e: e.get("t", e.get("start")))
