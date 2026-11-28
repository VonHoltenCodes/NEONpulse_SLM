"""Quality checks run on every master before triage (production Stage 3).

Two checks, from the Neon Pulse Archive tape flow:

  drift     last video timestamp vs last audio timestamp. A fraction of a
            second is normal; several seconds (6-10 s seen on some VHS discs)
            means the remux left the video short of the audio. Fix: retime
            the video to 29.97 fps to match the audio, keep the original as
            a drift backup and save the old video timestamps so scan times
            can be mapped.
  loudness  mean volume over a 10-minute window (from 20 min in, or a third
            of the way into a short file). Target about -29 to -31 dB mean;
            Betamax often comes in at -41 to -48 dB. Quieter than -34 dB:
            boost by the gap to -30 dB with a 60 Hz high-pass and a limiter,
            keep the original as a quiet backup, and transcribe again on the
            louder audio.

When both are needed: retime first, then boost. Either fix rewrites the master,
so every later layer (scan, transcript) must be made after it.
"""

import re
import subprocess

DRIFT_MAX = 2.0  # seconds; above this the video is retimed
QUIET_DB = -34.0  # mean volume below this is boosted
TARGET_DB = -30.0
WINDOW = 600.0


def _run(cmd, timeout=900):
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )


def last_pts(video, stream, duration):
    """Last packet time of the first video ('v') or audio ('a') stream."""
    start = max(0.0, duration - 120)
    p = _run(
        [
            "ffprobe", "-v", "error", "-select_streams", f"{stream}:0",
            "-read_intervals", f"{start:.1f}%", "-show_entries",
            "packet=pts_time,duration_time", "-of", "csv=p=0", str(video),
        ]
    )  # fmt: skip
    last = None
    for line in p.stdout.splitlines():
        parts = [x for x in line.strip().split(",") if x and x != "N/A"]
        if not parts:
            continue
        t = float(parts[0]) + (float(parts[1]) if len(parts) > 1 else 0.0)
        last = t if last is None else max(last, t)
    return last


def drift(video, duration):
    """Seconds the audio runs past the video (negative: video longer)."""
    v, a = last_pts(video, "v", duration), last_pts(video, "a", duration)
    if v is None or a is None:
        return None
    return round(a - v, 2)


def mean_volume(video, duration):
    start = 1200.0 if duration >= 1200 + WINDOW else duration / 3
    length = min(WINDOW, duration - start)
    p = _run(
        [
            "nice", "-n", "19", "ffmpeg", "-hide_banner", "-nostats",
            "-ss", f"{start:.1f}", "-t", f"{length:.1f}", "-i", str(video),
            "-vn", "-af", "volumedetect", "-f", "null", "-",
        ]
    )  # fmt: skip
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", p.stderr)
    return float(m.group(1)) if m else None


def check(video, duration):
    """{'drift': s, 'mean_db': dB, 'fixes': [ordered fix descriptions]}"""
    d = drift(video, duration)
    db = mean_volume(video, duration)
    fixes = []
    if d is not None and abs(d) > DRIFT_MAX:
        fixes.append(
            f"Picture and sound drift apart by {d:+.1f} s by the end. Retime the "
            "video to 29.97 fps to match the audio (keep the original as a drift "
            "backup and the old video timestamps for mapping scan times)."
        )
    if db is not None and db < QUIET_DB:
        gain = round(TARGET_DB - db)
        fixes.append(
            f"Audio is quiet (mean {db:.1f} dB; target about {TARGET_DB:.0f}). "
            f"Boost +{gain} dB with a 60 Hz high-pass and a limiter (keep the "
            "original as a quiet backup), then transcribe again on the louder audio."
        )
    return {"drift": d, "mean_db": db, "fixes": fixes}
