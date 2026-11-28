"""Find the exact cut near each cut the break layers proposed.

The layers get within a few seconds. Then:

  1. words    the cut sits between two words: the last word before it and the
              first word after it (Whisper word timings). A movie line, then
              "Tide gets out...": the cut is in that pause. The pause becomes
              the search window (capped at +-max_shift s around the proposed
              cut). A cut that lands inside a word keeps the full window. Ads
              with no words fall back to the full window too, where the other
              layers (black frames, the picture) decide.
  2. black    a black run in the window decides it, the way the archive places
              cuts: a spot STARTS where the black ends (the picture comes up)
              and ENDS where the black starts (the picture goes down). Measured
              on the 9 scored benchmark tapes: 268 of 313 true cuts are within
              1 s of black, at its end for starts and its start for ends.
  3. picture  no black: decode the window's fields and cut at the biggest
              change in the picture (grey histogram distance between fields).

refine(segs, words, blacks, video) returns the segments with their edges moved;
each moved edge says why in the returned log.

2026-11-28: NEUTRAL (boundary F1 0.675 -> 0.668 on the 9 scored tapes; 32 cuts
moved). The Splicer already lands 194 of 313 cuts within 0.1 s on the right
black edge. The losses are elsewhere: 56 false spots in the program, 33 spots
missed entirely (mostly channel promos, bumpers and featurettes whose words
sound like the program) and 40 merged or split spots. Not wired in.
"""

import subprocess

import numpy as np

NON_SHOW = {"commercial", "tag", "duplicate", "skip", "partial", "hold", "excluded"}
FIELD = 1 / 59.94


def word_gap(words, t, max_shift):
    """(lo, hi) search window from the pause around t, or the full window."""
    lo, hi = t - max_shift, t + max_shift
    if words is None or not len(words):
        return lo, hi, "no words"
    inside = (words[:, 0] + 0.15 < t) & (t < words[:, 1] - 0.15)
    if inside.any():
        return lo, hi, "inside a word"
    before = words[words[:, 1] <= t + 0.15]
    after = words[words[:, 0] >= t - 0.15]
    if len(before):
        lo = max(lo, before[-1, 1] - 0.2)
    if len(after):
        hi = min(hi, after[0, 0] + 0.2)
    return lo, hi, "pause"


def picture_change(video, lo, hi):
    """Time of the biggest field-to-field picture change in [lo, hi], or None."""
    if video is None or hi - lo < 2 * FIELD:
        return None
    raw = subprocess.run(
        [
            "nice", "-n", "19", "ionice", "-c", "3",
            "ffmpeg", "-v", "error", "-ss", f"{max(0.0, lo):.3f}", "-i", str(video),
            "-t", f"{hi - lo:.3f}", "-vf", "yadif=1,scale=160:120",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        capture_output=True,
        check=False,
    ).stdout  # fmt: skip
    k = len(raw) // (160 * 120)
    if k < 3:
        return None
    f = np.frombuffer(raw[: k * 160 * 120], np.uint8).reshape(k, -1)
    hists = np.stack([np.bincount(x // 8, minlength=32) / x.size for x in f])
    d = np.abs(np.diff(hists, axis=0)).sum(1)
    i = int(np.argmax(d)) + 1  # first field of the new shot
    return max(0.0, lo) + i * FIELD


def refine(segs, words, blacks, video=None, max_shift=3.0):
    """segs [(start, end, label)] -> (segs with exact edges, log)."""
    words = np.array(words, dtype=float).reshape(-1, 2) if words is not None else None
    bl = sorted((b["start"], b["end"]) for b in blacks)
    log, edges = [], {}
    for k, (a, b, lab) in enumerate(segs):
        if lab not in NON_SHOW:
            continue
        for side, t in (("start", a), ("end", b)):
            if any(abs(t - x) <= 0.1 for r in bl for x in r):
                continue  # already on a black edge
            lo, hi, why = word_gap(words, t, max_shift)
            pick = 1 if side == "start" else 0  # black end / black start
            cands = [r[pick] for r in bl if lo <= r[pick] <= hi]
            new = None
            if cands:
                new, how = min(cands, key=lambda x: abs(x - t)), "black"
            else:
                new, how = picture_change(video, lo, hi), "picture"
            if new is None or abs(new - t) > max_shift:
                continue
            edges[k, side] = new
            log.append({"t": round(t, 2), "new": round(new, 2), "side": side,
                        "window": why, "by": how})  # fmt: skip
    out = [list(s) for s in segs]
    for (k, side), t in edges.items():
        if side == "start":
            out[k][0] = t
            if k > 0 and out[k - 1][2] not in NON_SHOW:
                out[k - 1][1] = t
        else:
            out[k][1] = t
            if k + 1 < len(out) and out[k + 1][2] not in NON_SHOW:
                out[k + 1][0] = t
    out = [tuple(s) for s in out if s[1] - s[0] > 0.05]
    return out, log
