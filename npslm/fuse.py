"""Fuse the break layers into one timeline: Splicer, heuristic, black frames.

No layer decides alone. Every 0.1 s of tape gets a weighted vote:

  splicer    each window that read this moment says show / not show, with the
             probability it gave that line's label; windows count more the
             nearer the moment is to their centre (edges have least context)
  heuristic  the commercial_grab proposal (black + silence rules): 1 or 0

  score = (1 - heur_weight) * splicer + heur_weight * heuristic
  not show where score > threshold

So a confident Splicer wins, and the heuristic tips the call where the
Splicer is unsure or its windows disagree. Labels come from the Splicer where
it calls the moment not-show, else "commercial".

Cut points: the Splicer's own cuts (from the window that owns that moment),
plus the heuristic's cuts where the heuristic carried a stretch, or inside
a Splicer spot longer than heur_cuts seconds (likely two spots merged). With snap, every cut moves to the
middle of a black frame within snap seconds: spots are separated by black.

Results (17 benchmark tapes, settings chosen leave-one-tape-out):

  2026-11-27, Splicer that reads the heuristic's proposal (PROP lines): the
  vote did NOT help (boundary F1 0.52-0.58 vs 0.60) - the same evidence was
  counted twice.

  2026-11-28, Splicer that reads raw layers only (splicer-noprop-1.5b): the
  vote helps. Splicer alone / vote / heuristic alone:
    boundary F1 (1.5 s)     0.67 / 0.67 / 0.39
    tape time right         0.94 / 0.95 / 0.93
    marked time that is ad  0.61 / 0.73 / 0.45
    commercials found       0.76 / 0.80 / 0.81
  It rescues the tape the Splicer gets lost on (TVH9A: F1 0.18 -> 0.57,
  commercials 0.05 -> 0.53). Every held-out tape chose heuristic weight 0.5,
  threshold 0.6, so those are the defaults. Raising the heuristic's weight
  where the Splicer is unsure (unsure_weight / gate) scored the same (F1
  0.67, precision 0.71, commercials 0.81), so it stays off by default.

  2026-11-28, scorer corrected (TVH9A's truth is the heuristic's proposal, so
  it is left out; tapes without commercials reported apart). On the 9 tapes
  that can be scored, the vote without / with the visual check
  (train/visual_check.py, Qwen3.5-9B on 79 unsure stretches):
    boundary F1 (1.5 s)        0.675 / 0.681
    true ad time found         0.70  / 0.77
    marked time that is ad     0.78  / 0.79
    commercials found          0.82  / 0.83
    false alarms, no-ad tapes  0.55  / 0.13 min per hour
  Every held-out tape chose visual_weight 0.8 (and heuristic weight 0: the
  picture replaces the heuristic where they overlap).
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

STEP = 0.1
NON_SHOW = {"commercial", "tag", "duplicate", "skip", "partial", "hold", "excluded"}


@dataclass(frozen=True)
class Params:
    heur_weight: float = 0.5
    threshold: float = 0.6
    heur_cuts: float | None = 31.0
    snap: float = 0.0
    unsure_weight: float | None = None  # heuristic weight where the Splicer is unsure
    gate: float = 0.5  # unsure = certainty |splicer - 0.5| * 2 below this
    visual_weight: float = 0.0  # weight of the visual check where it looked


def _idx(t, n):
    return min(n, max(0, round(t / STEP)))


def _dedupe(ts, gap=0.3):
    out = []
    for t in sorted(ts):
        if not out or t - out[-1] > gap:
            out.append(t)
    return out


def _model_len(windows, owner, t):
    """Length of the not-show segment the owning window put at t (0 if show)."""
    k = owner[min(len(owner) - 1, _idx(t, len(owner)))]
    if k < 0:
        return 0.0
    for a, b, lab, _ in windows[k][2]:
        if a < t < b:
            return b - a if lab in NON_SHOW else 0.0
    return 0.0


def fuse(windows, heuristic, blacks, end, p=None, visual=()):
    """Fused segments [(start, end, label)].

    windows    [(w0, w1, [(start, end, label, label_conf), ...]), ...] absolute
               times; label_conf None counts as 1.0
    heuristic  [(start, end, label), ...] the proposal
    blacks     [{"start", "end"}, ...] black frames
    visual     [(start, end, p_commercial), ...] answers of the visual check
               (train/visual_check.py) for the stretches it looked at
    """
    p = p or Params()
    n = int(end / STEP) + 1
    num, den = np.zeros(n), np.zeros(n)
    best, owner = np.full(n, np.inf), np.full(n, -1)
    lab_best = np.array(["show"] * n, dtype=object)
    for k, (w0, w1, segs) in enumerate(windows):
        i0, i1 = _idx(w0, n), _idx(w1, n)
        if i1 <= i0:
            continue
        t = np.arange(i0, i1) * STEP
        mid, half = (w0 + w1) / 2, max((w1 - w0) / 2, STEP)
        w = np.clip(1 - np.abs(t - mid) / half, 0.05, None)
        pns = np.zeros(i1 - i0)  # P(not show) per tick, show by default
        labs = np.array(["show"] * (i1 - i0), dtype=object)
        for a, b, lab, c in segs:
            j0, j1 = _idx(a, n) - i0, _idx(b, n) - i0
            j0, j1 = max(0, j0), min(i1 - i0, j1)
            if j1 <= j0:
                continue
            c = 1.0 if c is None else c
            ns = lab in NON_SHOW
            pns[j0:j1] = c if ns else 1 - c
            labs[j0:j1] = lab if ns else "show"
        # show stretches the model did not write (gaps) keep pns 0 with conf 1
        num[i0:i1] += w * pns
        den[i0:i1] += w
        dist = np.abs(t - mid)
        take = dist < best[i0:i1]
        best[i0:i1][take] = dist[take]
        owner[i0:i1][take] = k
        lab_best[i0:i1][take] = labs[take]
    splicer = np.divide(num, den, out=np.zeros(n), where=den > 0)

    heur = np.zeros(n)
    for a, b, lab in heuristic:
        if lab in NON_SHOW:
            heur[_idx(a, n) : _idx(b, n)] = 1.0
    w = np.full(n, p.heur_weight)
    if p.unsure_weight is not None:
        w[np.abs(splicer - 0.5) * 2 < p.gate] = p.unsure_weight
    score = (1 - w) * splicer + w * heur
    if p.visual_weight:
        for a, b, pc in visual:
            sl = slice(_idx(a, n), _idx(b, n))
            score[sl] = (1 - p.visual_weight) * score[sl] + p.visual_weight * pc
    ns = score > p.threshold
    model_ns = splicer > 0.5

    # cuts
    def owned(k, t):
        return owner[min(n - 1, _idx(t, n))] == k

    mcuts = _dedupe(
        t
        for k, (w0, w1, segs) in enumerate(windows)
        for a, b, lab, _ in segs
        if not (lab == "show" and b - a < 1.0)
        for t in (a, b)
        if w0 + 0.5 < t < w1 - 0.5 and owned(k, t)
    )
    hcuts = _dedupe(
        t
        for a, b, lab in heuristic
        if not (lab == "show" and b - a < 1.0)
        for t in (a, b)
        if 0.5 < t < end - 0.5
    )
    cuts = list(mcuts)
    for t in hcuts:
        i = min(n - 1, _idx(t, n))
        near_m = any(abs(t - c) <= 1.5 for c in mcuts)
        lo, hi = max(0, i - 15), min(n, i + 15)
        carried = ns[lo:hi].any() and not model_ns[lo:hi].any()
        merged = p.heur_cuts is not None and _model_len(windows, owner, t) > p.heur_cuts
        if not near_m and (carried or merged):
            cuts.append(t)
    # every edge of the fused timeline is a cut; prefer a layer's cut nearby
    edges = np.flatnonzero(np.diff(ns.astype(int))) + 1
    for i in edges:
        t = i * STEP
        if not any(abs(t - c) <= 2.0 for c in cuts):
            cuts.append(t)
    if p.snap:
        mids = np.array([(b["start"] + b["end"]) / 2 for b in blacks] or [np.inf])
        snapped = []
        for c in cuts:
            j = int(np.argmin(np.abs(mids - c)))
            snapped.append(float(mids[j]) if abs(mids[j] - c) <= p.snap else c)
        cuts = snapped
    cuts = _dedupe(c for c in cuts if 0 < c < end)

    # segments: split at cuts, label each piece by its ticks
    segs, bounds = [], [0.0, *cuts, end]
    for a, b in pairwise(bounds):
        i0, i1 = _idx(a, n), max(_idx(a, n) + 1, _idx(b, n))
        piece = ns[i0:i1]
        if piece.mean() <= 0.5:
            segs.append((a, b, "show"))
            continue
        labs = [x for x in lab_best[i0:i1][piece] if x != "show"]
        lab = max(set(labs), key=labs.count) if labs else "commercial"
        segs.append((a, b, lab))
    return segs, {"splicer": splicer, "heuristic": heur, "score": score}
