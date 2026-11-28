#!/usr/bin/env python3
"""Extract archivist corrections from commercial_grab tape work folders.

For every *.grab folder (local DVD_Projects + ARCHIVE_V0* volumes, deduped by
real path) this rebuilds the heuristic proposal exactly as `commercial_grab
propose` made it (build_segments over candidates.json, default params), checks
it against the saved breaks.md, and compares it with the final, human-reviewed
segments.json.

Outputs (in --out, default ./dataset):
  segments.jsonl  one row per FINAL segment: label, break/spot, note, dup_of,
                  the proposal's label for that stretch, boundary fate, ASR + CC text
  boundaries.jsonl one row per boundary: kept / moved / added (final) or removed (proposal)
  tapes.jsonl     one row per tape: counts + whether the proposal rebuild matched
  report.md       summary
Read-only on the tape folders.
"""

import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path

CG = Path.home() / "Projects/neonpulsearchive/tools/commercial_grab"
sys.path.insert(0, str(CG))
from commercial_grab.propose import build_segments

KEEP_TOL = 0.5  # final boundary within this of a proposed cut = kept
MOVE_TOL = 3.0  # within this = moved (refit); beyond = added / removed
BLOCK_RE = re.compile(r"^### \d+ · `[^`]*` · [\d.]+s · \*\*(\w+)")


def find_grab_dirs():
    pats = [
        str(Path.home() / "Videos/DVD_Projects/*/*.grab"),
        "/media/devbase1/ARCHIVE_V0*/tapes/*/*.grab",
    ]
    seen = {}
    for p in pats:
        for d in sorted(glob.glob(p)):
            real = os.path.realpath(d)
            if real not in seen and os.path.exists(os.path.join(real, "segments.json")):
                seen[real] = d
    return seen


def text_between(items, start, end, max_chars=600):
    parts = [x.get("text", "") for x in items if x["end"] > start and x["start"] < end]
    t = " ".join(parts).strip()
    return t[:max_chars]


def nearest(x, arr):
    return min((abs(x - a) for a in arr), default=float("inf"))


def boundaries(segs):
    b = set()
    for s in segs:
        b.add(round(s["start"], 3))
        b.add(round(s["end"], 3))
    return sorted(b)


def overlap(a, b):
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def load_json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def process(real, shown):
    wd = Path(real)
    tape = wd.parent.name
    final = load_json(wd / "segments.json") or []
    cands = load_json(wd / "candidates.json")
    tr = load_json(wd / "transcript.json")
    tr_segs = tr.get("segments", []) if isinstance(tr, dict) else (tr or [])
    cues = load_json(wd / "captions.json") or []
    info = {"tape": tape, "path": shown, "final_segments": len(final)}
    if not final:
        return info, [], []
    duration = max(s["end"] for s in final)

    proposal, status = None, "no_candidates"
    if cands is not None:
        proposal = build_segments(cands, duration)
        status = "rebuilt"
        bm = wd / "breaks.md"
        if bm.exists():
            labels = [
                m.group(1).lower()
                for line in bm.read_text().splitlines()
                if (m := BLOCK_RE.match(line))
            ]
            status = (
                "rebuilt_verified"
                if labels == [s["label"] for s in proposal]
                else "rebuilt_mismatch"
            )
    info["proposal_status"] = status
    info["proposed_segments"] = len(proposal) if proposal else 0

    prop_cuts = boundaries(proposal)[1:-1] if proposal else []
    fin_cuts = boundaries(final)[1:-1]
    brows = []
    for b in fin_cuts:
        d = nearest(b, prop_cuts)
        fate = "kept" if d <= KEEP_TOL else "moved" if d <= MOVE_TOL else "added"
        brows.append(
            {
                "tape": tape,
                "t": b,
                "side": "final",
                "fate": fate,
                "dist": None if d == float("inf") else round(d, 3),
            }
        )
    for b in prop_cuts:
        if nearest(b, fin_cuts) > MOVE_TOL:
            brows.append({"tape": tape, "t": b, "side": "proposal", "fate": "removed"})

    srows = []
    for s in final:
        prop_label = None
        if proposal:
            best = max(proposal, key=lambda p: overlap(p, s))
            if overlap(best, s) > 0:
                prop_label = best["label"]
        dur = s.get("duration", round(s["end"] - s["start"], 3))
        # Sub-second "show" blocks are the black gaps between spots, not a relabel.
        gap = s.get("label") == "show" and dur < 1.0
        srows.append(
            {
                "tape": tape,
                "start": s["start"],
                "end": s["end"],
                "duration": dur,
                "gap": gap,
                "label": s.get("label"),
                "proposed_label": prop_label,
                "relabeled": (
                    not gap and prop_label is not None and prop_label != s.get("label")
                ),
                "break": s.get("break"),
                "spot": s.get("spot"),
                "note": s.get("note"),
                "dup_of": s.get("dup_of"),
                "start_fate": next(
                    (
                        r["fate"]
                        for r in brows
                        if r["side"] == "final" and r["t"] == round(s["start"], 3)
                    ),
                    "edge",
                ),
                "end_fate": next(
                    (
                        r["fate"]
                        for r in brows
                        if r["side"] == "final" and r["t"] == round(s["end"], 3)
                    ),
                    "edge",
                ),
                "asr": text_between(tr_segs, s["start"], s["end"]),
                "cc": text_between(cues, s["start"], s["end"]),
            }
        )
    c = collections.Counter(r["fate"] for r in brows)
    info.update({f"boundary_{k}": v for k, v in c.items()})
    info["relabeled"] = sum(r["relabeled"] for r in srows)
    info["notes"] = sum(1 for r in srows if r["note"])
    return info, srows, brows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).parent / "dataset"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = find_grab_dirs()
    tapes, segs, bnds = [], [], []
    for real, shown in dirs.items():
        i, s, b = process(real, shown)
        tapes.append(i)
        segs += s
        bnds += b
    for name, rows in (("tapes", tapes), ("segments", segs), ("boundaries", bnds)):
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    st = collections.Counter(t.get("proposal_status") for t in tapes)
    bf = collections.Counter(b["fate"] for b in bnds)
    lab = collections.Counter(
        "gap (black between spots)" if s["gap"] else s["label"] for s in segs
    )
    flips = collections.Counter(
        (s["proposed_label"], s["label"]) for s in segs if s["relabeled"]
    )
    notes = sum(1 for s in segs if s["note"])
    L = [
        "# Archivist correction dataset — summary",
        "",
        f"- Tapes: **{len(tapes)}**  (proposal rebuild: "
        + ", ".join(f"{k} {v}" for k, v in st.most_common())
        + ")",
        f"- Final segments: **{len(segs)}**, with archivist notes: **{notes}**",
        f"- Relabeled vs. proposal: **{sum(flips.values())}**",
        "",
        "## Final labels",
        "",
        "| label | count |",
        "|---|---|",
    ]
    L += [f"| {k} | {v} |" for k, v in lab.most_common()]
    L += [
        "",
        "## Boundary fates",
        "",
        (
            "kept = proposed cut used as-is (±0.5 s) · moved = refit within 3 s · "
            "added = archivist cut the heuristic missed · removed = proposed cut thrown away"
        ),
        "",
        "| fate | count |",
        "|---|---|",
    ]
    L += [f"| {k} | {v} |" for k, v in bf.most_common()]
    L += [
        "",
        "## Label changes (proposal → final)",
        "",
        "| proposed | final | count |",
        "|---|---|---|",
    ]
    L += [f"| {p} | {f} | {n} |" for (p, f), n in flips.most_common(20)]
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
