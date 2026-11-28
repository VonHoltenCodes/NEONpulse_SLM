"""Production clip rules: which spots become clips, how rows are numbered,
and what a title must look like (Neon Pulse Archive tape flow, Stages 4-5).

The Splicer finds where spots start and stop. These rules then decide, the
way triage does, which spots are clips ("commercial") and which stay in the
record without uploading ("tag"):

  tag   under 9.5 s (bumpers, billboards, short IDs and promos), except the
        first clean copy of a station or network ID
  tag   a fragment cut by the start or end of the recording, or by a seam,
        unless it runs over 20 s (and the Cataloger can identify it)
  tag   made before 1975, or the brand can't be identified from the screen or
        the audio (both come from the Cataloger; unknown is left alone)

"duplicate" is a library decision (the same spot already clipped from this
or an earlier tape), so it is never made here. Adult material is mapped as a
time range only and never described, clipped or uploaded.

Rows match segments.json: start, end, duration, label, break, spot. A show
gap over 60 s starts a new break; spots (and skip rows: seams, signal loss)
are numbered within their break.
"""

import re

SPOT_LABELS = {"commercial", "tag", "duplicate"}
NUMBERED = SPOT_LABELS | {"skip"}  # seams and signal loss are numbered too
MIN_CLIP = 9.5
MIN_FRAGMENT = 20.0
BREAK_GAP = 60.0
MIN_YEAR = 1975
TITLE_MAX = 100


def apply_clip_rules(segs, end, seams=(), info=None):
    """segs: [{"start", "end", "label", ...}] in time order.

    seams  times of recording seams (pauses, disc edges) inside the file
    info   optional per-segment Cataloger facts, keyed by segment index:
           {"year": int | None, "brand": str | None, "kind": "id" | ...,
            "first_copy": bool}
    Each spot that becomes a tag gets a "reason".
    """
    info = info or {}
    edges = [0.0, end, *seams]
    out = []
    for i, s in enumerate(segs):
        s = dict(s)
        s["duration"] = round(s["end"] - s["start"], 2)
        if s["label"] == "commercial":
            facts = info.get(i, {})
            reason = None
            cut = any(
                abs(s["start"] - t) < 1.0 or abs(s["end"] - t) < 1.0 for t in edges
            )
            first_id = facts.get("kind") == "id" and facts.get("first_copy")
            if s["duration"] < MIN_CLIP and not first_id:
                reason = f"under {MIN_CLIP:g} s"
            elif cut and s["duration"] <= MIN_FRAGMENT:
                reason = "fragment cut by a seam or the recording's edge"
            elif cut and "brand" in facts and not facts["brand"]:
                reason = "fragment that can't be identified"
            elif facts.get("year") is not None and facts["year"] < MIN_YEAR:
                reason = f"made before {MIN_YEAR}"
            elif "brand" in facts and not facts["brand"]:
                reason = "brand can't be identified"
            if reason:
                s["label"], s["reason"] = "tag", reason
        out.append(s)
    return number(out)


def number(segs):
    """Set break and spot numbers the way triage does (show gap > 60 s = new break)."""
    brk, spot, last_end = 0, 0, None
    for s in segs:
        if s["label"] not in NUMBERED:
            s["break"] = s["spot"] = None
            continue
        if last_end is None or s["start"] - last_end > BREAK_GAP:
            brk, spot = brk + 1, 0
        spot += 1
        s["break"], s["spot"] = brk, spot
        last_end = s["end"]
    return segs


def check_title(title, year):
    """Problems with a clip title; an empty list means OK.

    year is the broadcast year (the tape's air date), not the campaign's.
    Commercials end " - Vintage YYYY TV Commercial" (or " - YYYY TV Commercial"
    when that doesn't fit); promos, trailers and IDs end with the year in
    brackets, which may carry a qualifier: " (1993)", " (30s, 1993)",
    " (Feb 21 2000)".
    """
    problems = []
    if len(title) > TITLE_MAX:
        problems.append(f"{len(title)} characters (limit {TITLE_MAX})")
    y = str(year)
    m = re.search(
        r"(?: - (?:Vintage )?(\d{4}) TV Commercial| \(([^()]*?)(\d{4})\))$", title
    )
    if not m:
        problems.append(
            f"must end ' - Vintage {y} TV Commercial', ' - {y} TV Commercial' or ' ({y})'"
        )
        return problems
    found = m.group(1) or m.group(3)
    if found != y:
        problems.append(f"year {found} is not the broadcast year {y}")
    if not title[: m.start()].strip():
        problems.append("empty title")
    return problems
