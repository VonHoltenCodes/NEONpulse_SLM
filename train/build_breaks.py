#!/usr/bin/env python3
"""Build the break-review fine-tuning set: signal layers -> final segmentation.

For each tape, every final break (a run of non-show segments) becomes a window
padded by --margin seconds; proposed commercials the archivist turned back into
show become windows too (answer: all show). The prompt is a timed event log for
the window (times relative to its start):

  BLACK  12.3-12.5 silent      black frames (and whether audio was silent)
  SIL    40.1-40.6             silences not already covered by black
  ASR    13.0 "text…"          Whisper lines
  CC     13.2 "text…"          line 21 captions
  PROP   12.4-42.3 commercial  the heuristic's blocks

The answer is the archivist's segmentation, one "start-end label" line per
segment (black gaps under 1 s are left out). Benchmark tapes are frozen in
train/bench_tapes_breaks.txt (~4% of tapes, by hash) so whole breaks never leak.

Writes sft/breaks_train.jsonl and sft/breaks_bench.jsonl.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "Projects/neonpulsearchive/tools/commercial_grab"))
from commercial_grab.propose import build_segments

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (
    "You are an archivist reviewing a commercial break on a digitized broadcast "
    "tape. From the timed signal log, give the final segmentation of the window: "
    "one line per segment, 'start-end label', times in seconds from the window "
    "start. Labels: show, commercial, tag, duplicate, skip."
)
# "duplicate" is a library decision (the same spot already clipped), not
# something a window can show; with merge_dups the Splicer learns "commercial"
# and the dedupe step decides duplicates, as in the production flow.
SYSTEM_MERGED = SYSTEM.replace(", duplicate, skip", ", skip")
MAX_CC = 30
MAX_CHROMA = 40
MAX_PROMPT_CHARS = 8000
NON_SHOW = {"commercial", "tag", "duplicate", "skip", "partial", "hold", "excluded"}


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def windows(final, proposal, margin, merge_gap, max_len):
    """(start, end) windows around final breaks and rejected proposed commercials."""
    spans = []
    run = None
    for s in final:
        if s["label"] in NON_SHOW:
            run = [run[0], s["end"]] if run else [s["start"], s["end"]]
        elif run and not (s["label"] == "show" and s["duration"] < 1.0):
            spans.append(run)
            run = None
    if run:
        spans.append(run)
    breaks = list(spans)
    for p in proposal:
        if p["label"] != "commercial":
            continue
        if not any(
            p["end"] > b[0] - margin and p["start"] < b[1] + margin for b in breaks
        ):
            spans.append([p["start"], p["end"]])
    spans.sort()
    merged = []
    for s in spans:
        if merged and s[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(list(s))
    end = final[-1]["end"]
    out = []
    for a, b in merged:
        w0, w1 = max(0.0, a - margin), min(end, b + margin)
        if w1 - w0 <= max_len:
            out.append((round(w0, 2), round(w1, 2)))
    return out


def rel(t, w0):
    return f"{t - w0:.1f}"


def event_log(w0, w1, scan, tr_segs, cues, proposal, chroma=None):
    """Timed signal lines for [w0, w1). proposal=None leaves out PROP lines;
    chroma (events from chroma_events) adds CHROMA / MONO lines."""
    ev = []
    blacks = [b for b in scan.get("black", []) if b["end"] > w0 and b["start"] < w1]
    sils = [s for s in scan.get("silence", []) if s["end"] > w0 and s["start"] < w1]
    for b in blacks:
        silent = any(s["start"] <= b["end"] and s["end"] >= b["start"] for s in sils)
        ev.append(
            (
                b["start"],
                f"BLACK {rel(b['start'], w0)}-{rel(b['end'], w0)}"
                + (" silent" if silent else ""),
            )
        )
    for s in sils:
        if not any(b["start"] <= s["end"] and b["end"] >= s["start"] for b in blacks):
            ev.append((s["start"], f"SIL {rel(s['start'], w0)}-{rel(s['end'], w0)}"))
    for x in tr_segs:
        if x["end"] > w0 and x["start"] < w1:
            t = max(x["start"], w0)
            ev.append((t, f'ASR {rel(t, w0)} "{x["text"].strip()[:110]}"'))
    n_cc, last = 0, None
    for c in cues:
        text = c["text"].strip()[:90]
        if not (c["end"] > w0 and c["start"] < w1) or text == last or n_cc >= MAX_CC:
            continue
        letters = sum(ch.isalpha() for ch in text)
        if len(text) < 4 or letters < 0.6 * len(text):
            continue  # line 21 data feeds (tickers, XDS) rather than captions
        t = max(c["start"], w0)
        ev.append((t, f'CC {rel(t, w0)} "{text}"'))
        n_cc, last = n_cc + 1, text
    n_ch = 0
    for e in chroma or []:
        if n_ch >= MAX_CHROMA:
            break
        if e["type"] == "jump" and w0 <= e["t"] < w1:
            ev.append(
                (e["t"], f"CHROMA {rel(e['t'], w0)} {e['from']:.0f}>{e['to']:.0f}")
            )
            n_ch += 1
        elif e["type"] == "mono" and e["end"] > w0 and e["start"] < w1:
            a, b = max(e["start"], w0), min(e["end"], w1)
            ev.append((a, f"MONO {rel(a, w0)}-{rel(b, w0)}"))
            n_ch += 1
    for p in proposal or []:
        if p["end"] > w0 and p["start"] < w1:
            a, b = max(p["start"], w0), min(p["end"], w1)
            ev.append((a, f"PROP {rel(a, w0)}-{rel(b, w0)} {p['label']}"))
    ev.sort(key=lambda e: e[0])
    return "\n".join(e[1] for e in ev)


def answer(w0, w1, final, merge_dups=False):
    lines = []
    for s in final:
        if s["end"] <= w0 or s["start"] >= w1:
            continue
        if s["label"] == "show" and s["duration"] < 1.0:
            continue
        a, b = max(s["start"], w0), min(s["end"], w1)
        if b - a < 0.5:
            continue
        label = s["label"] if s["label"] in NON_SHOW | {"show"} else "show"
        if label in {"partial", "hold", "excluded"}:
            label = "skip"
        if merge_dups and label == "duplicate":
            label = "commercial"
        lines.append(f"{rel(a, w0)}-{rel(b, w0)} {label}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "sft"))
    ap.add_argument("--bench-tapes", default=str(ROOT / "train/bench_tapes_breaks.txt"))
    ap.add_argument("--margin", type=float, default=20.0)
    ap.add_argument("--merge-gap", type=float, default=30.0)
    ap.add_argument("--max-len", type=float, default=600.0)
    a = ap.parse_args()

    with open(a.tapes) as fh:
        tapes = [json.loads(line) for line in fh]
    bpath = Path(a.bench_tapes)
    if bpath.exists():
        bench = set(bpath.read_text().split()) - {""}
    else:
        bench = {
            t["tape"]
            for t in tapes
            if int(hashlib.sha1(t["tape"].encode()).hexdigest(), 16) % 25 == 0
        }
        bpath.write_text("\n".join(sorted(bench)) + "\n")
        print(f"created frozen break benchmark: {len(bench)} tapes -> {bpath}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "bench": 0, "skipped_long": 0, "chars": []}
    with open(out / "breaks_train.jsonl", "w") as tr, open(
        out / "breaks_bench.jsonl", "w"
    ) as be:
        for t in tapes:
            wd = Path(os.path.realpath(t["path"]))
            final = load(wd / "segments.json")
            cands = load(wd / "candidates.json")
            scan = load(wd / "scan.json") or {}
            if not final or cands is None:
                continue
            tr_json = load(wd / "transcript.json") or {}
            tr_segs = tr_json.get("segments", []) if isinstance(tr_json, dict) else []
            cues = load(wd / "captions.json") or []
            final.sort(key=lambda s: s["start"])
            proposal = build_segments(cands, max(s["end"] for s in final))
            for w0, w1 in windows(final, proposal, a.margin, a.merge_gap, a.max_len):
                user = f"Window: {w1 - w0:.1f}s\n" + event_log(
                    w0, w1, scan, tr_segs, cues, proposal
                )
                if len(user) > MAX_PROMPT_CHARS:
                    n["skipped_long"] += 1
                    continue
                ex = {
                    "id": f"{t['tape']}|{w0}",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user},
                    ],
                    "completion": [
                        {"role": "assistant", "content": answer(w0, w1, final)}
                    ],
                }
                split = "bench" if t["tape"] in bench else "train"
                (be if split == "bench" else tr).write(json.dumps(ex) + "\n")
                n[split] += 1
                n["chars"].append(len(user))
    ch = sorted(n.pop("chars"))
    print(
        f"train {n['train']}  bench {n['bench']}  skipped (too long) {n['skipped_long']}"
        f"  prompt chars median {ch[len(ch) // 2]}"
        f"  p90 {ch[int(len(ch) * 0.9)]}  max {ch[-1]}"
    )


if __name__ == "__main__":
    main()
