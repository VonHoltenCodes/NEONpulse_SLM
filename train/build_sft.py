#!/usr/bin/env python3
"""Build the spot-note fine-tuning set from dataset/segments.jsonl.

Task: given a commercial's length, Whisper transcript and line 21 captions,
write the archivist's catalog note. Commercials only. v1 adds context (default):
when the tape aired, its station/date summary (first clause only, so the list of
what aired is not handed over), break/spot position and the neighbouring
segments' opening words. --no-context rebuilds the v0 prompt.

Notes are cleaned of pipeline-state phrases the tape can't reveal ("not in
library", "first airing", "keep", "checked 25/50/75%", black-frame counts) and
filename-only notes are dropped.

The benchmark is FROZEN: train/bench_ids.txt lists its spot ids (tape|start).
If the file is missing it is created once from a hash rule (~2% of spots);
after that, new tapes only ever add training rows.

Writes sft/train.jsonl and sft/bench.jsonl (prompt/completion chat format).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (
    "You are an archivist cataloging TV commercials from broadcast tapes. "
    "Write the catalog note for the spot: advertiser or station first, then "
    "product, offer, prices, phone numbers, dates and length when known."
)
MIN_WORDS = 12

STATE = [
    r"[;,]?\s*\(?\bnot in (the )?library\)?",
    r"\(?\bfirst (airing|copy)\b(, keep)?\)?",
    r"\(keep\)",
    r"\(checked [^)]*\)",
    r"[;,]?\s*\d+ black frames?",
    r"\s+-\s+new$",
    r"\(new\)",
]
FILENAME = re.compile(r"^\S+\.(mkv|mp4|ts|mpg)$", re.IGNORECASE)


def clean_note(note):
    n = note.strip()
    if FILENAME.match(n):
        return None
    for p in STATE:
        n = re.sub(p, "", n, flags=re.IGNORECASE)
    # Comparisons with the clip library ("library Coors is 1996-2002") need the
    # library to answer: drop any parenthetical or ;-clause that mentions it.
    n = re.sub(r"\([^()]*\blibrary\b[^()]*\)", "", n, flags=re.IGNORECASE)
    n = "; ".join(
        c for c in n.split(";") if not re.search(r"\blibrary\b", c, re.IGNORECASE)
    )
    n = " - ".join(
        c for c in n.split(" - ") if not re.search(r"\blibrary\b", c, re.IGNORECASE)
    )
    n = re.sub(r"\(\s*[;,]?\s*\)", "", n)
    n = re.sub(r"\s{2,}", " ", n).strip(" -;,–")
    return n or None


def spot_id(r):
    return f"{r['tape']}|{r['start']}"


TAPE_INDEX = Path.home() / "Projects/neonpulsearchive/pipeline/tape_index.py"


def load_tape_index():
    """{folder: (aired, description)} from the archive's TAPES table, if present."""
    if not TAPE_INDEX.exists():
        return {}
    spec = importlib.util.spec_from_file_location("tape_index", TAPE_INDEX)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {t[1]: (t[2], t[3]) for t in mod.TAPES}


def first_clause(text, limit=200):
    """Station + date part of a tape summary, before the list of what aired."""
    text = re.sub(r"\*\*[^*]*\*\*", "", text).strip()
    text = re.split(r"[:;]|\.\s|, then ", text, maxsplit=1)[0].strip()
    return text[:limit]


def catalog_summary(tape_dir):
    cat = Path(tape_dir) / "catalog.md"
    if not cat.exists():
        return ""
    for para in cat.read_text().split("\n\n")[1:]:
        if para.strip() and not para.startswith("#"):
            return para
    return ""


def tape_context(tape, tape_dir, index):
    aired, desc = index.get(tape, ("", ""))
    summary = first_clause(desc or catalog_summary(tape_dir))
    return aired, summary


def snippet(seg, n=150):
    if seg is None:
        return "(tape edge)"
    text = (seg.get("asr") or "").strip()[:n] or "(no speech)"
    return f"[{seg['label']}, {seg['duration']:.0f}s] {text}"


def example(r, note, ctx=None):
    user = (
        f"Length: {r['duration']:.1f}s\n"
        f"Transcript: {r['asr']}\n"
        f"Captions: {r['cc'] or '(none)'}"
    )
    if ctx:
        user = (
            f"Tape aired: {ctx['aired'] or 'unknown'}\n"
            f"Tape: {ctx['summary'] or 'unknown'}\n"
            f"Position: break {r.get('break')}, spot {r.get('spot')}\n"
            f"Before: {snippet(ctx['prev'])}\n"
            f"After: {snippet(ctx['next'])}\n" + user
        )
    return {
        "id": spot_id(r),
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        "completion": [{"role": "assistant", "content": note}],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--segments", default=str(ROOT / "dataset/segments.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "sft"))
    ap.add_argument("--bench-ids", default=str(ROOT / "train/bench_ids.txt"))
    ap.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    ap.add_argument(
        "--no-context",
        action="store_true",
        help="v0 prompt: length + transcript + captions only",
    )
    a = ap.parse_args()

    index = {} if a.no_context else load_tape_index()
    tape_dirs = {}
    if not a.no_context:
        with open(a.tapes) as fh:
            for line in fh:
                t = json.loads(line)
                tape_dirs[t["tape"]] = os.path.realpath(t["path"])

    by_tape = {}
    with open(a.segments) as fh:
        for line in fh:
            r = json.loads(line)
            if not r.get("gap"):
                by_tape.setdefault(r["tape"], []).append(r)

    rows = []
    tape_ctx = {}
    for tape, segs in by_tape.items():
        segs.sort(key=lambda x: x["start"])
        if not a.no_context:
            tape_ctx[tape] = tape_context(tape, tape_dirs.get(tape, ""), index)
        for i, r in enumerate(segs):
            if r["label"] != "commercial" or not r.get("note"):
                continue
            if len((r.get("asr") or "").split()) < MIN_WORDS:
                continue
            note = clean_note(r["note"])
            if not note:
                continue
            ctx = None
            if not a.no_context:
                aired, summary = tape_ctx[tape]
                ctx = {
                    "aired": aired,
                    "summary": summary,
                    "prev": segs[i - 1] if i > 0 else None,
                    "next": segs[i + 1] if i + 1 < len(segs) else None,
                }
            rows.append((r, note, ctx))

    bench_path = Path(a.bench_ids)
    if bench_path.exists():
        bench = set(bench_path.read_text().split("\n")) - {""}
    else:
        bench = {
            spot_id(r)
            for r, _, _ in rows
            if int(hashlib.sha1(spot_id(r).encode()).hexdigest(), 16) % 50 == 0
        }
        bench_path.write_text("\n".join(sorted(bench)) + "\n")
        print(f"created frozen benchmark: {len(bench)} spots -> {bench_path}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "bench": 0}
    with open(out / "train.jsonl", "w") as tr, open(out / "bench.jsonl", "w") as be:
        for r, note, ctx in rows:
            split = "bench" if spot_id(r) in bench else "train"
            (be if split == "bench" else tr).write(
                json.dumps(example(r, note, ctx)) + "\n"
            )
            n[split] += 1
    missing = len(bench) - n["bench"]
    print(
        f"train {n['train']}  bench {n['bench']}"
        + (f"  (bench ids not found: {missing})" if missing else "")
    )


if __name__ == "__main__":
    main()
