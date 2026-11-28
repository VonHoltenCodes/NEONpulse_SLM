#!/usr/bin/env python3
"""Build the spot-note fine-tuning set from dataset/segments.jsonl.

Task (v0): given a commercial's length, Whisper transcript and line 21 captions,
write the archivist's catalog note. Commercials only.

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
import json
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


def example(r, note):
    user = (
        f"Length: {r['duration']:.1f}s\n"
        f"Transcript: {r['asr']}\n"
        f"Captions: {r['cc'] or '(none)'}"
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
    a = ap.parse_args()

    rows = []
    with open(a.segments) as fh:
        lines = fh.readlines()
    for line in lines:
        r = json.loads(line)
        if r["label"] != "commercial" or not r.get("note"):
            continue
        if len((r.get("asr") or "").split()) < MIN_WORDS:
            continue
        note = clean_note(r["note"])
        if note:
            rows.append((r, note))

    bench_path = Path(a.bench_ids)
    if bench_path.exists():
        bench = set(bench_path.read_text().split("\n")) - {""}
    else:
        bench = {
            spot_id(r)
            for r, _ in rows
            if int(hashlib.sha1(spot_id(r).encode()).hexdigest(), 16) % 50 == 0
        }
        bench_path.write_text("\n".join(sorted(bench)) + "\n")
        print(f"created frozen benchmark: {len(bench)} spots -> {bench_path}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "bench": 0}
    with open(out / "train.jsonl", "w") as tr, open(out / "bench.jsonl", "w") as be:
        for r, note in rows:
            split = "bench" if spot_id(r) in bench else "train"
            (be if split == "bench" else tr).write(json.dumps(example(r, note)) + "\n")
            n[split] += 1
    missing = len(bench) - n["bench"]
    print(
        f"train {n['train']}  bench {n['bench']}"
        + (f"  (bench ids not found: {missing})" if missing else "")
    )


if __name__ == "__main__":
    main()
