#!/usr/bin/env python3
"""Two more visual checks, each reading the words and the picture together.

cues    channel material the layers call program: promos, bumpers, station
        IDs and featurettes whose words sound like the show. A transcript
        line with a channel cue ("Turner Classic Movies", "stay tuned",
        "here on 11", "Wednesday at 12 p.m.") inside a stretch the vote calls
        program marks a block, from the black or silence before the line to
        the one after it. The model sees six frames (before, inside, after)
        and the words, and answers COMMERCIAL or PROGRAM.
splits  two spots merged into one, and one spot cut in two. 151 of 168 true
        commercials on the scored tapes run a standard length (10, 15, 20,
        30, 45, 60, 90, 120 s, within 1 s), so inside every non-show stretch
        of 19 s or more, each point where both pieces would be a standard
        length is a candidate split; every cut between two non-show segments
        is a candidate join. The model sees three frames of each piece (top
        row, bottom row) with each piece's words and answers TWO (different
        ads) or ONE (the same ad).

pick    (devbase1) write visual/cue_jobs.jsonl and visual/split_jobs.jsonl
(then)  visual_check.py grab / read --jobs <file> --name <name>
score   (devbase1) apply both on top of the vote + unsure-stretch check, with
        weights and thresholds chosen leave-one-tape-out, and print the
        headline as eval_tapes.py does.

2026-11-28 result: NEGATIVE for both; every held-out tape turned them off.
cues    246 blocks, only 11 truly ads (7 of the 22 missed spots covered).
        The answers separate somewhat (AUC 0.72), but at p >= 0.5 it is 7 ads
        to 36 program blocks. Most "false" ones are channel talk the archive
        files as program: WTTW pledge-drive pitches, sponsor billboards inside
        a show ("brought to you by Tylenol"), "we'll be right back".
splits  536 split candidates, 7 real (7 of 18 merged cuts covered): AUC 0.76
        but nothing real above p 0.5 (9 false). Joins: 136 real cuts vs 26
        false, AUC 0.65. Three frames a piece don't tell two 15s apart.
blocks  (pick-blocks; Trent 11-28: pledge pitches and sponsor lines inside a
        show are program) 56 black-bounded stretches <= 40 s the vote calls
        program, 15 truly ads but only 4 distinct items (9 are slices of one
        TCM promo; plus an AMC Coming Soon card, a WCIU promo, a Turner logo).
        AUC 0.74, the model is cautious (one ad above 0.5, no program).
        LOTO turns it on (weight 1.0) everywhere, but the gain is noise: ad
        recall 0.765 -> 0.768, boundary F1 unchanged. Too few wordless channel
        items on the 9-tape bench to measure; needs a bigger bench.
"""

import argparse
import json
import os
import re
import sys
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "visual"
STANDARD = (10, 15, 20, 30, 45, 60, 90, 120)
NON_SHOW = {"commercial", "tag", "duplicate", "skip", "partial", "hold", "excluded"}

CUE = re.compile(
    r"\b(turner classic movies|tcm|hbo|cinemax|showtime|cnn|headline news|"
    r"nbc|cbs|abc|fox|wgn|wttw|pbs|nickelodeon|mtv|vh1|espn|tbs|tnt|a&e|amc|"
    r"lifetime|discovery|bravo|comedy central|usa network|channel \d+|"
    r"stay tuned|coming up|up next|next on|tonight at|we now return|"
    r"we'll be right back|be right back|brought to you by|this is \w+|"
    r"only on|here on \d+|"
    r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?"
    r"( night| morning)? at \d|\d{1,2}(:\d\d)? ?[ap]\.?m\.?)",
    re.IGNORECASE,
)

CUE_PROMPT = (
    "These six frames come from an old VHS recording of broadcast TV, in time "
    "order, left to right, top row then bottom row. Frames 1 and 6 are a little "
    "before and after a stretch; frames 2 to 5 are inside it. The words spoken "
    'in the stretch:\n"{words}"\n'
    "Is the stretch the channel or an advertiser talking to the viewer (a "
    "commercial, a promo for another show or movie, a station or network ID, a "
    "bumper such as 'intermission' or 'we now return', a channel featurette or "
    "news segment about movies), or part of the program or movie itself? "
    "Answer with one word: COMMERCIAL or PROGRAM."
)

SPLIT_PROMPT = (
    "These six frames come from an old VHS recording of broadcast TV, in time "
    "order. The top row is three frames from piece A; the bottom row is three "
    "frames from piece B, which follows A directly.\n"
    'Words in A: "{wa}"\nWords in B: "{wb}"\n'
    "Are A and B two different commercials (a different product, brand, store "
    "or advertiser, or a promo or station ID next to an ad), or one and the "
    "same commercial? Answer with one word: TWO or ONE."
)


def words_in(tr, a, b, limit=300):
    ws = [
        w["word"].strip()
        for s in tr
        for w in s.get("words", [])
        if a <= w["start"] and w["end"] <= b
    ]
    text = " ".join(ws)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def standard(x, tol=1.0):
    return any(abs(x - s) <= tol for s in STANDARD)


def setup(a):
    import eval_tapes as E
    from visual_check import load_fuse_inputs

    from npslm.fuse import Params, fuse

    E.MERGE_DUPS = True
    metrics = json.loads(Path(a.metrics).read_text())["tapes"]
    params = {
        r["tape"]: Params(**r["fused_params"]) for r in metrics if "fused_params" in r
    }
    scored = {r["tape"] for r in metrics if r.get("scored")}
    paths = {}
    with open(a.tapes) as fh:
        for t in map(json.loads, fh):
            paths[t["tape"]] = t["path"]
    wins = load_fuse_inputs(a.pred, a.windows)
    vis = {}
    with open(a.visual) as fh:
        for j in map(json.loads, fh):
            vis.setdefault(j["tape"], []).append(
                (j["start"], j["end"], j["p_commercial"])
            )

    def base(tape, extra=()):
        d = E.tape_inputs(paths[tape])
        end = d["final"][-1]["end"]
        hsegs = [(p["start"], p["end"], p["label"]) for p in d["proposal"]]
        blacks = d["scan"].get("black", [])
        segs, lay = fuse(
            wins[tape], hsegs, blacks, end, params[tape], [*vis.get(tape, ()), *extra]
        )
        return d, end, segs, lay

    return E, params, scored, paths, base


BLOCK_PROMPT = (
    "These six frames come from an old VHS recording of broadcast TV, in time "
    "order, left to right, top row then bottom row. Frames 1 and 6 are a little "
    "before and after a short stretch that has black frames at both ends; "
    'frames 2 to 5 are inside it. Words spoken in it, if any:\n"{words}"\n'
    "Is the stretch a commercial, a promo, a station or network ID, or a bumper "
    "card (look at the screen: logos, channel names or numbers, 'intermission', "
    "'we now return', 'coming up', show titles with a date and time, product "
    "shots, prices), or is it part of the program or movie itself, including "
    "a pledge-drive pitch or a sponsor line inside the show? Answer with one "
    "word: COMMERCIAL or PROGRAM."
)


def pick_blocks(a):
    """Short black-bounded stretches the vote calls program -> block_jobs."""
    E, params, _, paths, base = setup(a)
    n = 0
    with open(OUT / "block_jobs.jsonl", "w") as out:
        for tape in sorted(params):
            d, end, segs, _ = base(tape)
            tl = E.timeline(segs, end)
            video = str(Path(os.path.realpath(paths[tape])).with_suffix(".mkv"))
            bl = sorted(d["scan"].get("black", []), key=lambda b: b["start"])
            k = 0
            for x, y in pairwise(bl):
                lo, hi = x["end"], y["start"]
                if not 3 <= hi - lo <= a.max_len:
                    continue
                sl = tl[int(lo / 0.1) : int(hi / 0.1)]
                if sum(v == "show" for v in sl) < 0.8 * len(sl):
                    continue
                inside = [lo + (hi - lo) * f for f in (0.15, 0.38, 0.62, 0.85)]
                job = {
                    "n": n, "tape": tape, "kind": "block",
                    "start": round(lo, 2), "end": round(hi, 2),
                    "times": [round(t, 2) for t in (max(0.0, lo - 2), *inside, min(end - 0.1, hi + 2))],
                    "video": video, "sheet": f"b{n:04d}.jpg",
                    "prompt": BLOCK_PROMPT.format(words=words_in(d["tr"], lo, hi) or "(none)"),
                }  # fmt: skip
                out.write(json.dumps(job) + "\n")
                n += 1
                k += 1
            print(f"{tape:16} blocks {k:3}")
    print(f"{n} block jobs -> {OUT / 'block_jobs.jsonl'}")


def pick(a):
    E, params, _, paths, base = setup(a)
    OUT.mkdir(exist_ok=True)
    nc = ns = 0
    with open(OUT / "cue_jobs.jsonl", "w") as cj, open(
        OUT / "split_jobs.jsonl", "w"
    ) as sj:
        for tape in sorted(params):
            d, end, segs, _ = base(tape)
            video = str(Path(os.path.realpath(paths[tape])).with_suffix(".mkv"))
            tl = E.timeline(segs, end)
            bounds = sorted(
                {b["end"] for b in d["scan"].get("black", [])}
                | {b["start"] for b in d["scan"].get("black", [])}
                | {(b["start"] + b["end"]) / 2 for b in d["scan"].get("silence", [])}
            )
            seen, kc = set(), 0
            for line in d["tr"]:
                if not CUE.search(line["text"]):
                    continue
                i = int(line["start"] / 0.1)
                if tl[min(i, len(tl) - 1)] != "show":
                    continue
                lo = max([x for x in bounds if x <= line["start"]], default=None)
                hi = min([x for x in bounds if x >= line["end"]], default=None)
                if lo is None or hi is None or hi - lo > a.max_block or hi - lo < 4:
                    continue
                sl = tl[int(lo / 0.1) : int(hi / 0.1)]
                if sum(x == "show" for x in sl) < 0.8 * len(sl) or (lo, hi) in seen:
                    continue
                seen.add((lo, hi))
                inside = [lo + (hi - lo) * f for f in (0.15, 0.38, 0.62, 0.85)]
                job = {
                    "n": nc, "tape": tape, "kind": "cue",
                    "start": round(lo, 2), "end": round(hi, 2),
                    "cue": line["text"].strip()[:120],
                    "times": [round(t, 2) for t in (max(0.0, lo - 2), *inside, min(end - 0.1, hi + 2))],
                    "video": video, "sheet": f"c{nc:04d}.jpg",
                    "prompt": CUE_PROMPT.format(words=words_in(d["tr"], lo, hi)),
                }  # fmt: skip
                cj.write(json.dumps(job) + "\n")
                nc += 1
                kc += 1
            # splits inside long non-show segments, joins between adjacent ones
            ks = kj = 0
            for k, (s0, s1, lab) in enumerate(segs):
                if lab not in NON_SHOW:
                    continue
                cands = []
                if s1 - s0 >= 19:
                    for x in STANDARD:
                        for c in (s0 + x, s1 - x):
                            if (
                                c - s0 >= 9
                                and s1 - c >= 9
                                and standard(c - s0)
                                and standard(s1 - c)
                            ):
                                cands.append(("split", s0, c, s1))
                if k + 1 < len(segs) and segs[k + 1][2] in NON_SHOW:
                    cands.append(("join", s0, s1, segs[k + 1][1]))
                done = set()
                for kind, p0, c, p1 in cands:
                    if round(c, 1) in done:
                        continue
                    done.add(round(c, 1))
                    ta = [p0 + (c - p0) * f for f in (0.2, 0.5, 0.85)]
                    tb = [c + (p1 - c) * f for f in (0.15, 0.5, 0.8)]
                    job = {
                        "n": ns, "tape": tape, "kind": kind,
                        "start": round(p0, 2), "cut": round(c, 2), "end": round(p1, 2),
                        "times": [round(t, 2) for t in (*ta, *tb)],
                        "video": video, "sheet": f"s{ns:04d}.jpg",
                        "answers": ["TWO", "ONE"],
                        "prompt": SPLIT_PROMPT.format(
                            wa=words_in(d["tr"], p0, c), wb=words_in(d["tr"], c, p1)
                        ),
                    }  # fmt: skip
                    sj.write(json.dumps(job) + "\n")
                    ns += 1
                    ks += kind == "split"
                    kj += kind == "join"
            print(f"{tape:16} cue blocks {kc:3}  split candidates {ks:3}  joins {kj:3}")
    print(f"{nc} cue jobs, {ns} split/join jobs -> {OUT}")


def apply(segs, cue_ans, split_ans, cue_w, split_th, join_th, base_fn, tape):
    """Re-fuse with the cue answers as visual votes, then split and join."""
    if cue_w:
        _, _, segs, _ = base_fn(tape, [(s, e, cue_w * p) for s, e, p in cue_ans])
    segs = [list(s) for s in segs]
    if join_th is not None:
        for j in split_ans:
            if j["kind"] != "join" or j["p"] > 1 - join_th:
                continue
            for k in range(len(segs) - 1):
                if abs(segs[k][1] - j["cut"]) < 0.3 and segs[k + 1][2] in NON_SHOW:
                    segs[k][1] = segs[k + 1][1]
                    segs.pop(k + 1)
                    break
    if split_th is not None:
        best = {}
        for j in split_ans:
            if j["kind"] == "split" and j["p"] >= split_th:
                key = (j["start"], j["end"])
                if key not in best or j["p"] > best[key]["p"]:
                    best[key] = j
        for j in best.values():
            for k, (s0, s1, lab) in enumerate(segs):
                if (
                    lab in NON_SHOW
                    and s0 < j["cut"] < s1
                    and abs(s0 - j["start"]) < 0.3
                ):
                    segs[k : k + 1] = [[s0, j["cut"], lab], [j["cut"], s1, lab]]
                    break
    return [tuple(s) for s in segs]


def score(a):
    from itertools import product

    E, params, scored, _, base = setup(a)
    cues, splits = {}, {}
    if a.cues:
        with open(a.cues) as fh:
            for j in map(json.loads, fh):
                cues.setdefault(j["tape"], []).append((j["start"], j["end"], j["p"]))
    if a.splits:
        with open(a.splits) as fh:
            for j in map(json.loads, fh):
                splits.setdefault(j["tape"], []).append(j)
    grid = list(
        product(
            (0.0, 1.0) if a.cues else (0.0,),
            (None, 0.5, 0.7, 0.9) if a.splits else (None,),
            (None, 0.5, 0.7, 0.9) if a.splits else (None,),
        )
    )
    tapes = sorted(t for t in params if t in scored or not a.scored_only)
    table, rows = {}, {}
    for tape in tapes:
        d, end, segs0, _ = base(tape)
        tsegs = [(s["start"], s["end"], s["label"]) for s in d["final"]]
        truth, tcuts = E.timeline(tsegs, end), E.seg_cuts(tsegs, end)
        for gi, (cw, st, jt) in enumerate(grid):
            segs = apply(
                segs0, cues.get(tape, []), splits.get(tape, []), cw, st, jt, base, tape
            )
            table[gi, tape] = E.score_tl(
                E.timeline(segs, end), E.seg_cuts(segs, end), truth, tcuts, d["final"]
            )

    def obj(m):
        return sum(m[k] for k in E.FUSE_KEYS) / len(E.FUSE_KEYS)

    for tape in tapes:
        others = [t for t in tapes if t != tape]
        gi = max(range(len(grid)), key=lambda g: sum(obj(table[g, o]) for o in others))
        rows[tape] = {"tape": tape, "scored": tape in scored, "grid": grid[gi]}
        rows[tape]["before"] = table[0, tape]
        rows[tape]["after"] = table[gi, tape]
        m0, m = table[0, tape], table[gi, tape]
        print(
            f"{tape:16} cue_w {grid[gi][0]} split {grid[gi][1]} join {grid[gi][2]}  "
            f"bf1 {m0['bf1_1.5']:.2f}->{m['bf1_1.5']:.2f}  "
            f"spots {m0['spots_found']}->{m['spots_found']}/{m['commercials']}  "
            f"prec {m0['ad_precision']:.2f}->{m['ad_precision']:.2f}"
        )
    rl = list(rows.values())
    for who in ("before", "after"):
        print("HEADLINE", who, json.dumps(E.headline(rl, who)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pick", "pick-blocks", "score"):
        p = sub.add_parser(name)
        p.add_argument(
            "--pred",
            default=str(ROOT / "runs/tapes-splicer-noprop/breaks_predictions.jsonl"),
        )
        p.add_argument("--windows", default=str(ROOT / "sft/tape_windows_noprop.jsonl"))
        p.add_argument("--metrics", default=str(OUT / "A_metrics_visual.json"))
        p.add_argument("--visual", default=str(OUT / "qwen35-9b.jsonl"))
        p.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
        if name == "pick":
            p.add_argument("--max-block", type=float, default=330.0)
        elif name == "pick-blocks":
            p.add_argument("--max-len", type=float, default=40.0)
        else:
            p.add_argument("--cues", help="read answers for cue_jobs")
            p.add_argument("--splits", help="read answers for split_jobs")
            p.add_argument("--scored-only", action="store_true")
    a = ap.parse_args()
    {"pick": pick, "pick-blocks": pick_blocks, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
