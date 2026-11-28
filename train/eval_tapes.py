#!/usr/bin/env python3
"""Whole-tape break test: find the commercials without knowing where they are.

The break benchmark (eval_breaks.py) centres each window on a known break.
Here the Splicer (break model) slides across every benchmark tape instead:

  build   overlapping windows (--win s long, --overlap s shared) over the whole
          tape, in the same signal-log format as training; a window whose log
          is over the training limit is shortened. Writes sft/tape_windows.jsonl
          (with the true segmentation as completion, so eval_breaks.py can also
          score each window).
  (run)   eval_breaks.py --bench sft/tape_windows.jsonl --name <run> on the GPU.
  score   stitch the window answers into one timeline per tape (each moment is
          taken from the window whose centre is nearest), then score against
          the archivist's final segmentation, with the heuristic proposal as
          the baseline:
            bf1_0.5 / bf1_1.5  every label change on the tape, ±0.5 / ±1.5 s
            label_acc          share of tape time with the right label
            ad_recall          share of true non-show time marked non-show
            ad_precision       share of marked non-show time that is non-show
            spot_recall        true commercials with both ends within ±1.5 s
            false_alarm        minutes per hour of show marked non-show
          Headline numbers (HEADLINE) come only from tapes that have
          commercials and whose truth is not just the heuristic's proposal
          copied over (a copied tape would score the heuristic perfect); spots
          are pooled over every commercial there, and each number carries a
          90% bootstrap interval over tapes. Tapes without commercials are
          reported apart (false alarms), since every spot score is 1.0 on them.
          With --fuse, also score npslm.fuse (Splicer + heuristic + black
          frames). Its weights are chosen leave-one-tape-out: for each tape,
          the setting that scores best on the other tapes is used, so no
          tape is scored with weights tuned on itself.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_breaks import (
    MAX_PROMPT_CHARS,
    NON_SHOW,
    SYSTEM,
    SYSTEM_MERGED,
    answer,
    build_segments,
    event_log,
    load,
)
from eval_breaks import boundary_f1, parse

ROOT = Path(__file__).resolve().parent.parent
STEP = 0.1


def tape_inputs(path):
    wd = Path(os.path.realpath(path))
    final = load(wd / "segments.json")
    cands = load(wd / "candidates.json")
    if not final or cands is None:
        return None
    final.sort(key=lambda s: s["start"])
    tr = load(wd / "transcript.json") or {}
    return {
        "final": final,
        "proposal": build_segments(cands, max(s["end"] for s in final)),
        "scan": load(wd / "scan.json") or {},
        "tr": tr.get("segments", []) if isinstance(tr, dict) else [],
        "cues": load(wd / "captions.json") or [],
    }


def prompt_for(w0, w1, d, prop=True):
    return f"Window: {w1 - w0:.1f}s\n" + event_log(
        w0,
        w1,
        d["scan"],
        d["tr"],
        d["cues"],
        d["proposal"] if prop else None,
        d.get("chroma"),
    )


def chroma_for(tape, layer_dir):
    """Chroma events for a tape from layers/<tape>.chroma.json (build_chroma.py)."""
    from npslm.layers import chroma_events

    c = load(Path(layer_dir) / f"{tape}.chroma.json")
    return chroma_events(c) if c else None


def build(a):
    import random

    rng = random.Random(a.seed)
    bench = set(Path(a.bench_tapes).read_text().split())
    n, shortened, dropped, no_chroma = 0, 0, 0, 0
    with open(a.tapes) as fh, open(a.out, "w") as out:
        for t in map(json.loads, fh):
            if (t["tape"] in bench) != (a.split == "bench"):
                continue
            d = tape_inputs(t["path"])
            if not d:
                continue
            if a.chroma:
                d["chroma"] = chroma_for(t["tape"], a.chroma)
                if d["chroma"] is None:
                    no_chroma += 1
                    continue
            end = d["final"][-1]["end"]
            w0 = rng.uniform(0, a.win - a.overlap) if a.random_offset else 0.0
            while w0 < end - 1:
                win = a.win
                while True:
                    w1 = min(end, w0 + win)
                    user = prompt_for(w0, w1, d, not a.no_prop)
                    if len(user) <= MAX_PROMPT_CHARS or win <= a.min_win:
                        break
                    win -= 30
                    shortened += 1
                ans = answer(w0, w1, d["final"], a.merge_dups)
                show_only = all(x.endswith(" show") for x in ans.splitlines())
                if show_only and rng.random() >= a.show_keep:
                    dropped += 1
                    if w1 >= end:
                        break
                    w0 = w1 - a.overlap
                    continue
                ex = {
                    "id": f"{t['tape']}|{round(w0, 2)}",
                    "prompt": [
                        {
                            "role": "system",
                            "content": SYSTEM_MERGED if a.merge_dups else SYSTEM,
                        },
                        {"role": "user", "content": user},
                    ],
                    "completion": [{"role": "assistant", "content": ans}],
                }
                out.write(json.dumps(ex) + "\n")
                n += 1
                if w1 >= end:
                    break
                w0 = w1 - a.overlap
    print(
        f"{n} windows -> {a.out} ({shortened} shortenings, "
        f"{dropped} show-only windows dropped, {no_chroma} tapes without chroma)"
    )


MERGE_DUPS = False  # score: count duplicate as commercial (set by --merge-dups)


def norm(label):
    if label in {"partial", "hold", "excluded"}:
        return "skip"
    if MERGE_DUPS and label == "duplicate":
        return "commercial"
    return label if label in NON_SHOW | {"show"} else "show"


def timeline(segs, length):
    """Label per STEP tick; later segments win; show <1 s is ignored."""
    tl = ["show"] * int(length / STEP + 1)
    for a, b, lab in segs:
        if lab == "show":
            continue
        for i in range(max(0, int(a / STEP)), min(len(tl), int(b / STEP))):
            tl[i] = norm(lab)
    return tl


def dedupe(ts, gap=0.3):
    out = []
    for t in sorted(ts):
        if not out or t - out[-1] > gap:
            out.append(t)
    return out


def seg_cuts(segs, end):
    """Interior boundaries of every segment (show < 1 s gaps skipped)."""
    cuts = []
    for a, b, lab in segs:
        if lab == "show" and b - a < 1.0:
            continue
        cuts += [t for t in (a, b) if 0.5 < t < end - 0.5]
    return dedupe(cuts)


def score_tl(pred, pcuts, truth, tcuts, truth_segs):
    n = min(len(pred), len(truth))
    pred, truth = pred[:n], truth[:n]
    ad_t = sum(x != "show" for x in truth)
    ad_p = sum(x != "show" for x in pred)
    both = sum(p != "show" and t != "show" for p, t in zip(pred, truth))
    false = sum(p != "show" and t == "show" for p, t in zip(pred, truth))
    edge = n * STEP

    def near(t):
        return t < 1.5 or t > edge - 1.5 or any(abs(c - t) <= 1.5 for c in pcuts)

    coms = [(s["start"], s["end"]) for s in truth_segs if s["label"] == "commercial"]
    found = sum(
        near(a) and near(b) and pred[min(n - 1, int((a + b) / 2 / STEP))] != "show"
        for a, b in coms
    )
    return {
        "bf1_0.5": boundary_f1(pcuts, tcuts, 0.5),
        "bf1_1.5": boundary_f1(pcuts, tcuts, 1.5),
        "label_acc": sum(p == t for p, t in zip(pred, truth)) / n,
        "ad_recall": both / ad_t if ad_t else 1.0,
        "ad_precision": both / ad_p if ad_p else (1.0 if not ad_t else 0.0),
        "spot_recall": found / len(coms) if coms else 1.0,
        "commercials": len(coms),
        "spots_found": found,
        "false_alarm": false * STEP / 60 / (n * STEP / 3600),
    }


FUSE_KEYS = ["bf1_1.5", "ad_recall", "ad_precision", "spot_recall"]


def fuse_grid(visual=False):
    from itertools import product

    from npslm.fuse import Params

    gates = ((None, 0.5), (0.7, 0.5), (0.9, 0.5), (0.7, 0.8), (0.9, 0.8))
    vws = (0.0, 0.5, 0.8) if visual else (0.0,)
    return [
        Params(w, th, hc, sn, uw, g, vw)
        for w, th, hc, sn, (uw, g), vw in product(
            (0.0, 0.2, 0.3, 0.4, 0.5, 0.6),
            (0.3, 0.4, 0.5, 0.6),
            (None, 0.0, 31.0, 46.0),
            (0.0, 0.5),
            gates,
            vws,
        )
    ]


def copied_truth(final, proposal, share=0.9):
    """True when the final segmentation is the heuristic's proposal kept as is."""

    def key(segs):
        return {
            (round(s["start"], 1), round(s["end"], 1), norm(s["label"]))
            for s in segs
            if norm(s["label"]) != "show"
        }

    f, p = key(final), key(proposal)
    return bool(f) and len(f & p) >= share * len(f)


def headline(rows, who, boots=2000, seed=0):
    """Averages over scored tapes, spots pooled, with 90% bootstrap intervals."""
    import random

    def stats(rs):
        n = sum(r[who]["commercials"] for r in rs)
        out = {
            k: sum(r[who][k] for r in rs) / len(rs)
            for k in ("bf1_1.5", "ad_recall", "ad_precision")
        }
        out["spots"] = sum(r[who]["spots_found"] for r in rs) / n if n else 0.0
        return out

    scored = [r for r in rows if r["scored"]]
    empty = [r for r in rows if who in r and r[who]["commercials"] == 0]
    if not scored:
        return {}
    point = stats(scored)
    rng = random.Random(seed)
    draws = [stats([rng.choice(scored) for _ in scored]) for _ in range(boots)]
    res = {
        "tapes": len(scored),
        "spots_total": sum(r[who]["commercials"] for r in scored),
    }
    for k, v in point.items():
        xs = sorted(d[k] for d in draws)
        lo, hi = xs[int(0.05 * boots)], xs[int(0.95 * boots) - 1]
        res[k] = [round(v, 3), round(lo, 3), round(hi, 3)]
    if empty:
        res["empty_tapes"] = len(empty)
        res["empty_false_alarm_min_per_h"] = round(
            sum(r[who]["false_alarm"] for r in empty) / len(empty), 2
        )
    return res


def fuse_cv(tapes, skip=(), visual=None):
    """tapes: [(tape, d, windows, truth, tcuts)] -> per-tape fused rows, summary."""
    from npslm.fuse import fuse

    grid = fuse_grid(bool(visual))
    visual = visual or {}
    table = {}  # (param index, tape) -> metrics
    for tape, d, wins, truth, tcuts in tapes:
        end = d["final"][-1]["end"]
        hsegs = [(p["start"], p["end"], p["label"]) for p in d["proposal"]]
        blacks = d["scan"].get("black", [])
        if tape in skip:
            continue
        for gi, prm in enumerate(grid):
            segs, _ = fuse(wins, hsegs, blacks, end, prm, visual.get(tape, ()))
            tl, cuts = timeline(segs, end), seg_cuts(segs, end)
            table[gi, tape] = score_tl(tl, cuts, truth, tcuts, d["final"])

    def obj(m):
        return sum(m[k] for k in FUSE_KEYS) / len(FUSE_KEYS)

    names = [t[0] for t in tapes if t[0] not in skip]
    rows = {}
    for tape in names:
        others = [x for x in names if x != tape]
        gi = max(
            range(len(grid)),
            key=lambda g: sum(obj(table[g, o]) for o in others),
        )
        rows[tape] = (grid[gi], table[gi, tape])
    g_all = max(range(len(grid)), key=lambda g: sum(obj(table[g, o]) for o in names))
    return rows, grid[g_all]


def score(a):
    global MERGE_DUPS
    MERGE_DUPS = a.merge_dups
    paths = {}
    with open(a.tapes) as fh:
        for t in map(json.loads, fh):
            paths[t["tape"]] = t["path"]
    by_tape = {}
    with open(a.pred) as fh:
        for r in map(json.loads, fh):
            tape, w0 = r["id"].rsplit("|", 1)
            by_tape.setdefault(tape, []).append((float(w0), r["pred"], r.get("conf")))
    win_len = {}
    with open(a.windows) as fh:
        for r in map(json.loads, fh):
            m = re.match(r"Window: ([\d.]+)s", r["prompt"][1]["content"])
            win_len[r["id"]] = float(m.group(1))
    keys = ["bf1_0.5", "bf1_1.5", "label_acc", "ad_recall", "ad_precision"]
    keys.append("spot_recall")
    tot = {"model": dict.fromkeys(keys, 0.0), "heuristic": dict.fromkeys(keys, 0.0)}
    per_tape, fuse_in = [], []
    for tape, wins in sorted(by_tape.items()):
        d = tape_inputs(paths[tape])
        end = d["final"][-1]["end"]
        n = int(end / STEP + 1)
        pred, best, owner = ["show"] * n, [1e9] * n, [-1] * n
        parsed = []
        fwins = []
        for k, (w0, text, conf) in enumerate(wins):
            w1 = w0 + win_len[f"{tape}|{round(w0, 2)}"]
            mid = (w0 + w1) / 2
            segs = [(w0 + x, w0 + y, lab) for x, y, lab in parse(text)]
            parsed.append((w0, w1, segs))
            confs = [c.get("label") for c in conf] if conf else []
            confs += [None] * (len(segs) - len(confs))
            fwins.append(
                (w0, w1, [(x, y, lab, c) for (x, y, lab), c in zip(segs, confs)])
            )
            tl = timeline(segs, end)
            for i in range(int(w0 / STEP), min(n, int(w1 / STEP))):
                dist = abs(i * STEP - mid)
                if dist < best[i]:
                    best[i], pred[i], owner[i] = dist, tl[i], k
        pcuts = dedupe(
            t
            for k, (w0, w1, segs) in enumerate(parsed)
            for t in seg_cuts(segs, end)
            if w0 + 0.5 < t < w1 - 0.5 and owner[min(n - 1, int(t / STEP))] == k
        )
        tsegs = [(s["start"], s["end"], s["label"]) for s in d["final"]]
        hsegs = [(p["start"], p["end"], p["label"]) for p in d["proposal"]]
        truth, tcuts = timeline(tsegs, end), seg_cuts(tsegs, end)
        heur, hcuts = timeline(hsegs, end), seg_cuts(hsegs, end)
        row = {"tape": tape, "hours": round(end / 3600, 2)}
        row["truth_is_proposal"] = copied_truth(d["final"], d["proposal"])
        for who, tl, cuts in (("model", pred, pcuts), ("heuristic", heur, hcuts)):
            s = score_tl(tl, cuts, truth, tcuts, d["final"])
            row[who] = {k: round(v, 4) for k, v in s.items()}
            for k in keys:
                tot[who][k] += s[k]
        row["scored"] = not row["truth_is_proposal"] and any(
            s["label"] == "commercial" for s in d["final"]
        )
        per_tape.append(row)
        fuse_in.append((tape, d, fwins, truth, tcuts))
        m, h = row["model"], row["heuristic"]
        print(
            f"{tape:16} {row['hours']:4.1f}h coms {m['commercials']:3}  "
            f"model bf1 {m['bf1_1.5']:.2f} acc {m['label_acc']:.2f} "
            f"rec {m['ad_recall']:.2f} prec {m['ad_precision']:.2f} "
            f"spots {m['spot_recall']:.2f} | heur bf1 {h['bf1_1.5']:.2f} "
            f"rec {h['ad_recall']:.2f} prec {h['ad_precision']:.2f} "
            f"spots {h['spot_recall']:.2f}"
            + ("  [truth = proposal, not scored]" if row["truth_is_proposal"] else "")
        )
    summary = {
        who: {k: round(v / len(per_tape), 4) for k, v in t.items()}
        for who, t in tot.items()
    }
    summary["tapes"] = len(per_tape)
    copied = {r["tape"] for r in per_tape if r["truth_is_proposal"]}
    if a.fuse:
        vis = {}
        if a.visual:
            with open(a.visual) as fh:
                for j in map(json.loads, fh):
                    vis.setdefault(j["tape"], []).append(
                        (j["start"], j["end"], j["p_commercial"])
                    )
        rows, chosen = fuse_cv(fuse_in, skip=copied, visual=vis)
        tot_f = dict.fromkeys(keys, 0.0)
        for row in per_tape:
            if row["tape"] not in rows:
                continue
            prm, m = rows[row["tape"]]
            row["fused"] = {k: round(v, 4) for k, v in m.items()}
            row["fused_params"] = prm.__dict__
            for k in keys:
                tot_f[k] += m[k]
            print(
                f"{row['tape']:16} fused bf1 {m['bf1_1.5']:.2f} "
                f"acc {m['label_acc']:.2f} rec {m['ad_recall']:.2f} "
                f"prec {m['ad_precision']:.2f} spots {m['spot_recall']:.2f}  "
                f"{prm}"
            )
        summary["fused_loto"] = {k: round(v / len(rows), 4) for k, v in tot_f.items()}
        summary["fuse_params_all_tapes"] = chosen.__dict__
    summary["headline"] = {
        who: headline(per_tape, who)
        for who in ("model", "heuristic", "fused")
        if all(who in r for r in per_tape if r["scored"])
    }
    for who, h in summary["headline"].items():
        print("HEADLINE", who, json.dumps(h))
    out = Path(a.pred).with_name("tapes_metrics.json")
    out.write_text(json.dumps({"summary": summary, "tapes": per_tape}, indent=2))
    print("SUMMARY", json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    b.add_argument("--bench-tapes", default=str(ROOT / "train/bench_tapes_breaks.txt"))
    b.add_argument("--out", default=str(ROOT / "sft/tape_windows.jsonl"))
    b.add_argument("--win", type=float, default=180.0)
    b.add_argument("--min-win", type=float, default=60.0)
    b.add_argument("--overlap", type=float, default=60.0)
    b.add_argument("--split", choices=["bench", "train"], default="bench")
    b.add_argument(
        "--random-offset",
        action="store_true",
        help="start each tape's grid at a random point (training)",
    )
    b.add_argument(
        "--show-keep",
        type=float,
        default=1.0,
        help="share of show-only windows to keep (training balance)",
    )
    b.add_argument("--seed", type=int, default=0)
    b.add_argument(
        "--no-prop",
        action="store_true",
        help="leave the heuristic's proposal (PROP lines) out of the log",
    )
    b.add_argument(
        "--chroma",
        default=None,
        help="folder of <tape>.chroma.json; adds CHROMA/MONO lines",
    )
    b.add_argument(
        "--merge-dups",
        action="store_true",
        help="answers say commercial for duplicates (the library decides those)",
    )
    s = sub.add_parser("score")
    s.add_argument(
        "--merge-dups",
        action="store_true",
        help="score duplicate and commercial as the same label",
    )
    s.add_argument("pred", help="runs/<name>/breaks_predictions.jsonl")
    s.add_argument("--windows", default=str(ROOT / "sft/tape_windows.jsonl"))
    s.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    s.add_argument("--fuse", action="store_true", help="also score the fusion")
    s.add_argument(
        "--visual",
        help="visual check answers (train/visual_check.py read) to add to the vote",
    )
    a = ap.parse_args()
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
