#!/usr/bin/env python3
"""Visual check of the calls the break layers are unsure of.

The vote (npslm.fuse) settles most of a tape. Where the Splicer and the
heuristic disagree, or the vote lands near its threshold, the picture decides:

  pick   (devbase1) fuse every benchmark tape with its leave-one-tape-out
         settings and find the unsure stretches: runs of 3 s or more where the
         two layers disagree or the vote is within --margin of the threshold.
         Writes visual/jobs.jsonl.
  grab   (devbase1, the videos are on the ARCHIVE drives; read only) one contact
         sheet per stretch: a frame 2 s before it, four frames inside it, a
         frame 2 s after it, deinterlaced, 320x240 each, 3x2 grid ->
         visual/sheets/<n>.jpg.
  read   (GPU box) Qwen3.5-9B vision looks at each sheet and answers
         COMMERCIAL or PROGRAM for the middle four frames; the probability of
         COMMERCIAL is kept. Writes visual/<name>.jsonl.

eval_tapes.py score --fuse --visual visual/<name>.jsonl then adds the answers
to the vote in those stretches and scores the result.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT))
OUT = ROOT / "visual"
STEP = 0.1
PROMPT = (
    "These six frames come from an old VHS recording of broadcast TV, in time "
    "order, left to right, top row then bottom row. Frames 1 and 6 are a little "
    "before and after the stretch in question; frames 2 to 5 are inside it.\n"
    "Is the stretch in frames 2-5 a TV commercial (an ad, a promo for a show, a "
    "station or network ID), or part of the program or movie itself? Look for "
    "product shots, logos, prices, phone numbers, store names and end cards "
    "(commercial) versus the same characters and set continuing from frame 1 "
    "(program). Answer with one word: COMMERCIAL or PROGRAM."
)


def runs(mask, min_len):
    """[(i0, i1)] maximal True runs of at least min_len ticks."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def load_fuse_inputs(pred, windows):
    """{tape: [(w0, w1, [(start, end, label, conf)])]} from a predictions file."""
    import re

    from eval_breaks import parse

    win_len = {}
    with open(windows) as fh:
        for r in map(json.loads, fh):
            m = re.match(r"Window: ([\d.]+)s", r["prompt"][1]["content"])
            win_len[r["id"]] = float(m.group(1))
    out = {}
    with open(pred) as fh:
        for r in map(json.loads, fh):
            tape, w0 = r["id"].rsplit("|", 1)
            w0 = float(w0)
            w1 = w0 + win_len[f"{tape}|{round(w0, 2)}"]
            segs = [(w0 + x, w0 + y, lab) for x, y, lab in parse(r["pred"])]
            confs = [c.get("label") for c in r.get("conf") or []]
            confs += [None] * (len(segs) - len(confs))
            out.setdefault(tape, []).append(
                (w0, w1, [(x, y, lab, c) for (x, y, lab), c in zip(segs, confs)])
            )
    return out


def pick(a):
    import eval_tapes as E

    from npslm.fuse import Params, fuse

    metrics = json.loads(Path(a.metrics).read_text())["tapes"]
    params = {
        r["tape"]: Params(**r["fused_params"]) for r in metrics if "fused_params" in r
    }
    paths = {}
    with open(a.tapes) as fh:
        for t in map(json.loads, fh):
            paths[t["tape"]] = t["path"]
    wins = load_fuse_inputs(a.pred, a.windows)
    OUT.mkdir(exist_ok=True)
    n = 0
    with open(OUT / "jobs.jsonl", "w") as out:
        for tape in sorted(wins):
            if tape not in params:
                continue
            d = E.tape_inputs(paths[tape])
            end = d["final"][-1]["end"]
            hsegs = [(p["start"], p["end"], p["label"]) for p in d["proposal"]]
            prm = params[tape]
            _, lay = fuse(wins[tape], hsegs, d["scan"].get("black", []), end, prm)
            sp, he, sc = lay["splicer"], lay["heuristic"], lay["score"]
            unsure = ((sp > 0.5) != (he > 0.5)) | (
                np.abs(sc - prm.threshold) < a.margin
            )
            video = Path(os.path.realpath(paths[tape])).with_suffix(".mkv")
            k = 0
            for i0, i1 in runs(unsure, int(a.min_len / STEP)):
                s, e = i0 * STEP, i1 * STEP
                inside = [s + (e - s) * f for f in (0.15, 0.38, 0.62, 0.85)]
                times = [max(0.0, s - 2.0), *inside, min(end - 0.1, e + 2.0)]
                job = {"n": n, "tape": tape, "start": round(s, 1), "end": round(e, 1)}
                job.update(
                    {
                        "splicer": round(float(sp[i0:i1].mean()), 3),
                        "heuristic": round(float(he[i0:i1].mean()), 3),
                        "score": round(float(sc[i0:i1].mean()), 3),
                        "times": [round(t, 2) for t in times],
                        "video": str(video),
                        "sheet": f"{n:04d}.jpg",
                    }
                )
                out.write(json.dumps(job) + "\n")
                n += 1
                k += 1
            print(f"{tape:16} {k:4} unsure stretches")
    print(f"{n} jobs -> {OUT / 'jobs.jsonl'}")


def grab(a):
    import cv2

    sheets = OUT / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    with open(a.jobs) as fh:
        jobs = [json.loads(x) for x in fh]
    done = 0
    for j in jobs:
        dest = sheets / j["sheet"]
        if dest.exists():
            continue
        tiles = []
        for t in j["times"]:
            raw = subprocess.run(
                [
                    "nice", "-n", "19", "ionice", "-c", "3",
                    "ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", j["video"],
                    "-frames:v", "1", "-vf", "yadif,scale=320:240",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
                ],
                capture_output=True,
                check=False,
            ).stdout  # fmt: skip
            if len(raw) == 320 * 240 * 3:
                tile = np.frombuffer(raw, np.uint8).reshape(240, 320, 3).copy()
            else:
                tile = np.zeros((240, 320, 3), np.uint8)
            cv2.putText(
                tile, str(len(tiles) + 1), (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 255), 2,
            )  # fmt: skip
            tiles.append(tile)
        sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        cv2.imwrite(str(dest), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        done += 1
    print(f"grabbed {done} sheets ({len(jobs)} jobs) -> {sheets}")


def read(a):
    import torch
    from PIL import Image
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        ),
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    tok = proc.tokenizer

    def first(word):
        return tok.encode(word, add_special_tokens=False)[0]

    with open(a.jobs) as fh:
        jobs = [json.loads(x) for x in fh]
    with open(OUT / f"{a.name}.jsonl", "w") as out:
        for j in jobs:
            yes, no = j.get("answers", ["COMMERCIAL", "PROGRAM"])
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": j.get("prompt", PROMPT)},
                    ],
                }
            ]
            text = proc.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False
            )
            img = Image.open(OUT / "sheets" / j["sheet"]).convert("RGB")
            enc = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[0, -1].float()
            p, _ = torch.softmax(logits[[first(yes), first(no)]], 0).tolist()
            j["p"] = round(p, 4)
            if "answers" not in j:
                j["p_commercial"] = j["p"]
            j.pop("prompt", None)
            out.write(json.dumps(j) + "\n")
            print(
                f"{j['n']:4} {j['tape']:16} {j['start']:8.1f} p({yes}) {p:.3f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("pred", help="runs/<name>/breaks_predictions.jsonl")
    p.add_argument("--windows", default=str(ROOT / "sft/tape_windows_noprop.jsonl"))
    p.add_argument("--metrics", help="tapes_metrics.json from score --fuse")
    p.add_argument("--tapes", default=str(ROOT / "dataset/tapes.jsonl"))
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--min-len", type=float, default=3.0)
    g = sub.add_parser("grab")
    g.add_argument("--jobs", default=str(OUT / "jobs.jsonl"))
    r = sub.add_parser("read")
    r.add_argument("--jobs", default=str(OUT / "jobs.jsonl"))
    r.add_argument("--model", default="Qwen/Qwen3.5-9B")
    r.add_argument("--name", default="qwen35-9b")
    a = ap.parse_args()
    {"pick": pick, "grab": grab, "read": read}[a.cmd](a)


if __name__ == "__main__":
    main()
