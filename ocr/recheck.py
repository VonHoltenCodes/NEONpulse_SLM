#!/usr/bin/env python3
"""Visual re-check of low-confidence on-screen text.

A line whose lowest digit-token probability is under --threshold (default 0.9)
gets a second, closer look:

  grab  (where the video is) for each flagged line, take the frames within
        +-0.2 s of the grab from the original tape, deinterlaced to fields, and
        keep the per-pixel median: on a still super that averages away most VHS
        snow and dropouts. Upscale 2x (Lanczos), boost local contrast
        (CLAHE) so faint supers on dark cards stand out, and save ocr/recheck/<n>.png
        plus ocr/recheck/flagged.jsonl.
  read  (on the GPU box) re-read each image with the line's shape given with the
        digits hidden (1-800-###-####), so the first guess can't be copied, and
        [?] asked for anything not legible. Writes ocr/recheck/<name>.jsonl with
        a verdict per line:
          confirmed  re-read agrees and is confident
          corrected  re-read is confident, same shape, different digits (kept)
          check      still unsure or unreadable: a person (or the API) looks
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "recheck"
PROMPT = (
    "This is an enhanced still from a TV commercial recorded off the air on VHS. "
    "Somewhere on screen is a line of text shaped like: {shape}\n"
    "(# = a digit, hidden on purpose.) Transcribe that line exactly as shown. "
    "Write [?] for every character you cannot make out with certainty; do not "
    "guess. If the line is not on screen, reply NOT FOUND. Reply with the line only."
)


def shape(line):
    return re.sub(r"\d", "#", line)


def digits(s):
    return re.sub(r"\D", "", s)


def same_shape(a, b):
    """Same digit count and close to the same text around the digits."""
    import difflib

    sa, sb = shape(a).lower(), shape(b).lower()
    return (
        len(digits(a)) == len(digits(b))
        and difflib.SequenceMatcher(None, sa, sb).ratio() >= 0.8
    )


def flagged(run, threshold):
    with open(run) as fh:
        for rec in map(json.loads, fh):
            for f in rec["frames"]:
                for ln, c in zip(f["lines"], f.get("conf", [])):
                    if c.get("digits") is not None and c["digits"] < threshold:
                        yield rec["id"], f["frame"], ln, c["digits"]


def grab(a):
    import cv2
    import numpy as np

    with open(ROOT / "frames" / "frames.jsonl") as fh:
        spots = {r["id"]: r for r in map(json.loads, fh)}
    OUT.mkdir(exist_ok=True)
    n = 0
    with open(OUT / "flagged.jsonl", "w") as out:
        for sid, k, line, p in flagged(a.run, a.threshold):
            s = spots[sid]
            t = float(sid.split("|")[1]) + s["frames"][k]["t"]
            raw = subprocess.run(
                [
                    "nice", "-n", "19", "ionice", "-c", "3",
                    "ffmpeg", "-v", "error", "-ss", f"{max(0.0, t - 0.2):.3f}",
                    "-i", s["video"], "-t", "0.4",
                    "-vf", "yadif=1,scale=640:480", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-",
                ],
                capture_output=True,
                check=True,
            ).stdout  # fmt: skip
            stack = np.frombuffer(raw, np.uint8).reshape(-1, 480, 640, 3)
            img = np.median(stack, axis=0).astype(np.uint8)
            img = cv2.resize(img, (1280, 960), interpolation=cv2.INTER_LANCZOS4)
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            lab[..., 0] = clahe.apply(lab[..., 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            name = f"{n:03d}.png"
            cv2.imwrite(str(OUT / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            row = {"n": n, "id": sid, "frame": k, "t": round(t, 2), "line": line}
            row.update({"p": p, "fields": len(stack), "image": name})
            out.write(json.dumps(row) + "\n")
            n += 1
    print(f"grabbed {n} flagged lines -> {OUT}")


def read(a):
    import torch
    from local_ocr import read_lines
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
    with open(OUT / "flagged.jsonl") as fh:
        rows = [json.loads(x) for x in fh]
    tally = {"confirmed": 0, "corrected": 0, "check": 0}
    with open(OUT / f"{a.name}.jsonl", "w") as out:
        for r in rows:
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": PROMPT.format(shape=shape(r["line"]))},
                    ],
                }
            ]
            text = proc.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False
            )
            img = Image.open(OUT / r["image"]).convert("RGB")
            enc = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
            with torch.no_grad():
                o = model.generate(
                    **enc,
                    max_new_tokens=120,
                    do_sample=False,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            lines, conf = read_lines(proc, o, enc["input_ids"].shape[1])
            reread = lines[0] if lines else ""
            p = conf[0]["digits"] if conf else None
            sure = (
                p is not None
                and p >= a.threshold
                and "[?]" not in reread
                and "NOT FOUND" not in reread.upper()
            )
            if not sure:
                verdict = "check"
            elif digits(reread) == digits(r["line"]):
                verdict = "confirmed"
            elif same_shape(reread, r["line"]):
                verdict = "corrected"
            else:
                verdict = "check"  # found a different line, not a re-read
            tally[verdict] += 1
            r.update({"reread": reread, "reread_p": p, "verdict": verdict})
            out.write(json.dumps(r) + "\n")
            print(f"{verdict:9} {r['line'][:40]!r} -> {reread[:40]!r} p={p}")
    print("TALLY", json.dumps(tally))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grab")
    g.add_argument("run", help="local_ocr output with conf")
    g.add_argument("--threshold", type=float, default=0.9)
    r = sub.add_parser("read")
    r.add_argument("--model", default="Qwen/Qwen3.5-9B")
    r.add_argument("--name", default="qwen35-9b")
    r.add_argument("--threshold", type=float, default=0.9)
    a = ap.parse_args()
    grab(a) if a.cmd == "grab" else read(a)


if __name__ == "__main__":
    main()
