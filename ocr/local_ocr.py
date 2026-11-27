#!/usr/bin/env python3
"""Read on-screen text from the sampled frames with a local vision model.

Same frames and instructions as the Claude answer key (claude_key.py), one
frame per request. Thinking is switched off (Qwen3.5 opens a think block by
default). The language model is loaded 4-bit; the vision tower stays bf16.
Writes ocr/local/<name>.jsonl in the key's shape: {id, frames:[{frame, lines}]}.
Score it with ocr/score_ocr.py.
"""

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "This is a still frame from a TV commercial recorded off the air on VHS. "
    "Transcribe the text that is visibly on screen: titles, supers, logos with "
    "words, phone numbers, prices, addresses, dates, fine print, station bugs. "
    "Copy it exactly as shown, one line of screen text per line of output; write "
    "[?] for characters you cannot read and do not guess or complete text that "
    "is not visible. If there is no text, reply NONE."
)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--frames", default=str(ROOT / "frames"))
    ap.add_argument("--name", default="qwen35-9b")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="first N spots only")
    a = ap.parse_args()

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

    frames_dir = Path(a.frames)
    with open(frames_dir / "frames.jsonl") as fh:
        spots = [json.loads(line) for line in fh]
    if a.limit:
        spots = spots[: a.limit]
    out_dir = ROOT / "local"
    out_dir.mkdir(exist_ok=True)
    t0 = time.time()
    n_frames = 0
    with open(out_dir / f"{a.name}.jsonl", "w") as out:
        for s in spots:
            rec = {"id": s["id"], "frames": []}
            for k, f in enumerate(s["frames"]):
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ]
                text = proc.apply_chat_template(
                    msgs, add_generation_prompt=True, enable_thinking=False
                )
                img = Image.open(frames_dir / f["file"]).convert("RGB")
                enc = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    o = model.generate(
                        **enc, max_new_tokens=a.max_new_tokens, do_sample=False
                    )
                reply = proc.decode(
                    o[0][enc["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
                lines = [x.strip() for x in reply.splitlines() if x.strip()]
                if lines in (["NONE"], ["None"], ["none"]):
                    lines = []
                rec["frames"].append({"frame": k, "lines": lines})
                n_frames += 1
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{len(rec['frames'])} frames {s['id']}", flush=True)
    dt = time.time() - t0
    print(f"DONE {n_frames} frames in {dt:.0f}s ({dt / max(1, n_frames):.1f} s/frame)")


if __name__ == "__main__":
    main()
