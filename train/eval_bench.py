#!/usr/bin/env python3
"""Score a model (base or base + LoRA adapter) on the frozen benchmark.

Metrics per spot, averaged:
  lead_match  first word of the note matches (usually the advertiser/station)
  token_f1    word-overlap F1 between predicted and true note
  exact       normalized exact match
  grounded    share of the note's words found in the prompt (transcript, captions,
              context); reported for the prediction and, as a yardstick, the truth
Writes runs/<name>/bench_predictions.jsonl and bench_metrics.json.
"""

import argparse
import collections
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def words(s):
    return re.findall(r"[a-z0-9$.']+", s.lower().replace("&", " and "))


def token_f1(p, t):
    p, t = words(p), words(t)
    common = sum((collections.Counter(p) & collections.Counter(t)).values())
    if not p or not t or not common:
        return 0.0
    pr, rc = common / len(p), common / len(t)
    return 2 * pr * rc / (pr + rc)


STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "at",
    "by",
    "from",
    "is",
    "are",
    "was",
    "this",
    "that",
    "it",
}


def grounded(note, prompt_text):
    w = [x for x in words(note) if x not in STOP]
    if not w:
        return 1.0
    src = set(words(prompt_text))
    return sum(x in src for x in w) / len(w)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument(
        "--adapter",
        default=None,
        help="runs/<name>/adapter; omit for the stock baseline",
    )
    ap.add_argument("--bench", default="sft/bench.jsonl")
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.adapter or a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map="cuda",
    )
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    with open(a.bench) as fh:
        rows = [json.loads(line) for line in fh]
    preds = []
    for i in range(0, len(rows), a.batch):
        chunk = rows[i : i + a.batch]
        texts = [
            tok.apply_chat_template(
                r["prompt"],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            for r in chunk
        ]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id
            )
        for r, o in zip(chunk, out):
            preds.append(
                tok.decode(
                    o[enc["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
            )

    out_dir = Path("runs") / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    m = collections.defaultdict(float)
    with open(out_dir / "bench_predictions.jsonl", "w") as f:
        for r, p in zip(rows, preds):
            t = r["completion"][0]["content"]
            pw, tw = words(p), words(t)
            src = " ".join(m["content"] for m in r["prompt"][1:])
            s = {
                "lead_match": float(bool(pw and tw and pw[0] == tw[0])),
                "token_f1": token_f1(p, t),
                "exact": float(pw == tw),
                "grounded": grounded(p, src),
                "truth_grounded": grounded(t, src),
            }
            for k, v in s.items():
                m[k] += v
            f.write(json.dumps({"id": r["id"], "truth": t, "pred": p, **s}) + "\n")
    metrics = {k: round(v / len(rows), 4) for k, v in m.items()}
    metrics.update({"n": len(rows), "model": a.model, "adapter": a.adapter})
    (out_dir / "bench_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("METRICS", json.dumps(metrics))


if __name__ == "__main__":
    main()
