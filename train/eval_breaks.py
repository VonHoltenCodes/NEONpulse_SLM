#!/usr/bin/env python3
"""Score break-review output on the frozen break benchmark.

Predictions are 'start-end label' lines (seconds from the window start).
Metrics, averaged over windows:
  bf1_0.5 / bf1_1.5  boundary F1 with ±0.5 s / ±1.5 s tolerance (interior cuts)
  label_acc          share of window time (0.1 s steps) with the right label
  parse_fail         windows whose output had no usable line
--conf also records how sure the model was of each answer line: "label" is
the probability of the label's first token (show vs commercial...), "times"
the lowest probability among the tokens of the two times. Stored per
prediction as conf: [{"label": p, "times": p}, ...], one per parsed line.
--heuristic scores the commercial_grab proposal (the PROP lines) instead of a
model, as the baseline to beat; it needs no GPU.
Writes runs/<name>/breaks_predictions.jsonl and breaks_metrics.json.
"""

import argparse
import json
import re
from pathlib import Path

LINE = re.compile(r"^\s*(-?[\d.]+)\s*-\s*([\d.]+)\s+([a-z]+)")
PROP = re.compile(r"^PROP (-?[\d.]+)-([\d.]+) (\w+)$", re.MULTILINE)


def parse(text):
    segs = []
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            segs.append((float(m.group(1)), float(m.group(2)), m.group(3)))
    return segs


def cuts(segs, length):
    out = set()
    for a, b, _ in segs:
        for t in (a, b):
            if 0.5 < t < length - 0.5:
                out.add(round(t, 1))
    return sorted(out)


def boundary_f1(pred, truth, tol):
    if not pred and not truth:
        return 1.0
    if not pred or not truth:
        return 0.0
    used, hit = set(), 0
    for p in pred:
        best = min(
            (i for i in range(len(truth)) if i not in used),
            key=lambda i: abs(truth[i] - p),
            default=None,
        )
        if best is not None and abs(truth[best] - p) <= tol:
            used.add(best)
            hit += 1
    if not hit:
        return 0.0
    pr, rc = hit / len(pred), hit / len(truth)
    return 2 * pr * rc / (pr + rc)


def label_at(segs, t):
    for a, b, lab in segs:
        if a <= t < b:
            return lab
    return "show"


def label_acc(pred, truth, length):
    steps = max(1, int(length * 10))
    ok = sum(label_at(pred, i / 10) == label_at(truth, i / 10) for i in range(steps))
    return ok / steps


def window_len(prompt):
    m = re.match(r"Window: ([\d.]+)s", prompt)
    return float(m.group(1)) if m else 0.0


def generate(model_name, adapter, rows, batch, conf=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(adapter or model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map="cuda",
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    preds = []
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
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
                **enc,
                max_new_tokens=400,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                output_logits=conf,
                return_dict_in_generate=True,
            )
        n_prompt = enc["input_ids"].shape[1]
        for k, o in enumerate(out.sequences):
            ids = o[n_prompt:].tolist()
            text = tok.decode(ids, skip_special_tokens=True).strip()
            if not conf:
                preds.append(text)
                continue
            probs = [
                torch.softmax(lg[k].float(), -1)[t].item()
                for lg, t in zip(out.logits, ids)
            ]
            preds.append((text, line_conf(tok, ids, probs)))
    return preds


def line_conf(tok, ids, probs):
    """Per answer line: probability of the label's first token, lowest time token."""
    special = set(tok.all_special_ids)
    lines, cur = [], []
    for t, p in zip(ids, probs):
        if t in special:
            break
        for j, part in enumerate(tok.decode([t]).split("\n")):
            if j:
                lines.append(cur)
                cur = []
            if part:
                cur.append((part, p))
    lines.append(cur)
    out = []
    for pieces in lines:
        text = "".join(x for x, _ in pieces)
        if not LINE.match(text):
            continue
        times, label, seen = [], None, ""
        for part, p in pieces:
            seen += part
            if label is None and re.search(r"[\d.]\s+[a-z]", seen):
                label = p
            elif label is None and any(c.isdigit() for c in part):
                times.append(p)
        out.append(
            {
                "label": round(label, 4) if label is not None else None,
                "times": round(min(times), 4) if times else None,
            }
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--heuristic", action="store_true")
    ap.add_argument("--bench", default="sft/breaks_bench.jsonl")
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", action="store_true", help="record line confidence")
    a = ap.parse_args()

    with open(a.bench) as fh:
        rows = [json.loads(line) for line in fh]
    if a.heuristic:
        preds = [
            "\n".join(
                f"{m[0]}-{m[1]} {m[2]}" for m in PROP.findall(r["prompt"][1]["content"])
            )
            for r in rows
        ]
    else:
        preds = generate(a.model, a.adapter, rows, a.batch, a.conf)
    confs = [p[1] if isinstance(p, tuple) else None for p in preds]
    preds = [p[0] if isinstance(p, tuple) else p for p in preds]

    out_dir = Path("runs") / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["bf1_0.5", "bf1_1.5", "label_acc", "parse_fail"]
    tot = dict.fromkeys(keys, 0.0)
    with open(out_dir / "breaks_predictions.jsonl", "w") as f:
        for r, p, c in zip(rows, preds, confs):
            length = window_len(r["prompt"][1]["content"])
            truth = parse(r["completion"][0]["content"])
            pred = parse(p)
            tc, pc = cuts(truth, length), cuts(pred, length)
            s = {
                "bf1_0.5": boundary_f1(pc, tc, 0.5),
                "bf1_1.5": boundary_f1(pc, tc, 1.5),
                "label_acc": label_acc(pred, truth, length),
                "parse_fail": float(not pred),
            }
            for k in keys:
                tot[k] += s[k]
            rec = {"id": r["id"], "pred": p, **s}
            if c is not None:
                rec["conf"] = c
            f.write(json.dumps(rec) + "\n")
    metrics = {k: round(v / len(rows), 4) for k, v in tot.items()}
    metrics.update({"n": len(rows), "model": None if a.heuristic else a.model})
    metrics["adapter"] = a.adapter
    (out_dir / "breaks_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("METRICS", json.dumps(metrics))


if __name__ == "__main__":
    main()
