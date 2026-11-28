#!/usr/bin/env python3
"""Build the on-screen text answer key with the Claude Message Batches API.

Claude reads the frames from ocr/pull_frames.py and transcribes the text on screen
(no transcript or note is given, so it only reports what it can see). The result
is a FROZEN test set for scoring local OCR (e.g. Qwen3.5 vision); it is used for
evaluation only, never as training data.

  submit   send one request per spot as a batch (50% price), save the batch id
  fetch    when the batch has ended, write ocr/key/onscreen_key.jsonl

Needs ANTHROPIC_API_KEY (devbase1: ~/.config/anthropic-api/env).
"""

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "ocr/frames"
KEY = ROOT / "ocr/key"
MODEL = "claude-opus-5-5"
PROMPT = (
    "These are {n} still frames from one TV commercial recorded off the air on "
    "VHS ({times}). Transcribe the text that is visibly on screen in each frame: "
    "titles, supers, logos with words, phone numbers, prices, addresses, dates, "
    "fine print, station bugs. Copy it exactly as shown, line by line; write [?] "
    "for characters you cannot read and do not guess or complete text that is "
    "not visible. If a frame has no text, give an empty list.\n"
    "Reply with JSON only, no prose: "
    '{{"frames": [{{"frame": 0, "lines": ["..."]}}, ...]}}'
)


def requests(rows):
    for i, r in enumerate(rows):
        content = []
        for f in r["frames"]:
            data = base64.standard_b64encode((FRAMES / f["file"]).read_bytes())
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": data.decode(),
                    },
                }
            )
        times = ", ".join(
            f"frame {k} at {f['t']:.1f}s of {r['duration']:.1f}s"
            for k, f in enumerate(r["frames"])
        )
        content.append(
            {"type": "text", "text": PROMPT.format(n=len(r["frames"]), times=times)}
        )
        yield Request(
            custom_id=f"s{i:04d}",
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=4000,
                messages=[{"role": "user", "content": content}],
            ),
        )


def submit(client):
    with open(FRAMES / "frames.jsonl") as fh:
        rows = [r for r in map(json.loads, fh) if r["frames"]]
    KEY.mkdir(parents=True, exist_ok=True)
    batch = client.messages.batches.create(requests=list(requests(rows)))
    meta = {
        "batch_id": batch.id,
        "model": MODEL,
        "ids": {f"s{i:04d}": r["id"] for i, r in enumerate(rows)},
    }
    (KEY / "batch.json").write_text(json.dumps(meta, indent=1))
    print(
        f"submitted {len(rows)} spots as batch {batch.id} ({batch.processing_status})"
    )


def parse(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(m.group(0))["frames"] if m else None
    except (ValueError, KeyError, TypeError):
        return None


def fetch(client):
    meta = json.loads((KEY / "batch.json").read_text())
    batch = client.messages.batches.retrieve(meta["batch_id"])
    c = batch.request_counts
    print(
        f"{batch.processing_status}: succeeded {c.succeeded} errored {c.errored} "
        f"processing {c.processing} expired {c.expired}"
    )
    if batch.processing_status != "ended":
        return 1
    n = {"ok": 0, "bad": 0}
    tok = {"in": 0, "out": 0}
    with open(KEY / "onscreen_key.jsonl", "w") as f:
        for res in client.messages.batches.results(meta["batch_id"]):
            sid = meta["ids"][res.custom_id]
            row = {"id": sid, "status": res.result.type, "frames": None}
            if res.result.type == "succeeded":
                msg = res.result.message
                tok["in"] += msg.usage.input_tokens
                tok["out"] += msg.usage.output_tokens
                text = "".join(b.text for b in msg.content if b.type == "text")
                row["frames"] = parse(text)
                if row["frames"] is None:
                    row["raw"] = text
            n["ok" if row["frames"] is not None else "bad"] += 1
            f.write(json.dumps(row) + "\n")
    # Batch price = half of $4 / $20 per million tokens (Opus 5.5).
    cost = (tok["in"] * 2 + tok["out"] * 10) / 1e6
    print(
        f"key rows ok {n['ok']}  unparsed/failed {n['bad']}  "
        f"tokens in {tok['in']} out {tok['out']}  ~${cost:.2f}"
    )
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=["submit", "fetch"])
    a = ap.parse_args()
    client = anthropic.Anthropic()
    return submit(client) if a.action == "submit" else fetch(client)


if __name__ == "__main__":
    sys.exit(main())
