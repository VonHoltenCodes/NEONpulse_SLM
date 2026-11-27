#!/usr/bin/env python3
"""Score an on-screen text run against the Claude answer key.

Per spot (all its frames pooled), averaged over spots the key has text for:
  word_p / word_r / word_f1   word overlap (case-folded, [?] dropped)
Over the whole set:
  phone_p / phone_r           phone numbers, digits only (letters keyed to digits)
  price_p / price_r           dollar amounts
  empty_agree                 share of frames where both see no text, or both see some
"""

import argparse
import collections
import json
import re

PHONE = re.compile(
    r"(?:1\W{0,3})?\(?\d{3}\)?\W{0,3}[\dA-Z]{3}\W{0,3}[\dA-Z]{4}(?![\dA-Za-z])"
)
PRICE = re.compile(r"\$\s?\d[\d,]*(?:\.\d\d)?")
KEYPAD = {
    c: str(d)
    for d, cs in enumerate(
        ["", "", "ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ"]
    )
    for c in cs
}


def words(lines):
    t = " ".join(lines).replace("[?]", " ").lower()
    return re.findall(r"[a-z0-9$.'&-]+", t)


def phones(lines):
    out = set()
    for m in PHONE.findall(" ".join(lines).upper()):
        d = "".join(KEYPAD.get(c, c) for c in m if c.isalnum())
        if len(d) == 11 and d[0] == "1":
            d = d[1:]
        if len(d) == 10 and sum(c.isdigit() for c in m) >= 7:
            out.add(d)
    return out


def prices(lines):
    return {p.replace(" ", "").replace(",", "") for p in PRICE.findall(" ".join(lines))}


def load(path):
    with open(path) as fh:
        return {r["id"]: r for r in map(json.loads, fh)}


def pool(rec):
    return [ln for f in rec.get("frames") or [] for ln in f.get("lines", [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--key", default="ocr/key/onscreen_key.jsonl")
    a = ap.parse_args()
    key, run = load(a.key), load(a.run)
    ids = [i for i in key if i in run and key[i].get("frames") is not None]
    tot = collections.Counter()
    f1s, ps, rs = [], [], []
    for i in ids:
        k, r = pool(key[i]), pool(run[i])
        kw, rw = collections.Counter(words(k)), collections.Counter(words(r))
        if kw:
            common = sum((kw & rw).values())
            p = common / sum(rw.values()) if rw else 0.0
            rc = common / sum(kw.values())
            ps.append(p)
            rs.append(rc)
            f1s.append(2 * p * rc / (p + rc) if common else 0.0)
        for name, fn in (("phone", phones), ("price", prices)):
            kp, rp = fn(k), fn(r)
            tot[f"{name}_key"] += len(kp)
            tot[f"{name}_run"] += len(rp)
            tot[f"{name}_hit"] += len(kp & rp)
        kf = {f["frame"]: bool(f.get("lines")) for f in key[i]["frames"]}
        for f in run[i]["frames"]:
            if f["frame"] in kf:
                tot["frames"] += 1
                tot["agree"] += kf[f["frame"]] == bool(f["lines"])

    def mean(x):
        return round(sum(x) / len(x), 4) if x else 0.0

    def div(a_, b_):
        return round(a_ / b_, 4) if b_ else 0.0

    m = {
        "spots": len(ids),
        "word_p": mean(ps),
        "word_r": mean(rs),
        "word_f1": mean(f1s),
        "phone_p": div(tot["phone_hit"], tot["phone_run"]),
        "phone_r": div(tot["phone_hit"], tot["phone_key"]),
        "phones_key": tot["phone_key"],
        "price_p": div(tot["price_hit"], tot["price_run"]),
        "price_r": div(tot["price_hit"], tot["price_key"]),
        "prices_key": tot["price_key"],
        "empty_agree": div(tot["agree"], tot["frames"]),
    }
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
