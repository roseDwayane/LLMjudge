"""Certify the meaning-keeping versions (E3/E6): a lexicon check + RoBERTa-large MNLI both ways, no Claude involved.

rw_* (same-span rewording): the rewritten span vs the original span - numbers equal, negation count equal, MNLI
  entailment >= 0.80 in both directions.
pp_* (whole paraphrase): numbers multiset equal (formatting ignored), negation count within 2, and >= 90 % of the
  sentences on each side entailed (>= 0.80) by some sentence within a +/-4 window at the same relative position.
Writes pilot_dev/certify_v2.json. Run from the run directory with the run's python.
"""
import difflib
import glob
import json
import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?")
NEG = re.compile(r"\b(not|no|never|neither|nor|without|none|cannot|fail(?:ed|s|ure)?|lack(?:ed|s|ing)?|absen(?:t|ce))\b|n't|\bnon-?(?=\w)", re.I)
SENT = re.compile(r"(?<=[.!?])\s+|\n+")
THR = 0.80
tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-large-mnli")
mdl = AutoModelForSequenceClassification.from_pretrained("FacebookAI/roberta-large-mnli").to("mps").eval()
ENT = mdl.config.label2id.get("ENTAILMENT", 2)


def entail(pairs, bs=32):
    out = []
    for i in range(0, len(pairs), bs):
        p, h = zip(*pairs[i:i + bs])
        x = tok(list(p), list(h), return_tensors="pt", truncation=True, max_length=256, padding=True).to("mps")
        with torch.no_grad():
            out += torch.softmax(mdl(**x).logits, -1)[:, ENT].tolist()
    return out


def nums(t):
    return sorted(n.replace(",", ".").lstrip("+") for n in NUM.findall(t))


def sents(t):
    return [s.strip() for s in SENT.split(t) if len(s.split()) >= 5 and not s.strip().startswith("|")]


def changed_span(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
    if not ops:
        return "", ""
    i1, j1 = ops[0][1], ops[0][3]
    i2, j2 = ops[-1][2], ops[-1][4]
    return a[i1:i2], b[j1:j2]


def windowed(a_s, b_s):
    pairs, idx = [], []
    for i, s in enumerate(a_s):
        c = int(round(i * (len(b_s) - 1) / max(1, len(a_s) - 1))) if b_s else 0
        for j in range(max(0, c - 4), min(len(b_s), c + 5)):
            pairs.append((b_s[j], s))
            idx.append(i)
    ps = entail(pairs) if pairs else []
    best = np.zeros(len(a_s))
    for i, p in zip(idx, ps):
        best[i] = max(best[i], p)
    return float(np.mean(best >= THR)) if len(a_s) else 1.0


def span_pair(v0, v, old):
    """The reworded span, from the known original span (edit 1's `old`) and the length change."""
    i = v0.find(old)
    if i < 0:
        return changed_span(v0, v)
    return old, v[i:i + len(old) + len(v) - len(v0)]


def main():
    audit = json.load(open("pilot_dev/ladder_v2_audit.json"))["reports"]
    res = {}
    for f in sorted(glob.glob("pilot_dev/versions_v2/*/*/*.md")):
        name = f.split("/")[-1][:-3]
        if not (name.startswith("rw_") or name.startswith("pp_")):
            continue
        d = "/".join(f.split("/")[:-1])
        v0, v = open(f"{d}/v0.md").read(), open(f).read()
        key = f"{d.split('/')[-2]}/{d.split('/')[-1]}/{name}"
        if name.startswith("rw_"):
            old = audit.get(f"{d.split('/')[-2]}/{d.split('/')[-1]}", {}).get("edit1_span") or ""
            a, b = span_pair(v0, v, old) if old else changed_span(v0, v)
            num_ok = nums(a) == nums(b)
            neg_ok = len(NEG.findall(a)) == len(NEG.findall(b))
            e = entail([(a, b), (b, a)]) if a and b else [0, 0]
            ok = num_ok and neg_ok and min(e) >= THR
            res[key] = {"ok": ok, "num_ok": num_ok, "neg_ok": neg_ok, "ent": [round(x, 3) for x in e]}
        else:
            num_ok = nums(v0) == nums(v)
            neg_ok = abs(len(NEG.findall(v0)) - len(NEG.findall(v))) <= 2
            a_s, b_s = sents(v0), sents(v)
            fwd, bwd = windowed(a_s, b_s), windowed(b_s, a_s)
            ok = num_ok and neg_ok and min(fwd, bwd) >= 0.90
            res[key] = {"ok": ok, "num_ok": num_ok, "neg_ok": neg_ok, "cover": [round(fwd, 3), round(bwd, 3)]}
        print(key, res[key], flush=True)
    summ = {}
    for w in ("rw_c", "rw_q", "pp_c", "pp_q"):
        r = [v for k, v in res.items() if k.endswith("/" + w)]
        if r:
            summ[w] = {"n": len(r), "pass_rate": round(float(np.mean([x["ok"] for x in r])), 3),
                       "num_ok": round(float(np.mean([x["num_ok"] for x in r])), 3),
                       "neg_ok": round(float(np.mean([x["neg_ok"] for x in r])), 3)}
    json.dump({"threshold": THR, "summary": summ, "items": res}, open("pilot_dev/certify_v2.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
