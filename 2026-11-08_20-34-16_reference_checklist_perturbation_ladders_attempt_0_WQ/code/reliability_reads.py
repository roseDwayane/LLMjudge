"""Readings of one judge's checklist marks against answers made true by MetaSyn's human-checked fields and our own edits.
Post hoc (asked for on 2026-11-07, after C1 was scored); estimates beside the claim, never deciding. Nothing is re-judged:
it reads the cached marks, the edit log and Sonnet's edit classes that code/heldout_score.py reads.

  detection    for every edit k of a ladder, each item the edit was classed to hit (Sonnet editclass: expected X or N) and
               marked S one rung down: the share marked as expected one rung up (exact), and the share no longer S (moved)
  false alarm  the items edit k was not classed to hit: the share whose mark changed between the two rungs; beside it the
               same share between v0 and its rewording (rw_c2) and between v0 and its second judging run (v0r)
  numbers      Q items on the intact reports (v0): the item's first number found in the report text by a regex (signs,
               thousands separators and trailing zeros normalised) is the answer "stated"; the judge's S rate when stated
               and when not; 'decimal' keeps the items whose number has a decimal point (fewer chance matches)
  direction    D0 on the intact RAG reports against MetaSyn's evaluator label (conclusion direction right / wrong)

Intervals: 90 % from 10,000 resamples of whole reviews (ratios of pooled counts).
usage: python code/reliability_reads.py [judge cache dir] [out]   (run dir)
"""
import glob
import json
import re
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402

RNG = np.random.default_rng(20261107)


def cluster_ratio(per, n=10000):
    """per: {rid: [num, den]} -> pooled ratio and its 90 % interval over resampled reviews."""
    per = {r: v for r, v in per.items() if v[1] > 0}
    if not per:
        return {"rate": None, "den": 0}
    a = np.array(list(per.values()), float)
    idx = RNG.integers(0, len(a), size=(n, len(a)))
    bs = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    return {"rate": float(a[:, 0].sum() / a[:, 1].sum()), "lo": float(np.quantile(bs, 0.05)),
            "hi": float(np.quantile(bs, 0.95)), "num": int(a[:, 0].sum()), "den": int(a[:, 1].sum()), "reviews": len(per)}


def add(d, key, rid, hit, n=1):
    d.setdefault(key, {}).setdefault(rid, [0, 0])
    d[key][rid][0] += hit
    d[key][rid][1] += n


def norm_num(s):
    s = s.replace("−", "-").replace("–", "-").replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return f"{v:.10g}"


NUM = re.compile(r"[−–-]?\d[\d,]*(?:\.\d+)?")


def task_blocks():
    """text id -> (item texts, report text) from the judge's task files."""
    out = {}
    for f in sorted(glob.glob(f"{hs.H}/judge/tasks/batch_*.md")):
        s = open(f, encoding="utf-8").read()
        for blk in s.split("### TEXT ")[1:]:
            tid = blk.split("\n", 1)[0].strip()
            items = dict(re.findall(r"^- ([A-Z]+\d*): (.*)$", blk.split("<<<TEXT")[0], re.M))
            body = blk.split("<<<TEXT", 1)[1] if "<<<TEXT" in blk else ""
            out[tid] = (items, body)
    return out


def main():
    if len(sys.argv) > 1:
        hs.J_DIR = sys.argv[1]
    out_f = sys.argv[2] if len(sys.argv) > 2 else f"{hs.H}/reliability_opus.json"
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{hs.H}/judge/map.json"))
    index = json.load(open(f"{hs.H}/judge/tasks/index.json"))
    J, models, problems = hs.judgements(index, idmap)
    no_ladder = {int(r) for r in json.load(open(f"{hs.H}/no_ladder.json")).get("reviews", {})}
    rids = held - no_ladder
    audit = json.load(open(f"{hs.H}/ladder_audit.json"))["reports"]
    ecls = hs.edit_classes()
    edit_log = {}
    for f in sorted(glob.glob(f"{hs.ED_DIR}/review_*.jsonl")):
        for o in hs.jsonl(f):
            if o.get("report"):
                edit_log[o["report"]] = o.get("edits", [])

    det, mov, fa = {}, {}, {}
    for rep, a in audit.items():
        rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        if rid not in rids:
            continue
        whats = [e.get("what") for e in edit_log.get(rep, [])]
        for k, ed in enumerate(a["edits"][:a["levels"]], start=1):
            lo, hi = J.get((rid, cfg, f"v{k-1}")), J.get((rid, cfg, f"v{k}"))
            if lo is None or hi is None:
                continue
            i = whats.index(ed["what"]) + 1 if ed["what"] in whats else None
            hits = dict(ecls.get(f"{rep}#{i}", [])) if i else {}
            kind = ed.get("kind")
            for item, exp in hits.items():
                if lo.get(item) == "S" and item in hi:
                    for key in ("all", kind):
                        add(det, key, rid, hi[item] == exp)
                        add(mov, key, rid, hi[item] != "S")
            for item in lo:
                if item not in hits and item in hi:
                    for key in ("all", kind):
                        add(fa, key, rid, lo[item] != hi[item])
    noise = {}
    for key, j0 in J.items():
        if key[0] == "ref" or key[2] != "v0" or key[0] not in held:
            continue
        r, c, n = key
        for other in ("rw_c2", "v0r"):
            j1 = J.get((r, c, other))
            if j1:
                for item in j0:
                    if item in j1:
                        add(noise, other, r, j0[item] != j1[item])

    # numbers: Q items on the intact reports
    blocks = task_blocks()
    key_of = {}
    for tid, m in idmap.items():
        if m["kind"] == "version" and m["name"] == "v0":
            key_of[(m["rid"], m["cfg"])] = tid
    num = {}
    for key, j in J.items():
        if key[0] == "ref" or key[2] != "v0" or key[0] not in held:
            continue
        r, c, n = key
        items, body = blocks.get(key_of.get((r, c)), ({}, ""))
        in_text = {norm_num(x) for x in NUM.findall(body)} - {None}
        for item, mark in j.items():
            if not item.startswith("Q") or item not in items:
                continue
            val = items[item].split("=", 1)[1] if "=" in items[item] else ""
            m0 = NUM.search(val)
            if not m0:
                continue
            target = norm_num(m0.group(0))
            stated = target in in_text or (target.lstrip("-") in in_text)
            dec = "." in m0.group(0)
            for sub in ("any",) + (("decimal",) if dec else ()):
                add(num, f"{sub}|stated" if stated else f"{sub}|absent", r, mark == "S")
    # direction: D0 on intact RAG reports vs MetaSyn's evaluator label
    y = hs.e9_labels(held)
    tab = {}
    for (r, c), lab in y.items():
        j = J.get((r, c, "v0"))
        if j and "D0" in j:
            tab.setdefault(f"label{lab}", {}).setdefault(j["D0"], 0)
            tab[f"label{lab}"][j["D0"]] += 1

    # agreement of D0 (S = states the reference direction, X = contradicts it) with the evaluator's right / wrong label
    a = tab.get("label1", {}).get("S", 0); b = tab.get("label1", {}).get("X", 0)
    c = tab.get("label0", {}).get("S", 0); d = tab.get("label0", {}).get("X", 0)
    n_dec = a + b + c + d
    po = (a + d) / n_dec if n_dec else None
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n_dec ** 2 if n_dec else None
    direction = {"table": tab, "decisive": n_dec, "agree": a + d, "agreement": po,
                 "kappa": (po - pe) / (1 - pe) if n_dec and pe < 1 else None,
                 "D0_N": sum(v.get("N", 0) for v in tab.values()),
                 "note": "both sides are LLMs (Opus D0 vs MetaSyn's evaluator); who is right in the disagreements is unknown"}

    res = {"judge_models": models, "n_problems": len(problems), "post_hoc": "asked 2026-11-07 after C1 was scored; beside",
           "detection_exact": {k: cluster_ratio(v) for k, v in det.items()},
           "detection_moved": {k: cluster_ratio(v) for k, v in mov.items()},
           "false_alarm_untargeted": {k: cluster_ratio(v) for k, v in fa.items()},
           "change_rate_no_edit": {k: cluster_ratio(v) for k, v in noise.items()},
           "numbers_S_rate": {k: cluster_ratio(v) for k, v in num.items()},
           "direction_D0_by_label": tab, "direction_agreement": direction}
    json.dump(res, open(out_f, "w"), indent=1)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
