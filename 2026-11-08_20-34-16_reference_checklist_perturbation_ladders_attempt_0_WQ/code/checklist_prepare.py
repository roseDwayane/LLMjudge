"""Dev-only, option B: reference-anchored checklist judging (prompt l4_checklist_v1).

One fixed checklist per dev review, built from the Opus l4_extract_v2 tuples of the reference text; the overall-direction
item takes MetaSyn's own Effect_Direction label instead of the extractor's. Every blinded text of that review (the
ladder versions, rw_c, pp_c, and the reference itself as a sanity check: it should come out all "S") is judged item by
item against it. The texts are copied verbatim from the v2 extraction batches (same U ids), lines over 1,500 characters
wrapped, shuffled within the review, about 24 per batch.

usage: python code/checklist_prepare.py   (run dir)
Writes pilot_dev/checklists_v1/<rid>.json and pilot_dev/checklist_tasks_v1/batch_XX.md (+ index.json).
"""
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import pilot_score_v2 as p2  # noqa: E402

P = "pilot_dev"
OUT_C, OUT_T = f"{P}/checklists_v1", f"{P}/checklist_tasks_v1"
PER_BATCH = 24
WRAP = 1500
DIR_WORDS = {"increase": "increases", "decrease": "decreases", "no_difference": "makes no difference to",
             "mixed": "has mixed / inconsistent effects on"}
DIR_NEG = {"increase": "does NOT increase", "decrease": "does NOT decrease", "no_difference": "DOES make a difference to",
           "mixed": "does NOT have mixed effects on"}


def checklist(ref_tuple, label):
    items = [{"item": "D0", "kind": "overall", "text": f"Overall conclusion: {label} answer to the review question",
              "value": label}]
    for k, c in enumerate(ref_tuple.get("criteria", []) or [], 1):
        items.append({"item": f"C{k}", "kind": "criterion",
                      "text": f"Eligibility: {c.get('polarity')}s {c.get('slot')} = {c.get('value')}", "tuple": c})
    for k, f in enumerate(ref_tuple.get("findings", []) or [], 1):
        verb = (DIR_NEG if f.get("negated") else DIR_WORDS).get(f.get("direction"), f.get("direction"))
        items.append({"item": f"F{k}", "kind": "finding",
                      "text": f"Finding: {f.get('exposure')} {verb} {f.get('outcome')}", "tuple": f})
    return items


def blocks():
    out = {}
    for f in sorted(glob.glob(f"{P}/extract_tasks_v2/batch_*.md")):
        for m in re.finditer(r"### TEXT (U\d+)\n(.*?TEXT>>>)", open(f).read(), re.S):
            out[m.group(1)] = m.group(2).strip()
    return out


def wrap(s):
    lines = []
    for ln in s.split("\n"):
        while len(ln) > WRAP:
            cut = ln.rfind(" ", 0, WRAP)
            cut = cut if cut > WRAP // 2 else WRAP
            lines.append(ln[:cut])
            ln = ln[cut:].lstrip()
        lines.append(ln)
    return "\n".join(lines)


def main():
    refs, _ = p2.load()
    idmap = json.load(open(f"{P}/extract_map_v2.json"))
    ex, _ = p2.extractions("opus", idmap)
    text = blocks()
    by_rid = defaultdict(list)
    for uid, m in idmap.items():
        by_rid[m["rid"]].append(uid)
    os.makedirs(OUT_C, exist_ok=True)
    os.makedirs(OUT_T, exist_ok=True)
    rng = random.Random(20261025)
    index, b = {}, 0
    for rid in sorted(refs):
        cl = checklist(ex[("ref", rid)], refs[rid]["Effect_Direction"])
        json.dump({"review_id": rid, "source": "opus l4_extract_v2 reference tuples; D0 = MetaSyn Effect_Direction",
                   "items": cl}, open(f"{OUT_C}/{rid}.json", "w"), indent=1)
        ids = sorted(u for u in by_rid[rid] if u in text)
        missing = sorted(set(by_rid[rid]) - set(ids))
        if missing:
            sys.exit(f"review {rid}: texts missing from the extraction batches: {missing}")
        rng.shuffle(ids)
        n = -(-len(ids) // PER_BATCH)
        for part in range(n):
            chunk = ids[part::n]
            name = f"{b:02d}"
            head = [f"# Checklist batch {name} ({len(chunk)} texts, one review)", "",
                    "## Checklist (the same for every text in this batch)", ""]
            head += [f"- {it['item']}: {it['text']}" for it in cl]
            body = [f"\n\n### TEXT {u}\n\n{wrap(text[u])}" for u in chunk]
            open(f"{OUT_T}/batch_{name}.md", "w").write("\n".join(head) + "".join(body) + "\n")
            index[name] = {"review_id": rid, "ids": chunk, "items": [it["item"] for it in cl]}
            b += 1
    json.dump(index, open(f"{OUT_T}/index.json", "w"), indent=1)
    print(f"{b} batches, {sum(len(v['ids']) for v in index.values())} texts, {len(refs)} checklists")


if __name__ == "__main__":
    main()
