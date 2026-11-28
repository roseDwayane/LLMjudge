"""Checklist judging in isolated batches: every text carries its own checklist, batches mix reviews, and no batch holds
two versions of the same report (so a judge cannot compare an intact report with its edited or reworded siblings).

usage (run dir):
  python code/checklist_iso.py confound   30 dev reports x (v0, v1, v3, rw_c) from ladder v2, checklist v1
                                          -> pilot_dev/checklist_iso_confound/ (batches + index.json)
Other callers import build().
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import checklist_prepare as cp  # noqa: E402

P = "pilot_dev"


def build(items, checklists, outdir, per=20, seed=20261025, title="Checklist batch"):
    """items: list of (uid, report_key, rid, text). checklists: rid -> list of {item, text}."""
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    n = max(-(-len(items) // per), max(sum(1 for x in items if x[1] == k) for k in {x[1] for x in items}))
    batches = [[] for _ in range(n)]
    for it in sorted(items, key=lambda x: x[1]):  # siblings placed together in the loop, spread over batches
        free = [b for b in batches if all(o[1] != it[1] for o in b)]
        min(free, key=len).append(it)
    os.makedirs(outdir, exist_ok=True)
    index = {}
    for k, b in enumerate(batches):
        rng.shuffle(b)
        name = f"{k:02d}"
        parts = [f"# {title} {name} ({len(b)} texts; each text has its own checklist)"]
        for uid, _, rid, text in b:
            cl = checklists[rid]
            parts.append(f"\n\n### TEXT {uid}\n\nChecklist for this text:\n" + "\n".join(f"- {c['item']}: {c['text']}" for c in cl)
                         + f"\n\n{cp.wrap(text)}")
        open(f"{outdir}/batch_{name}.md", "w").write("".join(parts) + "\n")
        index[name] = {"ids": [x[0] for x in b], "items": {x[0]: [c["item"] for c in checklists[x[2]]] for x in b},
                       "keys": {x[0]: x[1] for x in b}}
    json.dump(index, open(f"{outdir}/index.json", "w"), indent=1)
    return index


def confound():
    idmap = json.load(open(f"{P}/extract_map_v2.json"))
    audit = json.load(open(f"{P}/ladder_v2_audit.json"))["reports"]
    text = cp.blocks()
    inv = {(m["rid"], m.get("cfg"), m.get("name")): u for u, m in idmap.items() if m["kind"] != "ref"}
    ok = sorted(r for r, a in audit.items() if a["levels"] == 3 and a["reword_c"]
                and all((int(r.split("/")[0]), r.split("/")[1], v) in inv for v in ("v0", "v1", "v3", "rw_c")))
    by_rid = {}
    for r in ok:
        by_rid.setdefault(int(r.split("/")[0]), []).append(r)
    rng = random.Random(20261025)
    pick = []
    for rid in sorted(by_rid):  # about two reports per review, then fill to 30
        rng.shuffle(by_rid[rid])
        pick += by_rid[rid][:2]
    rest = [r for r in ok if r not in pick]
    rng.shuffle(rest)
    pick = sorted((pick + rest)[:30])
    checklists = {int(os.path.basename(f)[:-5]): json.load(open(f"{P}/checklists_v1/{f}"))["items"]
                  for f in os.listdir(f"{P}/checklists_v1")}
    items = []
    for r in pick:
        rid, cfg = int(r.split("/")[0]), r.split("/")[1]
        for v in ("v0", "v1", "v3", "rw_c"):
            u = inv[(rid, cfg, v)]
            items.append((u, r, rid, text[u]))
    idx = build(items, checklists, f"{P}/checklist_iso_confound", per=20)
    print(f"{len(pick)} reports, {len(items)} texts, {len(idx)} batches")


if __name__ == "__main__":
    {"confound": confound}[sys.argv[1]]()
