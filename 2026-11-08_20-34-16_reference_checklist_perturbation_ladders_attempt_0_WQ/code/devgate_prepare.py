"""g-devgate, step 1 (dev only): isolated checklist-v2 judging batches over the first registration's real-mix ladder
(versions_v2: v0-v3), Claude's certified same-span rewordings (rw_c2), a rerun of every intact report (v0r) and the 14
references (self-check); plus edit-classification tasks (each real-mix edit: which checklist item, if any, its replaced
text states), written so the classification is made before any text is judged.

Opaque ids G0001.. (shuffled, seed 20261031). Layout: code/checklist_iso.py (own checklist per text, mixed reviews, no
two versions of a report in one batch - the rerun of v0 counts as a version). Nothing held-out is read.

usage: python code/devgate_prepare.py   (run dir)
Writes pilot_dev/devgate/{map.json, tasks/ (batches + index.json), editclass/review_<rid>.md}.
"""
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import checklist_iso as ci  # noqa: E402

PRIOR = "pilot_dev_prior"
OUT = "pilot_dev/devgate"
SEED = 20261031
VERSIONS = ("v0", "v1", "v2", "v3", "rw_c2")


def main():
    split = json.load(open("data/freeze/splits_metasyn.json"))
    dev = {int(x) for x in split["dev"]}
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{PRIOR}/refs/*.json")}
    cls = {int(f[:-5]): json.load(open(f"{PRIOR}/checklists_v2/{f}"))["items"] for f in os.listdir(f"{PRIOR}/checklists_v2")}
    assert set(cls) <= dev, "a checklist outside the dev split"
    raw = [({"kind": "ref", "rid": rid}, f"ref/{rid}", refs[rid]["text"]) for rid in sorted(cls)]
    for d in sorted(glob.glob(f"{PRIOR}/versions_v2/*/*")):
        rid, cfg = int(d.split("/")[-2]), d.split("/")[-1]
        if rid not in cls:
            continue
        assert rid in dev
        for v in VERSIONS:
            f = f"{d}/{v}.md"
            if os.path.exists(f):
                raw.append(({"kind": "version", "rid": rid, "cfg": cfg, "name": v}, f"{rid}/{cfg}", open(f).read()))
        if os.path.exists(f"{d}/v0.md"):
            raw.append(({"kind": "version", "rid": rid, "cfg": cfg, "name": "v0r"}, f"{rid}/{cfg}", open(f"{d}/v0.md").read()))
    order = list(range(len(raw)))
    random.Random(SEED).shuffle(order)
    idmap, items = {}, []
    for k, i in enumerate(order, 1):
        m, rep, text = raw[i]
        uid = f"G{k:04d}"
        idmap[uid] = m
        q = refs[m["rid"]]["Research_Question"]
        items.append((uid, rep, m["rid"], f"Review question: {q}\n\n<<<TEXT\n{text}\nTEXT>>>"))
    os.makedirs(OUT, exist_ok=True)
    json.dump(idmap, open(f"{OUT}/map.json", "w"), indent=1)
    idx = ci.build(items, cls, f"{OUT}/tasks", per=20, seed=SEED)
    # edit classification: the edit log of the real-mix ladder against each review's frozen items
    os.makedirs(f"{OUT}/editclass", exist_ok=True)
    n_edits = 0
    for f in sorted(glob.glob("data/llm_cache_prior/opus/edit_v2/review_*.jsonl")):
        rid = int(os.path.basename(f)[7:-6])
        if rid not in cls:
            continue
        parts = [f"# Edit classification, review {rid}\n\nChecklist of this review:\n"
                 + "\n".join(f"- {c['item']}: {c['text']}" for c in cls[rid])]
        for line in open(f):
            o = json.loads(line)
            if "_meta" in o:
                continue
            for e_i, e in enumerate(o["edits"], 1):
                reps = "\n".join(f"  - OLD: {r['old']}\n    NEW: {r['new']}" for r in e.get("replacements", []))
                parts.append(f"\n\n### EDIT {o['report']}#{e_i}\nkind: {e['kind']}\nreplacements:\n{reps}")
                n_edits += 1
        open(f"{OUT}/editclass/review_{rid}.md", "w").write("".join(parts) + "\n")
    print(f"{len(items)} texts in {len(idx)} batches; {n_edits} edits to classify over "
          f"{len(glob.glob(f'{OUT}/editclass/*.md'))} reviews")


if __name__ == "__main__":
    main()
