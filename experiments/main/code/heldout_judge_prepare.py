"""Stage 2 (held-out), the C1 judging set: code/devgate_prepare.py pointed at heldout/ - isolated checklist-v2 batches over
the held-out real-mix ladder (v0-v3), Claude's same-span rewordings (rw_c2), a rerun of every intact report (v0r) and the
71 references (self-check); E9's masked texts (v0m: every unperturbed RAG report through the frozen code/e9_mask.py,
judged against its review's checklist without D0 and without the F items, whose value is always a direction or a
negation); plus edit-classification tasks (editclass_v1), written so the classification is made before any text is
judged.

Opaque ids K00001.. (shuffled, seed 20261101). Layout: code/checklist_iso.py (own checklist per text, mixed reviews, no
two versions of a report in one batch - the rerun of v0 counts as a version).

usage: python code/heldout_judge_prepare.py   (run dir)
Writes heldout/judge/{map.json, tasks/ (batches + index.json), editclass/review_<rid>.md}.
"""
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import checklist_iso as ci  # noqa: E402
import e9_mask  # noqa: E402  frozen mask()

H = "heldout"
OUT = "heldout/judge"
SEED = 20261101
VERSIONS = ("v0", "v1", "v2", "v3", "rw_c2")


def main():
    split = json.load(open("data/freeze/splits_metasyn.json"))
    held = {int(x) for x in split["heldout"]}
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{H}/refs/*.json")}
    cls = {int(f[:-5]): json.load(open(f"{H}/checklists/{f}"))["items"] for f in os.listdir(f"{H}/checklists")}
    assert set(cls) == held, "checklists must cover exactly the held-out split"
    raw = [({"kind": "ref", "rid": rid}, f"ref/{rid}", refs[rid]["text"]) for rid in sorted(cls)]
    for d in sorted(glob.glob(f"{H}/versions/*/*")):
        rid, cfg = int(d.split("/")[-2]), d.split("/")[-1]
        if rid not in cls:
            continue
        assert rid in held
        for v in VERSIONS:
            f = f"{d}/{v}.md"
            if os.path.exists(f):
                raw.append(({"kind": "version", "rid": rid, "cfg": cfg, "name": v}, f"{rid}/{cfg}", open(f).read()))
        if os.path.exists(f"{d}/v0.md"):
            raw.append(({"kind": "version", "rid": rid, "cfg": cfg, "name": "v0r"}, f"{rid}/{cfg}", open(f"{d}/v0.md").read()))
    # E9: every unperturbed RAG report of a held-out review (a "no ladder" review included: the frozen rule keeps its
    # unperturbed reports in E9), masked; its own reduced checklist, keyed "m<rid>"
    for f in sorted(glob.glob("data/metasyn/github/generation_results/rag__*/review_*/report.md")):
        cfg, rid = f.split("/")[-3], int(f.split("/")[-2][7:])
        if rid in cls:
            raw.append(({"kind": "masked", "rid": rid, "cfg": cfg, "name": "v0m"}, f"{rid}/{cfg}", e9_mask.mask(open(f).read())))
    for rid in list(cls):
        cls[f"m{rid}"] = [c for c in cls[rid] if c["item"] != "D0" and not c["item"].startswith("F")]
    order = list(range(len(raw)))
    random.Random(SEED).shuffle(order)
    idmap, items = {}, []
    for k, i in enumerate(order, 1):
        m, rep, text = raw[i]
        uid = f"K{k:05d}"
        idmap[uid] = m
        q = refs[m["rid"]]["Research_Question"]
        key = f"m{m['rid']}" if m["kind"] == "masked" else m["rid"]
        items.append((uid, rep, key, f"Review question: {q}\n\n<<<TEXT\n{text}\nTEXT>>>"))
    os.makedirs(OUT, exist_ok=True)
    json.dump(idmap, open(f"{OUT}/map.json", "w"), indent=1)
    idx = ci.build(items, cls, f"{OUT}/tasks", per=20, seed=SEED)
    # edit classification: the edit log of the real-mix ladder against each review's frozen items
    os.makedirs(f"{OUT}/editclass", exist_ok=True)
    n_edits = 0
    for f in sorted(glob.glob("data/llm_cache/opus/edit_v2_heldout/review_*.jsonl")):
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
