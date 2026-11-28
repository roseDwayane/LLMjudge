"""Held-out batches for the two post-hoc text-reading layers (decided 2026-11-07): L5 holistic judge (prompt
l5_judge_v1) and L3 claim decomposition (prompt l3_decompose_v1), over the SAME texts and opaque ids the checklist
judged (heldout/judge/map.json: ladder v0-v3, rw_c2, v0r, the masked E9 texts v0m, and the 71 references).

Layout follows the dev pilot (first run's code/l35_dev_prepare.py): about 34 texts per batch, mixed reviews, no two
versions of one report in a batch; L5 shows each text with its review question and its reference between
<<<REFERENCE / REFERENCE>>>; L3 shows the text alone (the reference is decomposed like any other text, for the recall
side). The references' texts are the ones L1 / L2 score against (heldout/refs/<rid>.json "text").
usage: python code/heldout_l35_prepare.py   (run dir) -> heldout/l35/tasks_l5/, heldout/l35/tasks_l3/ (+ index.json each)
"""
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import e9_mask  # noqa: E402

H = "heldout"
OUT = "heldout/l35"
SEED = 20261108
PER = 34


def wrap(s):
    return s.strip()


def texts():
    idmap = json.load(open(f"{H}/judge/map.json"))
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{H}/refs/*.json")}
    out = []
    for uid, m in idmap.items():
        rid = m["rid"]
        if m["kind"] == "ref":
            t, key = refs[rid]["text"], f"ref/{rid}"
        elif m["kind"] == "masked":
            f = f"data/metasyn/github/generation_results/{m['cfg']}/review_{rid}/report.md"
            t, key = e9_mask.mask(open(f).read()), f"{rid}/{m['cfg']}"
        else:
            name = "v0" if m["name"] == "v0r" else m["name"]
            t, key = open(f"{H}/versions/{rid}/{m['cfg']}/{name}.md").read(), f"{rid}/{m['cfg']}"
        out.append((uid, key, rid, t))
    return out, refs


def build(items, outdir, render, title):
    rng = random.Random(SEED)
    items = list(items); rng.shuffle(items)
    n = max(-(-len(items) // PER), max(sum(1 for x in items if x[1] == k) for k in {x[1] for x in items}))
    batches = [[] for _ in range(n)]
    for it in sorted(items, key=lambda x: x[1]):
        free = [b for b in batches if all(o[1] != it[1] for o in b)]
        min(free, key=len).append(it)
    os.makedirs(outdir, exist_ok=True)
    index = {}
    for k, b in enumerate(batches):
        rng.shuffle(b)
        name = f"{k:03d}"
        parts = [f"# {title} {name} ({len(b)} texts)"]
        for uid, key, rid, t in b:
            parts.append(render(uid, rid, t))
        open(f"{outdir}/batch_{name}.md", "w").write("".join(parts) + "\n")
        index[name] = {"ids": [x[0] for x in b], "keys": {x[0]: x[1] for x in b}}
    json.dump(index, open(f"{outdir}/index.json", "w"), indent=1)
    return index


def main():
    items, refs = texts()
    r5 = lambda uid, rid, t: (f"\n\n### TEXT {uid}\n\nReview question: {refs[rid]['Research_Question']}\n\n"  # noqa: E731
                              f"<<<REFERENCE\n{wrap(refs[rid]['text'])}\nREFERENCE>>>\n\n<<<TEXT\n{wrap(t)}\nTEXT>>>")
    r3 = lambda uid, rid, t: f"\n\n### TEXT {uid}\n\n<<<TEXT\n{wrap(t)}\nTEXT>>>"  # noqa: E731
    i5 = build(items, f"{OUT}/tasks_l5", r5, "L5 judging batch (each text against its own reference; grade each alone)")
    i3 = build(items, f"{OUT}/tasks_l3", r3, "Claim decomposition batch (decompose each alone)")
    size5 = sum(os.path.getsize(f) for f in glob.glob(f"{OUT}/tasks_l5/*.md")); size3 = sum(os.path.getsize(f) for f in glob.glob(f"{OUT}/tasks_l3/*.md"))
    json.dump({"seed": SEED, "per_batch": PER, "texts": len(items), "batches_l5": len(i5), "batches_l3": len(i3),
               "chars_l5": size5, "chars_l3": size3, "source": "heldout/judge/map.json (same opaque ids as the checklist)"},
              open(f"{OUT}/manifest.json", "w"), indent=1)
    print(f"{len(items)} texts: L5 {len(i5)} batches ({size5/1e6:.1f} MB), L3 {len(i3)} batches ({size3/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
