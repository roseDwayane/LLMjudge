"""Stage 2, held-out builders (the frozen operators of the first registration, pointed at the 71 held-out reviews).

Everything is written under heldout/ (never into pilot_dev/), from the frozen prompts in pilot_dev/frozen/ and the frozen
code in code/. Steps (subagent work between them, cached under data/llm_cache/<model>/<task>_heldout/):

  refs          heldout/refs/<rid>.json (code/pilot_prepare.py's template, the label kept out of the text);
                heldout/edit_tasks/review_<rid>.md (edit_v2 format, 4 kinds per report drawn without replacement at the
                frozen real-mix weights pilot_dev/frozen/edit_plan_v2.json, seed 20261031); heldout/edit_plan.json;
                heldout/extract_tasks/batch_XX.md (the 71 references, l4_extract_v2 format) + map
  checklists    heldout/checklists/<rid>.json = checklist v2 (D0 = Effect_Direction, C / F from Opus l4_extract_v2 tuples
                of the reference, Q from numeric_items_v1) - built before any held-out report is judged
  ladder        heldout/versions/<rid>/<cfg>/{v0..v3}.md from the Opus edit_v2 outputs (code/ladder_v2.py's apply rule; a
                failed edit truncates the ladder) + heldout/ladder_audit.json
Nothing here scores a text.

usage: python code/heldout_build.py refs|checklists|ladder   (run dir)
"""
import glob
import json
import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import checklist_prepare as cp  # noqa: E402  frozen checklist(), wrap()
import ladder_v2 as lv2  # noqa: E402  frozen locate() / apply()
import pilot_prepare as pp  # noqa: E402  frozen REF_FIELDS

H = "heldout"
SEED = 20261031
CONFIGS = sorted(c for c in os.listdir("data/metasyn/github/generation_results")
                 if os.path.isdir(f"data/metasyn/github/generation_results/{c}"))


def heldout_ids():
    s = json.load(open("data/freeze/splits_metasyn.json"))
    return [int(x) for x in s["heldout"]]


def cmd_refs():
    t = pd.read_parquet("data/metasyn/hf/data/reviews/test-00000-of-00001.parquet")
    t["ID"] = t["ID"].astype(int)
    w = json.load(open("pilot_dev/frozen/edit_plan_v2.json"))["weights"]
    kinds, p = list(w), np.array([w[k] for k in w])
    p = p / p.sum()                                    # the frozen weights are rounded to 4 decimals
    rng = np.random.default_rng(SEED)
    for d in ("refs", "edit_tasks", "extract_tasks"):
        os.makedirs(f"{H}/{d}", exist_ok=True)
    plan, refs = {}, {}
    for rid in heldout_ids():
        r = t[t["ID"] == rid].iloc[0]
        ref = {f: (None if r[f] is None else str(r[f])) for f in pp.REF_FIELDS}
        ref["Effect_Direction"] = str(r["Effect_Direction"])     # the label; NOT part of the reference text
        ref["review_id"] = rid
        ref["Title"] = str(r["Title"])
        ref["text"] = "\n\n".join(f"{f.replace('_', ' ')}: {ref[f]}" for f in pp.REF_FIELDS if ref[f])
        json.dump(ref, open(f"{H}/refs/{rid}.json", "w"), indent=1, ensure_ascii=False)
        refs[rid] = ref
        lines = [f"# Edit task v2, review {rid}\n", f"Review question: {ref['Research_Question']}\n",
                 f"Reference direction (human annotation): {ref['Effect_Direction']}\n",
                 "Reference (the source review's annotated fields):\n", "```", ref["text"], "```\n"]
        for c in CONFIGS:
            f = f"data/metasyn/github/generation_results/{c}/review_{rid}/report.md"
            if not os.path.exists(f):
                continue
            ks = [kinds[i] for i in rng.choice(len(kinds), size=4, replace=False, p=p)]
            plan[f"{rid}/{c}"] = ks
            lines += [f"\n## REPORT {rid}/{c}\n", f"Kinds in order of preference: {', '.join(ks)}\n",
                      "<<<REPORT", open(f).read(), "REPORT>>>\n"]
        open(f"{H}/edit_tasks/review_{rid}.md", "w").write("\n".join(lines))
    json.dump({"weights": w, "source": "pilot_dev/frozen/edit_plan_v2.json (frozen)", "seed": SEED, "assigned": plan},
              open(f"{H}/edit_plan.json", "w"), indent=1)
    # the references' extraction batches (l4_extract_v2), opaque ids, 24 per batch
    order = sorted(refs)
    random.Random(SEED).shuffle(order)
    idmap, n = {}, -(-len(order) // 24)
    for b in range(n):
        chunk = order[b::n]
        parts = [f"# Extraction batch {b:02d} ({len(chunk)} texts)\n"]
        for rid in chunk:
            uid = f"H{rid:04d}"
            idmap[uid] = {"kind": "ref", "rid": rid}
            parts.append(f"\n### TEXT {uid}\n\nReview question: {refs[rid]['Research_Question']}\n\n<<<TEXT\n"
                         f"{cp.wrap(refs[rid]['text'])}\nTEXT>>>\n")
        open(f"{H}/extract_tasks/batch_{b:02d}.md", "w").write("\n".join(parts))
    json.dump(idmap, open(f"{H}/extract_map.json", "w"), indent=1)
    print(f"{len(refs)} held-out references, {len(plan)} reports in {len(refs)} edit tasks, {n} reference extraction batches")


def cmd_checklists():
    idmap = json.load(open(f"{H}/extract_map.json"))
    ex = {}
    for f in sorted(glob.glob("data/llm_cache/opus/l4_extract_v2_heldout/batch_*.jsonl")):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if o.get("id") in idmap:
                ex[idmap[o["id"]]["rid"]] = o
    num = json.load(open(f"{H}/checklist_numeric.json"))["items"]
    miss = [r for r in heldout_ids() if r not in ex or str(r) not in num]
    if miss:
        sys.exit(f"missing reference tuples or numeric items for reviews {miss}")
    os.makedirs(f"{H}/checklists", exist_ok=True)
    n_items = []
    for rid in heldout_ids():
        ref = json.load(open(f"{H}/refs/{rid}.json"))
        items = cp.checklist(ex[rid], ref["Effect_Direction"])
        items += [{"item": "Q" + q["item"].lstrip("N"), "kind": "number", "text": f"Number: {q['quantity']} = {q['value']}",
                   "quantity": q["quantity"], "value": q["value"], "source": q.get("source")} for q in num[str(rid)]]
        json.dump({"review_id": rid, "source": "opus l4_extract_v2 reference tuples; D0 = MetaSyn Effect_Direction; "
                                                "Q items: opus numeric_items_v1 (checklist v2, frozen)", "items": items},
                  open(f"{H}/checklists/{rid}.json", "w"), indent=1, ensure_ascii=False)
        n_items.append(len(items))
    print(f"{len(n_items)} checklists, items per checklist median {int(np.median(n_items))} (min {min(n_items)}, max {max(n_items)})")


def cmd_ladder():
    """code/ladder_v2.py's main loop, unchanged except the paths: spans located in the intact report, no overlap, applied
    cumulatively; a failed edit truncates the ladder; rw_c from the edit writer's `reword` kept as written (not used:
    the deciding rewordings are reword_v2's rw_c2)."""
    from collections import Counter
    plan = json.load(open(f"{H}/edit_plan.json"))["assigned"]
    audit, applied, failed, writers = {}, Counter(), Counter(), set()
    for f in sorted(glob.glob("data/llm_cache/opus/edit_v2_heldout/review_*.jsonl")):
        meta, rows = lv2.read_jsonl(f)
        writers.add((meta or {}).get("model"))
        for o in rows:
            if o.get("report") not in plan:
                continue
            rid, cfg = o["report"].split("/")
            intact = open(f"data/metasyn/github/generation_results/{cfg}/review_{rid}/report.md").read()
            d = f"{H}/versions/{rid}/{cfg}"
            os.makedirs(d, exist_ok=True)
            open(f"{d}/v0.md", "w").write(intact)
            spans, status, level = [], [], 0
            for e in o.get("edits", [])[:3]:
                reps, ok = [], True
                for r in e.get("replacements", []):
                    s_ = lv2.locate(intact, r.get("old", ""))
                    if s_ is None or any(not (s_[1] <= a or s_[0] >= b) for a, b, _ in spans + reps):
                        ok = False
                        break
                    reps.append((s_[0], s_[1], r.get("new", "")))
                if not ok or not reps or lv2.apply(intact, spans + reps) == lv2.apply(intact, spans):
                    status.append({"kind": e.get("kind"), "ok": False})
                    failed[e.get("kind")] += 1
                    break
                spans += reps
                level += 1
                open(f"{d}/v{level}.md", "w").write(lv2.apply(intact, spans))
                status.append({"kind": e.get("kind"), "ok": True, "what": e.get("what")})
                applied[e.get("kind")] += 1
            rw = o.get("reword") or {}
            rw_ok = False
            if level >= 1 and rw.get("old"):
                s_ = lv2.locate(intact, rw["old"])
                if s_ is not None and rw.get("new") and rw["new"] != rw["old"]:
                    open(f"{d}/rw_c.md", "w").write(lv2.apply(intact, [(s_[0], s_[1], rw["new"])]))
                    rw_ok = True
            audit[o["report"]] = {"levels": level, "edits": status, "reword_c": rw_ok,
                                  "edit1_span": rw.get("old") if rw_ok else None, "skipped": o.get("skipped", [])}
    tried = sum(applied.values()) + sum(failed.values())
    summary = {"writer_models": sorted(w for w in writers if w), "reports": len(audit), "expected": len(plan),
               "levels_hist": dict(Counter(a["levels"] for a in audit.values())),
               "edit_pass_rate": round(sum(applied.values()) / max(1, tried), 4),
               "applied_by_kind": dict(applied), "failed_by_kind": dict(failed),
               "reword_c": sum(a["reword_c"] for a in audit.values())}
    json.dump({"summary": summary, "reports": audit}, open(f"{H}/ladder_audit.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    {"refs": cmd_refs, "checklists": cmd_checklists, "ladder": cmd_ladder}[sys.argv[1]]()
