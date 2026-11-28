"""Dev-only: score ladder v3 with checklist v2 (isolated judging, prompt l4_checklist_v2) for each judge model, next to
L1 ROUGE-L and both L2 variants computed on the v3 texts. Same diagnostics as code/pilot_anchored.py, plus the drop by
edit kind and by targeted item kind, the reference self-check and the unmasked E9 look. Nothing held-out is read.

usage: CL_MODELS=haiku,sonnet,opus python code/checklist_score_v3.py   (run dir; the run's python)
Writes pilot_dev/scores_v3.json and pilot_dev/results_v3.json.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pilot_anchored as pa  # noqa: E402
import pilot_score as ps  # noqa: E402
import pilot_score_v2 as p2  # noqa: E402

P = "pilot_dev"
MODELS = [m for m in os.environ.get("CL_MODELS", "haiku,sonnet,opus").split(",")
          if glob.glob(f"data/llm_cache/{m}/l4_checklist_v2/*.jsonl")]
LEVELS = p2.LEVELS


def judgements(model, index, idmap):
    out, ids, problems = {}, set(), []
    for name, b in index.items():
        f = f"data/llm_cache/{model}/l4_checklist_v2/batch_{name}.jsonl"
        got = {}
        if os.path.exists(f):
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    problems.append(f"{name}: bad line")
                    continue
                if "_meta" in o:
                    ids.add(o["_meta"].get("model"))
                elif o.get("id") in b["items"]:
                    got[o["id"]] = o.get("j", {})
        for u, its in b["items"].items():
            j = got.get(u)
            bad = None if j is None else [k for k in its if j.get(k) not in ("S", "X", "N")]
            if j is None or bad:
                problems.append(f"{name}: {u} " + ("missing" if j is None else f"items {bad[:4]}"))
                continue
            m = idmap[u]
            out[("ref", m["rid"]) if m["kind"] == "ref" else (m["rid"], m["cfg"], m["name"])] = dict(zip(its, (j[k] for k in its)))
    return out, sorted(i for i in ids if i), problems


def main():
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{P}/refs/*.json")}
    texts = {}
    for f in glob.glob(f"{P}/versions_v3/*/*/*.md"):
        _, _, rid, cfg, name = f.split("/")
        texts[(int(rid), cfg, name[:-3])] = open(f).read()
    refs = {r: refs[r] for r in sorted({k[0] for k in texts})}
    reports = sorted({(k[0], k[1]) for k in texts})
    index = json.load(open(f"{P}/checklist_tasks_v3/index.json"))
    idmap = json.load(open(f"{P}/checklist_map_v3.json"))
    audit = json.load(open(f"{P}/ladder_v3_audit.json"))["reports"]

    # L1 / L2 do not depend on the judge: computed once, cached in scores_v3_l12.json
    cache = f"{P}/scores_v3_l12.json"
    if os.path.exists(cache) and all(len(v) == len(texts) for v in json.load(open(cache)).values()):
        layers = {n: {(int(k.split("/")[0]), k.split("/")[1], k.split("/")[2]): s for k, s in d.items()}
                  for n, d in json.load(open(cache)).items()}
    else:
        from sentence_transformers import SentenceTransformer
        bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
        layers = {"L1_rougeL": ps.l1_scores(refs, texts), "L2_bge_cos": ps.l2_bge(refs, texts, bge),
                  "L2_specter_tokF1": ps.l2_specter_tokf1(refs, texts)}
        json.dump({n: {f"{k[0]}/{k[1]}/{k[2]}": s for k, s in d.items()} for n, d in layers.items()}, open(cache, "w"))
    L2 = "L2_specter_tokF1"  # fixed on dev v2 (level-1 discrimination); BGE reported alongside
    res = {"L2": L2, "n_reviews": len(refs), "n_reports": len(reports), "n_texts": len(texts),
           "ladder": json.load(open(f"{P}/ladder_v3_audit.json"))["summary"], "models": {}, "layers": {}, "delta_tau": {}}
    J = {}
    for m in MODELS:
        J[m], ids, problems = judgements(m, index, idmap)
        res["models"][m] = {"model_ids": ids, "judged": len(J[m]), "expected": len(idmap), "problems": problems[:20],
                            "n_problems": len(problems)}
        layers[f"CL_net_{m}"] = {k: (sum(v == "S" for v in j.values()) - sum(v == "X" for v in j.values())) / len(j)
                                 for k, j in J[m].items() if k[0] != "ref"}
        layers[f"CL_recall_{m}"] = {k: sum(v == "S" for v in j.values()) / len(j) for k, j in J[m].items() if k[0] != "ref"}
        rj = [v for r in refs for v in J[m].get(("ref", r), {}).values()]
        res["models"][m]["reference_self_check_S"] = float(np.mean([v == "S" for v in rj])) if rj else None
        # S / X / N on intact reports by item kind
        rates = {}
        for kd in "DCFQ":
            xs = [v for k, j in J[m].items() if k[0] != "ref" and k[2] == "v0" for it, v in j.items() if it[0] == kd]
            rates[kd] = {s: float(np.mean([x == s for x in xs])) for s in "SXN"} | {"n": len(xs)} if xs else None
        res["models"][m]["v0_rates_by_item_kind"] = rates
        # did the targeted item move? first edit only (v0 -> v1), by kind
        hit = {}
        for rep, a in audit.items():
            if a["levels"] < 1:
                continue
            rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
            j0, j1 = J[m].get((rid, cfg, "v0")), J[m].get((rid, cfg, "v1"))
            e = a["edits"][0]
            if not j0 or not j1 or e.get("item") not in j0:
                continue
            it = e["item"]
            rank = {"S": 2, "N": 1, "X": 0}
            hit.setdefault(e["kind"], []).append((rank[j0[it]] > rank[j1[it]],
                                                  layers[f"CL_net_{m}"][(rid, cfg, "v0")] - layers[f"CL_net_{m}"][(rid, cfg, "v1")]))
        res["models"][m]["first_edit_target_moved"] = {k: {"share_item_moved": float(np.mean([h for h, _ in v])),
                                                           "mean_drop": float(np.mean([d for _, d in v])), "n": len(v)}
                                                       for k, v in sorted(hit.items())}
    per = {}
    for name, sc in layers.items():
        per[name], res["layers"][name] = pa.diag(sc, refs, reports)
    for name in layers:
        if name != L2:
            res["delta_tau"][f"{name} - {L2}"] = p2.boot([per[name][r] - per[L2][r] for r in refs])
    corr = {}
    for f in glob.glob("data/metasyn/github/evaluation_results/rag__*/review_*.json"):
        o = json.load(open(f))
        corr[(o["review_id"], f.split("/")[-2])] = o["metrics"].get("conclusion_direction_accuracy")

    def concord(sc):
        out = {}
        for rid in refs:
            g = [sc[(rid, c, "v0")] for (r, c), v in corr.items() if r == rid and v == 1 and (rid, c, "v0") in sc]
            b = [sc[(rid, c, "v0")] for (r, c), v in corr.items() if r == rid and v == 0 and (rid, c, "v0") in sc]
            if g and b:
                out[rid] = float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in g for y in b]))
        return out
    e9 = {n: concord(sc) for n, sc in layers.items()}
    res["e9_dev_unmasked_delta"] = {f"{n} - {L2}": p2.boot([e9[n][r] - e9[L2][r] for r in e9[n] if r in e9[L2]])
                                    for n in layers if n != L2}
    json.dump({n: {f"{k[0]}/{k[1]}/{k[2]}": s for k, s in sc.items()} for n, sc in layers.items()},
              open(f"{P}/scores_v3.json", "w"))
    json.dump(res, open(f"{P}/results_v3.json", "w"), indent=1, default=float)
    print(f"written pilot_dev/results_v3.json ({', '.join(f'{m} {len(J[m])}/{len(idmap)}' for m in MODELS)})")


if __name__ == "__main__":
    main()
