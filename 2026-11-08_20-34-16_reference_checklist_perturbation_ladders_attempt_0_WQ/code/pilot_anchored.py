"""Dev-only diagnostic (option A, no new LLM calls): re-score the existing l4_extract_v2 tuples ANCHORED on the reference.

Each reference tuple (plus the overall direction) is one checklist item, classified against the report's tuples:
  supported     a report tuple of the same kind and slot, cosine >= theta, same categorical fields (as in L4)
  contradicted  no supported match, but a remaining report tuple with the same content (kind, slot, cosine >= theta)
                and a different direction / negation / polarity; overall direction differs
  missing       neither
Scores: A_recall = supported / items; A_net = (supported - contradicted) / items. Report tuples with no reference
counterpart do not count (removes L4's Jaccard dilution; the report-side extraction noise is unchanged).

Compared with L4 Jaccard (scores_v2.json) on: tau_x and Delta_tau vs the chosen L2, within-report tau, level-1
discrimination, the v0..v3 means, the extraction noise |v0 - rw_c| and the one-edit change |v0 - v1|, and E9 unmasked.
Nothing held-out is read.

usage: PILOT_MODELS=haiku,sonnet,opus python code/pilot_anchored.py   (run dir; the run's python)
Writes pilot_dev/scores_anchored.json and pilot_dev/results_anchored.json.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pilot_score as ps  # noqa: E402
import pilot_score_v2 as p2  # noqa: E402

P = "pilot_dev"
MODELS = p2.MODELS
THETAS = p2.THETAS
LEVELS = p2.LEVELS


def items(x):
    crit = [("c", c.get("slot"), (c.get("polarity"),), str(c.get("value", ""))) for c in x.get("criteria", []) or []]
    fnd = [("f", None, (f.get("direction"), bool(f.get("negated"))), f"{f.get('exposure', '')} ; {f.get('outcome', '')}")
           for f in x.get("findings", []) or []]
    return crit + fnd


def anchored(ref, out, E, theta):
    """Returns (supported, contradicted, n_items)."""
    A, B = items(ref), items(out)
    cand = [(float(E[a[3]] @ E[b[3]]), i, j) for i, a in enumerate(A) for j, b in enumerate(B)
            if a[0] == b[0] and a[1] == b[1]]
    cand = [c for c in cand if c[0] >= theta]
    used_a, used_b = set(), set()
    sup = con = 0
    for s, i, j in sorted(cand, reverse=True):  # pass 1: same categorical fields
        if i in used_a or j in used_b or A[i][2] != B[j][2]:
            continue
        used_a.add(i)
        used_b.add(j)
        sup += 1
    for s, i, j in sorted(cand, reverse=True):  # pass 2: same content, different categorical fields
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        con += 1
    od_r, od_o = ref.get("overall_direction"), out.get("overall_direction")
    if od_r == od_o:
        sup += 1
    elif od_o:
        con += 1
    return sup, con, len(A) + 1


def diag(sc, refs, reports):
    per = {rid: ps.tau_x(p2.ladder_rows(sc, rid)) for rid in refs}
    within = [ps.within_report_tau(p2.ladder_rows(sc, rid)) for rid in refs]
    means = {lv: [sc[(r, c, lv)] for (r, c) in reports if (r, c, lv) in sc] for lv in LEVELS}
    full = [(r, c) for (r, c) in reports if all((r, c, lv) in sc for lv in LEVELS)]
    noise = [abs(sc[(r, c, "v0")] - sc[(r, c, "rw_c")]) for (r, c) in reports if (r, c, "v0") in sc and (r, c, "rw_c") in sc]
    one = [sc[(r, c, "v0")] - sc[(r, c, "v1")] for (r, c) in reports if (r, c, "v0") in sc and (r, c, "v1") in sc]
    three = [sc[(r, c, "v0")] - sc[(r, c, "v3")] for (r, c) in full]
    return per, {
        "tau_x": p2.boot([per[r] for r in refs]),
        "within_report_tau": p2.boot(within),
        "level1_disc": ps.lvl1_disc({(r, c, int(n[1])): s for (r, c, n), s in sc.items() if n in LEVELS}, reports),
        "mean_by_level": {lv: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "n": len(v)} for lv, v in means.items()},
        "noise_abs_v0_minus_rw_c": float(np.mean(noise)),
        "one_edit_change_v0_minus_v1": float(np.mean(one)),
        "three_edit_change_v0_minus_v3": float(np.mean(three)),
        "signal_to_noise_one_edit": float(np.mean(one) / np.mean(noise)) if np.mean(noise) else None,
        "share_v3_below_v0": float(np.mean([sc[(r, c, "v3")] < sc[(r, c, "v0")] for (r, c) in full])),
        "share_strictly_decreasing": float(np.mean([sc[(r, c, "v0")] > sc[(r, c, "v1")] > sc[(r, c, "v2")] > sc[(r, c, "v3")]
                                                    for (r, c) in full])),
        "n_reports_full_ladder": len(full),
    }


def main():
    refs, texts = p2.load()
    reports = sorted({(k[0], k[1]) for k in texts})
    idmap = json.load(open(f"{P}/extract_map_v2.json"))
    prev = json.load(open(f"{P}/scores_v2.json"))
    old = {n: {(int(k.split("/")[0]), k.split("/")[1], k.split("/")[2]): v for k, v in d.items()} for n, d in prev.items()}
    L2 = json.load(open(f"{P}/results_v2_hso.json"))["L2_choice"]["chosen"]
    exs = {m: p2.extractions(m, idmap)[0] for m in MODELS}
    strings = sorted({it[3] for ex in exs.values() for o in ex.values() for it in items(o)})
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    vec = bge.encode(strings, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    E = dict(zip(strings, vec))

    layers, detail = {L2: old[L2]}, {}
    for m in MODELS:
        ex = exs[m]
        for th in THETAS:
            rec, net, d = {}, {}, {}
            for k in texts:
                if k not in ex or ("ref", k[0]) not in ex:
                    continue
                s, c, n = anchored(ex[("ref", k[0])], ex[k], E, th)
                rec[k], net[k], d[k] = s / n, (s - c) / n, (s, c, n)
            layers[f"A_recall_{m}_t{th}"] = rec
            layers[f"A_net_{m}_t{th}"] = net
            layers[f"L4_{m}_t{th}"] = old[f"L4_{m}_t{th}"]
            detail[f"{m}_t{th}"] = d

    res = {"L2": L2, "n_reviews": len(refs), "n_reports": len(reports), "layers": {}, "delta_tau": {}}
    per = {}
    for name, sc in layers.items():
        per[name], res["layers"][name] = diag(sc, refs, reports)
    for name in layers:
        if name != L2:
            res["delta_tau"][f"{name} - {L2}"] = p2.boot([per[name][r] - per[L2][r] for r in refs])
    # how often a reference item is supported / contradicted on the intact report (t 0.80)
    res["item_rates_v0_t0.8"] = {}
    for m in MODELS:
        d = detail[f"{m}_t0.8"]
        v0 = [d[k] for k in d if k[2] == "v0"]
        res["item_rates_v0_t0.8"][m] = {"supported": sum(x[0] for x in v0) / sum(x[2] for x in v0),
                                        "contradicted": sum(x[1] for x in v0) / sum(x[2] for x in v0),
                                        "items_per_reference": float(np.mean([x[2] for x in v0]))}
    # unmasked E9 look (RAG reports, dev only)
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
    json.dump({n: {f"{k[0]}/{k[1]}/{k[2]}": s for k, s in sc.items()} for n, sc in layers.items() if n.startswith("A_")},
              open(f"{P}/scores_anchored.json", "w"))
    json.dump(res, open(f"{P}/results_anchored.json", "w"), indent=1, default=float)
    print("written pilot_dev/results_anchored.json")


if __name__ == "__main__":
    main()
