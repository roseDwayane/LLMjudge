"""Results C (agrees with the human-made answers), one row per score layer x judge. Post hoc table (asked for 2026-11-08);
nothing is re-judged. Two kinds of reading, kept apart by where the answer comes from:

  real-error pairs (E9, the registered reading for the checklist vs L2): within a review, a RAG report MetaSyn's
      evaluator marked right on conclusion direction paired with one it marked wrong, on the masked texts (v0m); C = share
      of a review's pairs in which the correct report scores higher (ties half), averaged over reviews; here for every
      layer with a score on v0m (L1, L2, BGE, the checklist by Opus; since 2026-11-08 also the post hoc text-reading
      layers L5 / L3 when heldout/l35/scores_l{5,3}_opus.json exist) and per review for the figure. The answer is an
      LLM's reading of a human-checked field (code/heldout_score.py e9_labels).
  answer keys without an LLM, checklist judges only (heldout/reliability_opus.json, code/reliability_reads.py):
      the reference judged against itself (every item should be 'stated'), numbers (an item whose number appears nowhere
      in the report should not be 'stated'; when it appears, the S rate beside), and the conclusion item against the
      evaluator's label (two LLMs; agreement and kappa).
Since 2026-11-10 also the post hoc judges (levels_table.POSTHOC_JUDGES: astra, argon; beside): rows L4_checklist_<judge>
(C and delta C read from heldout/results_c1_<judge>.json when it exists, as Opus's are from results_c1.json; tie share)
and L5_holistic_<judge>, per-review values added to the reviews already listed, and answer_keys_<judge> from
heldout/reliability_<judge>.json; computed after every existing row, so no existing number changes; a judge whose cache /
files are absent is skipped.
usage: python code/agreement_table.py   (run dir) -> heldout/agreement_table.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402
from levels_table import l35_scores, posthoc_layers  # noqa: E402

RNG = np.random.default_rng(20261108)


def boot(x, n=10000):
    x = np.array([v for v in x if np.isfinite(v)], float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": int(len(x))}
    bs = RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "n": int(len(x)),
            "lo": float(np.quantile(bs, 0.05)), "hi": float(np.quantile(bs, 0.95))}


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    J, models, _ = hs.judgements(json.load(open(f"{hs.H}/judge/tasks/index.json")), json.load(open(f"{hs.H}/judge/map.json")))
    S = json.load(open(f"{hs.H}/scores_l12.json"))
    R = json.load(open(f"{hs.H}/results_c1.json"))
    REL = json.load(open(f"{hs.H}/reliability_opus.json"))
    y = hs.e9_labels(held)
    layers = {"L4_checklist_opus": {(k[0], k[1]): hs.net(j) for k, j in J.items() if k[0] != "ref" and k[2] == "v0m"}}
    for name, key in (("L1_rougeL", "L1_rougeL"), ("L2_specter_tokF1", "L2_specter_tokF1"), ("L2_bge_cos", "BGE_cos")):
        layers[name] = {(int(k.split("/")[0]), k.split("/")[1]): v for k, v in S[key].items() if k.endswith("/v0m")}
    for name, X in l35_scores(as_tuple=True).items():
        layers[name] = {(k[0], k[1]): v for k, v in X.items() if k[2] == "v0m"}
    per = {}
    for rid in sorted(held):
        row = {}
        for name, sc in layers.items():
            c, n = hs.concordance(sc, y, rid)
            if np.isfinite(c):
                row[name] = c; row["pairs"] = n
        if "L4_checklist_opus" in row and "L2_specter_tokF1" in row:
            per[str(rid)] = row
    rows = {}
    for name in layers:
        cs = [v[name] for v in per.values() if name in v]
        rows[name] = {"C": boot(cs), "delta_C_vs_L2": boot([v[name] - v["L2_specter_tokF1"] for v in per.values() if name in v]) if name != "L2_specter_tokF1" else None,
                      "share_reviews_above_half": float(np.mean([c > 0.5 for c in cs])), "share_reviews_above_L2": float(np.mean([v[name] > v["L2_specter_tokF1"] for v in per.values() if name in v])) if name != "L2_specter_tokF1" else None}
    # the registered pair of cells is read from the registered result (EV3), not re-bootstrapped with this script's seed,
    # so Table 3, the text and the figures print one interval (2026-11-09, adversarial review I-06)
    rows["L4_checklist_opus"]["C"] = R["E9_real_errors"]["C_CL"]; rows["L4_checklist_opus"]["delta_C_vs_L2"] = R["E9_real_errors"]["delta_C"]
    rows["L2_specter_tokF1"]["C"] = R["E9_real_errors"]["C_L2"]
    rows["L4_checklist_opus"]["source"] = rows["L2_specter_tokF1"]["source"] = "heldout/results_c1.json E9_real_errors (the registered reading)"
    # ties: the share of real-error pairs in which the checklist gives both reports exactly the same score (review I-04)
    tie = n_pairs = 0
    for rid in sorted(held):
        c = [k for k in layers["L4_checklist_opus"] if k[0] == rid and y.get(k) == 1]; w = [k for k in layers["L4_checklist_opus"] if k[0] == rid and y.get(k) == 0]
        for a in c:
            for b in w:
                n_pairs += 1; tie += layers["L4_checklist_opus"][a] == layers["L4_checklist_opus"][b]
    rows["L4_checklist_opus"]["tie_share_pairs"] = {"ties": tie, "pairs": n_pairs, "share": tie / n_pairs if n_pairs else None}
    # the post hoc judges (astra, argon), after every existing row: the shared generator and per-review 'pairs' stay as they were
    extra, by_judge = {}, {}
    for judge, cl, jm, l5 in posthoc_layers(as_tuple=True):
        new = {name: {(k[0], k[1]): hs.net(j) for k, j in Jx.items() if k[0] != "ref" and k[2] == "v0m"} for name, Jx in cl.items()}
        new.update({name: {(k[0], k[1]): v for k, v in X.items() if k[2] == "v0m"} for name, X in l5.items()})
        for name, sc in new.items():
            for rid in sorted(held):
                c, _ = hs.concordance(sc, y, rid)
                if np.isfinite(c) and str(rid) in per:
                    per[str(rid)][name] = c
            cs = [v[name] for v in per.values() if name in v]
            rows[name] = {"C": boot(cs), "delta_C_vs_L2": boot([v[name] - v["L2_specter_tokF1"] for v in per.values() if name in v]),
                          "share_reviews_above_half": float(np.mean([c > 0.5 for c in cs])),
                          "share_reviews_above_L2": float(np.mean([v[name] > v["L2_specter_tokF1"] for v in per.values() if name in v]))}
        f, name = f"{hs.H}/results_c1_{judge}.json", f"L4_checklist_{judge}"
        Rx = json.load(open(f)) if os.path.exists(f) else None
        if name in new:
            by_judge[judge] = jm
            if Rx:
                rows[name]["C"] = Rx["E9_real_errors"]["C_CL"]; rows[name]["delta_C_vs_L2"] = Rx["E9_real_errors"]["delta_C"]
                rows[name]["source"] = f"{f} E9_real_errors (post hoc judge; beside)"
            tie = n_pairs = 0
            for rid in sorted(held):
                c = [k for k in new[name] if k[0] == rid and y.get(k) == 1]; w = [k for k in new[name] if k[0] == rid and y.get(k) == 0]
                for a in c:
                    for b in w:
                        n_pairs += 1; tie += new[name][a] == new[name][b]
            rows[name]["tie_share_pairs"] = {"ties": tie, "pairs": n_pairs, "share": tie / n_pairs if n_pairs else None}
            g = f"{hs.H}/reliability_{judge}.json"
            if os.path.exists(g):
                RELx = json.load(open(g))
                extra[f"answer_keys_{judge}"] = {"reference_vs_itself_S": Rx["reference_self_check_S"] if Rx else None,
                                                 "numbers": {k: v for k, v in RELx["numbers_S_rate"].items()},
                                                 "direction_vs_evaluator": RELx["direction_agreement"]}
    keys = {"reference_vs_itself_S": R["reference_self_check_S"],
            "numbers": {k: v for k, v in REL["numbers_S_rate"].items()},
            "direction_vs_evaluator": REL["direction_agreement"]}
    res = {"judge_models": models, "post_hoc": "asked 2026-11-08 after C1 was scored; beside (E9 itself is the registered reading)",
           "pairs": sum(v["pairs"] for v in per.values()), "reviews_with_pairs": len(per), "labels": R["E9_real_errors"]["labels"],
           "rows": rows, "answer_keys_opus": keys, **extra, "per_review": per}
    if by_judge:
        res["judge_models_posthoc"] = by_judge
    json.dump(res, open(f"{hs.H}/agreement_table.json", "w"), indent=1)
    for name, r in rows.items():
        c = r["C"]; d = r["delta_C_vs_L2"]
        print(f"{name:18s} C {c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]  above 0.5 in {r['share_reviews_above_half']:.2f} of reviews"
              + (f"  dC vs L2 {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]  above L2 in {r['share_reviews_above_L2']:.2f}" if d else ""))
    print("pairs", res["pairs"], "reviews", res["reviews_with_pairs"])


if __name__ == "__main__":
    main()
