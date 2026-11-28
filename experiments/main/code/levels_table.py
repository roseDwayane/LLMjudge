"""Score by ladder level on the held-out reports with the full ladder (v0..v3), one row per score layer x judge
(Results A, table A0). Post hoc reading beside the claim (asked for on 2026-11-07); nothing is re-judged: it reads the
frozen L1 / L2 / BGE scores (heldout/scores_l12.json) and Opus's cached checklist marks the way code/heldout_score.py does;
since 2026-11-08 also the post hoc text-reading layers when their score files exist (heldout/l35/scores_l5_opus.json,
scores_l3_opus.json from code/heldout_l35_score.py; one score per text, keyed back through heldout/judge/map.json).

Per row: mean and SD of the score at v0..v3 over reports, the mean drop v0 - v3 and its SD, the share of reports whose
v3 scores below / equal to / above v0, and the drop in units of the SD of the v0 scores (the y axis of the ladder-curve
panel) with a 90 % review-level bootstrap band per level (added 2026-11-09 for the final Figure 2a). Beside the table: per review, the share of held-out reviews whose checklist tau exceeds the embedding tau (E7).
Since 2026-11-10 also the judges that read the frozen batches post hoc (POSTHOC_JUDGES: GPT-6 Astra, Gemini 4 Argon;
beside, never deciding): rows L4_checklist_<judge> from data/llm_cache/<judge>/heldout_checklist_v2 and L5_holistic_<judge>
from heldout/l35/scores_l5_<judge>.json, computed as Opus's rows are and appended after them (no existing row changes);
a judge whose cache / score file is absent is skipped.
usage: python code/levels_table.py   (run dir) -> heldout/levels_table.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402

LEVELS = ["v0", "v1", "v2", "v3"]
L35 = {"L3_nli_opus": "heldout/l35/scores_l3_opus.json", "L5_holistic_opus": "heldout/l35/scores_l5_opus.json"}
POSTHOC_JUDGES = ("astra", "argon")   # judged the frozen batches after C1 was scored; rows beside, appended after Opus's
# 2026-11-19: the five open-weight judges (code/ollama_judge.py; one text per call, temperature 0, thinking off), rows
# appended after Astra's and Argon's, so no earlier row changes
OPEN_JUDGES = ("gemma4_e4b", "qwen35_9b", "gemma4_12b", "qwen38_27b", "gemma4_31b")
POSTHOC_JUDGES += OPEN_JUDGES


def posthoc_checklist(judge):
    """(marks, models) of a post hoc judge's cached checklist, read the way Opus's are; None when its cache is absent."""
    d = f"data/llm_cache/{judge}/heldout_checklist_v2"
    if not os.path.isdir(d):
        return None
    old, hs.J_DIR = hs.J_DIR, d
    try:
        J, models, _ = hs.judgements(json.load(open(f"{hs.H}/judge/tasks/index.json")), json.load(open(f"{hs.H}/judge/map.json")))
    finally:
        hs.J_DIR = old
    return (J, models) if J else None


def posthoc_layers(as_tuple=False):
    """[(judge, {"L4_checklist_<judge>": marks J} or {}, models, {"L5_holistic_<judge>": scores} or {})] per post hoc judge present."""
    out = []
    for judge in POSTHOC_JUDGES:
        cl = posthoc_checklist(judge)
        l5 = l35_scores(as_tuple, {f"L5_holistic_{judge}": f"heldout/l35/scores_l5_{judge}.json"})
        if cl or l5:
            out.append((judge, {f"L4_checklist_{judge}": cl[0]} if cl else {}, cl[1] if cl else [], l5))
    return out


def l35_scores(as_tuple=False, files=None):
    """row name -> {"rid/cfg/name" (or (rid, cfg, name)): score} for every post hoc text-reading layer whose score file exists."""
    idmap = json.load(open(f"{hs.H}/judge/map.json"))
    out = {}
    for name, f in (L35 if files is None else files).items():
        if not os.path.exists(f):
            continue
        sc = json.load(open(f))["scores"]
        d = {}
        for u, v in sc.items():
            m = idmap.get(u)
            if m is None or m["kind"] == "ref" or v is None:
                continue
            d[(m["rid"], m["cfg"], m["name"]) if as_tuple else f"{m['rid']}/{m['cfg']}/{m['name']}"] = v
        out[name] = d
    return out


def load():
    S = json.load(open(f"{hs.H}/scores_l12.json"))
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    no_ladder = {int(r) for r in json.load(open(f"{hs.H}/no_ladder.json")).get("reviews", {})}
    rids = held - no_ladder
    audit = json.load(open(f"{hs.H}/ladder_audit.json"))["reports"]
    J, models, _ = hs.judgements(json.load(open(f"{hs.H}/judge/tasks/index.json")), json.load(open(f"{hs.H}/judge/map.json")))
    CL = {f"{k[0]}/{k[1]}/{k[2]}": hs.net(j) for k, j in J.items() if k[0] != "ref"}
    scores = {"L1_rougeL": S["L1_rougeL"], "L2_specter_tokF1": S["L2_specter_tokF1"], "L2_bge_cos": S["BGE_cos"], "L4_checklist_opus": CL}
    scores.update(l35_scores())   # post hoc text-reading layers, when scored
    full = [rep for rep, a in audit.items() if a["levels"] == 3 and int(rep.split("/")[0]) in rids]
    for _, cl, _, l5 in posthoc_layers():   # the post hoc judges, after every existing row
        for name, Jx in cl.items():
            scores[name] = {f"{k[0]}/{k[1]}/{k[2]}": hs.net(j) for k, j in Jx.items() if k[0] != "ref"}
        scores.update(l5)
    return scores, full, rids, models


def per_report(score, full):
    """report -> [s(v0)..s(v3)] for the full-ladder reports the score has at every level."""
    out = {}
    for rep in full:
        v = [score.get(f"{rep}/{lv}") for lv in LEVELS]
        if all(x is not None and not (isinstance(x, float) and np.isnan(x)) for x in v):
            out[rep] = v
    return out


def row(P):
    a = np.array(list(P.values()), float)
    drop = a[:, 0] - a[:, 3]
    sd0 = a[:, 0].std(ddof=1)
    return {"n_reports": int(len(a)), "n_reviews": len({r.split("/")[0] for r in P}),
            "mean": dict(zip(LEVELS, a.mean(0).tolist())), "sd": dict(zip(LEVELS, a.std(0, ddof=1).tolist())),
            "drop_mean": float(drop.mean()), "drop_sd": float(drop.std(ddof=1)),
            "share_v3_below_v0": float((a[:, 3] < a[:, 0]).mean()), "share_v3_tie_v0": float((a[:, 3] == a[:, 0]).mean()),
            "share_v3_above_v0": float((a[:, 3] > a[:, 0]).mean()),
            "drop_in_sd_v0": float(drop.mean() / sd0) if sd0 else None,
            "change_in_sd_v0": dict(zip(LEVELS, ((a - a[:, [0]]).mean(0) / sd0).tolist())) if sd0 else None,
            **band(a, [r.split("/")[0] for r in P], sd0)}


def band(a, rid_of, sd0, n_boot=2000, seed=20261107):
    """90 % review-level bootstrap band of the mean change from v0 in SD units, per level (the ladder-curve panel)."""
    if not sd0:
        return {}
    z = (a - a[:, [0]]) / sd0
    rid_of = np.array(rid_of); urids = np.unique(rid_of)
    groups = {r: np.where(rid_of == r)[0] for r in urids}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(urids, size=len(urids), replace=True)
        bs.append(z[np.concatenate([groups[r] for r in pick])].mean(0))
    bs = np.array(bs)
    return {"change_in_sd_v0_lo": dict(zip(LEVELS, np.quantile(bs, 0.05, 0).tolist())),
            "change_in_sd_v0_hi": dict(zip(LEVELS, np.quantile(bs, 0.95, 0).tolist()))}


def main():
    scores, full, rids, models = load()
    rows = {name: row(per_report(sc, full)) for name, sc in scores.items()}
    e7 = json.load(open(f"{hs.H}/results_c1.json"))["E7_ladder"]["per_review"]
    above = [v["tau_CL"] > v["tau_L2"] for v in e7.values()]
    nollm = [rows[k] for k in ("L1_rougeL", "L2_specter_tokF1", "L2_bge_cos")]
    res = {"judge_models": models, "post_hoc": "asked 2026-11-07 after C1 was scored; beside",
           "reports_full_ladder": len(full), "reviews_with_ladder": len(rids), "reports_total": 840,
           "rows": rows,
           "no_llm_max_abs_drop": max(abs(r["drop_mean"]) for r in nollm),
           "no_llm_max_abs_change_sd": max(abs(x) for r in nollm for x in r["change_in_sd_v0"].values()),
           "per_review_tau": {"reviews": len(above), "share_cl_above_l2": float(np.mean(above)), "n_cl_above_l2": int(sum(above))}}
    by_judge, tau_by_judge = {}, {}
    for judge, cl, jm, _ in posthoc_layers():
        if cl:
            by_judge[judge] = jm
        f = f"{hs.H}/results_c1_{judge}.json"
        if cl and os.path.exists(f):
            ab = [v["tau_CL"] > v["tau_L2"] for v in json.load(open(f))["E7_ladder"]["per_review"].values()]
            tau_by_judge[judge] = {"reviews": len(ab), "share_cl_above_l2": float(np.mean(ab)), "n_cl_above_l2": int(sum(ab))}
    if by_judge:
        res["judge_models_posthoc"] = by_judge
    if tau_by_judge:
        res["per_review_tau_posthoc"] = tau_by_judge
    json.dump(res, open(f"{hs.H}/levels_table.json", "w"), indent=1)
    for name, r in rows.items():
        print(f"{name:20s} n={r['n_reports']} " + " ".join(f"{r['mean'][l]:.3f}±{r['sd'][l]:.3f}" for l in LEVELS)
              + f"  drop {r['drop_mean']:.3f}±{r['drop_sd']:.3f} ({r['drop_in_sd_v0']:.2f} SD)  below {r['share_v3_below_v0']:.2f} tie {r['share_v3_tie_v0']:.2f}")
    print("reviews with tau_CL > tau_L2:", res["per_review_tau"])


if __name__ == "__main__":
    main()
