"""Results B (holds still when it should), one row per score layer x judge: the signed mean shift under the certified
rewordings (D_rw) and under the second judging run (D_re) with 90 % review-level intervals - the registered reading
(E6, band +-0.02) - beside what the registered reading does not show: how far a single text moves (mean |shift|), how
many texts do not move at all, and, for a checklist judge, which items change their mark. Post hoc table (asked for
2026-11-08); nothing is re-judged: Opus's cached marks are read the way code/heldout_score.py reads them, the no-LLM
layers come from heldout/scores_l12.json (v0) and heldout/scores_l12_reword.json (rw_c2; rows stay pending until it
exists). A second run of a deterministic layer is the same number, so its D_re is 0 by construction.
Scale: the mean fall from the intact report to the first edit, per layer (heldout/levels_table.json).
Since 2026-11-08 also the post hoc text-reading layers when scored (heldout/l35/scores_l{5,3}_opus.json, one score per
text, no items): their rows have the two shift readings and the scale, no item columns.
Since 2026-11-10 also the post hoc judges (levels_table.POSTHOC_JUDGES: astra, argon; beside): L4_checklist_<judge> from
the judge's cached marks, its two signed shifts read from heldout/results_c1_<judge>.json when that file exists (as
Opus's are read from results_c1.json), and L5_holistic_<judge>; computed after every existing row, so no existing number
changes; a judge whose cache / score file is absent is skipped.
usage: python code/invariance_table.py   (run dir) -> heldout/invariance_table.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402
from levels_table import l35_scores, posthoc_layers  # noqa: E402

RNG = np.random.default_rng(20261108)
GROUPS = {"D": "conclusion direction (D0)", "C": "eligibility criteria (C1-C12)", "F": "findings (F1-F4)", "Q": "numbers (Q1-Q5)"}


def boot_reviews(per):
    """per: {rid: [shifts]} -> mean of per-review means and its 90 % interval over resampled reviews."""
    x = np.array([np.mean(v) for v in per.values()])
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": int(len(x))}
    bs = RNG.choice(x, size=(10000, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(bs, 0.05)), "hi": float(np.quantile(bs, 0.95)), "n": int(len(x))}


def cluster_ratio(per):
    per = {r: v for r, v in per.items() if v[1] > 0}
    if not per:
        return {"rate": None, "den": 0}
    a = np.array(list(per.values()), float)
    idx = RNG.integers(0, len(a), size=(10000, len(a)))
    bs = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    return {"rate": float(a[:, 0].sum() / a[:, 1].sum()), "lo": float(np.quantile(bs, 0.05)), "hi": float(np.quantile(bs, 0.95)),
            "num": int(a[:, 0].sum()), "den": int(a[:, 1].sum()), "reviews": len(per)}


def pair_stats(pairs):
    """pairs: {rid: [(s0, s1), ...]} -> signed shift s0 - s1 (review bootstrap), mean |shift| per text, share unchanged."""
    per = {r: [a - b for a, b in v] for r, v in pairs.items()}
    flat = [d for v in per.values() for d in v]
    return {"signed": boot_reviews(per), "abs_per_text": float(np.mean(np.abs(flat))) if flat else None,
            "share_unchanged": float(np.mean([d == 0 for d in flat])) if flat else None, "n_texts": len(flat)}


def checklist_row(J, CL, rids, ok_rw):
    """the checklist readings of one judge's marks (the block that makes Opus's row, for a post hoc judge)."""
    rw, re_, items_rw, items_re = {}, {}, {}, {}
    for (rid, cfg, name), s0 in CL.items():
        if name != "v0" or rid not in rids:
            continue
        j0 = J[(rid, cfg, "v0")]
        if f"{rid}/{cfg}/rw_c2" in ok_rw and (rid, cfg, "rw_c2") in CL:
            rw.setdefault(rid, []).append((s0, CL[(rid, cfg, "rw_c2")]))
            j1 = J[(rid, cfg, "rw_c2")]
            for it in j0:
                if it in j1:
                    for g in ("all", it[0]):
                        items_rw.setdefault(g, {}).setdefault(rid, [0, 0]); items_rw[g][rid][0] += j0[it] != j1[it]; items_rw[g][rid][1] += 1
        if (rid, cfg, "v0r") in CL:
            re_.setdefault(rid, []).append((s0, CL[(rid, cfg, "v0r")]))
            j1 = J[(rid, cfg, "v0r")]
            for it in j0:
                if it in j1:
                    for g in ("all", it[0]):
                        items_re.setdefault(g, {}).setdefault(rid, [0, 0]); items_re[g][rid][0] += j0[it] != j1[it]; items_re[g][rid][1] += 1
    row = {"rewording": pair_stats(rw), "second_run": pair_stats(re_),
           "items_changed_rewording": {g: cluster_ratio(v) for g, v in items_rw.items()},
           "items_changed_second_run": {g: cluster_ratio(v) for g, v in items_re.items()}}
    return row, {"rewording": [p for v in rw.values() for p in v], "second_run": [p for v in re_.values() for p in v]}


def text_row(X, rids, ok_rw):
    """the two shift readings of a one-score-per-text layer (the block that makes Opus's L5 / L3 rows)."""
    rw, re_ = {}, {}
    for (rid, cfg, nm), s0 in X.items():
        if nm != "v0" or rid not in rids:
            continue
        if f"{rid}/{cfg}/rw_c2" in ok_rw and (rid, cfg, "rw_c2") in X:
            rw.setdefault(rid, []).append((s0, X[(rid, cfg, "rw_c2")]))
        if (rid, cfg, "v0r") in X:
            re_.setdefault(rid, []).append((s0, X[(rid, cfg, "v0r")]))
    return ({"rewording": pair_stats(rw), "second_run": pair_stats(re_), "note": "one score per text: no item readings"},
            {"rewording": [p for v in rw.values() for p in v], "second_run": [p for v in re_.values() for p in v]})


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    no_ladder = {int(r) for r in json.load(open(f"{hs.H}/no_ladder.json")).get("reviews", {})}
    rids = held - no_ladder
    cert = json.load(open(f"{hs.H}/reword/certify_reword.json"))["items"]
    J, models, _ = hs.judgements(json.load(open(f"{hs.H}/judge/tasks/index.json")), json.load(open(f"{hs.H}/judge/map.json")))
    CL = {k: hs.net(j) for k, j in J.items() if k[0] != "ref"}
    S = json.load(open(f"{hs.H}/scores_l12.json"))
    SR = json.load(open(f"{hs.H}/scores_l12_reword.json")) if os.path.exists(f"{hs.H}/scores_l12_reword.json") else None
    LT = json.load(open(f"{hs.H}/levels_table.json"))["rows"]
    ok_rw = {k for k, v in cert.items() if k.endswith("/rw_c2") and v.get("ok")}

    rows, per_text = {}, {}
    # the checklist judged by Opus
    rw, re_, items_rw, items_re = {}, {}, {}, {}
    for (rid, cfg, name), s0 in CL.items():
        if name != "v0" or rid not in rids:
            continue
        j0 = J[(rid, cfg, "v0")]
        if f"{rid}/{cfg}/rw_c2" in ok_rw and (rid, cfg, "rw_c2") in CL:
            rw.setdefault(rid, []).append((s0, CL[(rid, cfg, "rw_c2")]))
            j1 = J[(rid, cfg, "rw_c2")]
            for it in j0:
                if it in j1:
                    for g in ("all", it[0]):
                        items_rw.setdefault(g, {}).setdefault(rid, [0, 0]); items_rw[g][rid][0] += j0[it] != j1[it]; items_rw[g][rid][1] += 1
        if (rid, cfg, "v0r") in CL:
            re_.setdefault(rid, []).append((s0, CL[(rid, cfg, "v0r")]))
            j1 = J[(rid, cfg, "v0r")]
            for it in j0:
                if it in j1:
                    for g in ("all", it[0]):
                        items_re.setdefault(g, {}).setdefault(rid, [0, 0]); items_re[g][rid][0] += j0[it] != j1[it]; items_re[g][rid][1] += 1
    rows["L4_checklist_opus"] = {"rewording": pair_stats(rw), "second_run": pair_stats(re_),
                                 "items_changed_rewording": {g: cluster_ratio(v) for g, v in items_rw.items()},
                                 "items_changed_second_run": {g: cluster_ratio(v) for g, v in items_re.items()},
                                 "one_edit_fall": LT["L4_checklist_opus"]["mean"]["v0"] - LT["L4_checklist_opus"]["mean"]["v1"]}
    per_text["L4_checklist_opus"] = {"rewording": [p for v in rw.values() for p in v], "second_run": [p for v in re_.values() for p in v]}
    # the registered signed shifts are read from the registered result (EV3), not re-bootstrapped with this script's seed,
    # so Table 2 and the text print one interval (2026-11-09, adversarial review I-07)
    R = json.load(open(f"{hs.H}/results_c1.json"))["E6_invariance"]
    rows["L4_checklist_opus"]["rewording"]["signed"] = R["D_rw"]; rows["L4_checklist_opus"]["second_run"]["signed"] = R["D_re"]
    rows["L4_checklist_opus"]["source"] = "heldout/results_c1.json E6_invariance (the registered reading)"

    # the no-LLM layers: rewording from the reword score file; a second run is the same number
    for name, key in (("L1_rougeL", "L1_rougeL"), ("L2_specter_tokF1", "L2_specter_tokF1"), ("L2_bge_cos", "BGE_cos")):
        row = {"second_run": {"signed": {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": len(rids)}, "abs_per_text": 0.0, "share_unchanged": 1.0,
                              "n_texts": None, "note": "deterministic: a second run returns the same number"},
               "one_edit_fall": LT[name]["mean"]["v0"] - LT[name]["mean"]["v1"]}
        if SR:
            pairs = {}
            for k, s1 in SR[key].items():
                rid, cfg, _ = k.split("/")
                if int(rid) in rids and k in ok_rw and f"{rid}/{cfg}/v0" in S[key]:
                    pairs.setdefault(int(rid), []).append((S[key][f"{rid}/{cfg}/v0"], s1))
            row["rewording"] = pair_stats(pairs)
            per_text[name] = {"rewording": [p for v in pairs.values() for p in v]}
        else:
            row["rewording"] = {"pending": "run code/heldout_l2_reword.py"}
        rows[name] = row

    # the post hoc text-reading layers (one score per text): the same two readings, no items
    for name, X in l35_scores(as_tuple=True).items():
        rw, re_ = {}, {}
        for (rid, cfg, nm), s0 in X.items():
            if nm != "v0" or rid not in rids:
                continue
            if f"{rid}/{cfg}/rw_c2" in ok_rw and (rid, cfg, "rw_c2") in X:
                rw.setdefault(rid, []).append((s0, X[(rid, cfg, "rw_c2")]))
            if (rid, cfg, "v0r") in X:
                re_.setdefault(rid, []).append((s0, X[(rid, cfg, "v0r")]))
        rows[name] = {"rewording": pair_stats(rw), "second_run": pair_stats(re_), "note": "one score per text: no item readings",
                      "one_edit_fall": (LT[name]["mean"]["v0"] - LT[name]["mean"]["v1"]) if name in LT else None}
        per_text[name] = {"rewording": [p for v in rw.values() for p in v], "second_run": [p for v in re_.values() for p in v]}

    # the post hoc judges (astra, argon), after every existing row so the shared generator leaves those rows as they were
    by_judge = {}
    for judge, cl, jm, l5 in posthoc_layers(as_tuple=True):
        for name, Jx in cl.items():
            CLx = {k: hs.net(j) for k, j in Jx.items() if k[0] != "ref"}
            rows[name], per_text[name] = checklist_row(Jx, CLx, rids, ok_rw)
            rows[name]["one_edit_fall"] = (LT[name]["mean"]["v0"] - LT[name]["mean"]["v1"]) if name in LT else None
            f = f"{hs.H}/results_c1_{judge}.json"
            if os.path.exists(f):   # the signed shifts as that judge's own result file prints them
                Rx = json.load(open(f))["E6_invariance"]
                rows[name]["rewording"]["signed"] = Rx["D_rw"]; rows[name]["second_run"]["signed"] = Rx["D_re"]
                rows[name]["source"] = f"{f} E6_invariance (post hoc judge; beside)"
            by_judge[judge] = jm
        for name, X in l5.items():
            rows[name], per_text[name] = text_row(X, rids, ok_rw)
            rows[name]["one_edit_fall"] = (LT[name]["mean"]["v0"] - LT[name]["mean"]["v1"]) if name in LT else None

    res = {"judge_models": models, "post_hoc": "asked 2026-11-08 after C1 was scored; beside", "reviews": len(rids),
           "rewordings_certified": len(ok_rw), "margin": 0.02, "groups": GROUPS, "rows": rows}
    if by_judge:
        res["judge_models_posthoc"] = by_judge
    json.dump(res, open(f"{hs.H}/invariance_table.json", "w"), indent=1)
    json.dump(per_text, open(f"{hs.H}/invariance_per_text.json", "w"))
    for name, r in rows.items():
        for cond in ("rewording", "second_run"):
            c = r[cond]
            if "pending" in c:
                print(f"{name:18s} {cond:11s} pending"); continue
            s = c["signed"]
            print(f"{name:18s} {cond:11s} signed {s['mean']:+.4f} [{s.get('lo', 0):+.4f}, {s.get('hi', 0):+.4f}]  |shift| {c['abs_per_text']:.4f}  unchanged {c['share_unchanged']:.2f}  n {c['n_texts']}")
        print(f"{'':18s} one-edit fall {r['one_edit_fall']:.4f}" if r.get("one_edit_fall") is not None else f"{'':18s} one-edit fall n/a")
    for g, v in rows["L4_checklist_opus"]["items_changed_rewording"].items():
        w = rows["L4_checklist_opus"]["items_changed_second_run"].get(g, {})
        print(f"items {g}: rewording {v['rate']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] ({v['den']})  second run {w.get('rate', 0):.3f} ({w.get('den')})")


if __name__ == "__main__":
    main()
