"""Layer C: post hoc readings from the existing caches (2026-11-10; nothing here decides C1, no model is called).

  C1  tie-split concordance ("ties split half", decision_rules.md l.46 - a registered fixed reading, not computed until now)
  C2  within-report concordance (the essay's auxiliary index; not computed on held-out until now)
  C3  holistic score (L5, Opus): gain per kind of injected error; real-error reading on the criteria + numbers fields only
  C4  audit of the short ladders against the recorded edit failures
  C5  word overlap's (L1) concordance, which the tables printed as n/s
  C6  the mix of kinds: draw weights against the applied edits (added 2026-11-10)
-> heldout/posthoc/layer_c.json.  Run from the run dir: python code/posthoc_c.py
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402

H, L = "heldout", "heldout/l35"


def pairs_cdt(rows, within):
    """(concordant, discordant, tied) over pairs of versions with different edit counts; rows = (report, level, score).
    within=False: pairs from different reports of the review (the registered index); True: pairs of the same report."""
    c = d = t = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            (ra, ka, sa), (rb, kb, sb) = rows[i], rows[j]
            if ka == kb or (ra == rb) != within:
                continue
            if sa == sb:
                t += 1
            elif (ka < kb) == (sa > sb):
                c += 1
            else:
                d += 1
    return c, d, t


def per_review(X, rids, within=False, keep=None):
    out = {}
    for rid in rids:
        rows = []
        for k, s in X.items():
            if k[0] != rid or k[2] not in hs.LEVELS:
                continue
            lv = int(k[2][1])
            if keep is not None and lv > keep(f"{k[0]}/{k[1]}"):
                continue
            rows.append((k[1], lv, s))
        c, d, t = pairs_cdt(rows, within)
        if c + d + t:
            out[rid] = {"gamma": (c - d) / (c + d) if c + d else None, "tie_split": (c - d) / (c + d + t), "ties": t / (c + d + t)}
    return out


def summarise(per, per_l2, key):
    common = [r for r in per if r in per_l2 and per[r][key] is not None and per_l2[r][key] is not None]
    return {"tau": hs.boot([per[r][key] for r in common]), "delta_vs_L2": hs.boot([per[r][key] - per_l2[r][key] for r in common]),
            "tie_share": float(np.mean([per[r]["ties"] for r in common])) if common else None, "reviews": len(common)}


def l35_scores(layer, judge="opus"):
    f = f"{L}/scores_{layer}_{judge}.json"
    if not os.path.exists(f):
        return None
    sc = json.load(open(f))["scores"]
    M = json.load(open(f"{L}/map.json")) if os.path.exists(f"{L}/map.json") else None
    if M is None:
        import heldout_l35_score as l35
        M = l35.idmap()
    return {(m["rid"], m["cfg"], m["name"]): sc[u] for u, m in M.items() if m.get("kind") != "ref" and u in sc and sc[u] is not None}, M


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{H}/judge/map.json"))
    index = json.load(open(f"{H}/judge/tasks/index.json"))
    J, models, _ = hs.judgements(index, idmap)
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = sorted(held - no_ladder)
    S = json.load(open(f"{H}/scores_l12.json"))
    audit = json.load(open(f"{H}/ladder_audit.json"))
    CL = {k: hs.net(j) for k, j in J.items() if k[0] != "ref"}
    def from_s(name):
        return {k: S[name][f"{k[0]}/{k[1]}/{k[2]}"] for k in CL if f"{k[0]}/{k[1]}/{k[2]}" in S[name]}
    layers = {"L4_checklist_opus": CL, "L2_specter_tokF1": from_s("L2_specter_tokF1"), "BGE_cos": from_s("BGE_cos"), "L1_rougeL": from_s("L1_rougeL")}
    l5 = l35_scores("l5"); l3 = l35_scores("l3")
    if l5:
        layers["L5_holistic_opus"] = l5[0]
    if l3:
        layers["L3_entailment_opus"] = l3[0]
    res = {"post_hoc": "layer C, computed 2026-11-10 from the existing caches; beside, never deciding C1", "judge_models": models, "reviews_ladder": len(rids)}

    # C1 + C5: across reports, ties dropped (the registered index, replicated) and ties split half
    across = {n: per_review(X, rids, within=False) for n, X in layers.items()}
    res["C1_across_reports"] = {n: {"ties_dropped": summarise(across[n], across["L2_specter_tokF1"], "gamma"),
                                    "ties_split_half": summarise(across[n], across["L2_specter_tokF1"], "tie_split")} for n in layers}
    # C2: within one report
    within = {n: per_review(X, rids, within=True) for n, X in layers.items()}
    res["C2_within_report"] = {n: {"ties_dropped": summarise(within[n], within["L2_specter_tokF1"], "gamma"),
                                   "ties_split_half": summarise(within[n], within["L2_specter_tokF1"], "tie_split")} for n in layers}

    # C3a: gain per kind of injected error for the checklist (replication of results_c1) and for L5 / L3
    kinds = {(rep, k): ed.get("kind") for rep, a in audit["reports"].items() for k, ed in enumerate(a["edits"][:a["levels"]], start=1)}
    def first_out(kd):
        return lambda rep: next((k - 1 for k in (1, 2, 3) if (rep, k) in kinds and kinds[(rep, k)] != kd), audit["reports"].get(rep, {}).get("levels", 0))
    by_kind = {}
    for kd in sorted({v for v in kinds.values() if v}):
        by_kind[kd] = {}
        for n in ("L4_checklist_opus", "L5_holistic_opus", "L3_entailment_opus"):
            if n in layers:
                p = hs.ladder_delta(layers[n], layers["L2_specter_tokF1"], rids, keep=first_out(kd))
                by_kind[kd][n] = hs.boot([v["delta"] for v in p.values()])
    res["C3_gain_per_edit_kind"] = by_kind

    # C3b: L5 real-error reading on the criteria + numbers fields only (what the reduced checklist reads on the masked texts)
    if l5:
        M = l5[1]
        raw = {}
        for f in sorted(glob.glob("data/llm_cache/opus/heldout_l5_v1/*.jsonl")):
            for o in hs.jsonl(f):
                if o.get("id") and isinstance(o.get("scores"), dict):
                    raw[o["id"]] = o["scores"]
        def field_mean(fields):
            out = {}
            for u, m in M.items():
                if m.get("kind") == "ref" or m.get("name") != "v0m" or u not in raw:
                    continue
                v = [raw[u].get(f) for f in fields]
                if all(isinstance(x, (int, float)) for x in v):
                    out[(m["rid"], m["cfg"])] = (float(np.mean(v)) - 1) / 4
            return out
        y = hs.e9_labels(held)
        L2m = {(k[0], k[1]): S["L2_specter_tokF1"][f"{k[0]}/{k[1]}/v0m"] for k in CL if k[2] == "v0m" and f"{k[0]}/{k[1]}/v0m" in S["L2_specter_tokF1"]}
        CLm = {(k[0], k[1]): s for k, s in CL.items() if k[2] == "v0m"}
        def read(Xm):
            dC, C = [], []
            for rid in sorted(held):
                c1, _ = hs.concordance(Xm, y, rid); c2, _ = hs.concordance(L2m, y, rid)
                if np.isfinite(c1) and np.isfinite(c2):
                    dC.append(c1 - c2); C.append(c1)
            return {"C": hs.boot(C), "delta_C_vs_L2": hs.boot(dC)}
        res["C3_real_error_like_for_like"] = {
            "note": "the masked texts carry no conclusion and no direction cue; the reduced checklist reads criteria + number items only",
            "L5_all_four_fields": read(field_mean(("conclusion", "criteria", "findings", "numbers"))),
            "L5_criteria_numbers_only": read(field_mean(("criteria", "numbers"))),
            "L5_conclusion_findings_only": read(field_mean(("conclusion", "findings"))),
            "L4_checklist_reduced": read(CLm)}

    # C4: short ladders against recorded failures
    reps = audit["reports"]
    short = {k: v for k, v in reps.items() if v["levels"] < 3}
    with_fail = {k for k, v in short.items() if any(e.get("ok") is False for e in v["edits"])}
    with_skip = {k for k, v in short.items() if v.get("skipped")}
    fewer_drawn = {k for k, v in short.items() if len(v["edits"]) <= v["levels"] and k not in with_fail}
    fails = [e.get("kind") for v in reps.values() for e in v["edits"] if e.get("ok") is False]
    res["C4_short_ladder_audit"] = {"reports": len(reps), "short": len(short), "levels_hist": audit["summary"]["levels_hist"],
                                    "short_with_a_failed_edit": len(with_fail), "short_with_skipped": len(with_skip),
                                    "short_with_fewer_edits_logged_than_3_and_no_failure": len(fewer_drawn),
                                    "failed_edits_in_audit": len(fails), "failed_by_kind_summary": audit["summary"].get("failed_by_kind"),
                                    "edits_logged_hist": {str(n): sum(1 for v in short.values() if len(v["edits"]) == n) for n in range(0, 5)},
                                    "examples_no_failure": sorted(fewer_drawn)[:5]}
    # C6: the mix of kinds - the plan's draw weights against what was applied (kinds are drawn without repeating one in a report)
    plan = json.load(open(f"{H}/edit_plan.json"))
    applied = [e.get("kind") for v in reps.values() for e in v["edits"][:v["levels"]]]
    first = [v["edits"][0].get("kind") for v in reps.values() if v["levels"] >= 1]
    kinds_all = sorted(plan["weights"])
    res["C6_edit_mix"] = {
        "note": "four distinct kinds are assigned to every report (weighted draw without replacement) and the first three applicable ones are applied, "
                "so the applied mix is flatter than the draw weights",
        "draw_weights": plan["weights"], "kinds_assigned_per_report": sorted({len(v) for v in plan["assigned"].values()}),
        "assigned_kinds_distinct_in_every_report": all(len(set(v)) == len(v) for v in plan["assigned"].values()),
        "applied_edits": len(applied), "applied_count": {k: applied.count(k) for k in kinds_all},
        "applied_share": {k: applied.count(k) / len(applied) for k in kinds_all},
        "first_edit_share": {k: first.count(k) / len(first) for k in kinds_all},
        "reports_with_kind": {k: sum(1 for v in reps.values() if any(e.get("kind") == k for e in v["edits"][:v["levels"]])) for k in kinds_all},
        "reviews_with_kind": {k: len({rep.split("/")[0] for rep, v in reps.items() if any(e.get("kind") == k for e in v["edits"][:v["levels"]])}) for k in kinds_all}}
    os.makedirs(f"{H}/posthoc", exist_ok=True)
    json.dump(res, open(f"{H}/posthoc/layer_c.json", "w"), indent=1)
    show = lambda b: f"{b['mean']:+.3f} [{b.get('lo', float('nan')):+.3f}, {b.get('hi', float('nan')):+.3f}]" if b and b.get("mean") is not None else "n/a"  # noqa: E731
    for n in layers:
        a, w = res["C1_across_reports"][n], res["C2_within_report"][n]
        print(f"{n:22s} across: gamma {show(a['ties_dropped']['tau'])} split {show(a['ties_split_half']['tau'])} ties {a['ties_dropped']['tie_share']:.2f} | "
              f"gain vs L2: gamma {show(a['ties_dropped']['delta_vs_L2'])} split {show(a['ties_split_half']['delta_vs_L2'])}")
        print(f"{'':22s} within: gamma {show(w['ties_dropped']['tau'])} split {show(w['ties_split_half']['tau'])} | gain split {show(w['ties_split_half']['delta_vs_L2'])}")
    for kd, v in by_kind.items():
        print(f"kind {kd:20s} " + "  ".join(f"{n.split('_')[0]} {show(b)}" for n, b in v.items()))
    if l5:
        for k, v in res["C3_real_error_like_for_like"].items():
            if isinstance(v, dict):
                print(f"E9 {k:30s} C {show(v['C'])}  dC {show(v['delta_C_vs_L2'])}")
    print("C4", json.dumps(res["C4_short_ladder_audit"])[:700])


if __name__ == "__main__":
    main()
