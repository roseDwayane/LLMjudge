"""Layer E: the holistic score (L5) against the reference checklist (L4), head to head, per judge. POST HOC (asked
2026-11-10, after C1 was scored and after both scores had been read for all three judges); no rule, threshold or band
was registered for any reading here, nothing decides C1, no model is called. Everything is read from the caches the
registered scripts read.

  E1  concordance with the number of injected errors across reports (the registered index) and within one report,
      ties dropped and ties split half: each score, and the per-review difference L5 - L4 (same judge)
  E2  the same difference per kind of injected error (ladders cut at the first edit of another kind)
  E3  real-error pairs on the masked texts: pair share of L4 (the reduced checklist), of L5 on all four fields, on the
      criteria + numbers fields (what the reduced checklist can read) and on the conclusion + findings fields; the
      per-review differences L5 - L4
  E4  steadiness for scale: a single text's mean absolute shift under a certified rewording and a second run, and the
      mean fall at the first injected error, both in SD of the score's intact reports (from the registered tables)
-> heldout/posthoc/layer_e.json.  Run from the run dir: python code/posthoc_e.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_l35_score as l35  # noqa: E402
import heldout_score as hs  # noqa: E402
import posthoc_c as pc  # noqa: E402

H = "heldout"
JUDGES = ("opus", "astra", "argon")
# POSTHOC_SET=open (2026-11-19): the same readings for the five open-weight judges, written to a separate file so the
# three-judge file the manuscript reads is never rewritten
OPEN = os.environ.get("POSTHOC_SET") == "open"
if OPEN:
    from levels_table import OPEN_JUDGES as JUDGES  # noqa: E402
OUT = f"{H}/posthoc/layer_e{'_open' if OPEN else ''}.json"
FIELDS = ("conclusion", "criteria", "findings", "numbers")


def diff(per_a, per_b, key):
    common = [r for r in per_a if r in per_b and per_a[r][key] is not None and per_b[r][key] is not None]
    d = [per_a[r][key] - per_b[r][key] for r in common]
    return {"L5": hs.boot([per_a[r][key] for r in common]), "L4": hs.boot([per_b[r][key] for r in common]),
            "L5_minus_L4": hs.boot(d), "share_reviews_L5_above_L4": float(np.mean([x > 0 for x in d])) if d else None,
            "share_reviews_tied": float(np.mean([x == 0 for x in d])) if d else None, "reviews": len(common)}


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{H}/judge/map.json"))
    index = json.load(open(f"{H}/judge/tasks/index.json"))
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = sorted(held - no_ladder)
    S = json.load(open(f"{H}/scores_l12.json"))
    audit = json.load(open(f"{H}/ladder_audit.json"))
    LT = json.load(open(f"{H}/levels_table.json"))["rows"]
    IT = json.load(open(f"{H}/invariance_table.json"))["rows"]
    kinds = {(rep, k): ed.get("kind") for rep, a in audit["reports"].items() for k, ed in enumerate(a["edits"][:a["levels"]], start=1)}
    y = hs.e9_labels(held)

    def first_out(kd):
        return lambda rep: next((k - 1 for k in (1, 2, 3) if (rep, k) in kinds and kinds[(rep, k)] != kd), audit["reports"].get(rep, {}).get("levels", 0))

    res = {"post_hoc": "layer E. Post hoc, asked 2026-11-10 after C1 was scored and after L4 and L5 had been read for all three judges: "
                       "the holistic score against the reference checklist, same judge, same texts. No rule, threshold or band was "
                       "registered for these readings; they decide nothing. No model was called.",
           "intervals": "90 % bootstrap over reviews (heldout_score.boot, 10000 draws); a lower bound quoted alone is the 5 % quantile",
           "reviews_ladder": len(rids), "judges": {}}
    for j in JUDGES:
        hs.J_DIR = f"data/llm_cache/{j}/heldout_checklist_v2"
        J, models, problems = hs.judgements(index, idmap)
        CL = {k: hs.net(v) for k, v in J.items() if k[0] != "ref"}
        L5, M = pc.l35_scores("l5", j)
        L2 = {k: S["L2_specter_tokF1"][f"{k[0]}/{k[1]}/{k[2]}"] for k in CL if f"{k[0]}/{k[1]}/{k[2]}" in S["L2_specter_tokF1"]}
        out = {"checklist_judge_models": models, "texts_L4": len(CL), "texts_L5": len(L5), "problems_L4": len(problems)}

        # E1
        for name, within in (("E1_across_reports", False), ("E1_within_report", True)):
            a5, a4 = pc.per_review(L5, rids, within=within), pc.per_review(CL, rids, within=within)
            out[name] = {"ties_dropped": diff(a5, a4, "gamma"), "ties_split_half": diff(a5, a4, "tie_split"),
                         "tie_share_L5": float(np.mean([v["ties"] for v in a5.values()])), "tie_share_L4": float(np.mean([v["ties"] for v in a4.values()]))}

        # E2
        bk = {}
        for kd in sorted({v for v in kinds.values() if v}):
            p5 = hs.ladder_delta(L5, L2, rids, keep=first_out(kd)); p4 = hs.ladder_delta(CL, L2, rids, keep=first_out(kd))
            common = [r for r in p5 if r in p4]
            bk[kd] = {"L5_gain_vs_L2": hs.boot([p5[r]["delta"] for r in common]), "L4_gain_vs_L2": hs.boot([p4[r]["delta"] for r in common]),
                      "L5_minus_L4": hs.boot([p5[r]["tau_CL"] - p4[r]["tau_CL"] for r in common]), "reviews": len(common)}
        out["E2_per_edit_kind"] = bk

        # E3
        raw, _, _ = l35.outputs(j, "heldout_l5_v1", "scores")

        def field_mean(fields):
            o = {}
            for u, m in M.items():
                if m.get("kind") == "ref" or m.get("name") != "v0m" or u not in raw or not isinstance(raw[u].get("scores"), dict):
                    continue
                v = [raw[u]["scores"].get(f) for f in fields]
                if all(isinstance(x, (int, float)) for x in v):
                    o[(m["rid"], m["cfg"])] = (float(np.mean(v)) - 1) / 4
            return o
        L2m = {(k[0], k[1]): S["L2_specter_tokF1"][f"{k[0]}/{k[1]}/v0m"] for k in CL if k[2] == "v0m" and f"{k[0]}/{k[1]}/v0m" in S["L2_specter_tokF1"]}
        CLm = {(k[0], k[1]): s for k, s in CL.items() if k[2] == "v0m"}

        def shares(Xm):
            o = {}
            for rid in sorted(held):
                c, n = hs.concordance(Xm, y, rid)
                if np.isfinite(c):
                    o[rid] = c
            return o
        c4, c2 = shares(CLm), shares(L2m)
        e3 = {"L4_checklist_reduced": {"C": hs.boot([c4[r] for r in c4 if r in c2]), "delta_C_vs_L2": hs.boot([c4[r] - c2[r] for r in c4 if r in c2])}}
        for name, fields in (("L5_all_four_fields", FIELDS), ("L5_criteria_numbers_only", ("criteria", "numbers")),
                             ("L5_conclusion_findings_only", ("conclusion", "findings"))):
            c5 = shares(field_mean(fields))
            common = [r for r in c5 if r in c4 and r in c2]
            d = [c5[r] - c4[r] for r in common]
            e3[name] = {"C": hs.boot([c5[r] for r in common]), "delta_C_vs_L2": hs.boot([c5[r] - c2[r] for r in common]),
                        "L5_minus_L4": hs.boot(d), "share_reviews_L5_above_L4": float(np.mean([x > 0 for x in d])), "reviews": len(common)}
        out["E3_real_error_pairs"] = e3

        # E4 (from the registered tables: nothing recomputed)
        e4 = {}
        for lay, key in (("L4", f"L4_checklist_{j}"), ("L5", f"L5_holistic_{j}")):
            sd0 = LT[key]["sd"]["v0"]; fall1 = LT[key]["mean"]["v0"] - LT[key]["mean"]["v1"]
            rw, re_ = IT[key]["rewording"]["abs_per_text"], IT[key]["second_run"]["abs_per_text"]
            e4[lay] = {"sd_intact": sd0, "fall_one_edit": fall1, "fall_one_edit_in_sd": fall1 / sd0, "fall_three_edits_in_sd": LT[key]["drop_in_sd_v0"],
                       "abs_shift_rewording": rw, "abs_shift_rewording_in_sd": rw / sd0, "abs_shift_second_run": re_, "abs_shift_second_run_in_sd": re_ / sd0,
                       "fall_one_edit_over_abs_shift_rewording": fall1 / rw, "share_unchanged_rewording": IT[key]["rewording"]["share_unchanged"],
                       "source": "heldout/levels_table.json (full ladders) and heldout/invariance_table.json"}
        out["E4_steadiness_for_scale"] = e4
        res["judges"][j] = out

    json.dump(res, open(OUT, "w"), indent=1)
    sh = lambda b: f"{b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]" if b and b.get("lo") is not None else "n/a"  # noqa: E731
    for j, o in res["judges"].items():
        print(f"\n== {j}  ({o['texts_L4']} checklist texts, {o['texts_L5']} holistic texts)")
        for name in ("E1_across_reports", "E1_within_report"):
            for tie in ("ties_dropped", "ties_split_half"):
                d = o[name][tie]
                print(f" {name:18s} {tie:15s} L5 {sh(d['L5'])}  L4 {sh(d['L4'])}  L5-L4 {sh(d['L5_minus_L4'])}  L5>L4 in {d['share_reviews_L5_above_L4']:.2f} of {d['reviews']}")
        for kd, v in o["E2_per_edit_kind"].items():
            print(f" kind {kd:20s} L5 {sh(v['L5_gain_vs_L2'])}  L4 {sh(v['L4_gain_vs_L2'])}  L5-L4 {sh(v['L5_minus_L4'])}  ({v['reviews']})")
        for k, v in o["E3_real_error_pairs"].items():
            print(f" E9 {k:28s} C {sh(v['C'])}  vs L2 {sh(v['delta_C_vs_L2'])}" + (f"  L5-L4 {sh(v['L5_minus_L4'])}" if "L5_minus_L4" in v else ""))
        for lay, v in o["E4_steadiness_for_scale"].items():
            print(f" {lay}: one-edit fall {v['fall_one_edit_in_sd']:.3f} SD, three edits {v['fall_three_edits_in_sd']:.3f} SD, |shift| rewording {v['abs_shift_rewording_in_sd']:.3f} SD, "
                  f"second run {v['abs_shift_second_run_in_sd']:.3f} SD, fall/shift {v['fall_one_edit_over_abs_shift_rewording']:.2f}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
