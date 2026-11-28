"""One table of the readings already computed for every judge (2026-11-19, post hoc, beside; no model called, nothing
recomputed): the three frontier judges (opus, astra, argon) and the five open-weight judges (code/ollama_judge.py).
Sources: heldout/results_c1_<judge>.json (C1 readings of the checklist), heldout/posthoc/layer_g_open.json (G2: gain over
L2, one-text steadiness, error-vs-rewording probability, per way), heldout/posthoc/layer_f_open.json (F1 agreement with
Opus, F5 kind profile). -> heldout/posthoc/open_judges_summary.json + printed table.  usage: python code/open_judges_summary.py
"""
import json

H = "heldout"
JUDGES = ("opus", "astra", "argon", "gemma4_e4b", "qwen35_9b", "gemma4_12b", "qwen38_27b", "gemma4_31b")
G = json.load(open(f"{H}/posthoc/layer_g_open.json"))["G2_ensemble_of_three_judges"]
F = json.load(open(f"{H}/posthoc/layer_f_open.json"))
out = {"note": "post hoc, beside; read from the files named in code/open_judges_summary.py", "judges": {}}
for j in JUDGES + ("mean", "mean_open"):
    o = {}
    if j in JUDGES:
        r = json.load(open(f"{H}/results_c1{'' if j == 'opus' else '_' + j}.json"))
        o["C1_checklist"] = {"verdict": r["C1"]["verdict"], "E7": r["C1"]["E7"], "E6": r["C1"]["E6"], "E9": r["C1"]["E9"],
                             "E7_delta_tau": r["E7_ladder"]["delta_tau"], "E6_D_rw": r["E6_invariance"]["D_rw"], "E6_D_re": r["E6_invariance"]["D_re"],
                             "E9_delta_C": r["E9_real_errors"]["delta_C"]}
    for w in ("L4", "L5"):
        g = G[f"{w}/{j}"]; t = g["one_text"]
        o[w] = {"gain_vs_L2": g["across_reports_ties_dropped"]["delta_vs_L2"], "tau": g["across_reports_ties_dropped"]["tau"]["mean"],
                "tie_share": g["across_reports_ties_dropped"]["tie_share"],
                "fall_first_edit_in_sd": t["fall_first_edit_in_sd"], "abs_shift_rewording_in_sd": t["abs_shift_rewording_in_sd"],
                "abs_shift_second_run_in_sd": t["abs_shift_second_run_in_sd"], "fall_over_rewording_shift": t["fall_first_edit_over_abs_shift_rewording"],
                "share_unchanged_rewording": t["share_unchanged_rewording"],
                "p_error_falls_more_than_rewording": g["prob_error_step_falls_more_than_rewording_step"]["all_steps"],
                "excess_fall_per_kind": {kd: v["excess_over_rewording"]["diff"] for kd, v in g["per_kind"].items()}}
        if j in JUDGES and j != "opus":
            o[w]["rank_corr_with_opus_original_reports"] = F["F1_agreement_on_scores"][f"{w}:opus-{j}"]["rank_corr_original_reports"]
        if j in JUDGES:
            o[w]["kind_profile_rank_corr_with_opus"] = None if j == "opus" else F["F5_kind_profile"][w].get("rank_corr_between_judges", {}).get(f"opus-{j}")
    out["judges"][j] = o
json.dump(out, open(f"{H}/posthoc/open_judges_summary.json", "w"), indent=1)

ci = lambda b: f"{b['mean']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}]"  # noqa: E731
for w in ("L4", "L5"):
    print(f"\n{w}  judge         gain vs L2 (tau)          fall1/SD  |rw|/SD  |2nd|/SD  fall1/|rw|  P(err>rw)  rho w/ Opus  kind-prof rho")
    for j, o in out["judges"].items():
        x = o[w]; rc = x.get("rank_corr_with_opus_original_reports"); kp = x.get("kind_profile_rank_corr_with_opus")
        print(f"    {j:12s} {ci(x['gain_vs_L2']):28s} {x['fall_first_edit_in_sd']:7.3f} {x['abs_shift_rewording_in_sd']:8.3f} {x['abs_shift_second_run_in_sd']:8.3f} "
              f"{x['fall_over_rewording_shift']:9.2f} {x['p_error_falls_more_than_rewording']['mean']:9.2f}  {('%.2f' % rc['mean']) if rc else '  - ':>9s}  {('%.2f' % kp) if kp is not None else '  - ':>9s}")
print("\nC1 (checklist, registered rules read for each judge)")
for j, o in out["judges"].items():
    if "C1_checklist" in o:
        c = o["C1_checklist"]
        print(f"    {j:12s} {c['verdict']:10s} E7 {c['E7']:5s} {ci(c['E7_delta_tau'])}  E6 {c['E6']:5s} D_rw {ci(c['E6_D_rw'])} D_re {ci(c['E6_D_re'])}  E9 {c['E9']:9s} dC {ci(c['E9_delta_C'])}")
print(f"\n-> {H}/posthoc/open_judges_summary.json")
