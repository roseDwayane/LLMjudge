"""Post hoc layer G (asked 2026-11-13, after layers C-F were read; no model call, no rule registered, never deciding).

Two readings from the stored marks and ratings of the three judges:
  G1  the step readings of layer F split by ladder position: steps that add a report's FIRST edit (the earlier text is
      the intact report) against steps that add its second or third edit (the earlier text already carries an error);
      per kind, way of judging and judge: fall share, and its excess over the fall share of the certified rewordings.
  G2  the mean of the three judges' scores of a text (an ensemble), for the checklist and for the holistic score:
      concordance with the number of edits across reports and its gain over embedding similarity, the holistic-minus-
      checklist difference, the step readings by kind, the error-versus-rewording probability, and how far one text
      moves under a rewording and a second run against its fall at one edit; the single judges by the same computation.
Intervals: 90 %, reviews resampled (10000 draws). Writes heldout/posthoc/layer_g.json. Run from the run dir.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402
import posthoc_c as pc  # noqa: E402
import posthoc_f as pf  # noqa: E402

H = "heldout"
JUDGES = ("opus", "astra", "argon")
ENS = {"mean": JUDGES}   # ensemble name -> the judges it averages
# POSTHOC_SET=open (2026-11-19): the three judges plus the five open-weight judges, written to a separate file (the ensemble "mean" stays the three judges; "mean_open" = the five) so the
# three-judge file the manuscript reads is never rewritten
OPEN = os.environ.get("POSTHOC_SET") == "open"
if OPEN:
    from levels_table import OPEN_JUDGES  # noqa: E402
    JUDGES = JUDGES + OPEN_JUDGES
    ENS = {**ENS, "mean_open": OPEN_JUDGES}
OUT = f"heldout/posthoc/layer_g{'_open' if OPEN else ''}.json"
WAYS = ("L4", "L5")
pf.RNG = np.random.default_rng(20261113)


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{H}/judge/map.json"))
    index = json.load(open(f"{H}/judge/tasks/index.json"))
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = sorted(held - no_ladder)
    audit = json.load(open(f"{H}/ladder_audit.json"))
    cert = json.load(open(f"{H}/reword/certify_reword.json"))["items"]
    kinds = {(rep, k): ed.get("kind") for rep, a in audit["reports"].items() for k, ed in enumerate(a["edits"][:a["levels"]], start=1)}
    KINDS = sorted({v for v in kinds.values() if v})
    X = {}
    for j in JUDGES:
        hs.J_DIR = f"data/llm_cache/{j}/heldout_checklist_v2"
        J, _, _ = hs.judgements(index, idmap)
        X[("L4", j)] = {k: hs.net(v) for k, v in J.items() if k[0] != "ref"}
        X[("L5", j)] = pc.l35_scores("l5", j)[0]
    for w in WAYS:   # the ensemble: mean of its judges on the texts all of them scored
        for e, members in ENS.items():
            keys = set.intersection(*[set(X[(w, j)]) for j in members])
            X[(w, e)] = {k: float(np.mean([X[(w, j)][k] for j in members])) for k in keys}
    S = json.load(open(f"{H}/scores_l12.json"))["L2_specter_tokF1"]
    L2 = {}
    for key, v in S.items():
        r, c, n = key.split("/")
        L2[(int(r), c, n)] = v
    COLS = [(w, j) for w in WAYS for j in JUDGES + tuple(ENS)]
    reports = sorted({(k[0], k[1]) for k in X[("L4", "opus")] if k[0] in rids and k[2] == "v0"})

    steps, nulls_rw, nulls_re = [], [], []
    for rid, cfg in reports:
        lv = audit["reports"].get(f"{rid}/{cfg}", {}).get("levels", 0)
        for k in range(1, lv + 1):
            steps.append({"rid": rid, "cfg": cfg, "k": k, "kind": kinds.get((f"{rid}/{cfg}", k)),
                          "d": {c: (X[c][(rid, cfg, f"v{k}")] - X[c][(rid, cfg, f"v{k-1}")]) if (rid, cfg, f"v{k}") in X[c] and (rid, cfg, f"v{k-1}") in X[c] else None for c in COLS}})
        if cert.get(f"{rid}/{cfg}/rw_c2", {}).get("ok"):
            nulls_rw.append({"rid": rid, "cfg": cfg, "d": {c: (X[c][(rid, cfg, "rw_c2")] - X[c][(rid, cfg, "v0")]) if (rid, cfg, "rw_c2") in X[c] and (rid, cfg, "v0") in X[c] else None for c in COLS}})
        nulls_re.append({"rid": rid, "cfg": cfg, "d": {c: (X[c][(rid, cfg, "v0r")] - X[c][(rid, cfg, "v0")]) if (rid, cfg, "v0r") in X[c] and (rid, cfg, "v0") in X[c] else None for c in COLS}})

    def counts(rows, c, test=lambda d: d < 0):
        num, den = {}, {}
        for s in rows:
            d = s["d"][c]
            if d is None:
                continue
            den[s["rid"]] = den.get(s["rid"], 0) + 1
            num[s["rid"]] = num.get(s["rid"], 0) + int(test(d))
        return num, den

    def share(rows, c):
        return {**pf.cboot(*counts(rows, c)), "excess_over_rewording": pf.cboot_diff(*counts(rows, c), *counts(nulls_rw, c))} if rows else {"share": None, "n": 0}

    res = {"post_hoc": "layer G. Post hoc, asked 2026-11-13 after layers C-F were read: the step readings split by ladder position, and the mean of the "
                       "three judges' scores. No rule, threshold or margin registered; estimates beside the test, never deciding. No model called.",
           "intervals": "90 %, reviews resampled (10000 draws); shares pooled over reviews", "reviews": len(rids), "reports": len(reports), "steps": len(steps),
           "steps_first": sum(1 for s in steps if s["k"] == 1), "steps_later": sum(1 for s in steps if s["k"] > 1),
           "steps_by_kind_and_position": {kd: {"first": sum(1 for s in steps if s["kind"] == kd and s["k"] == 1), "later": sum(1 for s in steps if s["kind"] == kd and s["k"] > 1)} for kd in KINDS}}

    # G1 by ladder position (the single judges)
    g1 = {}
    for c in [(w, j) for w in WAYS for j in JUDGES]:
        o = {"rewording": pf.cboot(*counts(nulls_rw, c)), "per_kind": {}}
        for pos, test in (("first", lambda s: s["k"] == 1), ("later", lambda s: s["k"] > 1)):
            o[pos] = share([s for s in steps if test(s)], c)
        for kd in KINDS:
            o["per_kind"][kd] = {pos: share([s for s in steps if s["kind"] == kd and test(s)], c)
                                 for pos, test in (("first", lambda s: s["k"] == 1), ("later", lambda s: s["k"] > 1))}
        g1["/".join(c)] = o
    res["G1_by_ladder_position"] = g1

    # G2 the ensemble, and the single judges by the same computation
    per_l2 = pc.per_review(L2, rids)
    g2 = {}
    for w in WAYS:
        for j in JUDGES + tuple(ENS):
            c = (w, j)
            per = pc.per_review(X[c], rids)
            o = {"across_reports_ties_dropped": pc.summarise(per, per_l2, "gamma"), "across_reports_ties_split": pc.summarise(per, per_l2, "tie_split"),
                 "all_steps": share(steps, c), "rewording": pf.cboot(*counts(nulls_rw, c)), "second_run": pf.cboot(*counts(nulls_re, c)),
                 "per_kind": {kd: share([s for s in steps if s["kind"] == kd], c) for kd in KINDS}}

            def auc(err_rows):
                per_ = []
                for rid in rids:
                    e = [-s["d"][c] for s in err_rows if s["rid"] == rid and s["d"][c] is not None]
                    n = [-s["d"][c] for s in nulls_rw if s["rid"] == rid and s["d"][c] is not None]
                    if e and n:
                        per_.append(float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in e for y in n])))
                return hs.boot(per_)
            o["prob_error_step_falls_more_than_rewording_step"] = {"first_step": auc([s for s in steps if s["k"] == 1]), "all_steps": auc(steps),
                                                                   "per_kind": {kd: auc([s for s in steps if s["kind"] == kd]) for kd in KINDS}}
            v0 = np.array([X[c][(r, g, "v0")] for r, g in reports if (r, g, "v0") in X[c]])
            f1 = [-s["d"][c] for s in steps if s["k"] == 1 and s["d"][c] is not None]
            rw = [abs(s["d"][c]) for s in nulls_rw if s["d"][c] is not None]
            re_ = [abs(s["d"][c]) for s in nulls_re if s["d"][c] is not None]
            sd0 = float(v0.std(ddof=1))
            o["one_text"] = {"sd_intact": sd0, "fall_first_edit": float(np.mean(f1)), "abs_shift_rewording": float(np.mean(rw)), "abs_shift_second_run": float(np.mean(re_)),
                             "fall_first_edit_in_sd": float(np.mean(f1)) / sd0, "abs_shift_rewording_in_sd": float(np.mean(rw)) / sd0,
                             "abs_shift_second_run_in_sd": float(np.mean(re_)) / sd0, "fall_first_edit_over_abs_shift_rewording": float(np.mean(f1) / np.mean(rw)),
                             "share_unchanged_rewording": float(np.mean([x == 0 for x in rw])), "n_first_steps": len(f1), "n_rewordings": len(rw)}
            g2["/".join(c)] = o
    for e in ENS:
        pa, pb = pc.per_review(X[("L5", e)], rids), pc.per_review(X[("L4", e)], rids)
        for key in ("gamma", "tie_split"):
            common = [r for r in pa if r in pb and pa[r][key] is not None and pb[r][key] is not None]
            g2[f"L5_{e}_minus_L4_{e}/{key}"] = {**hs.boot([pa[r][key] - pb[r][key] for r in common]), "share_reviews_L5_above": float(np.mean([pa[r][key] > pb[r][key] for r in common]))}
    res["G2_ensemble_of_three_judges"] = g2
    json.dump(res, open(OUT, "w"), indent=1)

    def sh(o):
        return "   -  " if o.get("share") is None else f"{o['share']:.2f} (n={o['n']}) ex {o['excess_over_rewording']['diff']:+.2f} [{o['excess_over_rewording']['lo']:+.2f},{o['excess_over_rewording']['hi']:+.2f}]"
    print("G1 fall share, first step | later steps")
    for k, v in g1.items():
        print(f" {k}: first {sh(v['first'])} | later {sh(v['later'])} | reword {v['rewording']['share']:.2f}")
        for kd in KINDS:
            print(f"    {kd:20s} first {sh(v['per_kind'][kd]['first'])} | later {sh(v['per_kind'][kd]['later'])}")
    print("G2")
    for k, v in g2.items():
        if "one_text" not in v:
            print(f" {k}: {v['mean']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] above {v['share_reviews_L5_above']:.2f}"); continue
        a, t = v["across_reports_ties_dropped"], v["one_text"]
        print(f" {k}: tau {a['tau']['mean']:.3f} gain {a['delta_vs_L2']['mean']:.3f} [{a['delta_vs_L2']['lo']:.3f},{a['delta_vs_L2']['hi']:.3f}] split {v['across_reports_ties_split']['delta_vs_L2']['mean']:.3f} | "
              f"fall1 {t['fall_first_edit']:.3f} rw {t['abs_shift_rewording']:.3f} re {t['abs_shift_second_run']:.3f} ratio {t['fall_first_edit_over_abs_shift_rewording']:.2f} unchanged {t['share_unchanged_rewording']:.2f} | "
              f"rw fall {v['rewording']['share']:.2f} re fall {v['second_run']['share']:.2f} | auc first {v['prob_error_step_falls_more_than_rewording_step']['first_step']['mean']:.2f} all {v['prob_error_step_falls_more_than_rewording_step']['all_steps']['mean']:.2f}")
        print("      " + "  ".join(f"{kd[:8]} {v['per_kind'][kd]['excess_over_rewording']['diff']:+.2f}[{v['per_kind'][kd]['excess_over_rewording']['lo']:+.2f},{v['per_kind'][kd]['excess_over_rewording']['hi']:+.2f}] auc {v['prob_error_step_falls_more_than_rewording_step']['per_kind'][kd]['mean']:.2f}" for kd in KINDS))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
