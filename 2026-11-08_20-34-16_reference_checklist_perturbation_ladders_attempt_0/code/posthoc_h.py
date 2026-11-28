"""Post hoc layer H (asked 2026-11-19 by the person after the internal review of the draft; core round 2). Stage 2,
exploratory: no model call, no rule registered, nothing here decides the registered claim. Everything is computed from
the stored marks and ratings of the eight judges (opus, astra, argon and the five open-weight judges), with the loaders
of posthoc_f.py / posthoc_g.py and the same seeded resampling (whole reviews, 10000 draws, 90 % intervals).

What layers E / F / G already hold for the eight judges is READ from layer_e.json, layer_e_open.json, layer_f_open.json
and layer_g_open.json and marked with its source (so one quantity has one interval); only what is missing is computed.

  H1  the matched reading as primary baseline: a report with its first error (v1) against the rewording of the same
      passage (rw_c2) - lower / same / higher / lower minus higher, per judge x format x type and over all types; on
      arbitrable and on other first edits for changed numbers and omitted findings; the same for the mean score of the
      eight judges, of the three commercial judges and of the five open-weight judges
  H2  margin reading, margin 0.05 (set after the results were seen): beyond / below / unresolved + excludes_zero for
      every judge x format x type and both baselines (matched, pooled), the arbitrable subsets, counts over judges
  H3  the checklist without the conflict weight (items stated / K): pooled and matched excess by type, rank correlation
      of the seven-type profile with the same judge's net checklist, whether the two leading types are the same
  H4  the overall fall share and its excess over a rewording under the applied mix, equal weights and the draw weights
  H5  standardised effect by type: mean signed fall at an error step / SD of the signed shifts under rewording
  H6  the changed numbers the reference can arbitrate: number items against other items; one seeded example of a
      changed number the reference cannot arbitrate, printed in full
  H7  the eight judges together: kappa over 28 pairs, firmness of the two leading types, profile rank correlations,
      "at least one judge fell", and the mean of the eight judges' scores
  H8  the registered rule read for every judge's checklist (only the Opus row decides)
  H9  table material (first against later edits, reduced holistic score on real-error pairs, arbitrable subsets)
-> heldout/posthoc/layer_h.json.  Run from the run dir: python code/posthoc_h.py
"""
import glob
import itertools
import json
import random
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402
import posthoc_c as pc  # noqa: E402
import posthoc_f as pf  # noqa: E402
from levels_table import OPEN_JUDGES  # noqa: E402

H = "heldout"
P = f"{H}/posthoc"
OUT = f"{P}/layer_h.json"
COMM = ("opus", "astra", "argon")
JUDGES = COMM + tuple(OPEN_JUDGES)
ENS = {"mean_all8": JUDGES, "mean_commercial3": COMM, "mean_open5": tuple(OPEN_JUDGES)}
WAYS = ("L4", "L5")
MARGIN = 0.05
SEED = 20261119
NB = pf.NB
pf.RNG = np.random.default_rng(SEED)
hs.RNG = np.random.default_rng(SEED + 1)
SRC_F, SRC_G, SRC_E, SRC_EO = f"{P}/layer_f_open.json", f"{P}/layer_g_open.json", f"{P}/layer_e.json", f"{P}/layer_e_open.json"


def by_review(rows, val):
    """rows -> (review -> sum of val(row), review -> count); rows whose value is None are left out."""
    s, n = {}, {}
    for r in rows:
        v = val(r)
        if v is None:
            continue
        s[r["rid"]] = s.get(r["rid"], 0.0) + v
        n[r["rid"]] = n.get(r["rid"], 0) + 1
    return s, n


def mean_boot(rows, val):
    """pooled mean of val over rows, reviews resampled."""
    s, n = by_review(rows, val)
    r = sorted(n)
    if not r:
        return {"mean": None, "n": 0}
    a, b = np.array([s[x] for x in r]), np.array([n[x] for x in r], float)
    idx = pf.RNG.integers(0, len(r), (NB, len(r)))
    v = a[idx].sum(1) / b[idx].sum(1)
    return {"mean": float(a.sum() / b.sum()), "lo": float(np.quantile(v, 0.05)), "hi": float(np.quantile(v, 0.95)), "n": int(b.sum()), "reviews": len(r)}


def ratio_boot(rows1, val1, rows2, val2):
    """pooled mean of val1 over rows1 divided by pooled mean of val2 over rows2, reviews resampled together."""
    s1, n1 = by_review(rows1, val1)
    s2, n2 = by_review(rows2, val2)
    r = sorted(set(n1) | set(n2))
    A = [np.array([m.get(x, 0) for x in r], float) for m in (s1, n1, s2, n2)]
    if A[1].sum() == 0 or A[3].sum() == 0 or A[2].sum() == 0:
        return {"ratio": None}
    idx = pf.RNG.integers(0, len(r), (NB, len(r)))
    t = [a[idx].sum(1) for a in A]
    ok = (t[1] > 0) & (t[3] > 0) & (t[2] != 0)
    v = np.where(ok, (t[0] / np.where(t[1] > 0, t[1], 1)) / np.where(ok, t[2] / np.where(t[3] > 0, t[3], 1), 1), np.nan)
    return {"ratio": float((A[0].sum() / A[1].sum()) / (A[2].sum() / A[3].sum())), "lo": float(np.nanquantile(v, 0.05)), "hi": float(np.nanquantile(v, 0.95)),
            "n_numerator": int(A[1].sum()), "n_denominator": int(A[3].sum())}


def effect_boot(rows, val, nulls, nval):
    """mean of val over rows divided by the SD (ddof 1) of nval over nulls; reviews resampled together."""
    s1, n1 = by_review(rows, val)
    s2, n2 = by_review(nulls, nval)
    q2, _ = by_review(nulls, lambda x: None if nval(x) is None else nval(x) ** 2)
    r = sorted(set(n1) | set(n2))
    A = [np.array([m.get(x, 0) for x in r], float) for m in (s1, n1, s2, q2, n2)]
    if A[1].sum() == 0 or A[4].sum() < 2:
        return {"effect": None, "n": int(A[1].sum())}

    def sd(sx, sq, n):
        var = (sq - sx ** 2 / np.where(n > 0, n, 1)) / np.where(n > 1, n - 1, 1)
        return np.sqrt(np.where(var > 0, var, np.nan))
    idx = pf.RNG.integers(0, len(r), (NB, len(r)))
    t = [a[idx].sum(1) for a in A]
    ok = (t[1] > 0) & (t[4] > 1)
    v = np.where(ok, (t[0] / np.where(t[1] > 0, t[1], 1)) / sd(t[2], t[3], t[4]), np.nan)
    sd0 = float(sd(A[2].sum(), A[3].sum(), A[4].sum()))
    m = float(A[0].sum() / A[1].sum())
    return {"effect": m / sd0, "lo": float(np.nanquantile(v, 0.05)), "hi": float(np.nanquantile(v, 0.95)), "mean_fall": m, "sd_rewording_shift": sd0,
            "n": int(A[1].sum()), "n_rewordings": int(A[4].sum())}


def cls(b, key="diff"):
    """the margin reading of one interval."""
    if b is None or b.get(key) is None or b.get("lo") is None:
        return {"class": None, "excludes_zero": None}
    c = "beyond" if b["lo"] >= MARGIN else "below" if b["hi"] < MARGIN else "unresolved"
    return {"class": c, "excludes_zero": bool(b["lo"] > 0)}


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{H}/judge/map.json"))
    index = json.load(open(f"{H}/judge/tasks/index.json"))
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = sorted(held - no_ladder)
    audit = json.load(open(f"{H}/ladder_audit.json"))
    cert = json.load(open(f"{H}/reword/certify_reword.json"))["items"]
    plan = json.load(open(f"{H}/edit_plan.json"))
    kinds = {(rep, k): ed.get("kind") for rep, a in audit["reports"].items() for k, ed in enumerate(a["edits"][:a["levels"]], start=1)}
    KINDS = sorted({v for v in kinds.values() if v})
    FE, FO, GO, EE, EO = (json.load(open(f)) for f in (f"{P}/layer_f.json", SRC_F, SRC_G, SRC_E, SRC_EO))

    # the frozen edit classification matched to the applied edits (as heldout_score.py and posthoc_f.py do), with the items hit
    ecls, edit_log, hits, edit_rec = hs.edit_classes(), {}, {}, {}
    for f in sorted(glob.glob(f"{hs.ED_DIR}/review_*.jsonl")):
        for o in hs.jsonl(f):
            if o.get("report"):
                edit_log[o["report"]] = o.get("edits", [])
    item_kind = {}
    for f in sorted(glob.glob(f"{H}/checklists/*.json")):
        o = json.load(open(f))
        for it in o["items"]:
            item_kind[(int(o["review_id"]), it["item"])] = it.get("kind")
    for rep, a in audit["reports"].items():
        whats = [e.get("what") for e in edit_log.get(rep, [])]
        for k, ed in enumerate(a["edits"][:a["levels"]], start=1):
            i = whats.index(ed["what"]) + 1 if ed["what"] in whats else None
            hits[(rep, k)] = ecls.get(f"{rep}#{i}", []) if i else []
            edit_rec[(rep, k)] = (i, edit_log[rep][i - 1]) if i else (None, None)

    X, NS = {}, {}
    for j in JUDGES:
        hs.J_DIR = f"data/llm_cache/{j}/heldout_checklist_v2"
        J, _, _ = hs.judgements(index, idmap)
        X[("L4", j)] = {k: hs.net(v) for k, v in J.items() if k[0] != "ref"}
        NS[j] = {k: sum(x == "S" for x in v.values()) / len(v) for k, v in J.items() if k[0] != "ref" and v}
        X[("L5", j)] = pc.l35_scores("l5", j)[0]
    ens_check = {}
    for w in WAYS:   # ensembles: the mean of the members' scores on the texts all of them scored, rounded at 1e-12 so that equal means compare equal
        for e, members in ENS.items():
            keys = set.intersection(*[set(X[(w, j)]) for j in members])
            raw = {k: float(np.mean([X[(w, j)][k] for j in members])) for k in keys}
            X[(w, e)] = {k: round(v, 12) for k, v in raw.items()}
            ens_check[f"{w}/{e}"] = {"texts": len(keys), "raw": raw}
    S = json.load(open(f"{H}/scores_l12.json"))["L2_specter_tokF1"]
    L2 = {}
    for key, v in S.items():
        r, c, n = key.split("/")
        L2[(int(r), c, n)] = v
    COLS = [(w, j) for w in WAYS for j in JUDGES + tuple(ENS)]
    SINGLE = [(w, j) for w in WAYS for j in JUDGES]
    for j in JUDGES:
        X[("L4ns", j)] = NS[j]
    NSC = [("L4ns", j) for j in JUDGES]
    ALLC = COLS + NSC
    reports = sorted({(k[0], k[1]) for k in X[("L4", "opus")] if k[0] in rids and k[2] == "v0"})

    def delta(c, a, b):
        return (X[c][a] - X[c][b]) if a in X[c] and b in X[c] else None

    steps, nulls_rw, nulls_re, pairs = [], [], [], []
    for rid, cfg in reports:
        rep = f"{rid}/{cfg}"
        lv = audit["reports"].get(rep, {}).get("levels", 0)
        for k in range(1, lv + 1):
            h = hits.get((rep, k), [])
            steps.append({"rid": rid, "cfg": cfg, "k": k, "kind": kinds.get((rep, k)), "arb": bool(h),
                          "num_item": any(item_kind.get((rid, it)) == "number" for it, _ in h),
                          "d": {c: delta(c, (rid, cfg, f"v{k}"), (rid, cfg, f"v{k-1}")) for c in ALLC}})
        if cert.get(f"{rep}/rw_c2", {}).get("ok"):
            nulls_rw.append({"rid": rid, "cfg": cfg, "d": {c: delta(c, (rid, cfg, "rw_c2"), (rid, cfg, "v0")) for c in ALLC}})
            if lv >= 1:
                h = hits.get((rep, 1), [])
                pairs.append({"rid": rid, "cfg": cfg, "kind": kinds.get((rep, 1)), "arb": bool(h),
                              "num_item": any(item_kind.get((rid, it)) == "number" for it, _ in h),
                              "d": {c: delta(c, (rid, cfg, "v1"), (rid, cfg, "rw_c2")) for c in ALLC}})
        nulls_re.append({"rid": rid, "cfg": cfg, "d": {c: delta(c, (rid, cfg, "v0r"), (rid, cfg, "v0")) for c in ALLC}})
    first = [s for s in steps if s["k"] == 1]
    fall, tie, rise = (lambda d: d < 0), (lambda d: d == 0), (lambda d: d > 0)

    def counts(rows, c, test=fall):
        num, den = {}, {}
        for s in rows:
            d = s["d"][c]
            if d is None:
                continue
            den[s["rid"]] = den.get(s["rid"], 0) + 1
            num[s["rid"]] = num.get(s["rid"], 0) + int(test(d))
        return num, den

    def nn(rows, c):
        return sum(1 for s in rows if s["d"][c] is not None)

    def pooled(rows, c):
        """fall share at these steps and its excess over the fall share of the certified rewordings."""
        if not nn(rows, c):
            return {"n": 0, "falls": None, "excess": {"diff": None}}
        return {"n": nn(rows, c), "falls": pf.cboot(*counts(rows, c)), "excess": pf.cboot_diff(*counts(rows, c), *counts(nulls_rw, c))}

    def matched(rows, c):
        """first error against the rewording of the same passage: lower / same / higher / lower minus higher."""
        if not nn(rows, c):
            return {"n": 0, "lower": None, "same": None, "higher": None, "lower_minus_higher": {"diff": None}}
        return {"n": nn(rows, c), "lower": pf.cboot(*counts(rows, c, fall)), "same": pf.cboot(*counts(rows, c, tie)), "higher": pf.cboot(*counts(rows, c, rise)),
                "lower_minus_higher": pf.cboot_diff(*counts(rows, c, fall), *counts(rows, c, rise))}

    res = {"post_hoc": "layer H. Stage 2, exploratory, post hoc: asked 2026-11-19 after the internal review of the draft (core round 2), after C1 was scored and after "
                       "layers C-G and the open-weight judges had been read. No rule or threshold was registered for any reading here; the margin of H2 was set after "
                       "the results were seen. Nothing decides the registered claim. No model was called.",
           "intervals": f"90 % intervals, whole reviews resampled ({NB} draws, seed {SEED}), counts pooled; means over reviews by heldout_score.boot. A block marked "
                        "'source' is read from the named result file, with that file's interval; everything else is computed here.",
           "judges": list(JUDGES), "ensembles": {e: list(m) for e, m in ENS.items()},
           "ensemble_note": "an ensemble score is the mean of its members' scores of a text, on the texts all members scored, rounded at 1e-12 so that equal means compare equal",
           "reviews_ladder": len(rids), "reports": len(reports), "steps": len(steps), "first_steps": len(first), "rewordings_certified": len(nulls_rw),
           "second_runs": len(nulls_re), "matched_pairs": len(pairs),
           "matched_pairs_by_type": {kd: sum(p["kind"] == kd for p in pairs) for kd in KINDS},
           "steps_by_type": {kd: sum(s["kind"] == kd for s in steps) for kd in KINDS},
           "first_steps_by_type": {kd: sum(s["kind"] == kd for s in first) for kd in KINDS}}

    # checks against the stored files (the loaders must reproduce layer_f_open's point values)
    chk = {"pooled_excess_points_equal_layer_f_open": True, "matched_points_equal_layer_f_open": True}
    for w, j in SINGLE:
        for kd in KINDS:
            a = FO["F2_one_step"][f"{w}/{j}"]["per_kind"][kd]["falls_minus_rewording_falls"]["diff"]
            n1, d1 = counts([s for s in steps if s["kind"] == kd], (w, j)); n2, d2 = counts(nulls_rw, (w, j))
            if abs(a - (sum(n1.values()) / sum(d1.values()) - sum(n2.values()) / sum(d2.values()))) > 1e-12:
                chk["pooled_excess_points_equal_layer_f_open"] = False
            a = FO["F3_one_report_at_a_time"][f"{w}/{j}"]["corrupted_vs_reworded_same_report"]["per_kind_lower_minus_higher"][kd]["diff"]
            rows = [p for p in pairs if p["kind"] == kd]
            n1, d1 = counts(rows, (w, j), fall); n2, _ = counts(rows, (w, j), rise)
            if abs(a - (sum(n1.values()) - sum(n2.values())) / sum(d1.values())) > 1e-12:
                chk["matched_points_equal_layer_f_open"] = False
    # how many step / pair / rewording comparisons of an ensemble change sign when its mean is not rounded
    for key, o in ens_check.items():
        w, e = key.split("/")
        raw, n_diff, n_all = o.pop("raw"), 0, 0
        for rows, a_, b_ in ((steps, None, None), (nulls_rw, "rw_c2", "v0"), (pairs, "v1", "rw_c2")):
            for s in rows:
                ka, kb = ((s["rid"], s["cfg"], f"v{s['k']}"), (s["rid"], s["cfg"], f"v{s['k']-1}")) if a_ is None else ((s["rid"], s["cfg"], a_), (s["rid"], s["cfg"], b_))
                if ka in raw and kb in raw:
                    n_all += 1
                    n_diff += int(np.sign(raw[ka] - raw[kb]) != np.sign(X[(w, e)][ka] - X[(w, e)][kb]))
        o.update(comparisons=n_all, sign_changed_by_rounding=n_diff)
        g_name = {"mean_commercial3": "mean", "mean_open5": "mean_open"}.get(e)
        if g_name:   # layer G holds the same ensemble without the rounding: how far do its fall shares move?
            g = GO["G2_ensemble_of_three_judges"][f"{w}/{g_name}"]
            share = lambda rows: float(np.mean([s["d"][(w, e)] < 0 for s in rows if s["d"][(w, e)] is not None]))   # noqa: E731
            rw_here = share(nulls_rw)
            ex_here = {kd: share([s for s in steps if s["kind"] == kd]) - rw_here for kd in KINDS}
            o["against_layer_g_unrounded"] = {"layer_g_key": f"{SRC_G} > G2_ensemble_of_three_judges > {w}/{g_name}",
                                              "rewording_fall_share": {"layer_g": g["rewording"]["share"], "here": rw_here},
                                              "all_steps_fall_share": {"layer_g": g["all_steps"]["share"], "here": share(steps)},
                                              "excess_by_type_max_abs_difference": float(max(abs(g["per_kind"][kd]["excess_over_rewording"]["diff"] - ex_here[kd]) for kd in KINDS)),
                                              "excess_changed_number": {"layer_g": g["per_kind"]["number_changed"]["excess_over_rewording"]["diff"], "here": ex_here["number_changed"]}}
    chk["ensembles"] = ens_check
    res["checks"] = chk

    # ---------- H1 the matched reading
    h1 = {"definition": "a report with its first error (v1) against the certified rewording of the same passage of the same report (rw_c2): share of pairs in which "
                        "the text with the error scores lower / the same / higher, and lower minus higher. Pairs: reports with a certified rewording and a first edit.",
          "source_note": f"single judges: lower, higher and lower_minus_higher (all types and by type) and 'same' over all types are read from {SRC_F} > "
                         "F3_one_report_at_a_time > corrupted_vs_reworded_same_report; 'same' by type, the arbitrable / other subsets and the three ensembles are computed here",
          "cells": {}}
    for c in COLS:
        w, j = c
        o = {"all_types": None, "by_type": {}, "subsets": {}}
        if j in JUDGES:
            cv = FO["F3_one_report_at_a_time"][f"{w}/{j}"]["corrupted_vs_reworded_same_report"]
            o["all_types"] = {"n": cv["lower"]["n"], "lower": cv["lower"], "same": cv["same"], "higher": cv["higher"], "lower_minus_higher": cv["lower_minus_higher"], "source": SRC_F}
            for kd in KINDS:
                rows = [p for p in pairs if p["kind"] == kd]
                o["by_type"][kd] = {"n": cv["per_kind_lower_minus_higher"][kd]["n"], "lower": cv["per_kind_lower"][kd], "same": pf.cboot(*counts(rows, c, tie)),
                                    "higher": cv["per_kind_higher"][kd], "lower_minus_higher": {k: cv["per_kind_lower_minus_higher"][kd][k] for k in ("diff", "lo", "hi")},
                                    "source": SRC_F, "computed_here": ["same"]}
        else:
            o["all_types"] = matched(pairs, c)
            for kd in KINDS:
                o["by_type"][kd] = matched([p for p in pairs if p["kind"] == kd], c)
        for kd in ("number_changed", "finding_omitted"):
            o["subsets"][kd] = {name: matched([p for p in pairs if p["kind"] == kd and p["arb"] == sel], c) for name, sel in (("arbitrable", True), ("other", False))}
        h1["cells"][f"{w}/{j}"] = o
    h1["first_edits_by_type_and_arbitrable"] = {kd: {"arbitrable": sum(p["kind"] == kd and p["arb"] for p in pairs), "other": sum(p["kind"] == kd and not p["arb"] for p in pairs)} for kd in KINDS}
    res["H1_matched_first_error_vs_rewording"] = h1

    # the pooled reading for the ensembles and the changed-number subsets (needed by H2, H6, H7)
    def pooled_src(w, j, kd):
        b = FO["F2_one_step"][f"{w}/{j}"]["per_kind"][kd]
        return {"n": b["falls"]["n"], "falls": b["falls"], "excess": b["falls_minus_rewording_falls"], "source": SRC_F}

    def pooled_arb_src(w, j, kd, name="arbitrable"):
        b = FO["F6_arbitrable_by_the_reference"]["scores"][f"{w}/{j}"][name]["per_kind"][kd]
        return {"n": b["falls"]["n"], "falls": b["falls"], "excess": b["falls_minus_rewording_falls"], "source": SRC_F}

    # ---------- H2 the margin reading
    h2 = {"margin": MARGIN, "margin_set": "2026-11-19, after the results were seen (the person's decision D-margin); not registered",
          "rule": "beyond: lo >= margin; below: hi < margin; unresolved: the 90 % interval contains the margin; excludes_zero: lo > 0",
          "baselines": {"matched": "H1: share lower minus share higher, first error against the rewording of the same passage",
                        "pooled": f"fall share at all steps of the type minus the fall share of the certified rewordings ({SRC_F} > F2_one_step > per_kind > falls_minus_rewording_falls)",
                        "pooled_arbitrable": f"the same on the steps the reference can arbitrate ({SRC_F} > F6_arbitrable_by_the_reference): 176 changed numbers, 564 omitted findings",
                        "matched_arbitrable": "H1 subsets: the first edits of the type that the reference can arbitrate"},
          "cells": {}, "arbitrable_subsets": {}, "ensembles": {}}
    for w, j in SINGLE:
        o, oa = {}, {}
        for kd in KINDS:
            m = h1["cells"][f"{w}/{j}"]["by_type"][kd]; p = pooled_src(w, j, kd)
            o[kd] = {"matched": {"n": m["n"], **m["lower_minus_higher"], **cls(m["lower_minus_higher"])},
                     "pooled": {"n": p["n"], **p["excess"], **cls(p["excess"])}}
        for kd in ("number_changed", "finding_omitted"):
            m = h1["cells"][f"{w}/{j}"]["subsets"][kd]["arbitrable"]; p = pooled_arb_src(w, j, kd)
            oa[kd] = {"matched": {"n": m["n"], **m["lower_minus_higher"], **cls(m["lower_minus_higher"])},
                      "pooled": {"n": p["n"], **p["excess"], **cls(p["excess"])}}
        h2["cells"][f"{w}/{j}"] = o
        h2["arbitrable_subsets"][f"{w}/{j}"] = oa
    ens_pooled = {}
    for w in WAYS:
        for e in ENS:
            c = (w, e)
            ens_pooled[c] = {kd: pooled([s for s in steps if s["kind"] == kd], c) for kd in KINDS}
            h2["ensembles"][f"{w}/{e}"] = {kd: {"matched": {"n": h1["cells"][f"{w}/{e}"]["by_type"][kd]["n"], **h1["cells"][f"{w}/{e}"]["by_type"][kd]["lower_minus_higher"],
                                                            **cls(h1["cells"][f"{w}/{e}"]["by_type"][kd]["lower_minus_higher"])},
                                                "pooled": {"n": ens_pooled[c][kd]["n"], **ens_pooled[c][kd]["excess"], **cls(ens_pooled[c][kd]["excess"])}} for kd in KINDS}

    def tally(block, kds):
        out = {}
        for w in WAYS:
            out[w] = {}
            for base in ("matched", "pooled"):
                out[w][base] = {}
                for kd in kds:
                    cl = [block[f"{w}/{j}"][kd][base] for j in JUDGES]
                    out[w][base][kd] = {"beyond": sum(x["class"] == "beyond" for x in cl), "unresolved": sum(x["class"] == "unresolved" for x in cl),
                                        "below": sum(x["class"] == "below" for x in cl), "excludes_zero": sum(bool(x["excludes_zero"]) for x in cl),
                                        "judges": {j: x["class"] for j, x in zip(JUDGES, cl)}}
        return out
    h2["counts_over_eight_judges"] = tally(h2["cells"], KINDS)
    h2["counts_over_eight_judges_arbitrable_subsets"] = tally(h2["arbitrable_subsets"], ("number_changed", "finding_omitted"))
    # the three commercial judges also have intervals in the three-judge file the manuscript prints (other draws): where would the class differ?
    dis = []
    for w in WAYS:
        for j in COMM:
            for kd in KINDS:
                a = cls(FE["F2_one_step"][f"{w}/{j}"]["per_kind"][kd]["falls_minus_rewording_falls"])
                b = h2["cells"][f"{w}/{j}"][kd]["pooled"]
                if (a["class"], a["excludes_zero"]) != (b["class"], b["excludes_zero"]):
                    dis.append({"cell": f"{w}/{j}/{kd}", "baseline": "pooled", "layer_f": a, "layer_f_open": {"class": b["class"], "excludes_zero": b["excludes_zero"]}})
                a = cls(FE["F3_one_report_at_a_time"][f"{w}/{j}"]["corrupted_vs_reworded_same_report"]["per_kind_lower_minus_higher"][kd])
                b = h2["cells"][f"{w}/{j}"][kd]["matched"]
                if (a["class"], a["excludes_zero"]) != (b["class"], b["excludes_zero"]):
                    dis.append({"cell": f"{w}/{j}/{kd}", "baseline": "matched", "layer_f": a, "layer_f_open": {"class": b["class"], "excludes_zero": b["excludes_zero"]}})
            for kd in ("number_changed", "finding_omitted"):
                a = cls(FE["F6_arbitrable_by_the_reference"]["scores"][f"{w}/{j}"]["arbitrable"]["per_kind"][kd]["falls_minus_rewording_falls"])
                b = h2["arbitrable_subsets"][f"{w}/{j}"][kd]["pooled"]
                if (a["class"], a["excludes_zero"]) != (b["class"], b["excludes_zero"]):
                    dis.append({"cell": f"{w}/{j}/{kd}/arbitrable", "baseline": "pooled", "layer_f": a, "layer_f_open": {"class": b["class"], "excludes_zero": b["excludes_zero"]}})
    h2["class_differs_under_the_three_judge_file_intervals"] = {"note": "layer_f.json (three judges, the file the manuscript prints) and layer_f_open.json (eight judges) hold the same "
                                                                        "point values with intervals from different resampling draws; cells whose margin class or excludes_zero would differ", "cells": dis}
    res["H2_margin_reading"] = h2

    # ---------- H3 the checklist without the conflict weight
    h3 = {"definition": "checklist_ns = (number of items marked stated) / K: a contradicted item counts like an absent one. The net checklist of the paper is (stated - contradicted) / K.",
          "judges": {}}
    for j in JUDGES:
        c, cn = ("L4ns", j), ("L4", j)
        o = {"rewording_fall_share": pf.cboot(*counts(nulls_rw, c)), "rewording_fall_share_net": FO["F2_one_step"][f"L4/{j}"]["rewording"]["falls"]["share"],
             "all_steps": pooled(steps, c), "all_steps_excess_net": FO["F2_one_step"][f"L4/{j}"]["all_steps_falls_minus_rewording_falls"]["diff"],
             "pooled": {}, "matched": {}}
        for kd in KINDS:
            o["pooled"][kd] = {**pooled([s for s in steps if s["kind"] == kd], c), "excess_net": FO["F2_one_step"][f"L4/{j}"]["per_kind"][kd]["falls_minus_rewording_falls"]["diff"]}
            m = matched([p for p in pairs if p["kind"] == kd], c)
            o["matched"][kd] = {"n": m["n"], "lower_minus_higher": m["lower_minus_higher"],
                                "lower_minus_higher_net": FO["F3_one_report_at_a_time"][f"L4/{j}"]["corrupted_vs_reworded_same_report"]["per_kind_lower_minus_higher"][kd]["diff"]}
        prof = {"pooled": ([o["pooled"][kd]["excess"]["diff"] for kd in KINDS], [o["pooled"][kd]["excess_net"] for kd in KINDS]),
                "matched": ([o["matched"][kd]["lower_minus_higher"]["diff"] for kd in KINDS], [o["matched"][kd]["lower_minus_higher_net"] for kd in KINDS])}
        o["rank_corr_with_net_profile"], o["two_largest"] = {}, {}
        for base, (a, b) in prof.items():
            o["rank_corr_with_net_profile"][base] = float(spearmanr(a, b).correlation)
            ta, tb = sorted(sorted(KINDS, key=lambda kd: -a[KINDS.index(kd)])[:2]), sorted(sorted(KINDS, key=lambda kd: -b[KINDS.index(kd)])[:2])
            o["two_largest"][base] = {"without_conflict_weight": ta, "net": tb, "same": ta == tb,
                                      "order_without_conflict_weight": sorted(KINDS, key=lambda kd: -a[KINDS.index(kd)]), "order_net": sorted(KINDS, key=lambda kd: -b[KINDS.index(kd)])}
        # how often the two scores disagree on whether a step is a fall
        both = [(s["d"][c] < 0, s["d"][cn] < 0) for s in steps if s["d"][c] is not None and s["d"][cn] is not None]
        o["steps_where_fall_differs_from_net"] = {"n": len(both), "share": float(np.mean([a != b for a, b in both])), "fall_only_net": int(sum(b and not a for a, b in both)),
                                                  "fall_only_without_conflict_weight": int(sum(a and not b for a, b in both))}
        h3["judges"][j] = o
    h3["summary"] = {base: {"two_largest_same_in_n_judges": sum(h3["judges"][j]["two_largest"][base]["same"] for j in JUDGES),
                            "two_largest_are_reversed_conclusion_and_flipped_criterion_in_n_judges": sum(h3["judges"][j]["two_largest"][base]["without_conflict_weight"] == ["criteria_flipped", "direction_reversed"] for j in JUDGES),
                            "rank_corr_min": min(h3["judges"][j]["rank_corr_with_net_profile"][base] for j in JUDGES),
                            "rank_corr_max": max(h3["judges"][j]["rank_corr_with_net_profile"][base] for j in JUDGES),
                            "rank_corr": {j: h3["judges"][j]["rank_corr_with_net_profile"][base] for j in JUDGES}} for base in ("pooled", "matched")}
    res["H3_checklist_without_conflict_weight"] = h3

    # ---------- H4 draw weights
    applied = {kd: sum(s["kind"] == kd for s in steps) / len(steps) for kd in KINDS}
    WTS = {"equal_weight": {kd: 1 / len(KINDS) for kd in KINDS}, "draw_weights": {kd: plan["weights"][kd] / sum(plan["weights"][k] for k in KINDS) for kd in KINDS}}
    rr = sorted({s["rid"] for s in steps}); ri = {r: i for i, r in enumerate(rr)}
    idx4 = pf.RNG.integers(0, len(rr), (NB, len(rr)))   # the same draws for every judge, format and weighting

    def kind_arrays(c, rows=steps, test=fall):
        num, den = np.zeros((len(rr), len(KINDS))), np.zeros((len(rr), len(KINDS)))
        for s in rows:
            d = s["d"][c]
            if d is not None and s["kind"] in KINDS and s["rid"] in ri:
                den[ri[s["rid"]], KINDS.index(s["kind"])] += 1
                num[ri[s["rid"]], KINDS.index(s["kind"])] += test(d)
        return num, den

    def rw_arrays(c):
        rn, rd = np.zeros(len(rr)), np.zeros(len(rr))
        for s in nulls_rw:
            d = s["d"][c]
            if d is not None and s["rid"] in ri:
                rd[ri[s["rid"]]] += 1
                rn[ri[s["rid"]]] += d < 0
        return rn, rd
    h4 = {"definition": "overall fall share = sum over the seven types of weight x fall share of the type (all steps); excess = that minus the fall share of the certified rewordings",
          "weights": {"applied_mix": applied, **WTS, "draw_weights_source": f"{H}/edit_plan.json 'weights' (Table S8 of the supplement), renormalised over the seven types"},
          "note": f"applied_mix is the pooled share over all steps, read from {SRC_F} > F2_one_step > all_steps / all_steps_falls_minus_rewording_falls; equal_weight and draw_weights are computed here "
                  "(the same resampling draws for every judge, format and weighting; a draw in which a type has no step is left out)", "cells": {}}
    for c in SINGLE:
        w, j = c
        b = FO["F2_one_step"][f"{w}/{j}"]
        o = {"applied_mix": {"fall_share": b["all_steps"]["falls"], "excess": b["all_steps_falls_minus_rewording_falls"], "source": SRC_F},
             "rewording_fall_share": b["rewording"]["falls"]}
        num, den = kind_arrays(c); rn, rd = rw_arrays(c)
        D = den[idx4].sum(1)
        sk = num[idx4].sum(1) / np.where(D > 0, D, np.nan)            # (NB, kinds)
        rw = rn[idx4].sum(1) / rd[idx4].sum(1)
        pk, prw = num.sum(0) / den.sum(0), rn.sum() / rd.sum()
        for name, wt in WTS.items():
            wv = np.array([wt[kd] for kd in KINDS])
            v = (sk * wv).sum(1)
            o[name] = {"fall_share": {"share": float((pk * wv).sum()), "lo": float(np.nanquantile(v, 0.05)), "hi": float(np.nanquantile(v, 0.95)), "n": int(den.sum())},
                       "excess": {"diff": float((pk * wv).sum() - prw), "lo": float(np.nanquantile(v - rw, 0.05)), "hi": float(np.nanquantile(v - rw, 0.95))},
                       "draws_used": int(np.isfinite(v).sum())}
        h4["cells"][f"{w}/{j}"] = o
    res["H4_draw_weights"] = h4

    # ---------- H5 standardised effect by type
    h5 = {"definition": "mean signed fall at an error step (score before the edit minus score after it) divided by the SD (ddof 1) of the signed shifts under the certified "
                        "rewordings (score of the original minus score of its rewording); numerator and denominator resampled together",
          "cells": {}}
    for c in COLS:
        o = {"rewording": {"sd_signed_shift": float(np.std([-s["d"][c] for s in nulls_rw if s["d"][c] is not None], ddof=1)),
                           "mean_signed_shift": float(np.mean([-s["d"][c] for s in nulls_rw if s["d"][c] is not None])), "n": nn(nulls_rw, c)}}
        for name, rows in (("all_steps", steps), ("first_edits", first)):
            f_ = lambda s: None if s["d"][c] is None else -s["d"][c]   # noqa: E731
            o[name] = {"all_types": effect_boot(rows, f_, nulls_rw, f_), "by_type": {kd: effect_boot([s for s in rows if s["kind"] == kd], f_, nulls_rw, f_) for kd in KINDS}}
        h5["cells"]["/".join(c)] = o
    res["H5_standardised_effect"] = h5

    # ---------- H6 changed numbers the reference can arbitrate
    num_steps = [s for s in steps if s["kind"] == "number_changed"]
    arb_num = [s for s in num_steps if s["arb"]]

    def item_kinds_hit(s):
        return sorted({item_kind.get((s["rid"], it)) or "not in the checklist" for it, _ in hits[(f"{s['rid']}/{s['cfg']}", s["k"])]})
    combo = {}
    for s in arb_num:
        key = "+".join(item_kinds_hit(s))
        combo[key] = combo.get(key, 0) + 1
    eff = {"X": 0, "N": 0}
    for s in arb_num:
        for it, e in hits[(f"{s['rid']}/{s['cfg']}", s["k"])]:
            if item_kind.get((s["rid"], it)) == "number":
                eff[e] += 1
    h6 = {"definition": "arbitrable = the frozen edit classification (Sonnet, before any text was judged) names at least one item of the review's checklist that the edit "
                        "contradicts (X) or removes (N). A number item is a checklist item of kind 'number' (Q items).",
          "changed_number_steps": len(num_steps), "arbitrable": len(arb_num), "not_arbitrable": len(num_steps) - len(arb_num),
          "arbitrable_hits_a_number_item": sum(s["num_item"] for s in arb_num), "arbitrable_hits_only_other_items": sum(not s["num_item"] for s in arb_num),
          "arbitrable_by_kinds_of_item_hit": dict(sorted(combo.items())), "number_items_hit_by_effect": {"contradicted_X": eff["X"], "removed_N": eff["N"]},
          "first_edits": {"changed_number_pairs": sum(p["kind"] == "number_changed" for p in pairs),
                          "arbitrable": sum(p["kind"] == "number_changed" and p["arb"] for p in pairs),
                          "hits_a_number_item": sum(p["kind"] == "number_changed" and p["num_item"] for p in pairs),
                          "hits_only_other_items": sum(p["kind"] == "number_changed" and p["arb"] and not p["num_item"] for p in pairs)},
          "cells": {}}
    for c in COLS:
        w, j = c
        o = {}
        for name, sel in (("hits_a_number_item", lambda s: s["num_item"]), ("hits_only_other_items", lambda s: s["arb"] and not s["num_item"])):
            o[name] = {"pooled": pooled([s for s in num_steps if sel(s)], c),
                       "matched": {k: v for k, v in matched([p for p in pairs if p["kind"] == "number_changed" and sel(p)], c).items() if k in ("n", "lower", "higher", "lower_minus_higher")}}
        if j in JUDGES:
            o["all_arbitrable_pooled"] = pooled_arb_src(w, j, "number_changed")
            o["not_arbitrable_pooled"] = pooled_arb_src(w, j, "number_changed", "other")
        else:
            o["all_arbitrable_pooled"] = pooled(arb_num, c)
            o["not_arbitrable_pooled"] = pooled([s for s in num_steps if not s["arb"]], c)
        h6["cells"][f"{w}/{j}"] = o
    # one example of a changed number the reference cannot arbitrate: ONE seeded draw, printed in full
    pool = sorted((s["rid"], s["cfg"], s["k"]) for s in num_steps if not s["arb"] and edit_rec[(f"{s['rid']}/{s['cfg']}", s["k"])][0] is not None)
    rid, cfg, k = random.Random(SEED).choice(pool)
    i, ed = edit_rec[(f"{rid}/{cfg}", k)]
    ref = json.load(open(f"{H}/refs/{rid}.json"))
    cl = json.load(open(f"{H}/checklists/{rid}.json"))["items"]
    st = next(s for s in steps if (s["rid"], s["cfg"], s["k"]) == (rid, cfg, k))
    h6["example_not_arbitrable"] = {
        "how_chosen": f"one draw with random.Random({SEED}).choice from the {len(pool)} changed-number steps that the edit classification gives no checklist item "
                      f"(sorted by review, report, ladder position); of the {len(num_steps) - len(arb_num)} such steps, {len(num_steps) - len(arb_num) - len(pool)} have no matching edit-log entry. No second draw was made.",
        "review": rid, "report": f"{rid}/{cfg}", "ladder_position": k, "edit_number_in_the_edit_log": i, "type": ed.get("kind"), "what_the_edit_writer_logged": ed.get("what"),
        "replacements_old_to_new": [{"old": r.get("old"), "new": r.get("new")} for r in ed.get("replacements", [])],
        "edit_classification_items": hits[(f"{rid}/{cfg}", k)],
        "edit_classification_record": f"{hs.EC_DIR}/review_{rid}.jsonl, edit {rid}/{cfg}#{i}",
        "reference": {"review_question": ref.get("Research_Question"), "text_every_score_reads": ref.get("text"),
                      "checklist_number_items": [{"item": c_["item"], "quantity": c_.get("quantity"), "value": c_.get("value"), "source": c_.get("source")} for c_ in cl if c_.get("kind") == "number"],
                      "checklist_other_items": [{"item": c_["item"], "kind": c_.get("kind"), "text": c_.get("text")} for c_ in cl if c_.get("kind") != "number"]},
        "score_change_at_this_step": {f"{w}/{j}": st["d"][(w, j)] for w, j in SINGLE},
        "judges_whose_score_fell": {w: [j for j in JUDGES if st["d"][(w, j)] is not None and st["d"][(w, j)] < 0] for w in WAYS},
        "note": "what the reference holds for this finding is for a person to read off 'text_every_score_reads' and the number items; nothing here was judged by a model for this file"}
    res["H6_arbitrable_changed_numbers"] = h6

    # ---------- H7 the eight judges together
    PAIRS = [f"{a}-{b}" for a, b in itertools.combinations(JUDGES, 2)]

    def summ(d, key):
        v = {p: d[p][key] if isinstance(d[p], dict) else d[p] for p in PAIRS}
        lo_p, hi_p = min(v, key=v.get), max(v, key=v.get)
        within = lambda grp: [v[f"{a}-{b}"] for a, b in itertools.combinations(JUDGES, 2) if a in grp and b in grp]   # noqa: E731
        across = [v[f"{a}-{b}"] for a, b in itertools.combinations(JUDGES, 2) if (a in COMM) != (b in COMM)]
        return {"n_pairs": len(v), "min": v[lo_p], "min_pair": lo_p, "max": v[hi_p], "max_pair": hi_p, "median": float(np.median(list(v.values()))), "mean": float(np.mean(list(v.values()))),
                "mean_within_commercial3": float(np.mean(within(COMM))), "mean_within_open5": float(np.mean(within(OPEN_JUDGES))), "mean_commercial_with_open": float(np.mean(across))}
    h7 = {"kappa_on_falls": {}, "two_largest_firmness": {}, "profile_rank_corr": {}, "at_least_one_judge_fell_changed_numbers": {}, "mean_of_eight": {}}
    for w in WAYS:
        F4 = FO["F4_agreement_on_steps"][w]
        h7["kappa_on_falls"][w] = {name: {"summary": summ(F4[name], "kappa"), "pairs": {p: {k: F4[name][p][k] for k in ("kappa", "lo", "hi", "n")} for p in PAIRS},
                                          "all_judges_fall": F4[name]["all_judges_fall"], "none_falls": F4[name]["none_falls"], "at_least_one_falls": F4[name]["at_least_one_falls"],
                                          "source": f"{SRC_F} > F4_agreement_on_steps > {w} > {name}"} for name in ("first_step", "rewording")}
        kn = F4["kind:number_changed"]
        h7["at_least_one_judge_fell_changed_numbers"][w] = {"changed_number_steps": kn["at_least_one_falls"], "rewordings": F4["rewording"]["at_least_one_falls"],
                                                             "difference": kn["at_least_one_falls_minus_rewording"], "all_judges_fall_changed_number": kn["all_judges_fall"],
                                                             "none_falls_changed_number": kn["none_falls"], "source": f"{SRC_F} > F4_agreement_on_steps > {w} > kind:number_changed / rewording"}
        # firmness of the two leading types: pooled from layer F, matched computed here (the same draws for every judge)
        F5 = FO["F5_kind_profile"][w]
        top2 = [KINDS.index("direction_reversed"), KINDS.index("criteria_flipped")]
        E = {}
        for j in JUDGES:
            lo_, den = kind_arrays((w, j), rows=pairs, test=fall); hi_, _ = kind_arrays((w, j), rows=pairs, test=rise)
            D = den[idx4].sum(1)
            E[j] = (lo_[idx4].sum(1) - hi_[idx4].sum(1)) / np.where(D > 0, D, np.nan)
        ok = ~np.any([np.isnan(E[j]).any(1) for j in JUDGES], axis=0)
        t2 = {j: np.isin(np.argsort(-E[j][ok], axis=1)[:, :2], top2).all(1) for j in JUDGES}
        grp = lambda g: float(np.all([t2[j] for j in g], axis=0).mean())   # noqa: E731
        h7["two_largest_firmness"][w] = {
            "statement": "reversed conclusion and flipped criterion are the two types with the largest excess",
            "pooled": {"share_of_draws_under_all_eight": F5["firmness"]["share_of_draws"]["reversed_conclusions_and_flipped_criteria_are_the_two_largest_under_all_judges"],
                       "per_judge": {j: F5["firmness"]["per_judge_share_of_draws"][j]["two_largest_are_reversed_conclusions_and_flipped_criteria"] for j in JUDGES},
                       "draws_used": F5["firmness"]["draws_used"], "source": f"{SRC_F} > F5_kind_profile > {w} > firmness"},
            "matched": {"share_of_draws_under_all_eight": grp(JUDGES), "share_of_draws_under_commercial3": grp(COMM), "share_of_draws_under_open5": grp(OPEN_JUDGES),
                        "per_judge": {j: float(t2[j].mean()) for j in JUDGES}, "draws_used": int(ok.sum()),
                        "note": "lower minus higher by type of the first edit (18 reversed conclusions among the pairs); a draw in which a type has no pair is left out"}}
        # in the three-judge file the pooled statement for the three commercial judges
        h7["two_largest_firmness"][w]["pooled"]["share_of_draws_under_commercial3_three_judge_file"] = FE["F5_kind_profile"][w]["firmness"]["share_of_draws"]["reversed_conclusions_and_flipped_criteria_are_the_two_largest_under_all_three"]
        # point order per judge
        mp = {j: [h1["cells"][f"{w}/{j}"]["by_type"][kd]["lower_minus_higher"]["diff"] for kd in KINDS] for j in JUDGES}
        pp = {j: F5["falls_minus_rewording_falls"][j] for j in JUDGES}
        h7["two_largest_firmness"][w]["point_two_largest"] = {base: {j: sorted(sorted(KINDS, key=lambda kd: -prof[j][KINDS.index(kd)])[:2]) for j in JUDGES} for base, prof in (("pooled", pp), ("matched", mp))}
        rc_m = {f"{a}-{b}": float(spearmanr(mp[a], mp[b]).correlation) for a, b in itertools.combinations(JUDGES, 2)}
        h7["profile_rank_corr"][w] = {"pooled": {"summary": summ(F5["rank_corr_between_judges"], None), "pairs": F5["firmness"]["rank_corr_between_judges"],
                                                 "source": f"{SRC_F} > F5_kind_profile > {w} > rank_corr_between_judges, firmness"},
                                      "matched": {"summary": summ(rc_m, None), "pairs": rc_m, "note": "seven types, point values; descriptive"}}
    # the mean of the eight judges' scores (and, by the same computation here, the other two ensembles)
    per_l2 = pc.per_review(L2, rids)
    for w in WAYS:
        for e in ENS:
            c = (w, e)
            per = pc.per_review(X[c], rids)
            neg = lambda s: None if s["d"][c] is None else -s["d"][c]         # noqa: E731
            ab = lambda s: None if s["d"][c] is None else abs(s["d"][c])      # noqa: E731
            v0 = np.array([X[c][(r, g, "v0")] for r, g in reports if (r, g, "v0") in X[c]])

            def auc(err_rows):
                per_ = []
                for rid_ in rids:
                    e_ = [-s["d"][c] for s in err_rows if s["rid"] == rid_ and s["d"][c] is not None]
                    n_ = [-s["d"][c] for s in nulls_rw if s["rid"] == rid_ and s["d"][c] is not None]
                    if e_ and n_:
                        per_.append(float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in e_ for y in n_])))
                return hs.boot(per_)
            best = max(JUDGES, key=lambda j: GO["G2_ensemble_of_three_judges"][f"{w}/{j}"]["across_reports_ties_dropped"]["tau"]["mean"])
            o = {"members": list(ENS[e]), "texts": len(X[c]),
                 "abs_shift_rewording": mean_boot(nulls_rw, ab), "abs_shift_second_run": mean_boot(nulls_re, ab), "fall_first_edit": mean_boot(first, neg),
                 "fall_first_edit_over_abs_shift_rewording": ratio_boot(first, neg, nulls_rw, ab),
                 "sd_intact": float(v0.std(ddof=1)), "share_unchanged_rewording": float(np.mean([s["d"][c] == 0 for s in nulls_rw if s["d"][c] is not None])),
                 "rewording_fall_share": pf.cboot(*counts(nulls_rw, c)), "second_run_fall_share": pf.cboot(*counts(nulls_re, c)),
                 "all_steps": pooled(steps, c), "first_steps": pooled(first, c), "pooled_by_type": ens_pooled[c],
                 "discrimination_probability": {"first_step": auc(first), "all_steps": auc(steps), "by_type": {kd: auc([s for s in steps if s["kind"] == kd]) for kd in KINDS}},
                 "concordance_ties_dropped": pc.summarise(per, per_l2, "gamma"), "concordance_ties_split": pc.summarise(per, per_l2, "tie_split"),
                 "single_judges_for_comparison": {"source": f"{SRC_G} > G2_ensemble_of_three_judges > {w}/<judge>",
                                                  "abs_shift_rewording": {j: GO["G2_ensemble_of_three_judges"][f"{w}/{j}"]["one_text"]["abs_shift_rewording"] for j in JUDGES},
                                                  "fall_first_edit_over_abs_shift_rewording": {j: GO["G2_ensemble_of_three_judges"][f"{w}/{j}"]["one_text"]["fall_first_edit_over_abs_shift_rewording"] for j in JUDGES},
                                                  "tau": {j: GO["G2_ensemble_of_three_judges"][f"{w}/{j}"]["across_reports_ties_dropped"]["tau"]["mean"] for j in JUDGES},
                                                  "best_single_judge_tau": {"judge": best, "tau": GO["G2_ensemble_of_three_judges"][f"{w}/{best}"]["across_reports_ties_dropped"]["tau"]["mean"]}}}
            if e == "mean_all8":
                h7["mean_of_eight"][w] = o
            else:
                h7.setdefault("other_ensembles_same_computation", {})[f"{w}/{e}"] = {k: o[k] for k in ("members", "abs_shift_rewording", "fall_first_edit", "fall_first_edit_over_abs_shift_rewording",
                                                                                                       "share_unchanged_rewording", "discrimination_probability", "concordance_ties_dropped")}
    h7["other_ensembles_note"] = (f"layer G ({SRC_G}) holds 'mean' (= mean_commercial3) and 'mean_open' (= mean_open5) without rounding the mean; the values here are recomputed with the "
                                  "rounding of this file (see checks > ensembles) and carry intervals for the shift and the ratio")
    res["H7_eight_judges_together"] = h7

    # ---------- H8 the registered rule read for every judge's checklist
    SUMM = json.load(open(f"{P}/open_judges_summary.json"))["judges"]
    h8 = {"note": "the frozen rule of heldout_score.py read on each judge's checklist marks. Only the Opus row decides the registered claim (EV3); every other row is exploratory, beside.",
          "rule": {"E7": "met when the lower bound of the gain over embedding similarity >= 0.10; refuted when the upper bound < 0.10",
                   "E6": "met when both 90 % intervals (rewording, second run) lie in [-0.02, 0.02]; refuted when the rewording interval lies outside",
                   "E9": "met when the lower bound of the difference from embedding similarity > 0; refuted when the upper bound <= 0",
                   "E5": "gate: the oracle's concordance lower bound >= 0.10"},
          "rows": {}, "matches_open_judges_summary": True}
    for j in JUDGES:
        f = f"{H}/results_c1{'' if j == 'opus' else '_' + j}.json"
        r = json.load(open(f))
        b = lambda x: {k: x[k] for k in ("mean", "lo", "hi", "n")}   # noqa: E731
        row = {"file": f, "decides_the_claim": j == "opus", "judge_models": r["judge_models"], "judged": r["judged"], "n_problems": r["n_problems"],
               "verdict": r["C1"]["verdict"], "E5_gate_passes": r["C1"]["E5"], "E5_oracle_tau": b(r["E5_oracle"]["tau_x"]),
               "E7": {"outcome": r["C1"]["E7"], "delta_tau": b(r["E7_ladder"]["delta_tau"]), "tau_checklist": r["E7_ladder"]["tau_x_CL"]["mean"], "tau_L2": r["E7_ladder"]["tau_x_L2"]["mean"]},
               "E6": {"outcome": r["C1"]["E6"], "D_rw": b(r["E6_invariance"]["D_rw"]), "D_re": b(r["E6_invariance"]["D_re"]),
                      "abs_shift_rewording_per_text": r["E6_invariance"]["abs_shift_rewording_per_text"], "abs_shift_rerun_per_text": r["E6_invariance"]["abs_shift_rerun_per_text"]},
               "E9": {"outcome": r["C1"]["E9"], "delta_C": b(r["E9_real_errors"]["delta_C"]), "C_checklist": r["E9_real_errors"]["C_CL"]["mean"], "C_L2": r["E9_real_errors"]["C_L2"]["mean"],
                      "reviews_with_pairs": r["E9_real_errors"]["reviews_with_pairs"], "pairs": r["E9_real_errors"]["pairs"]}}
        s = SUMM[j]["C1_checklist"]
        if not (s["verdict"] == row["verdict"] and s["E7"] == row["E7"]["outcome"] and s["E6"] == row["E6"]["outcome"] and s["E9"] == row["E9"]["outcome"]
                and s["E7_delta_tau"] == r["E7_ladder"]["delta_tau"] and s["E6_D_rw"] == r["E6_invariance"]["D_rw"] and s["E6_D_re"] == r["E6_invariance"]["D_re"]
                and s["E9_delta_C"] == r["E9_real_errors"]["delta_C"]):
            h8["matches_open_judges_summary"] = False
        h8["rows"][j] = row
    h8["outcome_counts"] = {e: {o: sum(h8["rows"][j][e]["outcome"].startswith(o) for j in JUDGES) for o in ("met", "undecided", "refuted")} for e in ("E7", "E6", "E9")}
    h8["outcome_counts"]["E9"]["of_the_undecided_scope_check_only_because_E7_not_met"] = sum("scope check" in h8["rows"][j]["E9"]["outcome"] for j in JUDGES)
    h8["verdict_counts"] = {v: sum(h8["rows"][j]["verdict"] == v for j in JUDGES) for v in sorted({h8["rows"][j]["verdict"] for j in JUDGES})}
    res["H8_registered_rule_per_judge"] = h8

    # ---------- H9 table material (read from the stored files)
    G1 = GO["G1_by_ladder_position"]

    def pos(o):
        return {"n": o.get("n", 0), "fall_share": o.get("share"), "excess": o.get("excess_over_rewording")}
    h9 = {"table_S4_first_against_later_edits": {"source": f"{SRC_G} > G1_by_ladder_position", "steps_by_type_and_position": GO["steps_by_kind_and_position"],
                                                 "rows": {f"{w}/{j}": {"all_types": {p_: pos(G1[f"{w}/{j}"][p_]) for p_ in ("first", "later")}, "rewording_fall_share": G1[f"{w}/{j}"]["rewording"],
                                                                       "by_type": {kd: {p_: pos(G1[f"{w}/{j}"]["per_kind"][kd][p_]) for p_ in ("first", "later")} for kd in KINDS}} for w, j in SINGLE}},
          "table_S2_real_error_pairs_reduced_holistic": {"source": f"{SRC_E} > judges (opus, astra, argon) and {SRC_EO} > judges (the five open-weight judges) > E3_real_error_pairs",
                                                         "definition": "share of a review's (right, wrong) pairs in which the right report scores higher on the masked texts, ties half, mean over reviews; "
                                                                       "reduced holistic = mean of the criteria and numbers ratings; reduced checklist = criterion and number items",
                                                         "rows": {}},
          "arbitrable_subsets_pooled_excess": {"source": f"{SRC_F} > F6_arbitrable_by_the_reference", "steps_by_type": FO["F6_arbitrable_by_the_reference"]["steps_by_kind"], "rows": {}}}
    for j in JUDGES:
        e3 = (EE if j in COMM else EO)["judges"][j]["E3_real_error_pairs"]
        b = lambda x: {k: x[k] for k in ("mean", "lo", "hi", "n")}   # noqa: E731
        h9["table_S2_real_error_pairs_reduced_holistic"]["rows"][j] = {
            "reduced_checklist": {"C": b(e3["L4_checklist_reduced"]["C"]), "minus_L2": b(e3["L4_checklist_reduced"]["delta_C_vs_L2"])},
            "holistic_all_four_fields": {"C": b(e3["L5_all_four_fields"]["C"]), "minus_L2": b(e3["L5_all_four_fields"]["delta_C_vs_L2"]), "minus_reduced_checklist": b(e3["L5_all_four_fields"]["L5_minus_L4"])},
            "reduced_holistic_criteria_numbers": {"C": b(e3["L5_criteria_numbers_only"]["C"]), "minus_L2": b(e3["L5_criteria_numbers_only"]["delta_C_vs_L2"]),
                                                  "minus_reduced_checklist": b(e3["L5_criteria_numbers_only"]["L5_minus_L4"])},
            "holistic_conclusion_findings": {"C": b(e3["L5_conclusion_findings_only"]["C"]), "minus_L2": b(e3["L5_conclusion_findings_only"]["delta_C_vs_L2"]),
                                             "minus_reduced_checklist": b(e3["L5_conclusion_findings_only"]["L5_minus_L4"])}}
    for w, j in SINGLE:
        sc = FO["F6_arbitrable_by_the_reference"]["scores"][f"{w}/{j}"]
        h9["arbitrable_subsets_pooled_excess"]["rows"][f"{w}/{j}"] = {
            name: {"all_types": {"n": sc[name]["falls"]["n"], "fall_share": sc[name]["falls"]["share"], "excess": sc[name]["falls_minus_rewording_falls"]},
                   "by_type": {kd: {"n": sc[name]["per_kind"][kd]["falls"]["n"], "fall_share": sc[name]["per_kind"][kd]["falls"].get("share"), "excess": sc[name]["per_kind"][kd]["falls_minus_rewording_falls"]} for kd in KINDS}}
            for name in ("arbitrable", "other")}
    res["H9_table_material"] = h9

    json.dump(res, open(OUT, "w"), indent=1)

    # ---------- print
    AB = {"criteria_flipped": "crit", "direction_reversed": "dir", "finding_added": "add", "finding_negated": "neg", "finding_omitted": "omit", "magnitude_changed": "mag", "number_changed": "num"}
    d3 = lambda b, k="diff": "   n/a   " if not b or b.get(k) is None else f"{b[k]:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}]"   # noqa: E731
    print(f"{len(rids)} reviews, {len(reports)} reports, {len(steps)} steps ({len(first)} first), {len(nulls_rw)} certified rewordings, {len(pairs)} matched pairs")
    print("checks:", {k: v for k, v in chk.items() if k != "ensembles"}, {k: v["sign_changed_by_rounding"] for k, v in ens_check.items()})
    for w in ("L5", "L4"):
        print(f"\nH1 matched lower minus higher, {w}")
        for j in JUDGES + tuple(ENS):
            o = h1["cells"][f"{w}/{j}"]
            print(f" {j:17s} all {d3(o['all_types']['lower_minus_higher'])} | " + " ".join(f"{AB[kd]} {d3(o['by_type'][kd]['lower_minus_higher'])}" for kd in KINDS))
    print("\nH2 counts over eight judges (beyond / unresolved / below ; excludes zero)")
    for w in ("L5", "L4"):
        for base in ("matched", "pooled"):
            print(f" {w} {base:8s} " + "  ".join(f"{AB[kd]} {v['beyond']}/{v['unresolved']}/{v['below']};{v['excludes_zero']}" for kd, v in h2["counts_over_eight_judges"][w][base].items())
                  + "  | arbitrable: " + "  ".join(f"{AB[kd]} {v['beyond']}/{v['unresolved']}/{v['below']};{v['excludes_zero']}" for kd, v in h2["counts_over_eight_judges_arbitrable_subsets"][w][base].items()))
    print(" class differs under layer_f.json intervals:", [x["cell"] + "/" + x["baseline"] for x in dis])
    print("\nH3", json.dumps(h3["summary"]))
    print("\nH4 overall excess: applied | equal | draw")
    for k, v in h4["cells"].items():
        print(f" {k:16s} {d3(v['applied_mix']['excess'])} | {d3(v['equal_weight']['excess'])} | {d3(v['draw_weights']['excess'])}")
    print("\nH5 standardised effect, all steps (first edits)")
    for k, v in h5["cells"].items():
        print(f" {k:20s} " + " ".join(f"{AB[kd]} {v['all_steps']['by_type'][kd]['effect']:+.2f} ({v['first_edits']['by_type'][kd]['effect']:+.2f})" for kd in KINDS))
    print("\nH6", {k: v for k, v in h6.items() if k not in ("cells", "example_not_arbitrable", "definition")})
    for k, v in h6["cells"].items():
        print(f" {k:20s} number item: pooled {d3(v['hits_a_number_item']['pooled']['excess'])} matched {d3(v['hits_a_number_item']['matched']['lower_minus_higher'])} (n={v['hits_a_number_item']['matched']['n']})")
    ex = h6["example_not_arbitrable"]
    print(" example:", ex["report"], "position", ex["ladder_position"], "|", ex["what_the_edit_writer_logged"], "|", ex["replacements_old_to_new"])
    print("\nH7")
    for w in WAYS:
        for name in ("first_step", "rewording"):
            s = h7["kappa_on_falls"][w][name]["summary"]
            print(f" kappa {w} {name:10s} min {s['min']:.3f} ({s['min_pair']}) median {s['median']:.3f} max {s['max']:.3f} ({s['max_pair']})")
        t = h7["two_largest_firmness"][w]
        print(f" top two {w}: pooled all eight {t['pooled']['share_of_draws_under_all_eight']:.3f}, matched all eight {t['matched']['share_of_draws_under_all_eight']:.3f} (draws {t['matched']['draws_used']})")
        a = h7["at_least_one_judge_fell_changed_numbers"][w]
        print(f" any of eight fell {w}: changed number {a['changed_number_steps']['share']:.3f} rewording {a['rewordings']['share']:.3f} diff {d3(a['difference'])}")
        m = h7["mean_of_eight"][w]
        print(f" mean of eight {w}: |rw| {m['abs_shift_rewording']['mean']:.4f} fall1 {m['fall_first_edit']['mean']:.4f} ratio {d3(m['fall_first_edit_over_abs_shift_rewording'], 'ratio')} "
              f"P first {m['discrimination_probability']['first_step']['mean']:.3f} tau {m['concordance_ties_dropped']['tau']['mean']:.3f} gain {m['concordance_ties_dropped']['delta_vs_L2']['mean']:.3f}")
    print("\nH8", {j: (r["verdict"], r["E7"]["outcome"], r["E6"]["outcome"], r["E9"]["outcome"]) for j, r in h8["rows"].items()}, "matches summary:", h8["matches_open_judges_summary"])
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
