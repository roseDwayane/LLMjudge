"""Layer F: do the three judges agree with one another text by text, and do they catch and miss the same injected
errors? POST HOC (asked 2026-11-11, after C1 was scored and after layers C, D and E had been read for all three judges);
no rule, threshold or band was registered for any reading here, nothing decides C1, no model is called. Everything is
read from the caches the registered scripts read.

A step = one report's text with k injected errors set against the same report with k - 1; its kind is the kind of the
edit added at k. A null step = the original report set against its certified same-span rewording, or against its second
judging run. A score "falls" at a step when the later text scores strictly lower.

  F1  agreement on scores: per review, the Spearman rank correlation between two judges' scores of the review's
      original reports, and of all its ladder texts; per way of judging (L4 checklist, L5 holistic) and pair of judges
  F2  what one step does to a score: share of steps at which it falls / ties / rises, per judge and way of judging -
      the first step, all steps, per kind of edit; the same on the two null steps (a fall there is a false alarm);
      and the original against the text with one, two and three errors
  F3  one report at a time: (a) the corrupted text (one error) against the certified rewording of the same span of the
      same report - share of reports in which the corrupted text scores lower / the same / higher; (b) the probability
      that an error step of a review shows a larger fall than a rewording step of the same review (0.5 = cannot tell)
  F4  agreement between judges on the same step: both fall, Cohen's kappa, all three fall, none falls, at least one
      falls (also minus the same share at a rewording step) - first steps, all steps, per kind
  F5  the kinds as a profile: each judge's fall share per kind minus its false-alarm share, and the rank correlation of
      that profile between judges; how often, when reviews are resampled, the order statements hold (identical order, the
      two largest, the smallest)
  F6  can the reference arbitrate the edit? The frozen edit classification (heldout_score.edit_classes: the reference
      items an edit contradicts or removes; none = the reference cannot arbitrate it), matched to the applied edits as
      heldout_score.py does: the fall share and its excess over rewording (F2) on arbitrable and on other steps, overall and per kind
-> heldout/posthoc/layer_f.json.  Run from the run dir: python code/posthoc_f.py
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402
import posthoc_c as pc  # noqa: E402

H = "heldout"
JUDGES = ("opus", "astra", "argon")
# POSTHOC_SET=open (2026-11-19): the three judges plus the five open-weight judges, written to a separate file so the
# three-judge file the manuscript reads is never rewritten
OPEN = os.environ.get("POSTHOC_SET") == "open"
if OPEN:
    from levels_table import OPEN_JUDGES  # noqa: E402
    JUDGES = JUDGES + OPEN_JUDGES
ALL = "all_three" if len(JUDGES) == 3 else "all_judges"
OUT = f"heldout/posthoc/layer_f{'_open' if OPEN else ''}.json"
WAYS = ("L4", "L5")
RNG = np.random.default_rng(20261111)
NB = 10000


def cboot(num, den):
    """pooled share num/den with a 90 % interval from resampling reviews (num, den: review -> count)."""
    r = sorted(den)
    a, b = np.array([num.get(x, 0) for x in r], float), np.array([den[x] for x in r], float)
    if b.sum() == 0:
        return {"share": None, "n": 0, "reviews": 0}
    idx = RNG.integers(0, len(r), (NB, len(r)))
    d = b[idx].sum(1)
    v = np.where(d > 0, a[idx].sum(1) / np.where(d > 0, d, 1), np.nan)
    return {"share": float(a.sum() / b.sum()), "lo": float(np.nanquantile(v, 0.05)), "hi": float(np.nanquantile(v, 0.95)),
            "n": int(b.sum()), "reviews": int((b > 0).sum())}


def cboot_diff(num1, den1, num2, den2):
    """share1 - share2 (both pooled), reviews resampled together."""
    r = sorted(set(den1) | set(den2))
    A = [np.array([m.get(x, 0) for x in r], float) for m in (num1, den1, num2, den2)]
    if A[1].sum() == 0 or A[3].sum() == 0:
        return {"diff": None}
    idx = RNG.integers(0, len(r), (NB, len(r)))
    s = [a[idx].sum(1) for a in A]
    ok = (s[1] > 0) & (s[3] > 0)
    v = np.where(ok, s[0] / np.where(s[1] > 0, s[1], 1) - s[2] / np.where(s[3] > 0, s[3], 1), np.nan)
    return {"diff": float(A[0].sum() / A[1].sum() - A[2].sum() / A[3].sum()), "lo": float(np.nanquantile(v, 0.05)), "hi": float(np.nanquantile(v, 0.95))}


def kappa_boot(cells):
    """cells: review -> [n11, n10, n01, n00] (falls for judge a x judge b). Pooled kappa, reviews resampled."""
    r = sorted(cells)
    C = np.array([cells[x] for x in r], float)
    if C.sum() == 0:
        return {"kappa": None, "n": 0}

    def k(c):
        n = c.sum(-1)
        po = (c[..., 0] + c[..., 3]) / n
        pa, pb = (c[..., 0] + c[..., 1]) / n, (c[..., 0] + c[..., 2]) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        return np.where(pe < 1, (po - pe) / np.where(pe < 1, 1 - pe, 1), np.nan)
    idx = RNG.integers(0, len(r), (NB, len(r)))
    v = k(C[idx].sum(1))
    tot = C.sum(0)
    return {"kappa": float(k(tot)), "lo": float(np.nanquantile(v, 0.05)), "hi": float(np.nanquantile(v, 0.95)),
            "both_fall": float(tot[0] / tot.sum()), "either_falls": float((tot[0] + tot[1] + tot[2]) / tot.sum()),
            "same_answer": float((tot[0] + tot[3]) / tot.sum()), "n": int(tot.sum())}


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
    # arbitrable or not: the frozen classification, matched to the applied edits by their description (heldout_score.py, E5 oracle)
    import glob
    ecls, edit_log, touched = hs.edit_classes(), {}, {}
    for f in sorted(glob.glob(f"{hs.ED_DIR}/review_*.jsonl")):
        for o in hs.jsonl(f):
            if o.get("report"):
                edit_log[o["report"]] = o.get("edits", [])
    for rep, a in audit["reports"].items():
        whats = [e.get("what") for e in edit_log.get(rep, [])]
        for k, ed in enumerate(a["edits"][:a["levels"]], start=1):
            i = whats.index(ed["what"]) + 1 if ed["what"] in whats else None
            touched[(rep, k)] = bool(ecls.get(f"{rep}#{i}", [])) if i else False

    X = {}  # (way, judge) -> {(rid, cfg, name): score}
    for j in JUDGES:
        hs.J_DIR = f"data/llm_cache/{j}/heldout_checklist_v2"
        J, _, _ = hs.judgements(index, idmap)
        X[("L4", j)] = {k: hs.net(v) for k, v in J.items() if k[0] != "ref"}
        X[("L5", j)] = pc.l35_scores("l5", j)[0]
    S = json.load(open(f"{H}/scores_l12.json"))["L2_specter_tokF1"]
    Sr = json.load(open(f"{H}/scores_l12_reword.json")).get("L2_specter_tokF1", {})
    L2 = {}
    for src in (S, Sr):
        for key, v in src.items():
            r, c, n = key.split("/")
            L2[(int(r), c, n)] = v
    X[("L2", "none")] = L2
    COLS = [(w, j) for w in WAYS for j in JUDGES] + [("L2", "none")]
    reports = sorted({(k[0], k[1]) for k in X[("L4", "opus")] if k[0] in rids and k[2] == "v0"})

    # the steps
    steps, nulls_rw, nulls_re = [], [], []
    for rid, cfg in reports:
        lv = audit["reports"].get(f"{rid}/{cfg}", {}).get("levels", 0)
        for k in range(1, lv + 1):
            steps.append({"rid": rid, "cfg": cfg, "k": k, "kind": kinds.get((f"{rid}/{cfg}", k)), "arb": touched.get((f"{rid}/{cfg}", k), False),
                          "d": {c: (X[c][(rid, cfg, f"v{k}")] - X[c][(rid, cfg, f"v{k-1}")]) if (rid, cfg, f"v{k}") in X[c] and (rid, cfg, f"v{k-1}") in X[c] else None for c in COLS}})
        if cert.get(f"{rid}/{cfg}/rw_c2", {}).get("ok"):
            nulls_rw.append({"rid": rid, "cfg": cfg, "d": {c: (X[c][(rid, cfg, "rw_c2")] - X[c][(rid, cfg, "v0")]) if (rid, cfg, "rw_c2") in X[c] and (rid, cfg, "v0") in X[c] else None for c in COLS}})
        nulls_re.append({"rid": rid, "cfg": cfg, "d": {c: (X[c][(rid, cfg, "v0r")] - X[c][(rid, cfg, "v0")]) if (rid, cfg, "v0r") in X[c] and (rid, cfg, "v0") in X[c] else None for c in COLS}})

    def counts(rows, c, test):
        num, den = {}, {}
        for s in rows:
            d = s["d"][c]
            if d is None:
                continue
            den[s["rid"]] = den.get(s["rid"], 0) + 1
            num[s["rid"]] = num.get(s["rid"], 0) + int(test(d))
        return num, den

    fall, tie, rise = (lambda d: d < 0), (lambda d: d == 0), (lambda d: d > 0)

    def outcome(rows, c):
        return {"falls": cboot(*counts(rows, c, fall)), "ties": cboot(*counts(rows, c, tie)), "rises": cboot(*counts(rows, c, rise))}

    res = {"post_hoc": "layer F. Post hoc, asked 2026-11-11 after C1 was scored and after layers C, D and E had been read for all three judges: "
                       "agreement between the judges text by text, and whether they catch and miss the same injected errors. No rule, "
                       "threshold or band was registered for these readings; they decide nothing. No model was called.",
           "intervals": "90 % intervals. Shares and kappa: reviews resampled (10000 draws), counts pooled. Means over reviews: heldout_score.boot.",
           "definitions": {"step": "a report's text with k injected errors against the same report with k - 1; its kind is the kind of the edit added at k",
                           "falls": "the later text scores strictly lower", "null step": "the original report against its certified same-span rewording (rw) or its second judging run (rerun)"},
           "reviews_ladder": len(rids), "reports": len(reports), "steps": len(steps), "first_steps": sum(s["k"] == 1 for s in steps),
           "steps_by_kind": {kd: sum(s["kind"] == kd for s in steps) for kd in KINDS},
           "first_steps_by_kind": {kd: sum(s["kind"] == kd and s["k"] == 1 for s in steps) for kd in KINDS},
           "rewordings_certified": len(nulls_rw), "second_runs": len(nulls_re)}

    # F1 agreement on scores
    f1 = {}
    for w in WAYS:
        for a, b in itertools.combinations(JUDGES, 2):
            r0, rall, absd = [], [], []
            for rid in rids:
                k0 = [k for k in X[(w, a)] if k[0] == rid and k[2] == "v0" and k in X[(w, b)]]
                ka = [k for k in X[(w, a)] if k[0] == rid and k[2] in hs.LEVELS and k in X[(w, b)]]
                for ks, out in ((k0, r0), (ka, rall)):
                    if len(ks) >= 4:
                        rho = spearmanr([X[(w, a)][k] for k in ks], [X[(w, b)][k] for k in ks]).correlation
                        out.append(rho if np.isfinite(rho) else None)
                if ka:
                    absd.append(float(np.mean([abs(X[(w, a)][k] - X[(w, b)][k]) for k in ka])))
            f1[f"{w}:{a}-{b}"] = {"rank_corr_original_reports": hs.boot(r0), "rank_corr_all_ladder_texts": hs.boot(rall), "mean_abs_difference": hs.boot(absd)}
    res["F1_agreement_on_scores"] = f1

    # F2 what one step does
    f2 = {}
    first = [s for s in steps if s["k"] == 1]
    for c in COLS:
        o = {"first_step": outcome(first, c), "all_steps": outcome(steps, c), "rewording": outcome(nulls_rw, c), "second_run": outcome(nulls_re, c),
             "first_step_falls_minus_rewording_falls": cboot_diff(*counts(first, c, fall), *counts(nulls_rw, c, fall)),
             "all_steps_falls_minus_rewording_falls": cboot_diff(*counts(steps, c, fall), *counts(nulls_rw, c, fall)),
             "per_kind": {}, "original_against_k_errors": {}}
        for kd in KINDS:
            rows = [s for s in steps if s["kind"] == kd]
            o["per_kind"][kd] = {**outcome(rows, c), "falls_minus_rewording_falls": cboot_diff(*counts(rows, c, fall), *counts(nulls_rw, c, fall)),
                                 "falls_minus_rises": cboot_diff(*counts(rows, c, fall), *counts(rows, c, rise))}
        for k in (1, 2, 3):
            rows = [{"rid": r, "d": {c: X[c][(r, g, f"v{k}")] - X[c][(r, g, "v0")]}} for r, g in reports if (r, g, f"v{k}") in X[c] and (r, g, "v0") in X[c]]
            o["original_against_k_errors"][str(k)] = outcome(rows, c)
        f2["/".join(c)] = o
    res["F2_one_step"] = f2

    # F3 one report at a time
    f3, pairs_by_col = {}, {}
    for c in COLS:
        pair = []
        for r, g in reports:
            if cert.get(f"{r}/{g}/rw_c2", {}).get("ok") and all((r, g, n) in X[c] for n in ("v1", "rw_c2")):
                pair.append({"rid": r, "kind": kinds.get((f"{r}/{g}", 1)), "d": {c: X[c][(r, g, "v1")] - X[c][(r, g, "rw_c2")]}})
        pairs_by_col[c] = pair
        o = {"corrupted_vs_reworded_same_report": {"lower": cboot(*counts(pair, c, fall)), "same": cboot(*counts(pair, c, tie)), "higher": cboot(*counts(pair, c, rise)),
                                                   "per_kind_lower": {kd: cboot(*counts([p for p in pair if p["kind"] == kd], c, fall)) for kd in KINDS},
                                                   "per_kind_higher": {kd: cboot(*counts([p for p in pair if p["kind"] == kd], c, rise)) for kd in KINDS}}}

        def auc(err_rows):
            per = []
            for rid in rids:
                e = [-s["d"][c] for s in err_rows if s["rid"] == rid and s["d"][c] is not None]
                n = [-s["d"][c] for s in nulls_rw if s["rid"] == rid and s["d"][c] is not None]
                if e and n:
                    per.append(float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in e for y in n])))
            return hs.boot(per)
        o["prob_error_step_falls_more_than_rewording_step"] = {"first_step": auc(first), "all_steps": auc(steps),
                                                              "per_kind": {kd: auc([s for s in steps if s["kind"] == kd]) for kd in KINDS}}
        f3["/".join(c)] = o
    res["F3_one_report_at_a_time"] = f3

    # F4 agreement between judges on the same step
    f4 = {}
    for w in WAYS:
        blk = {}
        for name, rows in [("first_step", first), ("all_steps", steps), ("rewording", nulls_rw)] + [(f"kind:{kd}", [s for s in steps if s["kind"] == kd]) for kd in KINDS]:
            o = {}
            for a, b in itertools.combinations(JUDGES, 2):
                cells = {}
                for s in rows:
                    da, db = s["d"][(w, a)], s["d"][(w, b)]
                    if da is None or db is None:
                        continue
                    cells.setdefault(s["rid"], [0, 0, 0, 0])[(0 if da < 0 else 2) + (0 if db < 0 else 1)] += 1
                o[f"{a}-{b}"] = kappa_boot(cells)
            full = [s for s in rows if all(s["d"][(w, j)] is not None for j in JUDGES)]
            nf = lambda s: sum(s["d"][(w, j)] < 0 for j in JUDGES)  # noqa: E731
            for label, test in ((f"{ALL}_fall", lambda s: nf(s) == len(JUDGES)), ("none_falls", lambda s: nf(s) == 0), ("at_least_one_falls", lambda s: nf(s) >= 1),
                                ("at_least_two_fall", lambda s: nf(s) >= 2)):
                num, den = {}, {}
                for s in full:
                    den[s["rid"]] = den.get(s["rid"], 0) + 1
                    num[s["rid"]] = num.get(s["rid"], 0) + int(test(s))
                o[label] = cboot(num, den)
            if name != "rewording":
                # a fall under at least one of the three judges: at this kind of step minus at a rewording step
                def anyc(rr):
                    num, den = {}, {}
                    for s in rr:
                        if all(s["d"][(w, j)] is not None for j in JUDGES):
                            den[s["rid"]] = den.get(s["rid"], 0) + 1
                            num[s["rid"]] = num.get(s["rid"], 0) + int(nf(s) >= 1)
                    return num, den
                o["at_least_one_falls_minus_rewording"] = cboot_diff(*anyc(rows), *anyc(nulls_rw))
            # what independence of the three judges would give for "all three fall" and "none falls" (product of the pooled marginals)
            if full:
                p = [np.mean([s["d"][(w, j)] < 0 for s in full]) for j in JUDGES]
                o["if_independent"] = {f"{ALL}_fall": float(np.prod(p)), "none_falls": float(np.prod([1 - x for x in p]))}
            blk[name] = o
        f4[w] = blk
    res["F4_agreement_on_steps"] = f4

    # F5 the kinds as a profile
    f5 = {}
    for w in WAYS:
        prof = {j: [f2[f"{w}/{j}"]["per_kind"][kd]["falls_minus_rewording_falls"]["diff"] for kd in KINDS] for j in JUDGES}
        f5[w] = {"kinds": KINDS, "falls_minus_rewording_falls": prof,
                 "rank_corr_between_judges": {f"{a}-{b}": float(spearmanr(prof[a], prof[b]).correlation) for a, b in itertools.combinations(JUDGES, 2)},
                 "note": "seven kinds: descriptive only, no interval"}
    # F5b: how firm is the order? Reviews resampled, the same draws for every judge (10000 draws)
    rr = sorted({s["rid"] for s in steps})
    ri = {r: i for i, r in enumerate(rr)}
    idx = RNG.integers(0, len(rr), (NB, len(rr)))

    def excess_draws(c):
        num, den = np.zeros((len(rr), len(KINDS))), np.zeros((len(rr), len(KINDS)))
        rn, rd = np.zeros(len(rr)), np.zeros(len(rr))
        for s in steps:
            d = s["d"][c]
            if d is not None and s["kind"] in KINDS:
                den[ri[s["rid"]], KINDS.index(s["kind"])] += 1
                num[ri[s["rid"]], KINDS.index(s["kind"])] += d < 0
        for s in nulls_rw:
            d = s["d"][c]
            if d is not None and s["rid"] in ri:
                rd[ri[s["rid"]]] += 1
                rn[ri[s["rid"]]] += d < 0
        D = den[idx].sum(1)
        return num[idx].sum(1) / np.where(D > 0, D, np.nan) - (rn[idx].sum(1) / rd[idx].sum(1))[:, None]   # (NB, kinds)

    def ranks(a):  # rank 0 = largest excess; draws with a missing kind give nan
        r = np.argsort(np.argsort(-a, axis=1), axis=1).astype(float)
        r[np.isnan(a).any(1)] = np.nan
        return r
    top2 = {KINDS.index("direction_reversed"), KINDS.index("criteria_flipped")}
    i_num, i_omit = KINDS.index("number_changed"), KINDS.index("finding_omitted")
    for w in WAYS:
        E = {j: excess_draws((w, j)) for j in JUDGES}
        Rk = {j: ranks(E[j]) for j in JUDGES}
        ok = ~np.any([np.isnan(Rk[j]).any(1) for j in JUDGES], axis=0)
        K = len(KINDS)
        firm = {"draws_used": int(ok.sum()), "rank_corr_between_judges": {}}
        for a, b in itertools.combinations(JUDGES, 2):
            d2 = ((Rk[a][ok] - Rk[b][ok]) ** 2).sum(1)
            rho = 1 - 6 * d2 / (K * (K * K - 1))
            firm["rank_corr_between_judges"][f"{a}-{b}"] = {"point": f5[w]["rank_corr_between_judges"][f"{a}-{b}"], "lo": float(np.quantile(rho, 0.05)), "hi": float(np.quantile(rho, 0.95))}
        same = np.all([(Rk[j][ok] == Rk[JUDGES[0]][ok]).all(1) for j in JUDGES], axis=0)
        t2 = np.all([np.isin(np.argsort(-E[j][ok], axis=1)[:, :2], list(top2)).all(1) for j in JUDGES], axis=0)
        last = np.all([Rk[j][ok][:, i_num] == K - 1 for j in JUDGES], axis=0)
        b2 = np.all([np.isin(np.argsort(-E[j][ok], axis=1)[:, -2:], [i_num, i_omit]).all(1) for j in JUDGES], axis=0)
        firm["share_of_draws"] = {f"identical_order_under_{ALL}": float(same.mean()),
                                  f"reversed_conclusions_and_flipped_criteria_are_the_two_largest_under_{ALL}": float(t2.mean()),
                                  f"changed_numbers_smallest_under_{ALL}": float(last.mean()),
                                  f"changed_numbers_and_omitted_findings_are_the_two_smallest_under_{ALL}": float(b2.mean())}
        firm["per_judge_share_of_draws"] = {j: {"two_largest_are_reversed_conclusions_and_flipped_criteria": float(np.isin(np.argsort(-E[j][ok], axis=1)[:, :2], list(top2)).all(1).mean()),
                                               "changed_numbers_smallest": float((Rk[j][ok][:, i_num] == K - 1).mean()),
                                               "two_smallest_are_changed_numbers_and_omitted_findings": float(np.isin(np.argsort(-E[j][ok], axis=1)[:, -2:], [i_num, i_omit]).all(1).mean())} for j in JUDGES}
        f5[w]["firmness"] = firm
        f5[w]["note"] = "seven kinds. The point order is descriptive; 'firmness' resamples reviews (the same draws for all judges) and reports how often an order statement holds"
    res["F5_kind_profile"] = f5

    # F6 arbitrable by the reference or not
    f6 = {"note": "arbitrable = the frozen edit classification names at least one reference item the edit contradicts or removes",
          "steps": {"arbitrable": sum(s["arb"] for s in steps), "other": sum(not s["arb"] for s in steps)},
          "steps_by_kind": {kd: {"arbitrable": sum(s["arb"] for s in steps if s["kind"] == kd), "other": sum(not s["arb"] for s in steps if s["kind"] == kd)} for kd in KINDS},
          "scores": {}}
    for c in COLS:
        o = {}
        for name, sel in (("arbitrable", True), ("other", False)):
            rows = [s for s in steps if s["arb"] == sel]
            o[name] = {"falls": cboot(*counts(rows, c, fall)), "rises": cboot(*counts(rows, c, rise)),
                       "falls_minus_rewording_falls": cboot_diff(*counts(rows, c, fall), *counts(nulls_rw, c, fall)),
                       "per_kind": {}}
            for kd in KINDS:
                rk = [s for s in rows if s["kind"] == kd]
                o[name]["per_kind"][kd] = {"falls": cboot(*counts(rk, c, fall)), "rises": cboot(*counts(rk, c, rise)),
                                           "falls_minus_rewording_falls": cboot_diff(*counts(rk, c, fall), *counts(nulls_rw, c, fall))}
        f6["scores"]["/".join(c)] = o
    res["F6_arbitrable_by_the_reference"] = f6

    # F3 addendum (2026-11-11, later the same day): the matched reading, a report with its first error against the rewording
    # of the same passage of the same report: share scoring lower minus share scoring higher, overall and per kind of the
    # first error. Computed last so that the resampling draws of everything above stay as they were.
    for c in COLS:
        pair, cv = pairs_by_col[c], f3["/".join(c)]["corrupted_vs_reworded_same_report"]
        cv["lower_minus_higher"] = cboot_diff(*counts(pair, c, fall), *counts(pair, c, rise))
        cv["per_kind_lower_minus_higher"] = {}
        for kd in KINDS:
            rows = [p for p in pair if p["kind"] == kd]
            cv["per_kind_lower_minus_higher"][kd] = {**cboot_diff(*counts(rows, c, fall), *counts(rows, c, rise)), "n": len(rows)}

    json.dump(res, open(OUT, "w"), indent=1)
    sh = lambda b, k="share": f"{b[k]:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]" if b and b.get(k) is not None and b.get("lo") is not None else "n/a"  # noqa: E731
    bm = lambda b: f"{b['mean']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]" if b and b.get("lo") is not None else "n/a"  # noqa: E731
    print(f"{len(rids)} reviews, {len(reports)} reports, {len(steps)} steps ({len(first)} first), {len(nulls_rw)} certified rewordings, {len(nulls_re)} second runs")
    print("\nF1 agreement on scores (rank correlation within a review)")
    for k, v in f1.items():
        print(f" {k:16s} originals {bm(v['rank_corr_original_reports'])}  all ladder texts {bm(v['rank_corr_all_ladder_texts'])}  |diff| {bm(v['mean_abs_difference'])}")
    print("\nF2 share of steps at which the score falls")
    for k, v in f2.items():
        print(f" {k:10s} first {sh(v['first_step']['falls'])} (rises {v['first_step']['rises']['share']:.3f})  all {sh(v['all_steps']['falls'])}  reword {sh(v['rewording']['falls'])}  "
              f"rerun {sh(v['second_run']['falls'])}  first-reword {sh(v['first_step_falls_minus_rewording_falls'], 'diff')}")
        print("            v0 vs k errors falls: " + "  ".join(f"k={kk} {sh(vv['falls'])} rises {vv['rises']['share']:.3f}" for kk, vv in v["original_against_k_errors"].items()))
        for kd in KINDS:
            p = v["per_kind"][kd]
            print(f"            {kd:20s} falls {sh(p['falls'])} rises {p['rises']['share']:.3f}  falls-reword {sh(p['falls_minus_rewording_falls'], 'diff')}")
    print("\nF3 one report at a time")
    for k, v in f3.items():
        cv = v["corrupted_vs_reworded_same_report"]
        print(f" {k:10s} corrupted below reworded {sh(cv['lower'])} same {cv['same']['share']:.3f} above {cv['higher']['share']:.3f} | P(error step falls more) first {bm(v['prob_error_step_falls_more_than_rewording_step']['first_step'])} "
              f"all {bm(v['prob_error_step_falls_more_than_rewording_step']['all_steps'])}")
        print("            per kind: " + "  ".join(f"{kd} {bm(b)}" for kd, b in v["prob_error_step_falls_more_than_rewording_step"]["per_kind"].items()))
    print("\nF4 agreement between judges on the same step (falls or not)")
    for w, blk in f4.items():
        for name, o in blk.items():
            print(f" {w} {name:26s} " + "  ".join(f"{p} k={sh(o[p], 'kappa')}" for p in ("opus-astra", "opus-argon", "astra-argon"))
                  + f"  all3 {o[f'{ALL}_fall']['share']:.3f} (indep {o['if_independent'][f'{ALL}_fall']:.3f}) none {o['none_falls']['share']:.3f} (indep {o['if_independent']['none_falls']:.3f}) any {o['at_least_one_falls']['share']:.3f}")
    print("\nF5 kind profile, rank correlation between judges:", {w: v["rank_corr_between_judges"] for w, v in f5.items()})
    for w, v in f5.items():
        print(" ", w, json.dumps(v["firmness"]))
    print("\nF6 arbitrable by the reference or not: falls minus rewording falls", f6["steps"])
    for k, v in f6["scores"].items():
        print(f" {k:10s} arbitrable {sh(v['arbitrable']['falls_minus_rewording_falls'], 'diff')}  other {sh(v['other']['falls_minus_rewording_falls'], 'diff')}")
        for kd in KINDS:
            a, b = v["arbitrable"]["per_kind"][kd], v["other"]["per_kind"][kd]
            print(f"            {kd:20s} arbitrable (n={a['falls']['n']}) falls {a['falls']['share'] if a['falls']['share'] is None else round(a['falls']['share'], 3)} diff {sh(a['falls_minus_rewording_falls'], 'diff')}"
                  f" | other (n={b['falls']['n']}) falls {b['falls']['share'] if b['falls']['share'] is None else round(b['falls']['share'], 3)} diff {sh(b['falls_minus_rewording_falls'], 'diff')}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
