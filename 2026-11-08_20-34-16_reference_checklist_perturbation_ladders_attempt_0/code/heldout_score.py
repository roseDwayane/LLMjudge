"""Stage 2 (held-out), C1: code/devgate_score.py's quantities on the 71 held-out reviews, read by the frozen rules of
prereg/dev_freeze.json (thresholds, decision_rule) - nothing here is tuned on held-out scores.

  E5 oracle     the oracle checklist (edit classification applied to the intact judgements); its tau_x per review;
                one-sided 95 % lower bound >= 0.10, else no ladder comparison is read (leaf L3)
  E7 ladder     per review tau_x(CL_net) - tau_x(L2) over v0-v3 (cross-report pairs, score ties no evidence); met when
                the 5th percentile of the cluster bootstrap >= 0.10, refuted when the 95th < 0.10
  E6 invariance D_rw = CL(v0) - CL(rw_c2) over certified rewordings, D_re = CL(v0) - CL(v0r); per review, then over
                reviews; invariant when both 90 % intervals lie in [-0.02, 0.02]; refuted when D_rw's lies outside
  E9 real err.  within each review, pairs of unperturbed RAG reports, one direction-correct and one direction-wrong;
                C = share of pairs where the correct one scores higher (ties half); Delta_C = mean_t C(CL) - C(L2) on the
                masked texts (v0m; CL without D0 and the F items); met when its lower bound > 0, refuted when its upper
                bound <= 0; read once E7 is met
  C1            supported when E7 met, E6 invariant and E9 met; refuted when E7 or E6 refuted, or E9 refuted once E7 met;
                undecided otherwise
Readings beside (never deciding): BGE comparator; arbitrable vs other edits and per edit kind (each review's ladders
truncated at the first edit outside the class, so the nested levels stay nested); per generator family; levels lost;
E9 on deterministic labels only.

Labels for E9: a MetaSyn report has no categorical direction field (results.json holds ids and counts only; the report
is prose), so every label falls back to MetaSyn's evaluator record (evaluation_results/<cfg>/review_<rid>.json,
metrics.conclusion_direction_accuracy, skipped records left out) - the idea's stated fallback. The deterministic-only
reading is therefore empty and is reported as such.

usage: python code/heldout_score.py   (run dir) -> heldout/results_c1.json
"""
import glob
import json
import os

import numpy as np

H = "heldout"
J_DIR = os.environ.get("JUDGE_DIR", "data/llm_cache/opus/heldout_checklist_v2")   # another judge: JUDGE_DIR=data/llm_cache/<judge>/heldout_checklist_v2
OUT_NAME = os.environ.get("RESULTS_OUT", "results_c1.json")                          # ... RESULTS_OUT=results_c1_<judge>.json (post hoc, beside)
EC_DIR = "data/llm_cache/sonnet/editclass_heldout"
ED_DIR = "data/llm_cache/opus/edit_v2_heldout"
EVAL_DIR = "data/prior_inputs/metasyn_evaluation_results"   # byte-identical copy of MetaSyn evaluation_results/rag__* (the register reads inside the run)
LEVELS = ("v0", "v1", "v2", "v3")
RNG = np.random.default_rng(20261101)
LB, MARGIN = 0.10, 0.02


def boot(x, n=10000):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": int(len(x))}
    bs = RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "n": int(len(x)),
            "lo": float(np.quantile(bs, 0.05)), "hi": float(np.quantile(bs, 0.95))}


def tau_x(rows):
    c = d = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            (ra, ka, sa), (rb, kb, sb) = rows[i], rows[j]
            if ra == rb or ka == kb or sa == sb:
                continue
            if (ka < kb) == (sa > sb):
                c += 1
            else:
                d += 1
    return (c - d) / (c + d) if c + d else np.nan


def net(j):
    return (sum(v == "S" for v in j.values()) - sum(v == "X" for v in j.values())) / len(j) if j else np.nan


def jsonl(f):
    for line in open(f):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield {"_bad": line[:80]}


def judgements(index, idmap):
    out, models, problems = {}, set(), []
    for name, b in sorted(index.items()):
        got = {}
        # the batch, then its one resend (batch_<name>r: the texts the batch returned incomplete, sent back once)
        for f in (f"{J_DIR}/batch_{name}.jsonl", f"{J_DIR}/batch_{name}r.jsonl"):
            for o in (jsonl(f) if os.path.exists(f) else []):
                if "_bad" in o:
                    problems.append(f"{name}: bad line")
                elif "_meta" in o:
                    models.add(o["_meta"].get("model"))
                elif o.get("id") in b["items"]:
                    prev = got.get(o["id"])
                    if prev is None or any(prev.get(k) not in ("S", "X", "N") for k in b["items"][o["id"]]):
                        got[o["id"]] = o.get("j", {})
        for u, its in b["items"].items():
            j = got.get(u)
            bad = None if j is None else [k for k in its if j.get(k) not in ("S", "X", "N")]
            if j is None or bad:
                problems.append(f"{name}: {u} " + ("missing" if j is None else f"items {bad[:4]}"))
                continue
            m = idmap[u]
            key = ("ref", m["rid"]) if m["kind"] == "ref" else (m["rid"], m["cfg"], m["name"])
            out[key] = {k: j[k] for k in its}
    return out, sorted(x for x in models if x), problems


def edit_classes():
    cls = {}
    for f in sorted(glob.glob(f"{EC_DIR}/review_*.jsonl")):
        rid = os.path.basename(f)[7:-6]
        for o in jsonl(f):
            if "_meta" in o or "edit" not in o:
                continue
            e = o["edit"] if "/" in o["edit"] else f"{rid}/{o['edit']}"
            cls[e] = [(x["item"], x["effect"]) for x in o.get("items", []) if x.get("effect") in ("X", "N")]
    return cls


def family(cfg):
    return "DeepSeek" if "DeepSeek" in cfg else "GLM" if "GLM" in cfg else "GPT"


def e9_labels(held):
    y = {}
    for f in glob.glob(f"{EVAL_DIR}/rag__*/review_*.json"):
        o = json.load(open(f))
        rid, cfg = int(o["review_id"]), f.split("/")[-2]
        m = o.get("metrics", {})
        if rid in held and not m.get("conclusion_direction_skipped") and m.get("conclusion_direction_accuracy") in (0, 1):
            y[(rid, cfg)] = int(m["conclusion_direction_accuracy"])
    return y


def concordance(scores, y, rid):
    """share of (correct, wrong) pairs of review rid in which the correct report scores higher; ties count half."""
    ok = [s for (r, c), s in scores.items() if r == rid and y.get((r, c)) == 1]
    bad = [s for (r, c), s in scores.items() if r == rid and y.get((r, c)) == 0]
    if not ok or not bad:
        return np.nan, 0
    v = [1.0 if a > b else 0.5 if a == b else 0.0 for a in ok for b in bad]
    return float(np.mean(v)), len(v)


def ladder_delta(CL, L2, rids, keep=None):
    """per review tau_x(CL) - tau_x(L2); keep(report) -> highest level to use (None: all levels)."""
    per = {}
    for rid in rids:
        rc, rl = [], []
        for k, s in CL.items():
            if k[0] != rid or k[2] not in LEVELS or k not in L2:
                continue
            lv = int(k[2][1])
            if keep is not None and lv > keep(f"{k[0]}/{k[1]}"):
                continue
            rc.append((k[1], lv, s))
            rl.append((k[1], lv, L2[k]))
        tc, tl = tau_x(rc), tau_x(rl)
        if np.isfinite(tc) and np.isfinite(tl):
            per[rid] = {"tau_CL": tc, "tau_L2": tl, "delta": tc - tl}
    return per


def verdict_lb(b, thr, strict=False):
    if b.get("lo") is None:
        return "undecided"
    if (b["lo"] > thr) if strict else (b["lo"] >= thr):
        return "met"
    if (b["hi"] <= thr) if strict else (b["hi"] < thr):
        return "refuted"
    return "undecided"


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{H}/judge/map.json"))
    index = json.load(open(f"{H}/judge/tasks/index.json"))
    J, models, problems = judgements(index, idmap)
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = sorted(held - no_ladder)
    audit = json.load(open(f"{H}/ladder_audit.json"))["reports"]
    cert = json.load(open(f"{H}/reword/certify_reword.json"))["items"]
    S = json.load(open(f"{H}/scores_l12.json"))
    ecls = edit_classes()
    edit_log = {}
    for f in sorted(glob.glob(f"{ED_DIR}/review_*.jsonl")):
        for o in jsonl(f):
            if o.get("report"):
                edit_log[o["report"]] = o.get("edits", [])

    CL = {k: net(j) for k, j in J.items() if k[0] != "ref"}
    L2 = {k: S["L2_specter_tokF1"][f"{k[0]}/{k[1]}/{k[2]}"] for k in CL if f"{k[0]}/{k[1]}/{k[2]}" in S["L2_specter_tokF1"]}
    BGE = {k: S["BGE_cos"][f"{k[0]}/{k[1]}/{k[2]}"] for k in CL if f"{k[0]}/{k[1]}/{k[2]}" in S["BGE_cos"]}
    res = {"judge_models": models, "judged": len(J), "expected": len(idmap), "n_problems": len(problems),
           "problems": problems[:30], "reviews_heldout": len(held), "no_ladder": sorted(no_ladder), "reviews_ladder": len(rids)}

    rj = [v for r in held for v in J.get(("ref", r), {}).values()]
    res["reference_self_check_S"] = float(np.mean([v == "S" for v in rj])) if rj else None
    agree = [float(np.mean([J[(r, c, "v0")][i] == J[(r, c, "v0r")][i] for i in J[(r, c, "v0")]]))
             for (r, c, n) in [k for k in J if k[0] != "ref"] if n == "v0" and (r, c, "v0r") in J]
    res["two_run_item_agreement"] = boot(agree)

    # E5 oracle
    touched, kinds, d_o, oracle = {}, {}, [], {}
    for rep, a in audit.items():
        rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        j0 = J.get((rid, cfg, "v0"))
        if j0 is None or rid not in rids:
            continue
        whats = [e.get("what") for e in edit_log.get(rep, [])]
        cur = dict(j0)
        oracle[(rid, cfg, "v0")] = net(cur)
        for k, ed in enumerate(a["edits"][:a["levels"]], start=1):
            i = whats.index(ed["what"]) + 1 if ed["what"] in whats else None
            hits = ecls.get(f"{rep}#{i}", []) if i else []
            touched[(rep, k)], kinds[(rep, k)] = bool(hits), ed.get("kind")
            before = net(cur)
            for item, eff in hits:
                if item in cur:
                    cur[item] = eff
            oracle[(rid, cfg, f"v{k}")] = net(cur)
            d_o.append((before - net(cur), bool(hits)))
    per_or = {}
    for rid in rids:
        t = tau_x([(k[1], int(k[2][1]), s) for k, s in oracle.items() if k[0] == rid])
        if np.isfinite(t):
            per_or[rid] = t
    sig_b = [float(np.std([s for k, s in CL.items() if k[0] == rid and k[2] == "v0"], ddof=1)) for rid in rids
             if sum(1 for k in CL if k[0] == rid and k[2] == "v0") > 1]
    p_arb = float(np.mean(list(touched.values()))) if touched else None
    d_arb = [d for d, t in d_o if t]
    res["E5_oracle"] = {"tau_x": boot(list(per_or.values())), "p_arb": p_arb, "n_edits": len(touched),
                        "d_o_per_arbitrable_edit": float(np.mean(d_arb)) if d_arb else None,
                        "sigma_b": float(np.mean(sig_b)) if sig_b else None, "classified_edits": len(ecls)}
    e5_ok = (res["E5_oracle"]["tau_x"].get("lo") or -1) >= LB
    res["E5_oracle"]["passes (lower bound >= 0.10)"] = e5_ok

    # E7 ladder
    per = ladder_delta(CL, L2, rids)
    per_bge = ladder_delta(CL, BGE, rids)
    res["E7_ladder"] = {"delta_tau": boot([v["delta"] for v in per.values()]),
                        "tau_x_CL": boot([v["tau_CL"] for v in per.values()]),
                        "tau_x_L2": boot([v["tau_L2"] for v in per.values()]),
                        "mean_CL_by_level": {lv: float(np.mean([s for k, s in CL.items() if k[2] == lv and k[0] in rids]))
                                             for lv in LEVELS},
                        "levels_hist": json.load(open(f"{H}/ladder_audit.json"))["summary"]["levels_hist"],
                        "per_review": {str(k): v for k, v in per.items()}}
    e7 = verdict_lb(res["E7_ladder"]["delta_tau"], LB)
    res["E7_ladder"]["verdict"] = e7

    # E6 invariance
    rw, re_, rw_abs, re_abs = {}, {}, [], []
    for (rid, cfg, name), s0 in CL.items():
        if name != "v0" or rid not in rids:
            continue
        if cert.get(f"{rid}/{cfg}/rw_c2", {}).get("ok") and (rid, cfg, "rw_c2") in CL:
            d = s0 - CL[(rid, cfg, "rw_c2")]
            rw.setdefault(rid, []).append(d)
            rw_abs.append(abs(d))
        if (rid, cfg, "v0r") in CL:
            d = s0 - CL[(rid, cfg, "v0r")]
            re_.setdefault(rid, []).append(d)
            re_abs.append(abs(d))
    drw, dre = boot([np.mean(v) for v in rw.values()]), boot([np.mean(v) for v in re_.values()])
    inside = lambda b: b.get("lo") is not None and -MARGIN <= b["lo"] and b["hi"] <= MARGIN  # noqa: E731
    outside = lambda b: b.get("lo") is not None and (b["lo"] > MARGIN or b["hi"] < -MARGIN)  # noqa: E731
    e6 = "met" if inside(drw) and inside(dre) else "refuted" if outside(drw) else "undecided"
    res["E6_invariance"] = {"D_rw": drw, "D_re": dre, "abs_shift_rewording_per_text": float(np.mean(rw_abs)) if rw_abs else None,
                            "abs_shift_rerun_per_text": float(np.mean(re_abs)) if re_abs else None,
                            "n_rewordings_certified": len(rw_abs), "n_reruns": len(re_abs), "verdict": e6}

    # E9 real errors on the masked texts
    y = e9_labels(held)
    CLm = {(k[0], k[1]): s for k, s in CL.items() if k[2] == "v0m"}
    L2m = {(k[0], k[1]): S["L2_specter_tokF1"][f"{k[0]}/{k[1]}/v0m"] for k in CL if k[2] == "v0m"}
    BGEm = {(k[0], k[1]): S["BGE_cos"][f"{k[0]}/{k[1]}/v0m"] for k in CL if k[2] == "v0m"}
    dC, dC_bge, pairs, perC = [], [], 0, {}
    for rid in sorted(held):
        c1, n = concordance(CLm, y, rid)
        c2, _ = concordance(L2m, y, rid)
        c3, _ = concordance(BGEm, y, rid)
        if np.isfinite(c1) and np.isfinite(c2):
            dC.append(c1 - c2)
            dC_bge.append(c1 - c3)
            pairs += n
            perC[str(rid)] = {"C_CL": c1, "C_L2": c2, "C_BGE": c3, "pairs": n}
    bC = boot(dC)
    e9 = verdict_lb(bC, 0.0, strict=True)
    res["E9_real_errors"] = {"delta_C": bC, "reviews_with_pairs": len(dC), "pairs": pairs,
                             "C_CL": boot([v["C_CL"] for v in perC.values()]), "C_L2": boot([v["C_L2"] for v in perC.values()]),
                             "labels": {"n": len(y), "correct": sum(y.values()),
                                        "source": "MetaSyn evaluator record (conclusion_direction_accuracy); no report states "
                                                  "a categorical field, so the deterministic-only reading is empty"},
                             "deterministic_only": {"n_labels": 0, "delta_C": None},
                             "memorisation_probe": "E14 not run before this verdict: no review excluded",
                             "verdict": e9, "per_review": perC}

    # C1
    if not e5_ok:
        c1 = "no ladder comparison read (E5 below 0.10, leaf L3)"
    elif e7 == "refuted" or e6 == "refuted" or (e7 == "met" and e9 == "refuted"):
        c1 = "refuted"
    elif e7 == "met" and e6 == "met" and e9 == "met":
        c1 = "supported"
    else:
        c1 = "undecided"
    res["C1"] = {"verdict": c1, "E5": e5_ok, "E7": e7, "E6": e6, "E9": e9 if e7 == "met" else f"{e9} (scope check: E7 not met)"}

    # readings beside
    first_out = lambda cls_of: (lambda rep: next((k - 1 for k in (1, 2, 3) if (rep, k) in touched and not cls_of(rep, k)),  # noqa: E731
                                                 audit.get(rep, {}).get("levels", 0)))
    arb = ladder_delta(CL, L2, rids, keep=first_out(lambda r, k: touched[(r, k)]))
    oth = ladder_delta(CL, L2, rids, keep=first_out(lambda r, k: not touched[(r, k)]))
    by_kind = {}
    for kd in sorted({v for v in kinds.values() if v}):
        p = ladder_delta(CL, L2, rids, keep=first_out(lambda r, k, kd=kd: kinds[(r, k)] == kd))
        by_kind[kd] = boot([v["delta"] for v in p.values()])
    by_fam = {}
    for fam in ("GPT", "DeepSeek", "GLM"):
        sub = {k: s for k, s in CL.items() if family(k[1]) == fam}
        p = ladder_delta(sub, L2, rids)
        by_fam[fam] = boot([v["delta"] for v in p.values()])
    lost = {}
    for rep, a in audit.items():
        lost.setdefault(family(rep.split("/")[1]), []).append(a["levels"])
    res["beside"] = {
        "delta_tau_vs_BGE": boot([v["delta"] for v in per_bge.values()]),
        "delta_C_vs_BGE": boot(dC_bge),
        "arbitrable_edits": boot([v["delta"] for v in arb.values()]),
        "other_edits": boot([v["delta"] for v in oth.values()]),
        "per_edit_kind": by_kind, "per_generator_family": by_fam,
        "mean_levels_by_family": {f: float(np.mean(v)) for f, v in lost.items()},
        "level0_by_family": {f: int(sum(x == 0 for x in v)) for f, v in lost.items()}}
    o = res["beside"]["other_edits"]
    res["beside"]["scope_to_arbitrable"] = o.get("hi") is not None and o["hi"] < LB
    json.dump(res, open(f"{H}/{OUT_NAME}", "w"), indent=1, default=float)
    show = {k: res[k] for k in ("judged", "expected", "n_problems", "reference_self_check_S", "C1")}
    show["delta_tau"], show["D_rw"], show["D_re"], show["delta_C"] = (res["E7_ladder"]["delta_tau"], drw, dre, bC)
    show["oracle_tau"] = res["E5_oracle"]["tau_x"]
    show["beside"] = {k: v for k, v in res["beside"].items() if k not in ("per_edit_kind",)}
    print(json.dumps(show, indent=1, default=float))


if __name__ == "__main__":
    main()
