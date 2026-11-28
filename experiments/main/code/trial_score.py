"""Scoring of the three trial batches of core round 2, Part C (post-freeze, exploratory; trial only: 28 reports / 30
masked texts, so every number here is a check of the plumbing and of the size of the thing, not a result). No model call.

  python code/trial_score.py status                 answer files found, texts answered / expected, problems, per trial batch
  python code/trial_score.py usage TRIAL BATCH --tokens T [--tools U] [--ms D] [--model M]
                                                    append one subagent's usage (from its completion notice) to heldout/trials/usage.jsonl
                                                    TRIAL = c1_neutral | c2_l5 | c2_checklist | c3_mask_probe
  python code/trial_score.py c1 [--judge opus]      neutral rubric against the frozen rubric on the same 84 texts -> heldout/trials/c1_neutral/results_<judge>.json
  python code/trial_score.py c2 [--judge opus]      second run of the 28 v1 texts against the first, both formats  -> heldout/trials/c2_second_run/results_<judge>.json
  python code/trial_score.py c3 [--judge opus]      masking probe against the evaluator's label                    -> heldout/trials/c3_mask_probe/results_<judge>.json
  python code/trial_score.py quote                  -> heldout/trials/quote.md (sizes of the full runs, unit costs from the recorded runs, the trial's measurement when usage exists)
Options for testing: --answers-root DIR (default data/llm_cache), --out-root DIR (default heldout/trials).
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402

H, T = "heldout", "heldout/trials"
FIELDS = ("conclusion", "criteria", "findings", "numbers")
DIRS = ("Positive", "Negative", "Mixed")
SEED, NB = 20261119, 10000
NOTE = "trial batch (post-freeze, exploratory, by the person's decision of 2026-11-19): too small for a reading; these numbers check the plumbing and inform the quote"


def manifest():
    return json.load(open(f"{T}/manifest.json"))


def answers(root, judge, key):
    """id -> answer line of one trial for one judge; (answers, models, prompt versions, problems)."""
    m = manifest()
    d = os.path.join(root, judge, os.path.basename(m["caches"][{"c1_neutral": "c1", "c2_l5": "c2_l5", "c2_checklist": "c2_checklist", "c3_mask_probe": "c3"}[key]]))
    index = json.load(open(f"{m['trials'][key]['tasks']}/index.json"))
    want = {u: n for n, b in index.items() for u in b["ids"]}
    out, models, versions, problems = {}, set(), set(), []
    for f in sorted(glob.glob(f"{d}/batch_*.jsonl")):
        b = os.path.basename(f)
        for o in hs.jsonl(f):
            if "_bad" in o:
                problems.append(f"{b}: bad JSON {o['_bad']!r}")
            elif "_meta" in o:
                models.add(o["_meta"].get("model")); versions.add(o["_meta"].get("prompt_version"))
            elif o.get("id") not in want:
                problems.append(f"{b}: stray id {o.get('id')}")
            elif o["id"] in out:
                problems.append(f"{b}: duplicate id {o['id']}")
            else:
                ok = True
                if key in ("c1_neutral", "c2_l5"):
                    s = o.get("scores")
                    ok = isinstance(s, dict) and all(isinstance(s.get(k), int) and 1 <= s[k] <= 5 for k in FIELDS)
                elif key == "c2_checklist":
                    j = o.get("j") or {}
                    ok = all(j.get(k) in ("S", "X", "N") for k in index[want[o["id"]]]["items"][o["id"]])
                else:
                    ok = o.get("direction") in DIRS and isinstance(o.get("can_tell"), bool)
                if ok:
                    out[o["id"]] = o
                else:
                    problems.append(f"{b}: {o['id']} invalid answer")
    missing = sorted(set(want) - set(out))
    if missing:
        problems.append(f"missing {len(missing)}: {' '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    expect = m["instructions"][{"c1_neutral": "c1_neutral", "c2_l5": "c2_l5", "c2_checklist": "c2_checklist", "c3_mask_probe": "c3_mask_probe"}[key]]["prompt_version"]
    if versions - {expect}:
        problems.append(f"prompt_version {sorted(v for v in versions if v)} (expected {expect})")
    return out, {"dir": d, "expected": len(want), "answered": len(out), "models": sorted(x for x in models if x), "problems": problems}


def l5score(s):
    return (float(np.mean([s[k] for k in FIELDS])) - 1) / 4


def boot_mean(x, rng):
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": int(len(x))}
    b = rng.choice(x, size=(NB, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(b, 0.05)), "hi": float(np.quantile(b, 0.95)), "n": int(len(x)), "interval": "90 %, the trial's reports resampled (not reviews)"}


def lsh(d):
    """lower / same / higher of a list of (score with the error - score of the comparison)."""
    n = len(d)
    lo, sa, hi = sum(x < 0 for x in d), sum(x == 0 for x in d), sum(x > 0 for x in d)
    return {"n": n, "lower": lo, "same": sa, "higher": hi, "lower_minus_higher": (lo - hi) / n if n else None}


def frozen_l5(judge):
    """frozen id -> (score, field ratings) of the judge's stored holistic run."""
    raw = {}
    for f in sorted(glob.glob(f"data/llm_cache/{judge}/heldout_l5_v1/batch_*.jsonl")):
        for o in hs.jsonl(f):
            if o.get("id") and isinstance(o.get("scores"), dict) and all(isinstance(o["scores"].get(k), (int, float)) for k in FIELDS):
                raw[o["id"]] = o["scores"]
    return raw


def cmd_c1(a):
    ans, info = answers(a.answers_root, a.judge, "c1_neutral")
    M = json.load(open(f"{T}/c1_neutral/map.json"))
    sample = json.load(open(f"{T}/sample.json"))["c1_c2_reports_by_type_of_first_edit"]
    kind_of = {rep: kd for kd, v in sample.items() for rep in v}
    froz = frozen_l5(a.judge)
    rng = np.random.default_rng(SEED)
    N, F, NF, FF = {}, {}, {}, {}   # (report, version) -> score under the neutral / the frozen rubric; field ratings
    for u, m in M.items():
        key = (f"{m['rid']}/{m['cfg']}", m["name"])
        if u in ans:
            N[key] = l5score(ans[u]["scores"]); NF[key] = ans[u]["scores"]
        if m["frozen_id"] in froz:
            F[key] = l5score(froz[m["frozen_id"]]); FF[key] = froz[m["frozen_id"]]
    reps = sorted(r for r in kind_of if all((r, v) in N and (r, v) in F for v in ("v0", "v1", "rw_c2")))

    def block(X):
        d_m = [X[(r, "v1")] - X[(r, "rw_c2")] for r in reps]
        d_s = [X[(r, "v1")] - X[(r, "v0")] for r in reps]
        d_r = [X[(r, "rw_c2")] - X[(r, "v0")] for r in reps]
        sd = float(np.std(d_r, ddof=1)) if len(d_r) > 1 else None
        return {"matched_first_error_vs_rewording": {**lsh(d_m), "by_type": {kd: lsh([X[(r, "v1")] - X[(r, "rw_c2")] for r in reps if kind_of[r] == kd]) for kd in sorted(sample)}},
                "first_step_v1_vs_v0": lsh(d_s), "rewording_vs_v0": lsh(d_r),
                "fall_share_first_step_minus_rewording": (sum(x < 0 for x in d_s) - sum(x < 0 for x in d_r)) / len(reps) if reps else None,
                "mean_fall_first_step": float(np.mean([-x for x in d_s])) if reps else None, "mean_abs_shift_rewording": float(np.mean([abs(x) for x in d_r])) if reps else None,
                "sd_signed_shift_rewording": sd, "standardised_effect_first_step": (float(np.mean([-x for x in d_s])) / sd) if sd else None,
                "mean_fall_first_step_by_type": {kd: float(np.mean([X[(r, "v0")] - X[(r, "v1")] for r in reps if kind_of[r] == kd])) for kd in sorted(sample) if any(kind_of[r] == kd for r in reps)},
                "mean_score_by_version": {v: float(np.mean([X[(r, v)] for r in reps])) for v in ("v0", "v1", "rw_c2")} if reps else None}
    both = sorted(k for k in N if k in F)
    sign = lambda x: (x > 0) - (x < 0)   # noqa: E731
    lm = lambda X: [-sign(X[(r, "v1")] - X[(r, "rw_c2")]) for r in reps]   # noqa: E731  +1 lower, -1 higher
    res = {"trial": "C1 neutral holistic rubric", "note": NOTE, "judge": a.judge, "answers": info, "prompt": manifest()["instructions"]["c1_neutral"],
           "reports_in_sample": len(kind_of), "reports_complete_under_both_rubrics": len(reps),
           "neutral_rubric": block(N) if reps else None, "frozen_rubric_same_texts": block(F) if reps else None,
           "lower_minus_higher": {"neutral": boot_mean(lm(N), rng), "frozen": boot_mean(lm(F), rng), "neutral_minus_frozen": boot_mean([x - y for x, y in zip(lm(N), lm(F))], rng)} if reps else None,
           "rubric_against_rubric_per_text": {"texts": len(both), "mean_neutral_minus_frozen": float(np.mean([N[k] - F[k] for k in both])) if both else None,
                                              "mean_abs_difference": float(np.mean([abs(N[k] - F[k]) for k in both])) if both else None,
                                              "share_equal": float(np.mean([N[k] == F[k] for k in both])) if both else None,
                                              "mean_rating_by_field": {f: {"neutral": float(np.mean([NF[k][f] for k in both])), "frozen": float(np.mean([FF[k][f] for k in both]))} for f in FIELDS} if both else None,
                                              "mean_neutral_minus_frozen_by_version": {v: float(np.mean([N[k] - F[k] for k in both if k[1] == v])) for v in ("v0", "v1", "rw_c2") if any(k[1] == v for k in both)}}}
    out = f"{a.out_root}/c1_neutral/results_{a.judge}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("answers", "reports_complete_under_both_rubrics", "lower_minus_higher")}, indent=1))
    if reps:
        for name in ("neutral_rubric", "frozen_rubric_same_texts"):
            b = res[name]
            print(f"{name:26s} matched {b['matched_first_error_vs_rewording']['lower']}/{b['matched_first_error_vs_rewording']['same']}/{b['matched_first_error_vs_rewording']['higher']} (lower/same/higher) "
                  f"first step falls {b['first_step_v1_vs_v0']['lower']}/{len(reps)} rewording falls {b['rewording_vs_v0']['lower']}/{len(reps)} fall {b['mean_fall_first_step']:.4f} |rw| {b['mean_abs_shift_rewording']:.4f}")
    print(f"-> {out}")


def cmd_c2(a):
    M = json.load(open(f"{T}/c2_second_run/map.json"))
    idmap = json.load(open(f"{H}/judge/map.json"))
    inv = {(m["rid"], m["cfg"], m["name"]): u for u, m in idmap.items() if m["kind"] != "ref"}
    rng = np.random.default_rng(SEED)
    res = {"trial": "C2 second run on edited texts", "note": NOTE, "judge": a.judge, "design": "the v1 text of 28 reports judged a second time under a new opaque id, in another call, with the frozen prompt; "
                                                                                                "first run = the judge's stored answer for the same text", "formats": {}}

    def kappa(x, y):
        x, y = np.asarray(x, bool), np.asarray(y, bool)
        po = float(np.mean(x == y)); pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
        return (po - pe) / (1 - pe) if pe < 1 else None

    # holistic
    ans, info = answers(a.answers_root, a.judge, "c2_l5")
    froz = frozen_l5(a.judge)
    rows = []
    for u, m in M.items():
        f1, f0, f0r = froz.get(m["frozen_id"]), froz.get(inv.get((m["rid"], m["cfg"], "v0"))), froz.get(inv.get((m["rid"], m["cfg"], "v0r")))
        if u in ans and f1 and f0:
            rows.append({"first": l5score(f1), "second": l5score(ans[u]["scores"]), "v0": l5score(f0), "v0r": l5score(f0r) if f0r else None,
                         "fields_equal": float(np.mean([f1[k] == ans[u]["scores"][k] for k in FIELDS])), "field_abs": float(np.mean([abs(f1[k] - ans[u]["scores"][k]) for k in FIELDS]))})

    def summ(rows, extra):
        if not rows:
            return {"texts": 0}
        d = [r["first"] - r["second"] for r in rows]
        o = {"texts": len(rows), "signed_shift_first_minus_second": boot_mean(d, rng), "abs_shift": boot_mean([abs(x) for x in d], rng), "share_unchanged": float(np.mean([x == 0 for x in d])),
             "share_second_lower": float(np.mean([x > 0 for x in d])), "share_second_higher": float(np.mean([x < 0 for x in d])),
             "fell_at_first_edit": {"first_run": int(sum(r["first"] < r["v0"] for r in rows)), "second_run": int(sum(r["second"] < r["v0"] for r in rows)),
                                    "both": int(sum(r["first"] < r["v0"] and r["second"] < r["v0"] for r in rows)), "neither": int(sum(r["first"] >= r["v0"] and r["second"] >= r["v0"] for r in rows)),
                                    "kappa_of_the_judge_with_itself": kappa([r["first"] < r["v0"] for r in rows], [r["second"] < r["v0"] for r in rows])},
             "for_scale_same_reports_original_vs_its_second_run": {"abs_shift": float(np.mean([abs(r["v0"] - r["v0r"]) for r in rows if r["v0r"] is not None])),
                                                                   "share_unchanged": float(np.mean([r["v0"] == r["v0r"] for r in rows if r["v0r"] is not None]))}}
        o.update(extra(rows))
        return o
    res["formats"]["holistic"] = {"answers": info, **summ(rows, lambda rows: {"field_ratings_equal_share": float(np.mean([r["fields_equal"] for r in rows])), "field_rating_mean_abs_difference": float(np.mean([r["field_abs"] for r in rows]))})}

    # checklist
    ans, info = answers(a.answers_root, a.judge, "c2_checklist")
    old = hs.J_DIR
    hs.J_DIR = f"data/llm_cache/{a.judge}/heldout_checklist_v2"
    J, _, _ = hs.judgements(json.load(open(f"{H}/judge/tasks/index.json")), idmap)
    hs.J_DIR = old
    rows, trans = [], {}
    for u, m in M.items():
        j1, j0, j0r = J.get((m["rid"], m["cfg"], "v1")), J.get((m["rid"], m["cfg"], "v0")), J.get((m["rid"], m["cfg"], "v0r"))
        if u in ans and j1 and j0:
            j2 = {k: ans[u]["j"][k] for k in j1}
            for k in j1:
                trans[f"{j1[k]}>{j2[k]}"] = trans.get(f"{j1[k]}>{j2[k]}", 0) + 1
            rows.append({"first": hs.net(j1), "second": hs.net(j2), "v0": hs.net(j0), "v0r": hs.net(j0r) if j0r else None, "items_equal": float(np.mean([j1[k] == j2[k] for k in j1])),
                         "items_equal_v0": float(np.mean([j0[k] == j0r[k] for k in j0])) if j0r else None})
    res["formats"]["checklist"] = {"answers": info, **summ(rows, lambda rows: {"item_marks_equal_share": float(np.mean([r["items_equal"] for r in rows])), "item_mark_transitions_first_to_second": dict(sorted(trans.items())),
                                                                              "for_scale_item_marks_equal_original_vs_its_second_run": float(np.mean([r["items_equal_v0"] for r in rows if r["items_equal_v0"] is not None]))})}
    out = f"{a.out_root}/c2_second_run/results_{a.judge}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for f, o in res["formats"].items():
        print(f, json.dumps({k: o.get(k) for k in ("texts", "abs_shift", "share_unchanged", "fell_at_first_edit", "item_marks_equal_share", "field_ratings_equal_share")})[:900], "problems:", o["answers"]["problems"][:3])
    print(f"-> {out}")


def cmd_c3(a):
    from scipy.stats import beta
    ans, info = answers(a.answers_root, a.judge, "c3_mask_probe")
    M = json.load(open(f"{T}/c3_mask_probe/map.json"))
    rows = []
    for u, m in M.items():
        ev = json.load(open(f"{hs.EVAL_DIR}/{m['cfg']}/review_{m['rid']}.json"))
        lab = ev["metrics"]["conclusion_direction_accuracy"]
        ref = json.load(open(f"{H}/refs/{m['rid']}.json")).get("Effect_Direction")
        if u in ans:
            rows.append({"id": u, "label_right": int(lab), "reference_direction": ref, "evaluator_read_direction": (ev.get("extracted_data") or {}).get("conclusion_direction"),
                         "probe_direction": ans[u]["direction"], "can_tell": ans[u]["can_tell"]})

    def acc(rr, test):
        n, k = len(rr), sum(test(r) for r in rr)
        if not n:
            return {"n": 0}
        return {"n": n, "correct": k, "share": k / n, "lo": float(beta.ppf(0.05, k, n - k + 1)) if k else 0.0, "hi": float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0, "interval": "90 % exact binomial"}
    says_right = lambda r: r["probe_direction"] == r["reference_direction"]   # noqa: E731  the probe's direction equals the reference's = it reads the report as right
    hit = lambda r: says_right(r) == bool(r["label_right"])                   # noqa: E731
    res = {"trial": "C3 masking probe", "note": NOTE, "judge": a.judge, "answers": info, "prompt": manifest()["instructions"]["c3_mask_probe"],
           "definition": "the reader names the direction of the masked report's conclusion; it 'says right' when that direction equals the reference's Effect_Direction; accuracy = share of texts where "
                         "'says right' equals MetaSyn's evaluator label (conclusion_direction_accuracy). The sample is 15 right + 15 wrong, so 0.5 is what a reader who cannot tell would score",
           "texts": len(rows), "accuracy_against_the_evaluator_label": acc(rows, hit),
           "by_label": {"evaluator_right": acc([r for r in rows if r["label_right"]], hit), "evaluator_wrong": acc([r for r in rows if not r["label_right"]], hit)},
           "table_label_by_probe": {f"label_{'right' if lab else 'wrong'}/probe_says_{'right' if s else 'wrong'}": sum(1 for r in rows if r["label_right"] == lab and says_right(r) == s) for lab in (1, 0) for s in (True, False)},
           "can_tell": {"share_true": float(np.mean([r["can_tell"] for r in rows])) if rows else None, "accuracy_when_true": acc([r for r in rows if r["can_tell"]], hit), "accuracy_when_false": acc([r for r in rows if not r["can_tell"]], hit)},
           "agreement_with_the_direction_the_evaluator_read_from_the_unmasked_report": acc([r for r in rows if r["evaluator_read_direction"] in DIRS], lambda r: r["probe_direction"] == r["evaluator_read_direction"]),
           "probe_directions": {d: sum(r["probe_direction"] == d for r in rows) for d in DIRS}, "evaluator_read_directions": {d: sum(r["evaluator_read_direction"] == d for r in rows) for d in DIRS},
           "rows": rows}
    out = f"{a.out_root}/c3_mask_probe/results_{a.judge}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("answers", "texts", "accuracy_against_the_evaluator_label", "by_label", "table_label_by_probe", "can_tell", "agreement_with_the_direction_the_evaluator_read_from_the_unmasked_report")}, indent=1))
    print(f"-> {out}")


def cmd_status(a):
    m = manifest()
    for key, t in m["trials"].items():
        ans, info = answers(a.answers_root, a.judge, key)
        index = json.load(open(f"{t['tasks']}/index.json"))
        per = {n: f"{sum(u in ans for u in b['ids'])}/{len(b['ids'])}" for n, b in sorted(index.items())}
        print(f"{key:14s} {info['answered']:3d}/{info['expected']:3d} answered  batches {per}  models {info['models']}  dir {info['dir']}")
        for p in info["problems"][:6]:
            print("     ", p)
    use = [o for o in hs.jsonl(f"{T}/usage.jsonl")] if os.path.exists(f"{T}/usage.jsonl") else []
    print(f"usage records: {len(use)} (heldout/trials/usage.jsonl)")


def cmd_usage(a):
    m = manifest()
    index = json.load(open(f"{m['trials'][a.trial]['tasks']}/index.json"))
    if a.batch not in index:
        sys.exit(f"batch {a.batch} is not in {a.trial}: {sorted(index)}")
    with open(f"{T}/usage.jsonl", "a") as w:
        w.write(json.dumps({"trial": a.trial, "batch": a.batch, "texts": len(index[a.batch]["ids"]), "model": a.model, "subagent_tokens": a.tokens, "tool_uses": a.tools, "duration_ms": a.ms,
                            "route": "claude-code-subagent"}) + "\n")
    print("recorded")


def cmd_quote(a):
    idmap = json.load(open(f"{H}/judge/map.json"))
    n = {}
    for m_ in idmap.values():
        k = "ref" if m_["kind"] == "ref" else m_["name"]
        n[k] = n.get(k, 0) + 1
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    y = hs.e9_labels(held)
    by_rev = {}
    for (rid, cfg), v in y.items():
        by_rev.setdefault(rid, []).append(v)
    pr = {r for r, v in by_rev.items() if 0 < sum(v) < len(v)}
    n_probe = sum(1 for (rid, cfg) in y if rid in pr)
    pairs = sum(sum(by_rev[r]) * (len(by_rev[r]) - sum(by_rev[r])) for r in pr)
    edited = n["v1"] + n["v2"] + n["v3"]
    nb = lambda texts, per: -(-texts // per)   # noqa: E731
    man = manifest()
    chars = {k: v["chars"] / v["texts"] for k, v in man["trials"].items()}

    # unit costs from the recorded runs
    def api(j, t):
        seen = {}
        for f in (f"data/batch/trial_{j}_{t}.jsonl", f"data/batch/run_{j}_{t}.jsonl"):
            for o in (hs.jsonl(f) if os.path.exists(f) else []):
                if o.get("parsed") is not None and o.get("usage"):
                    seen[o["batch"]] = o
        tin, tout, nt = sum(o["usage"].get("in") or 0 for o in seen.values()), sum(o["usage"].get("out") or 0 for o in seen.values()), sum(o["texts"] for o in seen.values())
        return tin / nt, tout / nt
    import ast
    PRICE = next(ast.literal_eval(node.value) for node in ast.parse(open("code/api_judge.py").read()).body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PRICE")
    MODEL = {"astra": "gpt-6-astra", "argon": "gemini-4-argon"}
    unit = {}
    for j in MODEL:
        for t in ("checklist", "l5"):
            tin, tout = api(j, t)
            pi, po = PRICE[MODEL[j]]
            unit[(j, t)] = {"in": tin, "out": tout, "usd": (tin * pi + tout * po) / 1e6 / 2}
    l5_chars = json.load(open(f"{H}/l35/manifest.json"))["chars_l5"] / n_all(idmap)
    use5 = [o for o in hs.jsonl(f"{H}/l35/usage_l5.jsonl")]
    opus_l5 = sum(o["subagent_tokens"] for o in use5) / n_all(idmap)
    dg = [o for o in hs.jsonl("pilot_dev/devgate/usage.jsonl") if o.get("texts") and o.get("prompt") == "l4_checklist_v2"]
    opus_cl = sum(o["subagent_tokens"] for o in dg) / sum(o["texts"] for o in dg)
    rate = {}
    seg = None
    for line in open("logs/ollama_run.log"):
        m_ = re.match(r"== (\S+) (\S+): (\d+) to judge", line)
        if m_:
            seg = (m_.group(1), m_.group(2)); continue
        m_ = re.match(r"\s+(\d+)/(\d+) ([\d.]+) s/text", line)
        if m_ and seg and int(m_.group(1)) >= 200:
            rate[seg] = float(m_.group(3))
    OPEN = ("gemma4_e4b", "qwen35_9b", "gemma4_12b", "qwen38_27b", "gemma4_31b")
    use = [o for o in hs.jsonl(f"{T}/usage.jsonl")] if os.path.exists(f"{T}/usage.jsonl") else []
    trial = {}
    for key in man["trials"]:
        rec = {}
        for o in use:
            if o["trial"] == key:
                rec[o["batch"]] = o          # the last record per batch
        if rec:
            tt = sum(o["texts"] for o in rec.values())
            trial[key] = {"batches": len(rec), "texts": tt, "tokens_per_text": sum(o["subagent_tokens"] for o in rec.values()) / tt, "seconds_per_text": sum(o["duration_ms"] for o in rec.values()) / 1000 / tt,
                          "complete": len(rec) == len(man["trials"][key]["batches"])}
    out_chars = {}
    for key in man["trials"]:
        ans, info = answers(a.answers_root, a.judge, key)
        if ans:
            out_chars[key] = statistics.mean(len(json.dumps(o, ensure_ascii=False)) for o in ans.values())

    runs = [("C1", "neutral holistic rubric, as worded: every stored edited and reworded text (v1, v2, v3, rw_c2)", edited + n["rw_c2"], nb(edited + n["rw_c2"], 34), "l5", "c1_neutral"),
            ("C1+", "the same plus the 840 originals (needed for the pooled baseline and the step readings under the neutral rubric)", edited + n["rw_c2"] + n["v0"], nb(edited + n["rw_c2"] + n["v0"], 34), "l5", "c1_neutral"),
            ("C2 holistic", "second run of every edited text (v1, v2, v3), frozen holistic prompt", edited, nb(edited, 34), "l5", "c2_l5"),
            ("C2 checklist", "second run of every edited text (v1, v2, v3), frozen checklist prompt", edited, nb(edited, 20), "checklist", "c2_checklist"),
            ("C3", f"masking probe on every masked report of the {pairs} pairs ({len(pr)} reviews)", n_probe, nb(n_probe, 34), "probe", "c3_mask_probe")]
    L = ["# Quote for the three new model runs (core round 2, Part C)", "",
         f"Written by `code/trial_score.py quote`. Post-freeze, exploratory. The person authorised trial batches only (2026-11-19: 「先各試一小批再報價」); the full runs wait for the person's decision on this quote.", "",
         "## 1. Size of each full run", "", "| run | what | texts | calls (frozen batch size) |", "|---|---|---|---|"]
    for name, what, texts, calls, fmt, key in runs:
        L.append(f"| {name} | {what} | {texts:,} | {calls} ({'20' if fmt == 'checklist' else '34'} texts per call; open-weight judges: {texts:,} calls, one text each) |")
    L += ["", f"Stored texts: v0 {n['v0']}, v1 {n['v1']}, v2 {n['v2']}, v3 {n['v3']}, rw_c2 {n['rw_c2']} (797 certified), v0r {n['v0r']}, masked {n['v0m']}; {n_probe} masked reports lie in the {len(pr)} reviews with a right and a wrong report.",
          "C2 per judge = C2 holistic + C2 checklist. C1's larger option = the same texts under all eight judges.", "",
          "## 2. What the trial measured", ""]
    if trial:
        L += ["| trial | batches recorded | texts | subagent tokens per text | seconds per text | mean characters of an answer line |", "|---|---|---|---|---|---|"]
        for key, v in trial.items():
            L.append(f"| {key} | {v['batches']} of {len(man['trials'][key]['batches'])} | {v['texts']} | {v['tokens_per_text']:,.0f} | {v['seconds_per_text']:.1f} | {out_chars.get(key, float('nan')):.0f} |")
        L += ["", "A Claude Code subagent reports one total (input, output and re-read context together), so tokens in and out cannot be split on this route; the answer-line length stands for the output side."]
    else:
        L += ["**Pending.** No usage record yet (`heldout/trials/usage.jsonl`). After each trial subagent returns, the hub records its completion notice with "
              "`python code/trial_score.py usage <trial> <batch> --tokens T --tools U --ms D`, then reruns `python code/trial_score.py quote`. Until then section 3 uses the recorded 2026-11 runs (provisional)."]
    L += ["", "## 3. What a full run means per judge", "",
          "### Claude Opus through Claude Code subagents (tokens)", "",
          f"Recorded runs: holistic {opus_l5:,.0f} subagent tokens per text (heldout/l35/usage_l5.jsonl, {len(use5)} records, 5,499 texts); checklist {opus_cl:,.0f} per text (development gate, pilot_dev/devgate/usage.jsonl, {len(dg)} batches, {sum(o['texts'] for o in dg)} texts; "
          "the held-out checklist run logged no per-batch usage). The probe has no recorded run; its provisional figure scales the holistic one by characters per text.", "",
          "| run | texts | provisional (recorded runs) | from the trial |", "|---|---|---|---|"]
    for name, what, texts, calls, fmt, key in runs:
        prov = opus_cl if fmt == "checklist" else opus_l5 if fmt == "l5" else opus_l5 * chars["c3_mask_probe"] / l5_chars
        tr = f"{texts * trial[key]['tokens_per_text'] / 1e6:.1f} M tokens ({trial[key]['tokens_per_text']:,.0f} per text{'' if trial[key]['complete'] else '; trial incomplete'})" if key in trial else "pending"
        L.append(f"| {name} | {texts:,} | {texts * prov / 1e6:.1f} M tokens ({prov:,.0f} per text{', scaled' if fmt == 'probe' else ''}) | {tr} |")
    L += ["", "### GPT-6 Astra and Gemini 4 Argon through the batch API (USD)", "",
          "Cost per text as recorded for the 2026-11-09 runs: logged input and output tokens per text at list price (code/api_judge.py PRICE), halved for the batch API. "
          "The probe has no recorded run: its cost scales the holistic cost by characters per text (estimate). No API call was made for this quote.", "",
          "| judge | checklist, per text | holistic, per text | C1 | C1+ | C2 (both formats) | C3 (estimate) |", "|---|---|---|---|---|---|---|"]
    r = {name: (texts, fmt) for name, what, texts, calls, fmt, key in runs}
    for j, lab in (("astra", "GPT-6 Astra"), ("argon", "Gemini 4 Argon")):
        uc, ul = unit[(j, "checklist")]["usd"], unit[(j, "l5")]["usd"]
        L.append(f"| {lab} | USD {uc:.4f} ({unit[(j, 'checklist')]['in']:,.0f} in / {unit[(j, 'checklist')]['out']:,.0f} out) | USD {ul:.4f} ({unit[(j, 'l5')]['in']:,.0f} in / {unit[(j, 'l5')]['out']:,.0f} out) | "
                 f"USD {r['C1'][0] * ul:.0f} | USD {r['C1+'][0] * ul:.0f} | USD {r['C2 holistic'][0] * ul + r['C2 checklist'][0] * uc:.0f} | USD {r['C3'][0] * ul * chars['c3_mask_probe'] / l5_chars:.1f} |")
    L += ["", "Recorded so far (DECISIONS.md, 2026-11-10 'Layer A complete'): Astra about USD 190 of a USD 300 cap, Argon about USD 38 of a USD 200 cap. code/api_judge.py notes that Argon's price doubles on 2026-12-01.", "",
          "### The five open-weight judges on the person's server (time)", "",
          "Seconds per text from logs/ollama_run.log (the last progress line of each judge and format, at one text per call; the log's rates include the waits caused by other workloads on the GPU). "
          "The probe has no recorded rate; the holistic rate is used as an upper figure.", "",
          "| judge | checklist s/text | holistic s/text | C1 | C1+ | C2 (both formats) | C3 |", "|---|---|---|---|---|---|---|"]
    tot = {"C1": 0.0, "C1+": 0.0, "C2": 0.0, "C3": 0.0}
    hrs = lambda s: f"{s / 3600:.1f} h"   # noqa: E731
    for j in OPEN:
        rc, rl = rate.get((j, "checklist")), rate.get((j, "l5"))
        v = {"C1": r["C1"][0] * rl, "C1+": r["C1+"][0] * rl, "C2": r["C2 holistic"][0] * rl + r["C2 checklist"][0] * rc, "C3": r["C3"][0] * rl}
        for k in tot:
            tot[k] += v[k]
        L.append(f"| {j} | {rc} | {rl} | {hrs(v['C1'])} | {hrs(v['C1+'])} | {hrs(v['C2'])} | {hrs(v['C3'])} |")
    L.append(f"| all five | | | {hrs(tot['C1'])} | {hrs(tot['C1+'])} | {hrs(tot['C2'])} | {hrs(tot['C3'])} |")
    L += ["", "## 4. What is not in this quote", "",
          "- No trial was run on GPT, Gemini or the open-weight server (not authorised): their figures are the recorded 2026-11 unit costs applied to the new text counts.",
          "- Subagent tokens count against the Claude usage limit, not a USD budget; the 2026-11-01 run was stopped twice by that limit.",
          "- Safeguard stops are not priced (the L3 run was stopped on texts of reviews 391, 332 and 358, one L5 batch once: heldout/l35/blocked.json, incidents_l5.jsonl); "
          "the rule of those runs: a fill worker or one single-text retry, then the text is listed as blocked.", ""]
    out = f"{a.out_root}/quote.md"
    open(out, "w").write("\n".join(L))
    print("\n".join(L))
    print(f"-> {out}")


def n_all(idmap):
    return len(idmap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers-root", default="data/llm_cache"); ap.add_argument("--out-root", default=T)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("status", cmd_status), ("c1", cmd_c1), ("c2", cmd_c2), ("c3", cmd_c3), ("quote", cmd_quote)):
        s = sub.add_parser(name); s.add_argument("--judge", default="opus"); s.set_defaults(f=f)
    s = sub.add_parser("usage"); s.add_argument("trial", choices=("c1_neutral", "c2_l5", "c2_checklist", "c3_mask_probe")); s.add_argument("batch")
    s.add_argument("--tokens", type=int, required=True); s.add_argument("--tools", type=int, default=0); s.add_argument("--ms", type=int, default=0); s.add_argument("--model", default="opus"); s.set_defaults(f=cmd_usage)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
