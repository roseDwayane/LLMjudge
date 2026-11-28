"""g-devgate, step 2 (dev only): read the checklist judgements (Opus, isolated) of the real-mix ladder, the certified
rewordings, the reruns and the references, and the edit classification, and compute what the gate reads - fixed in
advance in experiment_plan.json (g-devgate) and gen_6's argument:

  delta_tau     per review tau_x(CL_net) - tau_x(L2 SPECTER2 token F1) over versions v0-v3 of the real-mix ladder
                (cross-report pairs, ties as no evidence); mean, 90 % interval (cluster bootstrap), per-review SD
  invariance    D_rw = mean CL(v0) - CL(rw_c2) over certified rewordings, D_re = mean CL(v0) - CL(v0 rerun); per review,
                then over reviews (90 % intervals); per-text absolute shifts beside
  agreement     share of items judged alike in v0 and its rerun; reference self-check (share S on the 14 references)
  oracle        an edit touching items (edit classification) turns them X or N in the intact judgements; tau_x of the
                oracle; arbitrable share p_arb, per-edit change d_o, between-report SD sigma_b, index p_arb x d_o / sigma_b
Readings: self-check >= 0.95, agreement >= 0.90, oracle index >= 0.19 (else the committed density doubling);
Delta_tau < 0.15 -> supported branch unlikely; D_rw or D_re 90 % interval outside +/- 0.02 -> invariance at risk.

usage: python code/devgate_score.py   (run dir) -> pilot_dev/devgate/results_devgate.json
"""
import glob
import json
import os

import numpy as np

INP = "data/prior_inputs"     # byte-identical copies of the first registration's files (the register reads inside the run)
OUT = "pilot_dev/devgate"
LEVELS = ("v0", "v1", "v2", "v3")
RNG = np.random.default_rng(20261031)


def boot(x, n=10000, q=(0.05, 0.95)):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": int(len(x))}
    bs = RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "n": int(len(x)),
            "lo": float(np.quantile(bs, q[0])), "hi": float(np.quantile(bs, q[1]))}


def tau_x(rows):
    """rows: (report, level, score); cross-report pairs at different levels; a score tie counts as no evidence."""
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
    return (sum(v == "S" for v in j.values()) - sum(v == "X" for v in j.values())) / len(j)


def judgements(index, idmap):
    out, models, problems = {}, set(), []
    for name, b in sorted(index.items()):
        f = f"data/llm_cache/opus/devgate_checklist_v2/batch_{name}.jsonl"
        got = {}
        if os.path.exists(f):
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    problems.append(f"{name}: bad line")
                    continue
                if "_meta" in o:
                    models.add(o["_meta"].get("model"))
                elif o.get("id") in b["items"]:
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
    for f in sorted(glob.glob("data/llm_cache/sonnet/devgate_editclass_v1/review_*.jsonl")):
        rid = os.path.basename(f)[7:-6]
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if "_meta" not in o:
                # one file per review: an id written without its "<review>/" prefix is that review's (cache kept as written)
                e = o["edit"] if "/" in o["edit"] else f"{rid}/{o['edit']}"
                cls[e] = [(x["item"], x["effect"]) for x in o.get("items", []) if x.get("effect") in ("X", "N")]
    return cls


def main():
    idmap = json.load(open(f"{OUT}/map.json"))
    index = json.load(open(f"{OUT}/tasks/index.json"))
    J, models, problems = judgements(index, idmap)
    refs = sorted({m["rid"] for m in idmap.values()})
    cert = json.load(open(f"{INP}/certify_reword_v2.json"))["items"]
    l2_all = json.load(open(f"{INP}/scores_v2.json"))["L2_specter_tokF1"]
    audit = json.load(open(f"{INP}/ladder_v2_audit.json"))["reports"]
    ecls = edit_classes()
    edit_log = {}
    for f in sorted(glob.glob(f"{INP}/edit_v2/review_*.jsonl")):
        for line in open(f):
            o = json.loads(line)
            if "_meta" not in o:
                edit_log[o["report"]] = o["edits"]

    CL = {k: net(j) for k, j in J.items() if k[0] != "ref"}
    L2 = {}
    for k in CL:
        if k[2] in LEVELS:
            s = l2_all.get(f"{k[0]}/{k[1]}/{k[2]}")
            if s is not None:
                L2[k] = s
    res = {"judge_models": models, "judged": len(J), "expected": len(idmap), "n_problems": len(problems),
           "problems": problems[:20], "reviews": len(refs)}

    # reference self-check
    rj = [v for r in refs for v in J.get(("ref", r), {}).values()]
    res["reference_self_check_S"] = float(np.mean([v == "S" for v in rj])) if rj else None

    # ladder: per review tau_x of CL and L2 over v0-v3, cross-report
    per = {}
    for rid in refs:
        rows_cl = [(k[1], int(k[2][1]), s) for k, s in CL.items() if k[0] == rid and k[2] in LEVELS]
        rows_l2 = [(k[1], int(k[2][1]), s) for k, s in L2.items() if k[0] == rid]
        tc, tl = tau_x(rows_cl), tau_x(rows_l2)
        if np.isfinite(tc) and np.isfinite(tl):
            per[rid] = {"tau_CL": tc, "tau_L2": tl, "delta": tc - tl}
    res["ladder"] = {"tau_x_CL": boot([v["tau_CL"] for v in per.values()]),
                     "tau_x_L2": boot([v["tau_L2"] for v in per.values()]),
                     "delta_tau": boot([v["delta"] for v in per.values()]), "per_review": per,
                     "mean_CL_by_level": {lv: float(np.mean([s for k, s in CL.items() if k[2] == lv])) for lv in LEVELS}}

    # invariance: signed shifts per review, then over reviews
    rw, re_, rw_abs, re_abs = {}, {}, [], []
    for (rid, cfg, name), s0 in CL.items():
        if name != "v0":
            continue
        if cert.get(f"{rid}/{cfg}/rw_c2", {}).get("ok") and (rid, cfg, "rw_c2") in CL:
            d = s0 - CL[(rid, cfg, "rw_c2")]
            rw.setdefault(rid, []).append(d)
            rw_abs.append(abs(d))
        if (rid, cfg, "v0r") in CL:
            d = s0 - CL[(rid, cfg, "v0r")]
            re_.setdefault(rid, []).append(d)
            re_abs.append(abs(d))
    res["invariance"] = {"D_rw": boot([np.mean(v) for v in rw.values()]),
                         "D_re": boot([np.mean(v) for v in re_.values()]),
                         "abs_shift_rewording_per_text": float(np.mean(rw_abs)) if rw_abs else None,
                         "abs_shift_rerun_per_text": float(np.mean(re_abs)) if re_abs else None,
                         "n_rewordings_certified": len(rw_abs), "n_reruns": len(re_abs)}

    # two-run item agreement on intact reports
    agree = [float(np.mean([J[(r, c, "v0")][i] == J[(r, c, "v0r")][i] for i in J[(r, c, "v0")]]))
             for (r, c, n) in (k for k in J if k[0] != "ref") if n == "v0" and (r, c, "v0r") in J]
    res["two_run_item_agreement"] = boot(agree)

    # oracle and the arbitrable share
    touched, d_o, oracle, per_or = [], [], {}, {}
    for rep, a in audit.items():
        rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        j0 = J.get((rid, cfg, "v0"))
        if j0 is None or rid not in refs:
            continue
        log = edit_log.get(rep, [])
        whats = [e["what"] for e in log]
        cur = dict(j0)
        oracle[(rid, cfg, "v0")] = net(cur)
        for k, ed in enumerate(a["edits"][:a["levels"]], start=1):
            i = whats.index(ed["what"]) + 1 if ed["what"] in whats else None
            hits = ecls.get(f"{rep}#{i}", []) if i else []
            touched.append(bool(hits))
            before = net(cur)
            for item, eff in hits:
                if item in cur:
                    cur[item] = eff
            oracle[(rid, cfg, f"v{k}")] = net(cur)
            d_o.append(before - net(cur))
    for rid in refs:
        rows = [(k[1], int(k[2][1]), s) for k, s in oracle.items() if k[0] == rid]
        t = tau_x(rows)
        if np.isfinite(t):
            per_or[rid] = t
    sig_b = [float(np.std([s for k, s in CL.items() if k[0] == rid and k[2] == "v0"], ddof=1)) for rid in refs
             if sum(1 for k in CL if k[0] == rid and k[2] == "v0") > 1]
    p_arb = float(np.mean(touched)) if touched else None
    d_o_arb = float(np.mean([d for d, t in zip(d_o, touched) if t])) if any(touched) else None
    sigma_b = float(np.mean(sig_b)) if sig_b else None
    res["oracle"] = {"tau_x": boot(list(per_or.values())), "p_arb": p_arb, "n_edits": len(touched),
                     "d_o_per_arbitrable_edit": d_o_arb, "sigma_b": sigma_b,
                     "index": (p_arb * d_o_arb / sigma_b) if p_arb is not None and d_o_arb and sigma_b else None,
                     "classified_edits": len(ecls)}

    sc, ag, ox = res["reference_self_check_S"], res["two_run_item_agreement"].get("mean"), res["oracle"]["index"]
    dt, inv = res["ladder"]["delta_tau"], res["invariance"]
    res["readings"] = {
        "self_check >= 0.95": sc is not None and sc >= 0.95,
        "item_agreement >= 0.90": ag is not None and ag >= 0.90,
        "oracle_index >= 0.19": ox is not None and ox >= 0.19,
        "delta_tau_dev >= 0.15 (else supported branch unlikely)": dt.get("mean") is not None and dt["mean"] >= 0.15,
        "D_rw 90% within +/-0.02": inv["D_rw"].get("lo") is not None and -0.02 <= inv["D_rw"]["lo"] and inv["D_rw"]["hi"] <= 0.02,
        "D_re 90% within +/-0.02": inv["D_re"].get("lo") is not None and -0.02 <= inv["D_re"]["lo"] and inv["D_re"]["hi"] <= 0.02}
    res["blocked"] = not (res["readings"]["self_check >= 0.95"] and res["readings"]["item_agreement >= 0.90"])
    json.dump(res, open(f"{OUT}/results_devgate.json", "w"), indent=1, default=float)
    show = {k: res[k] for k in ("judged", "expected", "n_problems", "reference_self_check_S", "readings", "blocked")}
    show["delta_tau"], show["D_rw"], show["D_re"] = dt, inv["D_rw"], inv["D_re"]
    show["item_agreement"], show["oracle"] = res["two_run_item_agreement"], {k: v for k, v in res["oracle"].items() if k != "tau_x"}
    print(json.dumps(show, indent=1, default=float))


if __name__ == "__main__":
    main()
