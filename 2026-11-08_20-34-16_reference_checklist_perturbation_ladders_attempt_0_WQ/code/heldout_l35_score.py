"""Held-out scores of the two post-hoc text-reading layers (decided 2026-11-07; beside the claim, never deciding):

  nli   L3 step 2: DeBERTa-v3 MNLI both ways on the claims a decomposer wrote (data/llm_cache/<judge>/heldout_l3_v1/),
        reference claims against the text (recall side) and text claims against the reference (precision side), the
        first run's windows / top-k / cut (code/l35_dev_score.py, frozen on dev) -> heldout/l35/nli_<judge>.json  (slow, MPS)
  l3    L3 = F1 of the two entailment rates; L3_net = (E - C) / reference claims beside -> heldout/l35/scores_l3_<judge>.json
  l5    L5 = (mean of the four 1-5 field scores - 1) / 4 from data/llm_cache/<judge>/heldout_l5_v1/ -> heldout/l35/scores_l5_<judge>.json
  read  the three readings for a score file: tau_x with injected errors per review and Delta_tau vs L2 (E7's reading;
        for L3 also E8's registered C2 rule, marked post hoc), D_rw / D_re (E6's), C on the real-error pairs vs L2 (E9's)
        -> heldout/l35/results_<layer>_<judge>.json
usage: python code/heldout_l35_score.py nli|l3|l5|read --judge opus|astra|argon [--layer l3|l5]   (run dir, the run's python)
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402

H = "heldout"; L = "heldout/l35"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"   # the first run's dev settings (l35_dev_score.py), frozen
WINDOW, TOPK, CUT, BATCH = 3, 5, 0.5, 64
RNG = np.random.default_rng(20261108)


def outputs(judge, task, key):
    """text id -> record, from every batch_<name>.jsonl (+ batch_<name>r.jsonl resends) of the judge's cache."""
    d = f"data/llm_cache/{judge}/{task}"
    out, models, problems = {}, set(), []
    for f in sorted(glob.glob(f"{d}/batch_*.jsonl")):
        for o in hs.jsonl(f):
            if "_meta" in o:
                models.add(o["_meta"].get("model"))
            elif "id" in o and key in o:
                out[o["id"]] = o
            elif "id" in o:
                problems.append(f"{os.path.basename(f)}: {o['id']} no {key}")
    return out, sorted(m for m in models if m), problems


def idmap():
    return json.load(open(f"{H}/judge/map.json"))


def text_of(m):
    rid = m["rid"]
    if m["kind"] == "ref":
        return json.load(open(f"{H}/refs/{rid}.json"))["text"]
    if m["kind"] == "masked":
        import e9_mask
        return e9_mask.mask(open(f"data/metasyn/github/generation_results/{m['cfg']}/review_{rid}/report.md").read())
    name = "v0" if m["name"] == "v0r" else m["name"]
    return open(f"{H}/versions/{rid}/{m['cfg']}/{name}.md").read()


def sentences(text):
    out = []
    for ln in text.split("\n"):
        ln = re.sub(r"^\s*(#+|[-*]|\d+[.)])\s*", "", ln).replace("**", "").replace("*", "").strip()
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if len(s.strip()) > 3]
    return out


def windows(text):
    s = sentences(text)
    return [" ".join(s[i:i + WINDOW]) for i in range(max(1, len(s) - WINDOW + 1))] if s else [""]


def cmd_nli(a):
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    M = idmap(); dec, models, problems = outputs(a.judge, "heldout_l3_v1", "claims")
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{H}/refs/*.json")}
    ref_uid = {m["rid"]: u for u, m in M.items() if m["kind"] == "ref"}
    out_f = f"{L}/nli_{a.judge}.json"
    res = json.load(open(out_f))["texts"] if os.path.exists(out_f) else {}   # resumable
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to("mps").eval()
    lab = {v.lower(): k for k, v in mdl.config.id2label.items()}
    iE, iC = lab.get("entailment", 0), lab.get("contradiction", 2)

    def judge(claims, premise_text):
        if not claims:
            return [], 0
        win = windows(premise_text)
        cv = bge.encode(claims, normalize_embeddings=True, show_progress_bar=False)
        wv = bge.encode(win, normalize_embeddings=True, show_progress_bar=False)
        top = np.argsort(-(cv @ wv.T), axis=1)[:, :TOPK]
        pairs = [(win[j], c) for c, row in zip(claims, top) for j in row]
        order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][0]) + len(pairs[k][1]))
        probs = np.zeros((len(pairs), mdl.config.num_labels))
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            x = tok([pairs[k][0] for k in idx], [pairs[k][1] for k in idx], return_tensors="pt", truncation="only_first", max_length=512, padding=True).to("mps")
            with torch.no_grad():
                probs[idx] = torch.softmax(mdl(**x).logits, -1).cpu().numpy()
        pr = probs.reshape(len(claims), top.shape[1], -1)
        out = []
        for c, p in zip(claims, pr):
            e, k = float(p[:, iE].max()), float(p[:, iC].max())
            out.append({"claim": c, "e": round(e, 6), "c": round(k, 6), "label": "E" if e >= CUT else "C" if k >= CUT else "N"})
        return out, len(pairs)

    n_pairs, t0, done = 0, time.time(), 0
    for u, m in sorted(M.items()):
        if u in res and "missing" not in res[u]:
            continue                                  # incremental: a text whose claims were missing last time is tried again
        rc = dec.get(ref_uid.get(m["rid"]), {}).get("claims"); tc = dec.get(u, {}).get("claims")
        if rc is None or tc is None:
            res[u] = {"missing": [x for x, y in (("reference claims", rc), ("text claims", tc)) if y is None]}
            continue
        text = text_of(m)
        rec, n1 = judge(rc, text) if rc else ([], 0)
        pre, n2 = judge(tc, refs[m["rid"]]["text"]) if tc else ([], 0)
        res[u] = {"recall_side": rec, "precision_side": pre}
        n_pairs += n1 + n2; done += 1
        if done % 200 == 0:
            json.dump({"model": NLI_MODEL, "window": WINDOW, "topk": TOPK, "cut": CUT, "decomposer": models, "texts": res}, open(out_f, "w"), indent=0)
            print(f"{done} texts, {n_pairs} pairs, {time.time() - t0:.0f} s", flush=True)
    json.dump({"model": NLI_MODEL, "window": WINDOW, "topk": TOPK, "cut": CUT, "decomposer": models, "problems": problems[:50],
               "seconds": round(time.time() - t0), "texts": res}, open(out_f, "w"), indent=0)
    print(f"done: {len(res)} texts -> {out_f}")


def cmd_l3(a):
    nli = json.load(open(f"{L}/nli_{a.judge}.json"))
    scores, net = {}, {}
    for u, r in nli["texts"].items():
        if "missing" in r:
            continue
        rec, pre = r["recall_side"], r["precision_side"]
        R = np.mean([x["label"] == "E" for x in rec]) if rec else np.nan
        P = np.mean([x["label"] == "E" for x in pre]) if pre else np.nan
        f1 = 2 * R * P / (R + P) if R + P > 0 else 0.0
        scores[u] = float(f1) if np.isfinite(f1) else None
        net[u] = float((sum(x["label"] == "E" for x in rec) - sum(x["label"] == "C" for x in rec)) / len(rec)) if rec else None
    json.dump({"layer": "L3", "judge": a.judge, "nli_model": nli["model"], "definition": "F1 of recall (entailed reference claims / reference claims) and precision (entailed text claims / text claims); L3_net beside",
               "scores": scores, "net": net, "n": len(scores)}, open(f"{L}/scores_l3_{a.judge}.json", "w"), indent=0)
    print(f"L3 {a.judge}: {len(scores)} texts scored")


def cmd_l5(a):
    out, models, problems = outputs(a.judge, "heldout_l5_v1", "scores")
    scores = {}
    for u, o in out.items():
        s = o["scores"]
        vals = [s.get(k) for k in ("conclusion", "criteria", "findings", "numbers")]
        if all(isinstance(v, (int, float)) for v in vals):
            scores[u] = (float(np.mean(vals)) - 1) / 4
    json.dump({"layer": "L5", "judge": a.judge, "models": models, "definition": "(mean of the four 1-5 field scores - 1) / 4", "scores": scores,
               "n": len(scores), "problems": problems[:50]}, open(f"{L}/scores_l5_{a.judge}.json", "w"), indent=0)
    print(f"L5 {a.judge}: {len(scores)} texts scored; {len(problems)} problems")


def cmd_read(a):
    """the three readings of one score file, with L2 beside, in results_c1.json's shapes."""
    sc = json.load(open(f"{L}/scores_{a.layer}_{a.judge}.json"))["scores"]
    M = idmap()
    S = json.load(open(f"{H}/scores_l12.json")); SR = json.load(open(f"{H}/scores_l12_reword.json")) if os.path.exists(f"{H}/scores_l12_reword.json") else {"L2_specter_tokF1": {}}
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = held - no_ladder
    cert = json.load(open(f"{H}/reword/certify_reword.json"))["items"]
    X = {(m["rid"], m["cfg"], m["name"]): sc[u] for u, m in M.items() if m["kind"] != "ref" and u in sc and sc[u] is not None}
    L2 = {}
    for k in X:
        if k[2] == "rw_c2":
            v = SR["L2_specter_tokF1"].get(f"{k[0]}/{k[1]}/rw_c2")
        elif k[2] == "v0r":
            v = S["L2_specter_tokF1"].get(f"{k[0]}/{k[1]}/v0")
        else:
            v = S["L2_specter_tokF1"].get(f"{k[0]}/{k[1]}/{k[2]}")
        if v is not None:
            L2[k] = v
    # E7 reading: tau with the number of injected errors, per review, vs L2
    per = hs.ladder_delta(X, L2, rids)
    dtau = hs.boot([v["delta"] for v in per.values()]); taux = hs.boot([v["tau_CL"] for v in per.values()])
    # E6 reading: rewording (certified) and second run shifts
    rw, re_ = {}, {}
    for (rid, cfg, name), s0 in X.items():
        if name != "v0" or rid not in rids:
            continue
        if cert.get(f"{rid}/{cfg}/rw_c2", {}).get("ok") and (rid, cfg, "rw_c2") in X:
            rw.setdefault(rid, []).append(s0 - X[(rid, cfg, "rw_c2")])
        if (rid, cfg, "v0r") in X:
            re_.setdefault(rid, []).append(s0 - X[(rid, cfg, "v0r")])
    drw = hs.boot([np.mean(v) for v in rw.values()]); dre = hs.boot([np.mean(v) for v in re_.values()])
    # E9 reading: C on the masked real-error pairs vs L2
    y = hs.e9_labels(held)
    Xm = {(k[0], k[1]): v for k, v in X.items() if k[2] == "v0m"}
    L2m = {(k[0], k[1]): S["L2_specter_tokF1"][f"{k[0]}/{k[1]}/v0m"] for k in X if k[2] == "v0m" and f"{k[0]}/{k[1]}/v0m" in S["L2_specter_tokF1"]}
    dC, perC = [], {}
    for rid in sorted(held):
        c1, n = hs.concordance(Xm, y, rid); c2, _ = hs.concordance(L2m, y, rid)
        if np.isfinite(c1) and np.isfinite(c2):
            dC.append(c1 - c2); perC[str(rid)] = {"C": c1, "C_L2": c2, "pairs": n}
    res = {"layer": a.layer, "judge": a.judge, "post_hoc": "decided 2026-11-07; beside, never deciding C1", "n_texts": len(X),
           "E7_reading": {"delta_tau_vs_L2": dtau, "tau_x": taux, "per_review": per},
           "E6_reading": {"D_rw": drw, "D_re": dre, "abs_shift_rewording_per_text": float(np.mean([abs(d) for v in rw.values() for d in v])) if rw else None,
                          "abs_shift_rerun_per_text": float(np.mean([abs(d) for v in re_.values() for d in v])) if re_ else None},
           "E9_reading": {"delta_C_vs_L2": hs.boot(dC), "C": hs.boot([v["C"] for v in perC.values()]), "per_review": perC}}
    if a.layer == "l3":
        lb, ub = dtau.get("lo"), dtau.get("hi")
        res["C2_registered_rule"] = {"rule": "E8: supported when the one-sided 95 % lower bound of Delta_tau(L3 - L2) >= 0.10; refuted when the upper bound < 0.10",
                                     "verdict": "supported" if lb is not None and lb >= 0.10 else "refuted" if ub is not None and ub < 0.10 else "undecided",
                                     "note": "computed after C1 was scored and after the storyline was written; reported as post hoc"}
    json.dump(res, open(f"{L}/results_{a.layer}_{a.judge}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("E7_reading", "E9_reading")} | {"delta_tau": dtau, "tau_x": taux, "delta_C": res["E9_reading"]["delta_C_vs_L2"]}, indent=1)[:1500])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("nli", "l3", "l5", "read")); ap.add_argument("--judge", required=True); ap.add_argument("--layer", choices=("l3", "l5"))
    a = ap.parse_args()
    if a.cmd == "read" and not a.layer:
        sys.exit("read needs --layer l3|l5")
    {"nli": cmd_nli, "l3": cmd_l3, "l5": cmd_l5, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
