"""Dev pilot of L3 (claim-level entailment) and L5 (LLM judge), step 2: scores and the E2 checkpoints.

  nli  model inference for L3 (DeBERTa-v3-large MNLI, both ways), slow:
       every claim of a text is checked against the other text. The other text is cut into windows of up to three
       consecutive sentences; the five windows closest to the claim by BGE-large cosine are the premises; a claim is
       E (entailed) when its highest entailment probability is >= 0.5, else C (contradicted) when its highest
       contradiction probability is >= 0.5, else N. Fixed before any score; nothing is tuned.
       -> pilot_dev/l3_dev/nli_l3_dev.json (per text: the reference's claims against the text = recall side, the text's
          claims against the reference = precision side) + pairs per second
  l3   L3 = F1 of the two entailment rates (recall: entailed reference claims / reference claims; precision: entailed
       text claims / text claims), the pre-registered "both ways"; L3_net = (E - C) / reference claims beside it.
       -> pilot_dev/l3_dev/results_l3_dev.json, scores_l3_dev.json
  l5   L5 = (mean of the four 1-5 field scores - 1) / 4.
       -> pilot_dev/l5_dev/results_l5_dev.json, scores_l5_dev.json
The pilot set is pilot_dev/l35_dev_set.json (30 reports x v0, v1, v3, rw_c + the 14 references). Both results files
carry the same diagnostics for the checklist (Opus) and L2 (SPECTER2) on the identical texts. Nothing held-out is read.

usage: python code/l35_dev_score.py nli|l3|l5   (run dir; the run's python)
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pilot_score as ps  # noqa: E402
import pilot_score_v2 as p2  # noqa: E402

P = "pilot_dev"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
WINDOW, TOPK, CUT = 3, 5, 0.5
BATCH = 64          # pairs per forward pass, sorted by length (speed only: labels equal batch 16 on a 487-claim check)


def outputs(prompt, key):
    """id -> parsed object from data/llm_cache/opus/<prompt>/batch_*_p*.jsonl; plus model ids and problems."""
    got, models, problems = {}, set(), []
    for f in sorted(glob.glob(f"data/llm_cache/opus/{prompt}/batch_*.jsonl")):
        for n, line in enumerate(open(f), 1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"{os.path.basename(f)}:{n} bad JSON")
                continue
            if "_meta" in o:
                models.add(o["_meta"].get("model"))
            elif o.get("id") and key in o:
                got[o["id"]] = o
    return got, sorted(m for m in models if m), problems


def expected(layer):
    idx = json.load(open(f"{P}/{layer}_dev/tasks/index.json"))
    return {u: k for b in idx.values() for u, k in b["keys"].items()}


def texts_of():
    s = json.load(open(f"{P}/l35_dev_set.json"))
    refs = {int(f[:-5]): json.load(open(f"{P}/refs/{f}")) for f in os.listdir(f"{P}/refs")}
    out = {}
    for u, key in s["texts"].items():
        if key.startswith("ref/"):
            rid = int(key[4:])
            out[u] = {"rid": rid, "kind": "ref", "text": refs[rid]["text"]}
        else:
            rid, cfg = int(key.split("/")[0]), key.split("/")[1]
            name = json.load(open(f"{P}/checklist_map_v3.json"))[u]["name"]
            out[u] = {"rid": rid, "cfg": cfg, "name": name, "kind": "version",
                      "text": open(f"{P}/versions_v3/{rid}/{cfg}/{name}.md").read()}
    return out, refs


def sentences(text):
    out = []
    for ln in text.split("\n"):
        ln = re.sub(r"^\s*(#+|[-*]|\d+[.)])\s*", "", ln).replace("**", "").replace("*", "").strip()
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if len(s.strip()) > 3]
    return out


def windows(text):
    s = sentences(text)
    return [" ".join(s[i:i + WINDOW]) for i in range(max(1, len(s) - WINDOW + 1))] if s else [""]


def cmd_nli():
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    texts, refs = texts_of()
    dec, _, _ = outputs("l3_decompose_v1", "claims")
    ref_uid = {t["rid"]: u for u, t in texts.items() if t["kind"] == "ref"}
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to("mps").eval()

    def judge(claims, premise_text):
        if not claims:
            return [], 0
        win = windows(premise_text)
        cv = bge.encode(claims, normalize_embeddings=True, show_progress_bar=False)
        wv = bge.encode(win, normalize_embeddings=True, show_progress_bar=False)
        top = np.argsort(-(cv @ wv.T), axis=1)[:, :TOPK]
        pairs = [(win[j], c) for c, row in zip(claims, top) for j in row]
        order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][0]) + len(pairs[k][1]))   # less padding
        probs = np.zeros((len(pairs), 3))
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            x = tok([pairs[k][0] for k in idx], [pairs[k][1] for k in idx], return_tensors="pt",
                    truncation="only_first", max_length=512, padding=True).to("mps")
            with torch.no_grad():
                probs[idx] = torch.softmax(mdl(**x).logits, -1).cpu().numpy()
        pr = probs.reshape(len(claims), top.shape[1], 3)
        out = []
        for c, p in zip(claims, pr):
            e, k = float(p[:, 0].max()), float(p[:, 2].max())
            out.append({"claim": c, "e": round(e, 6), "c": round(k, 6),
                        "label": "E" if e >= CUT else "C" if k >= CUT else "N"})
        return out, len(pairs)

    res, n_pairs, t0 = {}, 0, time.time()
    for u, t in sorted(texts.items()):
        rc = dec.get(ref_uid[t["rid"]], {}).get("claims")
        tc = dec.get(u, {}).get("claims")
        if rc is None or tc is None:
            res[u] = {"missing": [x for x, y in (("reference claims", rc), ("text claims", tc)) if y is None]}
            continue
        rec, a = judge(rc, t["text"]) if rc else ([], 0)
        pre, b = judge(tc, refs[t["rid"]]["text"]) if tc else ([], 0)
        res[u] = {"recall_side": rec, "precision_side": pre}
        n_pairs += a + b
    secs = time.time() - t0
    json.dump({"model": NLI_MODEL, "window": WINDOW, "topk": TOPK, "cut": CUT, "pairs": n_pairs,
               "seconds": round(secs, 1), "pairs_per_second": round(n_pairs / secs, 1), "texts": res},
              open(f"{P}/l3_dev/nli_l3_dev.json", "w"), indent=0)
    print(f"{n_pairs} pairs in {secs:.0f} s = {n_pairs / secs:.1f} pairs/s")


def diag(sc, reports):
    """The pilot's readings for one score on the 30 reports (levels v0, v1, v3; rw_c the rewording)."""
    reports = sorted(reports)                      # a set's order changes between processes (hash seed)
    rows = lambda rid: [(c, int(n[1]), s) for (r, c, n), s in sorted(sc.items()) if r == rid and n in ("v0", "v1", "v3")]
    rids = sorted({r for r, _ in reports})
    full = [(r, c) for r, c in reports if all((r, c, n) in sc for n in ("v0", "v1", "v3", "rw_c"))]
    one = [sc[(r, c, "v0")] - sc[(r, c, "v1")] for r, c in full]
    three = [sc[(r, c, "v0")] - sc[(r, c, "v3")] for r, c in full]
    noise = [abs(sc[(r, c, "v0")] - sc[(r, c, "rw_c")]) for r, c in full]
    return {"n_reports": len(full),
            "tau_x": p2.boot([ps.tau_x(rows(r)) for r in rids]),
            "within_report_tau": p2.boot([ps.within_report_tau(rows(r)) for r in rids]),
            "one_edit_drop": p2.boot(one), "three_edit_drop": p2.boot(three), "rewording_noise": p2.boot(noise),
            "signal_to_noise": float(np.mean(one) / np.mean(noise)) if np.mean(noise) else None,
            "share_v3_below_v0": float(np.mean([d > 0 for d in three]))}


def comparators(reports):
    s3 = json.load(open(f"{P}/scores_v3.json"))
    out = {}
    for name in ("CL_net_opus", "L2_specter_tokF1"):
        sc = {(int(k.split("/")[0]), k.split("/")[1], k.split("/")[2]): v for k, v in s3[name].items()}
        sc = {k: v for k, v in sc.items() if (k[0], k[1]) in reports}
        out[name] = diag(sc, reports)
    return out


def finish(layer, scores, texts, extra):
    reports = sorted({(t["rid"], t["cfg"]) for t in texts.values() if t["kind"] == "version"})
    sc = {(texts[u]["rid"], texts[u]["cfg"], texts[u]["name"]): v for u, v in scores.items()
          if texts[u]["kind"] == "version"}
    res = {"layer": layer, "n_texts_expected": len(texts), **extra, "diagnostics": diag(sc, set(reports)),
           "comparators_same_texts": comparators(set(reports))}
    json.dump({f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(sc.items())},
              open(f"{P}/{layer}_dev/scores_{layer}_dev.json", "w"), indent=0)
    json.dump(res, open(f"{P}/{layer}_dev/results_{layer}_dev.json", "w"), indent=1, default=float)
    d = res["diagnostics"]
    print(f"{layer}: parse {extra['parse_rate']:.3f}, within tau {d['within_report_tau']['mean']:.2f}, "
          f"drop1 {d['one_edit_drop']['mean']:.3f}, drop3 {d['three_edit_drop']['mean']:.3f}, "
          f"noise {d['rewording_noise']['mean']:.3f}, S/N {d['signal_to_noise']}")


def cmd_l3():
    texts, _ = texts_of()
    nli = json.load(open(f"{P}/l3_dev/nli_l3_dev.json"))
    dec, models, problems = outputs("l3_decompose_v1", "claims")
    exp = expected("l3")
    ok = [u for u in exp if isinstance(dec.get(u, {}).get("claims"), list)]
    scores, net, self_check = {}, {}, {}
    for u, r in nli["texts"].items():
        if "missing" in r:
            continue
        rec, pre = r["recall_side"], r["precision_side"]
        rr = sum(x["label"] == "E" for x in rec) / len(rec) if rec else 0.0
        pp = sum(x["label"] == "E" for x in pre) / len(pre) if pre else 0.0
        f1 = 2 * rr * pp / (rr + pp) if rr + pp else 0.0
        if texts[u]["kind"] == "ref":
            self_check[u] = f1
        else:
            scores[u] = f1
            net[u] = (sum(x["label"] == "E" for x in rec) - sum(x["label"] == "C" for x in rec)) / len(rec) if rec else 0.0
    claims = [len(dec[u]["claims"]) for u in ok]
    extra = {"prompt": "l3_decompose_v1", "decomposer": models, "nli_model": nli["model"],
             "parse_rate": len(ok) / len(exp), "problems": problems[:20],
             "claims_per_text": {"mean": float(np.mean(claims)), "min": int(min(claims)), "max": int(max(claims))},
             "nli_pairs_per_second": nli["pairs_per_second"], "nli_pairs": nli["pairs"],
             "reference_self_check_f1": {"mean": float(np.mean(list(self_check.values()))), "n": len(self_check)},
             "checkpoints": {"parse >= 0.98": len(ok) / len(exp) >= 0.98, "nli >= 20 pairs/s": nli["pairs_per_second"] >= 20}}
    reports = {(texts[u]["rid"], texts[u]["cfg"]) for u in scores}
    extra["L3_net_diagnostics"] = diag({(texts[u]["rid"], texts[u]["cfg"], texts[u]["name"]): v for u, v in net.items()},
                                       reports)
    finish("l3", scores, texts, extra)


def cmd_l5():
    texts, _ = texts_of()
    got, models, problems = outputs("l5_judge_v1", "scores")
    exp = expected("l5")
    fields = ("conclusion", "criteria", "findings", "numbers")
    ok = {u: got[u]["scores"] for u in exp if u in got and all(got[u]["scores"].get(f) in (1, 2, 3, 4, 5) for f in fields)}
    scores = {u: (np.mean([s[f] for f in fields]) - 1) / 4 for u, s in ok.items() if texts[u]["kind"] == "version"}
    refs = [s for u, s in ok.items() if texts[u]["kind"] == "ref"]
    by_field = {f: {lv: float(np.mean([s[f] for u, s in ok.items() if texts[u].get("name") == lv]))
                    for lv in ("v0", "v1", "v3", "rw_c")} for f in fields}
    extra = {"prompt": "l5_judge_v1", "judge": models, "parse_rate": len(ok) / len(exp), "problems": problems[:20],
             "reference_self_check_all5": float(np.mean([all(s[f] == 5 for f in fields) for s in refs])) if refs else None,
             "mean_field_score_by_version": by_field,
             "checkpoints": {"parse >= 0.98": len(ok) / len(exp) >= 0.98}}
    finish("l5", scores, texts, extra)


if __name__ == "__main__":
    {"nli": cmd_nli, "l3": cmd_l3, "l5": cmd_l5}[sys.argv[1]]()
