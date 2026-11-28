"""Layer D: two sentence-aligned comparators, POST HOC (asked 2026-11-09 after C1 was scored and reviewed; beside the
registered comparator L2 = whole-document SPECTER2 token F1, never replacing it and never deciding C1). No API call.

  D1  sentence-aligned embedding F1: reference and text split into sentences (heldout_l35_score.sentences), sentences
      embedded with BAAI/bge-large-en-v1.5 (the checkpoint heldout_l2.py uses, from the local cache); recall = mean over
      reference sentences of the max cosine to any text sentence, precision the converse, F1 of the two.
  D2  NLI sentence consistency (SummaC-ZS style): MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (cached; the
      checkpoint of the post hoc L3 layer); for each reference sentence the max over text sentences of
      P(entail) - P(contradict) with the text sentence as premise and the reference sentence as hypothesis; the score
      is the mean over reference sentences.
Texts: every text with an L2 score - heldout/versions/<rid>/<cfg>/v0..v3.md, rw_c2.md, and the masked RAG reports (v0m)
- against the same reference text L2 uses (heldout/refs/<rid>.json "text"). Sentences shared by the texts of one review
are computed once (a ladder version differs from its v0 in a few sentences), which changes no score.

usage (run dir, the run's python):
  python code/posthoc_d.py time            20 texts timed, full-set estimate -> heldout/posthoc/timing_d.json
  python code/posthoc_d.py score --only d1|d2 [--subset]   resumable per review -> heldout/posthoc/scores_d.json
  python code/posthoc_d.py read            the readings -> heldout/posthoc/layer_d.json + a table
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "code")
import e9_mask  # noqa: E402
import heldout_l35_score as l35  # noqa: E402
import heldout_score as hs  # noqa: E402
import levels_table as lt  # noqa: E402
import posthoc_c as pc  # noqa: E402

H, P = "heldout", "heldout/posthoc"
BGE_MODEL = "BAAI/bge-large-en-v1.5"
NLI_MODEL = l35.NLI_MODEL
NLI_MAXLEN, NLI_BATCH = 256, 96
OUT, TIMING = f"{P}/scores_d.json", f"{P}/timing_d.json"
os.environ.setdefault("HF_HUB_OFFLINE", "1")        # cache only: no download
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_texts():
    """(rid, cfg, name) -> text for every key that has an L2 score, and the references."""
    S = json.load(open(f"{H}/scores_l12.json"))["L2_specter_tokF1"]
    SR = json.load(open(f"{H}/scores_l12_reword.json"))["L2_specter_tokF1"]
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f))["text"] for f in glob.glob(f"{H}/refs/*.json")}
    texts = {}
    for key in list(S) + list(SR):
        rid, cfg, name = key.split("/")
        if name == "v0m":
            t = e9_mask.mask(open(f"data/metasyn/github/generation_results/{cfg}/review_{rid}/report.md").read())
        else:
            t = open(f"{H}/versions/{rid}/{cfg}/{name}.md").read()
        texts[(int(rid), cfg, name)] = t
    return texts, refs


def by_review(texts):
    out = {}
    for k in sorted(texts):
        out.setdefault(k[0], []).append(k)
    return out


def split_review(keys, texts, ref):
    """reference sentences, the review's unique text sentences, and each text's sentence indices."""
    R = l35.sentences(ref)
    uniq, idx = {}, {}
    for k in keys:
        idx[k] = [uniq.setdefault(s, len(uniq)) for s in l35.sentences(texts[k])]
    return R, list(uniq), idx


def nli_load():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to("mps").eval()
    lab = {v.lower(): k for k, v in mdl.config.id2label.items()}
    return torch, tok, mdl, lab["entailment"], lab["contradiction"]


def nli_matrix(nli, U, R):
    """M[u, r] = P(entail) - P(contradict), premise = text sentence U[u], hypothesis = reference sentence R[r]."""
    torch, tok, mdl, iE, iC = nli
    pairs = [(u, r) for u in range(len(U)) for r in range(len(R))]
    order = sorted(range(len(pairs)), key=lambda k: len(U[pairs[k][0]]) + len(R[pairs[k][1]]))
    M = np.zeros((len(U), len(R)), np.float32)
    i, size = 0, NLI_BATCH
    while i < len(order):
        b = [pairs[k] for k in order[i:i + size]]
        try:
            x = tok([U[u] for u, _ in b], [R[r] for _, r in b], return_tensors="pt", truncation="only_first",
                    max_length=NLI_MAXLEN, padding=True).to("mps")
            with torch.no_grad():
                p = torch.softmax(mdl(**x).logits.float(), -1).cpu().numpy()
        except RuntimeError as e:                      # MPS out of memory (the machine is shared): smaller batch, same pairs
            if "out of memory" not in str(e) or size == 1:
                raise
            del x
            torch.mps.empty_cache()
            size = max(1, size // 2)
            continue
        for (u, r), q in zip(b, p):
            M[u, r] = q[iE] - q[iC]
        i += len(b)
        del x
        if (i // max(size, 1)) % 50 == 0:
            torch.mps.empty_cache()
    return M


def d2_of(M, ix):
    return float(M[sorted(set(ix))].max(0).mean()) if ix and M.shape[1] else None


def d1_of(C, ix):
    """C[u, r] cosine; ix = the text's sentence indices (duplicates kept for precision)."""
    if not ix or not C.shape[1]:
        return None
    sub = C[ix]
    rec, prec = float(sub.max(0).mean()), float(sub.max(1).mean())
    return {"f1": 2 * rec * prec / (rec + prec) if rec + prec > 0 else 0.0, "recall": rec, "precision": prec}


def load_out():
    if os.path.exists(OUT):
        return json.load(open(OUT))
    return {"post_hoc": "layer D, sentence-aligned comparators computed 2026-11-09 after C1 was scored; beside L2, never deciding C1",
            "sentence_splitter": "code/heldout_l35_score.py sentences(): per line, markdown markers stripped, split on (?<=[.!?])\\s+, fragments of <= 3 characters dropped",
            "D1": {"model": BGE_MODEL, "scores": {}, "recall": {}, "precision": {}, "reviews_done": [], "seconds": 0},
            "D2": {"model": NLI_MODEL, "max_length": NLI_MAXLEN, "premise": "text sentence", "hypothesis": "reference sentence",
                   "scores": {}, "reviews_done": [], "seconds": 0, "pairs": 0}}


def save_out(o):
    os.makedirs(P, exist_ok=True)
    json.dump(o, open(OUT + ".tmp", "w"), indent=0)
    os.replace(OUT + ".tmp", OUT)


def subset_reviews():
    return sorted(json.load(open("prereg/judge_subset.json"))["reviews"])


def cmd_time(a):
    texts, refs = load_texts()
    BR = by_review(texts)
    tot = {}
    for rid, keys in BR.items():
        R, U, idx = split_review(keys, texts, refs[rid])
        tot[rid] = {"texts": len(keys), "unique_sentences": len(U), "ref_sentences": len(R), "pairs": len(U) * len(R),
                    "pairs_without_sharing": sum(len(set(v)) for v in idx.values()) * len(R)}
    rng = np.random.default_rng(20261109)
    keys = sorted(texts)
    pick = [keys[i] for i in rng.permutation(len(keys))[:20]]
    nli = nli_load()
    nli_matrix(nli, ["warm up."], ["warm up."])
    t0, n = time.time(), 0
    for k in pick:
        R = l35.sentences(refs[k[0]]); U = sorted(set(l35.sentences(texts[k])))
        nli_matrix(nli, U, R); n += len(U) * len(R)
    sec = time.time() - t0
    rate = n / sec
    sub = subset_reviews()
    full_pairs = sum(v["pairs"] for v in tot.values()); sub_pairs = sum(tot[r]["pairs"] for r in sub if r in tot)
    res = {"timed_texts": ["/".join(map(str, k)) for k in pick], "timed_pairs": n, "seconds": round(sec, 1), "pairs_per_second": round(rate, 1),
           "texts": len(texts), "full_set_unique_pairs": full_pairs, "full_set_pairs_without_sharing": sum(v["pairs_without_sharing"] for v in tot.values()),
           "full_set_hours_estimate": round(full_pairs / rate / 3600, 2),
           "full_set_hours_without_sharing": round(sum(v["pairs_without_sharing"] for v in tot.values()) / rate / 3600, 2),
           "subset_reviews": len(sub), "subset_texts": sum(tot[r]["texts"] for r in sub if r in tot), "subset_unique_pairs": sub_pairs,
           "subset_hours_estimate": round(sub_pairs / rate / 3600, 2), "batch": NLI_BATCH, "max_length": NLI_MAXLEN, "device": "mps"}
    os.makedirs(P, exist_ok=True)
    json.dump(res, open(TIMING, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "timed_texts"}, indent=1))


def cmd_score(a):
    texts, refs = load_texts()
    BR = by_review(texts)
    rids = [r for r in sorted(BR) if not a.subset or r in set(subset_reviews())]
    o = load_out()
    D = o["D1" if a.only == "d1" else "D2"]
    if a.only == "d1":
        from sentence_transformers import SentenceTransformer
        bge = SentenceTransformer(BGE_MODEL, device="mps")
    else:
        nli = nli_load()
    for n, rid in enumerate(rids):
        if rid in D["reviews_done"]:
            continue
        t0 = time.time()
        R, U, idx = split_review(BR[rid], texts, refs[rid])
        if a.only == "d1":
            ev = bge.encode(U + R, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
            C = ev[:len(U)] @ ev[len(U):].T
            for k in BR[rid]:
                s = d1_of(C, idx[k]); key = "/".join(map(str, k))
                D["scores"][key] = s and s["f1"]; D["recall"][key] = s and s["recall"]; D["precision"][key] = s and s["precision"]
        else:
            M = nli_matrix(nli, U, R)
            D["pairs"] += len(U) * len(R)
            for k in BR[rid]:
                D["scores"]["/".join(map(str, k))] = d2_of(M, idx[k])
        D["reviews_done"].append(rid); D["seconds"] = round(D["seconds"] + time.time() - t0, 1)
        if a.only == "d2":
            D["scope"] = "the 14 reviews of prereg/judge_subset.json" if a.subset else "every text with an L2 score (the 14 reviews of prereg/judge_subset.json were scored first, on 2026-11-09)"
        save_out(o)
        print(f"{a.only} review {rid} ({n + 1}/{len(rids)}): {len(BR[rid])} texts, {len(U)} x {len(R)} sentences, {time.time() - t0:.0f} s", flush=True)
    print(f"done {a.only}: {len(D['scores'])} texts, {D['seconds']} s -> {OUT}")


# ------------------------------------------------------------------------------------------------------------ readings
def readings(X, L2, CL, ctx):
    """X, L2, CL keyed (rid, cfg, name); X restricted to the texts the checklist judged."""
    rids, held, cert, audit, kinds, y = ctx
    X = {k: v for k, v in X.items() if v is not None and k in CL and k in L2}
    rv = sorted({k[0] for k in X})
    CLx = {k: CL[k] for k in X}; L2x = {k: L2[k] for k in X}
    res = {"n_texts": len(X), "n_reviews": len(rv), "texts_by_name": {n: sum(1 for k in X if k[2] == n) for n in ("v0", "v1", "v2", "v3", "rw_c2", "v0m")}}
    # (a) concordance with the number of injected errors
    per = hs.ladder_delta(X, L2x, rids); per_cl = hs.ladder_delta(CLx, X, rids); per_cl2 = hs.ladder_delta(CLx, L2x, rids)
    ax, al, ac = (pc.per_review(Z, sorted(rids), within=False) for Z in (X, L2x, CLx))
    res["a_concordance"] = {
        "ties_dropped": {"tau": hs.boot([v["tau_CL"] for v in per.values()]), "tau_L2_same_reviews": hs.boot([v["tau_L2"] for v in per.values()]),
                         "gain_vs_L2": hs.boot([v["delta"] for v in per.values()]),
                         "tau_checklist_same_reviews": hs.boot([v["tau_CL"] for v in per_cl.values()]),
                         "checklist_gain_over_this": hs.boot([v["delta"] for v in per_cl.values()]),
                         "checklist_gain_over_L2_same_reviews": hs.boot([v["delta"] for v in per_cl2.values()])},
        "ties_split_half": {"this_vs_L2": pc.summarise(ax, al, "tie_split"), "checklist_vs_this": pc.summarise(ac, ax, "tie_split"),
                            "checklist_vs_L2_same_reviews": pc.summarise(ac, al, "tie_split")},
        "share_reviews_this_above_L2": float(np.mean([v["delta"] > 0 for v in per.values()])) if per else None,
        "share_reviews_checklist_above_this": float(np.mean([v["delta"] > 0 for v in per_cl.values()])) if per_cl else None}
    # (d) change by level in SD of the v0 scores (levels_table.py, the Figure 2a axis)
    full = [rep for rep, a in audit.items() if a["levels"] == 3 and int(rep.split("/")[0]) in rids]
    sd_rows = {}
    for nm, Z in (("this", X), ("L2", L2x), ("checklist", CLx)):
        Pr = lt.per_report({"/".join(map(str, k)): v for k, v in Z.items()}, full)
        if len(Pr) > 2:
            r = lt.row(Pr)
            sd_rows[nm] = {k: r.get(k) for k in ("n_reports", "n_reviews", "mean", "drop_mean", "drop_in_sd_v0", "change_in_sd_v0", "change_in_sd_v0_lo",
                                                 "change_in_sd_v0_hi", "share_v3_below_v0", "share_v3_tie_v0", "share_v3_above_v0")}
            sd_rows[nm]["sd_v0"] = r["sd"]["v0"]
    res["d_change_in_sd"] = sd_rows
    # (b) certified rewording: D = score(v0) - score(rw_c2), per review, then over reviews
    def rewording(Z, sd0):
        rw, ab = {}, []
        for (rid, cfg, name), s0 in Z.items():
            if name == "v0" and rid in rids and cert.get(f"{rid}/{cfg}/rw_c2", {}).get("ok") and (rid, cfg, "rw_c2") in Z:
                d = s0 - Z[(rid, cfg, "rw_c2")]
                rw.setdefault(rid, []).append(d); ab.append(abs(d))
        b = hs.boot([np.mean(v) for v in rw.values()])
        inside = b.get("lo") is not None and -hs.MARGIN <= b["lo"] and b["hi"] <= hs.MARGIN
        o = {"D_rw": b, "inside_band_0.02_raw_units": inside, "abs_shift_per_text": float(np.mean(ab)) if ab else None, "n_rewordings_certified": len(ab)}
        if sd0:
            o["D_rw_in_sd_v0"] = hs.boot([np.mean(v) / sd0 for v in rw.values()]); o["abs_shift_per_text_in_sd_v0"] = float(np.mean(ab)) / sd0 if ab else None
            o["sd_v0"] = sd0
        return o
    res["b_rewording"] = {nm: rewording(Z, sd_rows.get(nm, {}).get("sd_v0")) for nm, Z in (("this", X), ("L2", L2x), ("checklist", CLx))}
    res["b_rewording"]["note"] = ("the +-0.02 band was registered on the checklist's scale; this score is on another scale, so the SD-unit shift is the "
                                  "comparable number. A second run (v0r) is the same text, so a deterministic score shifts by exactly 0.")
    # (c) real errors on the masked texts
    Xm, L2m, CLm = ({(k[0], k[1]): v for k, v in Z.items() if k[2] == "v0m"} for Z in (X, L2x, CLx))
    Cs, dC, dCc, C2, Cc, pairs = [], [], [], [], [], 0
    for rid in sorted(held):
        c1, n = hs.concordance(Xm, y, rid); c2, _ = hs.concordance(L2m, y, rid); c3, _ = hs.concordance(CLm, y, rid)
        if np.isfinite(c1) and np.isfinite(c2):
            Cs.append(c1); C2.append(c2); Cc.append(c3); dC.append(c1 - c2); dCc.append(c3 - c1); pairs += n
    res["c_real_errors"] = {"C": hs.boot(Cs), "C_L2_same_reviews": hs.boot(C2), "C_checklist_same_reviews": hs.boot(Cc), "delta_C_vs_L2": hs.boot(dC),
                            "checklist_delta_C_over_this": hs.boot(dCc), "reviews_with_pairs": len(dC), "pairs": pairs}
    # (e) per kind of injected error (each report's ladder cut at the first edit of another kind)
    def first_out(kd):
        return lambda rep: next((k - 1 for k in (1, 2, 3) if (rep, k) in kinds and kinds[(rep, k)] != kd), audit.get(rep, {}).get("levels", 0))
    bk = {}
    for kd in sorted({v for v in kinds.values() if v}):
        p1 = hs.ladder_delta(X, L2x, rids, keep=first_out(kd)); p2 = hs.ladder_delta(CLx, X, rids, keep=first_out(kd))
        bk[kd] = {"tau": hs.boot([v["tau_CL"] for v in p1.values()]), "gain_vs_L2": hs.boot([v["delta"] for v in p1.values()]),
                  "checklist_gain_over_this": hs.boot([v["delta"] for v in p2.values()])}
    res["e_per_edit_kind"] = bk
    return res


def cmd_read(a):
    t0 = time.time()
    o = load_out()
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    no_ladder = {int(r) for r in json.load(open(f"{H}/no_ladder.json")).get("reviews", {})}
    rids = held - no_ladder
    J, models, _ = hs.judgements(json.load(open(f"{H}/judge/tasks/index.json")), json.load(open(f"{H}/judge/map.json")))
    CL = {k: hs.net(j) for k, j in J.items() if k[0] != "ref"}
    S = json.load(open(f"{H}/scores_l12.json")); SR = json.load(open(f"{H}/scores_l12_reword.json"))
    tup = lambda d: {(int(k.split("/")[0]), k.split("/")[1], k.split("/")[2]): v for k, v in d.items()}  # noqa: E731
    L2 = tup(S["L2_specter_tokF1"]) | tup(SR["L2_specter_tokF1"])
    BGE = tup(S["BGE_cos"]) | tup(SR["BGE_cos"])
    audit = json.load(open(f"{H}/ladder_audit.json"))["reports"]
    kinds = {(rep, k): ed.get("kind") for rep, au in audit.items() for k, ed in enumerate(au["edits"][:au["levels"]], start=1)}
    cert = json.load(open(f"{H}/reword/certify_reword.json"))["items"]
    ctx = (rids, held, cert, audit, kinds, hs.e9_labels(held))
    D1, D2 = tup(o["D1"]["scores"]), tup(o["D2"]["scores"])
    d2_rev = {k[0] for k in D2}
    comps = {"D1_sentence_aligned_embedding_F1": D1, "D2_nli_sentence_consistency": D2}
    if D2 and d2_rev != {k[0] for k in D1}:
        comps["D1_on_the_reviews_D2_covers"] = {k: v for k, v in D1.items() if k[0] in d2_rev}
    comps["BGE_whole_document_cosine (registered beside, for scale)"] = BGE
    timing = json.load(open(TIMING)) if os.path.exists(TIMING) else None
    res = {"post_hoc": "Layer D. Post hoc analysis asked for on 2026-11-09, after C1 was scored and after review: two sentence-aligned comparators read "
                       "beside the registered comparator L2 (whole-document SPECTER2 token F1). They do not replace L2 and decide nothing; no rule, "
                       "threshold or band was registered for them. No model was tuned and no API was called.",
           "judge_models_checklist": models, "reviews_heldout": len(held), "reviews_ladder": len(rids),
           "sentence_splitter": o["sentence_splitter"], "reference_text": "heldout/refs/<rid>.json 'text' (the text L2 scores against)",
           "intervals": "90 % bootstrap over reviews (heldout_score.boot, 10000 draws); SD-unit bands: levels_table.band (2000 draws)",
           "models": {"D1": {"checkpoint": BGE_MODEL, "from": "local HF cache, device mps", "definition": "F1 of recall (mean over reference sentences of max cosine to a text sentence) and precision (the converse)"},
                      "D2": {"checkpoint": NLI_MODEL, "from": "local HF cache, device mps", "max_length": o["D2"].get("max_length"),
                             "definition": "mean over reference sentences of max over text sentences of P(entail) - P(contradict); premise = text sentence, hypothesis = reference sentence (SummaC-ZS style)"}},
           "runtime": {"D1_seconds": o["D1"]["seconds"], "D2_seconds": o["D2"]["seconds"], "D2_pairs": o["D2"].get("pairs"), "D2_timing_test": timing},
           "scope": {"D1_texts_scored": sum(v is not None for v in D1.values()), "D1_reviews": len({k[0] for k in D1}),
                     "D2_texts_scored": sum(v is not None for v in D2.values()), "D2_reviews": len(d2_rev), "D2_scope": o["D2"].get("scope", "every text with an L2 score"),
                     "texts_with_an_L2_score": len(L2), "texts_without_sentences": sorted("/".join(map(str, k)) for k, v in D1.items() if v is None)},
           "comparators": {n: readings(X, L2, CL, ctx) for n, X in comps.items() if X}}
    # (no wall-clock of this read in the result: the file must re-make identically)
    # added 2026-11-10: each judge's checklist (L4) and holistic score (L5) against each comparator, same reviews
    idmap = json.load(open(f"{H}/judge/map.json")); index = json.load(open(f"{H}/judge/tasks/index.json"))
    by_judge = {}
    for j in ("opus", "astra", "argon"):
        hs.J_DIR = f"data/llm_cache/{j}/heldout_checklist_v2"
        Jj, _, _ = hs.judgements(index, idmap)
        by_judge[j] = {"L4": {k: hs.net(v) for k, v in Jj.items() if k[0] != "ref"}, "L5": pc.l35_scores("l5", j)[0]}
    hs.J_DIR = "data/llm_cache/opus/heldout_checklist_v2"
    over = {}
    for n, X in comps.items():
        if not X or n.startswith("BGE"):
            continue
        over[n] = {}
        for j, lay in by_judge.items():
            for nm, Z in lay.items():
                Zx = {k: Z[k] for k in X if k in Z}
                Xx = {k: X[k] for k in Zx}
                per = hs.ladder_delta(Zx, Xx, rids)
                az, ax = pc.per_review(Zx, sorted(rids), within=False), pc.per_review(Xx, sorted(rids), within=False)
                over[n][f"{nm}_{j}"] = {"gain_over_this": hs.boot([v["delta"] for v in per.values()]),
                                         "gain_over_this_ties_split": pc.summarise(az, ax, "tie_split")["delta_vs_L2"], "reviews": len(per)}
    res["judged_scores_over_comparators"] = over
    json.dump(res, open(f"{P}/layer_d.json", "w"), indent=1, default=float)

    def sh(b, f="+.3f"):
        return f"{b['mean']:{f}} [{b['lo']:{f}}, {b['hi']:{f}}]" if b and b.get("lo") is not None else (f"{b['mean']:{f}} (n={b['n']})" if b and b.get("mean") is not None else "n/a")
    for n, r in res["comparators"].items():
        A, T = r["a_concordance"]["ties_dropped"], r["a_concordance"]["ties_split_half"]
        print(f"\n== {n}: {r['n_texts']} texts, {r['n_reviews']} reviews {r['texts_by_name']}")
        print(f" (a) tau {sh(A['tau'])} | L2 {sh(A['tau_L2_same_reviews'])} | gain vs L2 {sh(A['gain_vs_L2'])} | checklist tau {sh(A['tau_checklist_same_reviews'])} | checklist gain over it {sh(A['checklist_gain_over_this'])} (over L2: {sh(A['checklist_gain_over_L2_same_reviews'])})")
        print(f"     tie-split: tau {sh(T['this_vs_L2']['tau'])} gain vs L2 {sh(T['this_vs_L2']['delta_vs_L2'])} ties {T['this_vs_L2']['tie_share']:.3f} | checklist gain over it {sh(T['checklist_vs_this']['delta_vs_L2'])}")
        print(f"     reviews above L2 {r['a_concordance']['share_reviews_this_above_L2']:.2f}; checklist above it {r['a_concordance']['share_reviews_checklist_above_this']:.2f}")
        for nm in ("this", "L2", "checklist"):
            B = r["b_rewording"][nm]
            print(f" (b) rewording {nm:9s} D_rw {sh(B['D_rw'], '+.4f')} inside +-0.02: {B['inside_band_0.02_raw_units']} | in SD(v0) {sh(B.get('D_rw_in_sd_v0'))} | mean |shift| {B['abs_shift_per_text']:.4f} = {B.get('abs_shift_per_text_in_sd_v0', float('nan')):.3f} SD (n={B['n_rewordings_certified']})")
        C = r["c_real_errors"]
        print(f" (c) real errors C {sh(C['C'])} | L2 {sh(C['C_L2_same_reviews'])} | diff vs L2 {sh(C['delta_C_vs_L2'])} | checklist C {sh(C['C_checklist_same_reviews'])}, checklist - it {sh(C['checklist_delta_C_over_this'])} ({C['reviews_with_pairs']} reviews, {C['pairs']} pairs)")
        for nm, d in r["d_change_in_sd"].items():
            print(f" (d) v0->v3 {nm:9s} {d['change_in_sd_v0']['v3']:+.3f} SD [{d['change_in_sd_v0_lo']['v3']:+.3f}, {d['change_in_sd_v0_hi']['v3']:+.3f}]  v1 {d['change_in_sd_v0']['v1']:+.3f} v2 {d['change_in_sd_v0']['v2']:+.3f}  v3<v0 in {d['share_v3_below_v0']:.2f} ({d['n_reports']} reports)")
        for kd, v in r["e_per_edit_kind"].items():
            print(f" (e) {kd:20s} tau {sh(v['tau'])} gain vs L2 {sh(v['gain_vs_L2'])} checklist gain over it {sh(v['checklist_gain_over_this'])}")
    for n, v in over.items():
        print(f"\n== judged scores over {n}")
        for k, r in v.items():
            print(f"  {k:10s} gain {sh(r['gain_over_this'])}  tie-split {sh(r['gain_over_this_ties_split'])}  ({r['reviews']} reviews)")
    print(f"\n-> {P}/layer_d.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("time", "score", "read"))
    ap.add_argument("--only", choices=("d1", "d2"), default="d1")
    ap.add_argument("--subset", action="store_true", help="D2 on the 14 reviews of prereg/judge_subset.json only")
    a = ap.parse_args()
    {"time": cmd_time, "score": cmd_score, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
