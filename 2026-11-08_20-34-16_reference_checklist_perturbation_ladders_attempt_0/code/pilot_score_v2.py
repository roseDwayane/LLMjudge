"""Dev-only scoring of ladder v2 (prompt l4_extract_v2): E7 ladder statistics, E6 rewording ratios, E5 oracle, the E2
direction check, and an unmasked E9 look. Reuses pilot_score.py's layers and statistics. Nothing held-out is read.

usage: PILOT_MODELS=haiku[,sonnet,opus] python code/pilot_score_v2.py   (run dir; the run's python)
Writes pilot_dev/results_v2.json and pilot_dev/scores_v2.json.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import pilot_score as ps  # noqa: E402

P = "pilot_dev"
MODELS = [m for m in os.environ.get("PILOT_MODELS", "haiku").split(",")
          if glob.glob(f"data/llm_cache/{m}/l4_extract_v2/*.jsonl")]
THETAS = [0.75, 0.80, 0.85]
RNG = np.random.default_rng(1)
LEVELS = ("v0", "v1", "v2", "v3")


def load():
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{P}/refs/*.json")}
    texts = {}
    for f in glob.glob(f"{P}/versions_v2/*/*/*.md"):
        _, _, rid, cfg, name = f.split("/")
        texts[(int(rid), cfg, name[:-3])] = open(f).read()
    rids = sorted({k[0] for k in texts})
    return {r: refs[r] for r in rids}, texts


def extractions(model, idmap):
    out, ids = {}, set()
    for f in glob.glob(f"data/llm_cache/{model}/l4_extract_v2/*.jsonl"):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_meta" in o:
                ids.add(o["_meta"].get("model"))
                continue
            m = idmap.get(o.get("id"))
            if m:
                out[("ref", m["rid"]) if m["kind"] == "ref" else (m["rid"], m["cfg"], m["name"])] = o
    return out, sorted(i for i in ids if i)


def boot(x, n=10000, q=(0.05, 0.95)):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return {"mean": float(x.mean()) if len(x) else None, "n": int(len(x))}
    bs = RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "n": int(len(x)),
            "lo": float(np.quantile(bs, q[0])), "hi": float(np.quantile(bs, q[1]))}


def ladder_rows(sc, rid):
    return [(k[1], int(k[2][1]), s) for k, s in sc.items() if k[0] == rid and k[2] in LEVELS]


def ratio_by_review(sc, rid, writer):
    """E6: mean(intact - rewritten) / mean(intact - level 1) within one review (one value per review)."""
    num, den = [], []
    for (r, cfg, name), s0 in sc.items():
        if r != rid or name != "v0":
            continue
        s1, sw = sc.get((r, cfg, "v1")), sc.get((r, cfg, writer))
        if s1 is None or sw is None:
            continue
        num.append(s0 - sw)
        den.append(s0 - s1)
    if not den or abs(np.mean(den)) < 1e-9:
        return None, (float(np.mean(num)) if num else None), (float(np.mean(den)) if den else None)
    return float(np.mean(num) / np.mean(den)), float(np.mean(num)), float(np.mean(den))


def oracle_scores(ex, refs, audit, embed, theta):
    """E5: oracle L4* = the intact tuples with one matched element removed per encoded edit (none for unencoded)."""
    enc = {"direction_reversed", "finding_negated", "criteria_flipped", "finding_omitted", "finding_added"}
    out = {}
    for rep, a in audit.items():
        rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        if ("ref", rid) not in ex or (rid, cfg, "v0") not in ex:
            continue
        j0 = ps.l4_jaccard(ex[("ref", rid)], ex[(rid, cfg, "v0")], embed, theta)
        # recover the matched count m and the union size from J = m / (N - m)
        A = len(ex[("ref", rid)].get("criteria", []) or []) + len(ex[("ref", rid)].get("findings", []) or []) + 1
        B = len(ex[(rid, cfg, "v0")].get("criteria", []) or []) + len(ex[(rid, cfg, "v0")].get("findings", []) or []) + 1
        n = A + B
        m = j0 * n / (1 + j0)
        out[(rid, cfg, "v0")] = j0
        e = 0
        for k, ed in enumerate(a["edits"][:a["levels"]], start=1):
            e += ed["kind"] in enc
            mk = max(0.0, m - e)
            out[(rid, cfg, f"v{k}")] = mk / (n - mk)
    return out


def main():
    refs, texts = load()
    idmap = json.load(open(f"{P}/extract_map_v2.json"))
    audit = json.load(open(f"{P}/ladder_v2_audit.json"))["reports"]
    cert = json.load(open(f"{P}/certify_v2.json"))["items"] if os.path.exists(f"{P}/certify_v2.json") else {}
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    cache = {}

    def embed(s):
        if s not in cache:
            cache[s] = bge.encode([s], normalize_embeddings=True)[0]
        return cache[s]

    # L1 / L2 do not depend on the extractor: reuse them from an earlier scores_v2.json when it covers every text
    layers, prev = {}, {}
    if os.path.exists(f"{P}/scores_v2.json"):
        prev = json.load(open(f"{P}/scores_v2.json"))
    for name, fn in (("L1_rougeL", lambda: ps.l1_scores(refs, texts)), ("L2_bge_cos", lambda: ps.l2_bge(refs, texts, bge)),
                     ("L2_specter_tokF1", lambda: ps.l2_specter_tokf1(refs, texts))):
        old = prev.get(name, {})
        if len(old) == len(texts):
            layers[name] = {(int(k.split("/")[0]), k.split("/")[1], k.split("/")[2]): v for k, v in old.items()}
        else:
            layers[name] = fn()
    reports = sorted({(k[0], k[1]) for k in texts})
    disc = lambda sc: ps.lvl1_disc({(r, c, int(n[1])): s for (r, c, n), s in sc.items() if n in LEVELS}, reports)
    l2d = {k: disc(layers[k]) for k in ("L2_bge_cos", "L2_specter_tokF1")}
    L2 = max(l2d, key=l2d.get)
    res = {"L2_choice": {"level1_discrimination": l2d, "chosen": L2, "rule": "higher level-1 discrimination on dev"},
           "models": {}, "n_reviews": len(refs), "n_reports": len(reports)}
    oracle = {}
    for m in MODELS:
        ex, ids = extractions(m, idmap)
        hits = [ex[("ref", r)].get("overall_direction") == refs[r]["Effect_Direction"] for r in refs if ("ref", r) in ex]
        res["models"][m] = {"model_ids": ids, "parsed": len(ex), "expected": len(idmap),
                            "parse_rate": round(len(ex) / len(idmap), 4),
                            "ref_direction_acc": round(float(np.mean(hits)), 4) if hits else None,
                            "ref_direction_n": len(hits)}
        for th in THETAS:
            layers[f"L4_{m}_t{th}"] = {k: ps.l4_jaccard(ex[("ref", k[0])], ex[k], embed, th)
                                       for k in texts if k in ex and ("ref", k[0]) in ex}
            oracle[f"oracle_{m}_t{th}"] = oracle_scores(ex, refs, audit, embed, th)
    per = defaultdict(dict)
    for name, sc in {**layers, **oracle}.items():
        for rid in refs:
            rows = ladder_rows(sc, rid)
            per[name][rid] = {"tau_x": ps.tau_x(rows), "within": ps.within_report_tau(rows)}
    res["layers"] = {}
    for name, sc in {**layers, **oracle}.items():
        entry = {"tau_x": boot([per[name][r]["tau_x"] for r in refs]),
                 "within_report_tau": boot([per[name][r]["within"] for r in refs]),
                 "level1_disc": disc(sc)}
        if name in layers:
            for w in ("rw_c", "pp_c"):
                rr = [ratio_by_review(sc, r, w) for r in refs]
                rr_cert = [ratio_by_review({k: v for k, v in sc.items()
                                            if k[2] != w or cert.get(f"{k[0]}/{k[1]}/{w}", {}).get("ok", True)}, r, w)
                           for r in refs]
                entry[f"ratio_{w}"] = boot([x[0] for x in rr])
                entry[f"ratio_{w}_certified_only"] = boot([x[0] for x in rr_cert])
                entry[f"one_edit_change_{w}"] = boot([x[2] for x in rr])
        res["layers"][name] = entry
    res["delta_tau"] = {f"{n} - {L2}": boot([per[n][r]["tau_x"] - per[L2][r]["tau_x"] for r in refs])
                        for n in layers if n.startswith("L4_")}
    # oracle index p_enc x d_o / sigma_b (E3/E5 checkpoint), per model at its threshold
    enc = {"direction_reversed", "finding_negated", "criteria_flipped", "finding_omitted", "finding_added"}
    kinds = [e["kind"] for a in audit.values() for e in a["edits"][:a["levels"]]]
    p_enc = float(np.mean([k in enc for k in kinds])) if kinds else None
    res["edit_mix_realised"] = {"p_enc": p_enc, "n_edits": len(kinds)}
    res["oracle_index"] = {}
    for name, sc in oracle.items():
        d_o, sig = [], []
        for rid in refs:
            v0 = [s for (r, c, n), s in sc.items() if r == rid and n == "v0"]
            if len(v0) > 1:
                sig.append(np.std(v0, ddof=1))
            for (r, c, n), s in sc.items():
                if r == rid and n == "v0" and (r, c, "v1") in sc:
                    if audit[f"{r}/{c}"]["edits"][0]["kind"] in enc:
                        d_o.append(s - sc[(r, c, "v1")])
        res["oracle_index"][name] = {"p_enc": p_enc, "d_o": float(np.mean(d_o)) if d_o else None,
                                     "sigma_b": float(np.mean(sig)) if sig else None,
                                     "index": (p_enc * np.mean(d_o) / np.mean(sig)) if d_o and sig else None}
    # unmasked E9 look on intact reports (RAG only)
    corr = {}
    for f in glob.glob("data/metasyn/github/evaluation_results/rag__*/review_*.json"):
        o = json.load(open(f))
        corr[(o["review_id"], f.split("/")[-2])] = o["metrics"].get("conclusion_direction_accuracy")

    def concord(sc):
        out = {}
        for rid in refs:
            g = [sc[(rid, c, "v0")] for (r, c), v in corr.items() if r == rid and v == 1 and (rid, c, "v0") in sc]
            b = [sc[(rid, c, "v0")] for (r, c), v in corr.items() if r == rid and v == 0 and (rid, c, "v0") in sc]
            if g and b:
                out[rid] = float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x in g for y in b]))
        return out
    e9 = {n: concord(sc) for n, sc in layers.items()}
    res["e9_dev_unmasked_delta"] = {f"{n} - {L2}": boot([e9[n][r] - e9[L2][r] for r in e9[n] if r in e9[L2]])
                                    for n in layers if n.startswith("L4_")}
    json.dump({n: {f"{k[0]}/{k[1]}/{k[2]}": s for k, s in sc.items()} for n, sc in layers.items()},
              open(f"{P}/scores_v2.json", "w"))
    json.dump(res, open(f"{P}/results_v2.json", "w"), indent=1, default=float)
    print("written pilot_dev/results_v2.json")


if __name__ == "__main__":
    main()
