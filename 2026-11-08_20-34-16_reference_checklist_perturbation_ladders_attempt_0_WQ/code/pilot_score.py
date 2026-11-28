"""Dev-only pilot, step 4: score every dev version with L1, L2 (two variants) and L4 (one per extractor model),
then the ladder statistics the plan reads on dev (E7's tau_x and Delta_tau with the per-review SD, level-1
discrimination) and a dev-only, UNMASKED look at E9's real-error concordance.

Nothing here touches a held-out review. Run from the run directory with the run's python.
Writes pilot_dev/scores.json and pilot_dev/results.json, and prints the summary.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

P = "pilot_dev"
MODELS = [m for m in os.environ.get("PILOT_MODELS", "haiku,sonnet,opus,fable").split(",")
          if glob.glob(f"data/llm_cache/{m}/l4_extract_v1/*.jsonl")]
TAG = os.environ.get("PILOT_TAG", "")
THETAS = [0.75, 0.80, 0.85]
THETA = 0.80
RNG = np.random.default_rng(0)


# ---------- texts ----------
def load_texts():
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{P}/refs/*.json")}
    versions = {}
    for f in glob.glob(f"{P}/versions/*/*/v*.md"):
        _, _, rid, cfg, v = f.split("/")
        versions[(int(rid), cfg, int(v[1:-3]))] = open(f).read()
    return refs, versions


# ---------- L1 ----------
def l1_scores(refs, versions):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return {k: sc.score(refs[k[0]]["text"], t)["rougeL"].fmeasure for k, t in versions.items()}


# ---------- L2 ----------
def chunks(words, n=300):
    return [" ".join(words[i:i + n]) for i in range(0, max(1, len(words)), n)] or [""]


def l2_bge(refs, versions, model):
    def emb(text):
        e = model.encode(chunks(text.split()), normalize_embeddings=True)
        v = e.mean(0)
        return v / np.linalg.norm(v)
    R = {rid: emb(r["text"]) for rid, r in refs.items()}
    return {k: float(emb(t) @ R[k[0]]) for k, t in versions.items()}


def l2_specter_tokf1(refs, versions):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
    mdl = AutoModel.from_pretrained("allenai/specter2_base").to("mps").eval()

    def tokemb(text):
        out = []
        for c in chunks(text.split(), 300):
            x = tok(c, return_tensors="pt", truncation=True, max_length=512).to("mps")
            with torch.no_grad():
                h = mdl(**x).last_hidden_state[0, 1:-1]
            out.append(torch.nn.functional.normalize(h, dim=-1).cpu())
        return torch.cat(out)
    R = {rid: tokemb(r["text"]) for rid, r in refs.items()}
    s = {}
    for k, t in versions.items():
        a, b = tokemb(t), R[k[0]]
        sim = a @ b.T
        p, r = sim.max(1).values.mean().item(), sim.max(0).values.mean().item()
        s[k] = 2 * p * r / (p + r)
    return s


# ---------- L4 ----------
def load_extractions(model, idmap):
    out, meta = {}, []
    for f in glob.glob(f"data/llm_cache/{model}/l4_extract_v1/*.jsonl"):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_meta" in o:
                meta.append(o["_meta"].get("model"))
                continue
            m = idmap.get(o.get("id"))
            if m is None:
                continue
            key = ("ref", m["rid"]) if m["kind"] == "ref" else (m["rid"], m["cfg"], m["level"])
            out[key] = o
    return out, sorted(set(x for x in meta if x))


def l4_jaccard(ref, out, embed, theta, drop_direction=False):
    """Slot Jaccard over a one-to-one greedy match; overall direction counts as one slot on each side."""
    def items(x):
        crit = [("c", c.get("slot"), c.get("polarity"), str(c.get("value", ""))) for c in x.get("criteria", []) or []]
        fnd = [("f", None if drop_direction else f.get("direction"), None if drop_direction else bool(f.get("negated")),
                f"{f.get('exposure', '')} ; {f.get('outcome', '')}") for f in x.get("findings", []) or []]
        return crit + fnd
    A, B = items(ref), items(out)
    m = 0
    if not drop_direction:
        m += int(ref.get("overall_direction") == out.get("overall_direction"))
    cand = []
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if a[0] == b[0] and a[1] == b[1] and a[2] == b[2]:
                cand.append((float(embed(a[3]) @ embed(b[3])), i, j))
    used_a, used_b = set(), set()
    for s, i, j in sorted(cand, reverse=True):
        if s < theta:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        m += 1
    n = len(A) + len(B) + (0 if drop_direction else 2)
    return m / max(1, n - m)


# ---------- statistics ----------
def tau_x(rows):
    """rows: list of (report, level, score). Cross-report pairs with different levels; ties in score = no evidence."""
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


def within_report_tau(rows):
    by = defaultdict(list)
    for r, k, s in rows:
        by[r].append((k, s))
    c = d = 0
    for v in by.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                (ka, sa), (kb, sb) = v[i], v[j]
                if ka == kb or sa == sb:
                    continue
                c += (ka < kb) == (sa > sb)
                d += (ka < kb) != (sa > sb)
    return (c - d) / (c + d) if c + d else np.nan


def lvl1_disc(scores, reports):
    """Share of reports whose intact version scores above its level-1 version (ties half)."""
    v = []
    for (rid, cfg) in reports:
        a, b = scores.get((rid, cfg, 0)), scores.get((rid, cfg, 1))
        if a is None or b is None:
            continue
        v.append(1.0 if a > b else 0.5 if a == b else 0.0)
    return float(np.mean(v)) if v else np.nan


def boot_mean(x, n=10000):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        return {"mean": float(np.mean(x)) if len(x) else None, "n": int(len(x))}
    bs = RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "n": int(len(x)),
            "lb95_one_sided": float(np.quantile(bs, 0.05)), "ub95_one_sided": float(np.quantile(bs, 0.95))}


def main():
    refs, versions = load_texts()
    idmap = json.load(open(f"{P}/extract_map.json"))
    reports = sorted({(k[0], k[1]) for k in versions})
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    cache = {}

    def embed(s):
        if s not in cache:
            cache[s] = bge.encode([s], normalize_embeddings=True)[0]
        return cache[s]

    layers = {"L1_rougeL": l1_scores(refs, versions)}
    print("L1 done", file=sys.stderr)
    layers["L2_bge_cos"] = l2_bge(refs, versions, bge)
    layers["L2_specter_tokF1"] = l2_specter_tokf1(refs, versions)
    print("L2 done", file=sys.stderr)
    l2_disc = {k: lvl1_disc(layers[k], reports) for k in ("L2_bge_cos", "L2_specter_tokF1")}
    L2 = max(l2_disc, key=l2_disc.get)

    res = {"models": {}, "L2_choice": {"level1_discrimination": l2_disc, "chosen": L2}, "theta": THETA}
    for m in MODELS:
        ex, ids = load_extractions(m, idmap)
        n_expected = len(idmap)
        res["models"][m] = {"model_ids": ids, "parsed": len(ex), "expected": n_expected,
                            "parse_rate": round(len(ex) / n_expected, 3)}
        # direction check on the references (the label line is NOT in the reference text)
        hits = [ex[("ref", rid)].get("overall_direction") == refs[rid]["Effect_Direction"]
                for rid in refs if ("ref", rid) in ex]
        res["models"][m]["ref_direction_acc"] = round(float(np.mean(hits)), 3) if hits else None
        for th in THETAS:
            sc = {}
            for k in versions:
                if k in ex and ("ref", k[0]) in ex:
                    sc[k] = l4_jaccard(ex[("ref", k[0])], ex[k], embed, th)
            layers[f"L4_{m}_t{th}"] = sc
    print("L4 done", file=sys.stderr)

    # ladder statistics per review
    per_review = defaultdict(dict)
    for name, sc in layers.items():
        for rid in refs:
            rows = [(f"{k[1]}", k[2], s) for k, s in sc.items() if k[0] == rid]
            per_review[name][rid] = {"tau_x": tau_x(rows), "within_tau": within_report_tau(rows)}
    summ = {}
    for name in layers:
        tx = [v["tau_x"] for v in per_review[name].values()]
        wt = [v["within_tau"] for v in per_review[name].values()]
        summ[name] = {"tau_x": boot_mean(tx), "within_report_tau": boot_mean(wt),
                      "level1_disc": lvl1_disc(layers[name], reports), "n_versions": len(layers[name])}
    res["layers"] = summ
    res["delta_tau"] = {}
    for name in layers:
        if not name.startswith("L4_"):
            continue
        d = [per_review[name][rid]["tau_x"] - per_review[L2][rid]["tau_x"] for rid in refs]
        res["delta_tau"][f"{name} - {L2}"] = boot_mean(d)

    # E9 on dev, UNMASKED (the plan masks direction cues and drops L4's direction fields; this is an upper bound)
    corr = {}
    for f in glob.glob("data/metasyn/github/evaluation_results/rag__*/review_*.json"):
        o = json.load(open(f))
        corr[(o["review_id"], f.split("/")[-2])] = o["metrics"].get("conclusion_direction_accuracy")
    def concord(sc):
        out = []
        for rid in refs:
            good = [sc[(rid, c, 0)] for (r, c), v in corr.items() if r == rid and v == 1 and (rid, c, 0) in sc]
            bad = [sc[(rid, c, 0)] for (r, c), v in corr.items() if r == rid and v == 0 and (rid, c, 0) in sc]
            if good and bad:
                pairs = [(1.0 if g > b else 0.5 if g == b else 0.0) for g in good for b in bad]
                out.append((rid, float(np.mean(pairs))))
        return dict(out)
    e9 = {name: concord(layers[name]) for name in layers}
    res["e9_dev_unmasked"] = {name: boot_mean(list(v.values())) for name, v in e9.items()}
    res["e9_dev_unmasked_delta"] = {}
    for name in layers:
        if name.startswith("L4_"):
            common = [rid for rid in e9[name] if rid in e9[L2]]
            res["e9_dev_unmasked_delta"][f"{name} - {L2}"] = boot_mean([e9[name][r] - e9[L2][r] for r in common])

    # per-kind level-1 drop (which layer sees which kind)
    audit = json.load(open(f"{P}/edit_audit.json"))["reports"]
    kind_drop = defaultdict(lambda: defaultdict(list))
    for rep, a in audit.items():
        rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        if a["levels"] < 1:
            continue
        k1 = a["edits"][0]["kind"]
        for name, sc in layers.items():
            if (rid, cfg, 0) in sc and (rid, cfg, 1) in sc:
                kind_drop[name][k1].append(1.0 if sc[(rid, cfg, 0)] > sc[(rid, cfg, 1)] else
                                           0.5 if sc[(rid, cfg, 0)] == sc[(rid, cfg, 1)] else 0.0)
    res["level1_disc_by_kind"] = {n: {k: [round(float(np.mean(v)), 3), len(v)] for k, v in d.items()}
                                  for n, d in kind_drop.items()}
    json.dump({n: {f"{k[0]}/{k[1]}/v{k[2]}": s for k, s in sc.items()} for n, sc in layers.items()},
              open(f"{P}/scores{TAG}.json", "w"))
    json.dump(res, open(f"{P}/results{TAG}.json", "w"), indent=1, default=float)
    print("written", f"{P}/results{TAG}.json")


if __name__ == "__main__":
    main()
