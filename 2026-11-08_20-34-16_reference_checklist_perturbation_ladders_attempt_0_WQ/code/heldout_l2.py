"""Stage 2 (held-out), the embedding comparators with the frozen code (code/pilot_score.py): L1 ROUGE-L F, L2 SPECTER2
token F1 (decides C1's contrasts), BGE-large cosine (read beside), each text against its review's reference text.

Texts: the held-out real-mix ladder heldout/versions/<rid>/<cfg>/v0..v3 and E9's masked texts (every unperturbed RAG
report of a held-out review through the frozen code/e9_mask.py - the same texts the checklist judges as v0m).

usage: /opt/anaconda3/envs/drug/bin/python code/heldout_l2.py   (run dir) -> heldout/scores_l12.json
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import e9_mask  # noqa: E402
import pilot_score as ps  # noqa: E402  frozen L1 / L2 / BGE

H = "heldout"
LEVELS = ("v0", "v1", "v2", "v3")


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{H}/refs/*.json")}
    assert set(refs) == held
    texts = {}
    for d in sorted(glob.glob(f"{H}/versions/*/*")):
        rid, cfg = int(d.split("/")[-2]), d.split("/")[-1]
        for v in LEVELS:
            if os.path.exists(f"{d}/{v}.md"):
                texts[(rid, cfg, v)] = open(f"{d}/{v}.md").read()
    for f in sorted(glob.glob("data/metasyn/github/generation_results/rag__*/review_*/report.md")):
        cfg, rid = f.split("/")[-3], int(f.split("/")[-2][7:])
        if rid in held:
            texts[(rid, cfg, "v0m")] = e9_mask.mask(open(f).read())
    t0 = time.time()
    L1 = ps.l1_scores(refs, texts)
    L2 = ps.l2_specter_tokf1(refs, texts)
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    BGE = ps.l2_bge(refs, texts, bge)
    key = lambda k: f"{k[0]}/{k[1]}/{k[2]}"  # noqa: E731
    out = {"code": "code/pilot_score.py (frozen)", "n_texts": len(texts), "seconds": round(time.time() - t0),
           "L1_rougeL": {key(k): float(v) for k, v in L1.items()},
           "L2_specter_tokF1": {key(k): float(v) for k, v in L2.items()},
           "BGE_cos": {key(k): float(v) for k, v in BGE.items()}}
    json.dump(out, open(f"{H}/scores_l12.json", "w"), indent=0)
    print(f"{len(texts)} texts scored in {out['seconds']} s -> {H}/scores_l12.json")


if __name__ == "__main__":
    main()
