"""The no-LLM layers (L1 ROUGE-L, L2 SPECTER2 token F1, BGE cosine) on the held-out rewordings, with the frozen code
(code/pilot_score.py), each text against its review's reference text - the same call heldout_l2.py makes for the
ladder versions. Post hoc (asked for on 2026-11-08 for Results B's layer x judge table); no key, no LLM.

Texts: heldout/versions/<rid>/<cfg>/rw_c2.md (edit 1's span reworded with its meaning kept; certification in
heldout/reword/certify_reword.json is applied by the reader, not here).
usage: /opt/anaconda3/envs/drug/bin/python code/heldout_l2_reword.py   (run dir) -> heldout/scores_l12_reword.json
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import pilot_score as ps  # noqa: E402  frozen L1 / L2 / BGE

H = "heldout"


def main():
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{H}/refs/*.json")}
    assert set(refs) == held
    texts = {}
    for f in sorted(glob.glob(f"{H}/versions/*/*/rw_c2.md")):
        rid, cfg = int(f.split("/")[-3]), f.split("/")[-2]
        texts[(rid, cfg, "rw_c2")] = open(f).read()
    t0 = time.time()
    L1 = ps.l1_scores(refs, texts)
    L2 = ps.l2_specter_tokf1(refs, texts)
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-large-en-v1.5", device="mps")
    BGE = ps.l2_bge(refs, texts, bge)
    key = lambda k: f"{k[0]}/{k[1]}/{k[2]}"  # noqa: E731
    out = {"code": "code/pilot_score.py (frozen)", "post_hoc": "asked 2026-11-08; beside", "n_texts": len(texts),
           "seconds": round(time.time() - t0),
           "L1_rougeL": {key(k): float(v) for k, v in L1.items()},
           "L2_specter_tokF1": {key(k): float(v) for k, v in L2.items()},
           "BGE_cos": {key(k): float(v) for k, v in BGE.items()}}
    json.dump(out, open(f"{H}/scores_l12_reword.json", "w"), indent=0)
    print(f"{len(texts)} rewordings scored in {out['seconds']} s -> {H}/scores_l12_reword.json")


if __name__ == "__main__":
    main()
