"""g-clef: draw the CLEF TAR 2017-2019 topic split (5 dev / 30 held-out) before any score, and confirm that every drawn
topic has content-level labels. Rule fixed before the draw: a topic is eligible when its content-level qrels hold >= 5
relevant records and its abstract-level qrels >= 5 hard negatives (included at abstract level, excluded at content
level), which E10 samples (up to 30 relevant, 30 hard negatives, 30 random non-relevant). A topic that appears in
several years keeps its latest year's files. Draw: numpy default_rng(20261024).permutation(sorted eligible ids); first 5
dev, next 30 held-out (the MetaSyn rule).

usage: python code/clef_split.py   (run dir) -> data/freeze/splits_clef_tar.json
"""
import hashlib
import json
from collections import defaultdict

import numpy as np

T = "data/clef_qrels"   # copies of the 16 qrels files of data/clef_tar/tar (same relative paths)
PAIRS = [   # (year, content-level qrels, abstract-level qrels)
    (2017, "2017-TAR/training/qrels/qrel_content_train", "2017-TAR/training/qrels/qrel_abs_train"),
    (2017, "2017-TAR/testing/qrels/qrel_content_test.txt", "2017-TAR/testing/qrels/qrel_abs_test.txt"),
    (2018, "2018-TAR/Task2/Training/qrels/full.train.content.2018.qrels", "2018-TAR/Task2/Training/qrels/full.train.abs.2018.qrels"),
    (2018, "2018-TAR/Task2/Testing/qrels/full.test.content.2018.qrels", "2018-TAR/Task2/Testing/qrels/full.test.abs.2018.qrels"),
    (2019, "2019-TAR/Task2/Training/DTA/qrels/full.train.dta.content.2019.qrels", "2019-TAR/Task2/Training/DTA/qrels/full.train.dta.abs.2019.qrels"),
    (2019, "2019-TAR/Task2/Training/Intervention/qrels/full.train.int.content.2019.qrels", "2019-TAR/Task2/Training/Intervention/qrels/full.train.int.abs.2019.qrels"),
    (2019, "2019-TAR/Task2/Testing/DTA/qrels/full.test.dta.content.2019.qrels", "2019-TAR/Task2/Testing/DTA/qrels/full.test.dta.abs.2019.qrels"),
    (2019, "2019-TAR/Task2/Testing/Intervention/qrels/full.test.intervention.content.2019.qrels", "2019-TAR/Task2/Testing/Intervention/qrels/full.test.intervention.abs.2019.qrels"),
]
SEED, N_DEV, N_HELD, MIN_REL, MIN_HARD = 20261024, 5, 30, 5, 5


def qrels(path):
    out = defaultdict(dict)
    for line in open(f"{T}/{path}"):
        p = line.split()
        if len(p) >= 4:
            out[p[0]][p[2]] = int(p[3])
    return out


def sha(path):
    return hashlib.sha256(open(f"{T}/{path}", "rb").read()).hexdigest()[:16]


def main():
    topics = {}
    for year, cpath, apath in PAIRS:
        c, a = qrels(cpath), qrels(apath)
        for t in c:
            rel = [d for d, v in c[t].items() if v > 0]
            hard = [d for d, v in a.get(t, {}).items() if v > 0 and c[t].get(d, 0) <= 0]
            if t not in topics or year >= topics[t]["year"]:
                topics[t] = {"year": year, "content_qrels": cpath, "abs_qrels": apath, "n_records": len(c[t]),
                             "n_relevant_content": len(rel), "n_hard_negative": len(hard)}
    elig = sorted(t for t, v in topics.items() if v["n_relevant_content"] >= MIN_REL and v["n_hard_negative"] >= MIN_HARD)
    order = [elig[i] for i in np.random.default_rng(SEED).permutation(len(elig))]
    dev, held = order[:N_DEV], order[N_DEV:N_DEV + N_HELD]
    out = {"seed": SEED, "rule": f"eligible: >= {MIN_REL} content-level relevant and >= {MIN_HARD} hard negatives; numpy "
                                 f"default_rng(seed).permutation(sorted eligible ids); first {N_DEV} dev, next {N_HELD} held-out",
           "drawn": "2026-10-31", "note": "drawn before any score; no topic text read",
           "n_topics": len(topics), "n_eligible": len(elig), "dev": dev, "heldout": held,
           "topics": {t: topics[t] for t in dev + held},
           "files": {p: sha(p) for _, cp, ap in PAIRS for p in (cp, ap)},
           "check": {"every drawn topic has content-level labels": all(topics[t]["n_relevant_content"] >= MIN_REL for t in dev + held),
                     "enough eligible topics": len(elig) >= N_DEV + N_HELD}}
    json.dump(out, open("data/freeze/splits_clef_tar.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_topics", "n_eligible", "dev", "check")}, indent=1))
    print("held-out:", len(held))


if __name__ == "__main__":
    main()
