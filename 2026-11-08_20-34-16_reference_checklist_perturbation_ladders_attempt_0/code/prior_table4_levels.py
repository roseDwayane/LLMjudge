"""Copy of the FIRST run's code/table4_levels.py (experiments/2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0),
re-pointed at data/prior_inputs/ so the dev-ladder table the storyline cites (dev.lv.*) is re-made inside this run and can be
registered (RG-I1). Only the paths changed (P and the output folder). Original docstring:

Table 4: mean ± SD of every scorer on every version (v0, rw_c, pp_c, v1, v2, v3), the mean drop v0 - v3 and the
share of reports with score(v3) < score(v0). Only reports that have all six versions. L4 Jaccard rows are on ladder v2
(the texts L4 was extracted from); checklist rows on ladder v3; L1/L2 are shown on both ladders.

usage: python code/prior_table4_levels.py   (run dir) -> writes data/prior_inputs/table4_levels.md + .json
"""
import json

import numpy as np

P = "data/prior_inputs"   # byte-identical copies of the first run's pilot_dev/scores_v2.json and scores_v3.json
NAMES = ("v0", "rw_c", "pp_c", "v1", "v2", "v3")
ROWS = {
    "v2": [("L1 ROUGE-L", "L1_rougeL"), ("L2 SPECTER2", "L2_specter_tokF1"), ("L2 BGE", "L2_bge_cos"),
           ("Haiku L4 - Jaccard", "L4_haiku_t0.8"), ("Sonnet L4 - Jaccard", "L4_sonnet_t0.8"), ("Opus L4 - Jaccard", "L4_opus_t0.8")],
    "v3": [("L1 ROUGE-L", "L1_rougeL"), ("L2 SPECTER2", "L2_specter_tokF1"), ("L2 BGE", "L2_bge_cos"),
           ("Haiku 檢查清單", "CL_net_haiku"), ("Sonnet 檢查清單", "CL_net_sonnet"), ("Opus 檢查清單", "CL_net_opus")],
}
FILES = {"v2": "scores_v2.json", "v3": "scores_v3.json"}


def main():
    out, md = {}, []
    for ladder, rows in ROWS.items():
        sc = json.load(open(f"{P}/{FILES[ladder]}"))
        reps = None
        for _, key in rows:
            have = {k.rsplit("/", 1)[0] for k in sc[key]}
            ok = {r for r in have if all(f"{r}/{n}" in sc[key] for n in NAMES)}
            reps = ok if reps is None else reps & ok
        reps = sorted(reps)
        md += [f"### 改錯階梯 {ladder}（{len(reps)} 份報告，六個版本都有）", "",
               "| | v0 | rw_c | pp_c | v1 | v2 | v3 | 平均下降 (v0 − v3) | v3 < v0 的比例 |", "|---|---|---|---|---|---|---|---|---|"]
        for label, key in rows:
            s = sc[key]
            col = {n: np.array([s[f"{r}/{n}"] for r in reps]) for n in NAMES}
            drop = col["v0"] - col["v3"]
            out[f"{ladder}/{key}"] = {n: [float(v.mean()), float(v.std(ddof=1))] for n, v in col.items()} | \
                {"drop_mean": float(drop.mean()), "drop_sd": float(drop.std(ddof=1)),
                 "share_v3_below_v0": float(np.mean(col["v3"] < col["v0"])), "n_reports": len(reps)}
            cells = [f"{col[n].mean():.3f} ± {col[n].std(ddof=1):.3f}" for n in NAMES]
            md.append(f"| {label} | " + " | ".join(cells) + f" | {drop.mean():.3f} ± {drop.std(ddof=1):.3f} | "
                      f"{np.mean(col['v3'] < col['v0']):.0%} |")
        md.append("")
    json.dump(out, open(f"{P}/table4_levels.json", "w"), indent=1)
    open(f"{P}/table4_levels.md", "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
