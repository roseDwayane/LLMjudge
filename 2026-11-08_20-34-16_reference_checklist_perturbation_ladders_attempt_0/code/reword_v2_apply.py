"""DV10, step 2: write the reword_v2 outputs as versions beside the old ones (never over them) and certify them with
the frozen certifier's own functions and thresholds (code/certify.py, unchanged).

  rw_c2.md  = v0 with edit 1's span replaced by the new rewording (the span must occur exactly once)
  pp_c2.md  = the new whole-text paraphrase of the intact report
usage: python code/reword_v2_apply.py   (run dir; the run's python)
  -> pilot_dev/versions_v2/<rid>/<cfg>/{rw_c2,pp_c2}.md, pilot_dev/reword_v2/certify_reword_v2.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import certify as c  # noqa: E402  (loads RoBERTa-large MNLI)

P = "pilot_dev"


def main():
    audit = json.load(open(f"{P}/ladder_v2_audit.json"))["reports"]
    want = {r for keys in json.load(open(f"{P}/reword_v2/tasks/index.json")).values() for r in keys}
    got, problems = {}, []
    for f in sorted(glob.glob("data/llm_cache/opus/reword_v2/task_*.jsonl")):
        for n, line in enumerate(open(f), 1):
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"{os.path.basename(f)}:{n} bad JSON")
                continue
            if o.get("report") in want and isinstance(o.get("rw"), str) and isinstance(o.get("pp"), str):
                got[o["report"]] = o
    res = {}
    for r in sorted(want):
        rid, cfg = r.split("/")
        d = f"{P}/versions_v2/{rid}/{cfg}"
        v0 = open(f"{d}/v0.md").read()
        o = got.get(r)
        if o is None:
            res[f"{r}/rw_c2"] = res[f"{r}/pp_c2"] = {"ok": False, "missing": True}
            continue
        span = audit[r]["edit1_span"]
        if v0.count(span) == 1:
            rw = v0.replace(span, o["rw"])
            open(f"{d}/rw_c2.md", "w").write(rw)
            a, b = span, o["rw"]
            num_ok, neg_ok = c.nums(a) == c.nums(b), len(c.NEG.findall(a)) == len(c.NEG.findall(b))
            e = c.entail([(a, b), (b, a)])
            res[f"{r}/rw_c2"] = {"ok": num_ok and neg_ok and min(e) >= c.THR, "num_ok": num_ok, "neg_ok": neg_ok,
                                 "ent": [round(x, 3) for x in e]}
        else:
            res[f"{r}/rw_c2"] = {"ok": False, "span_not_unique": v0.count(span)}
        pp = o["pp"]
        open(f"{d}/pp_c2.md", "w").write(pp)
        num_ok = c.nums(v0) == c.nums(pp)
        neg_ok = abs(len(c.NEG.findall(v0)) - len(c.NEG.findall(pp))) <= 2
        fwd, bwd = c.windowed(c.sents(v0), c.sents(pp)), c.windowed(c.sents(pp), c.sents(v0))
        res[f"{r}/pp_c2"] = {"ok": num_ok and neg_ok and min(fwd, bwd) >= 0.90, "num_ok": num_ok, "neg_ok": neg_ok,
                             "cover": [round(fwd, 3), round(bwd, 3)]}
    summ = {}
    for w in ("rw_c2", "pp_c2"):
        rows = [v for k, v in res.items() if k.endswith("/" + w)]
        summ[w] = {"n": len(rows), "pass_rate": round(float(np.mean([x["ok"] for x in rows])), 3),
                   "num_ok": round(float(np.mean([x.get("num_ok", False) for x in rows])), 3),
                   "neg_ok": round(float(np.mean([x.get("neg_ok", False) for x in rows])), 3)}
    out = {"prompt": "reword_v2", "certifier": "code/certify.py (unchanged)", "threshold": c.THR, "summary": summ,
           "problems": problems, "items": res}
    json.dump(out, open(f"{P}/reword_v2/certify_reword_v2.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
