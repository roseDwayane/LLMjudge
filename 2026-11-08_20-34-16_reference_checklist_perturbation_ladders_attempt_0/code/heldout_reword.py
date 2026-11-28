"""Stage 2, held-out rewordings: code/reword_v2_prepare.py and code/reword_v2_apply.py (the frozen rewording prompt
reword_v2 and the frozen certifier code/certify.py), pointed at heldout/.

  tasks   heldout/reword/tasks/task_XX.md (+ index.json): per report edit 1's span, edit 1's change (for scale) and the
          intact report, two reviews per task (the frozen layout); --retry RID [RID ...] one task per review
  apply   heldout/versions/<rid>/<cfg>/{rw_c2,pp_c2}.md from data/llm_cache/opus/reword_v2_heldout/task_*.jsonl and
          heldout/reword/certify_reword.json (the frozen certify functions and thresholds)
usage: python code/heldout_reword.py tasks|apply   (run dir; the run's python for apply)
"""
import glob
import json
import os
import sys

import numpy as np

H = "heldout"


def cmd_tasks():
    audit = json.load(open(f"{H}/ladder_audit.json"))["reports"]
    first = {}
    for f in glob.glob("data/llm_cache/opus/edit_v2_heldout/review_*.jsonl"):
        for line in open(f):
            o = json.loads(line) if line.strip() else {}
            if o.get("report") and o.get("edits"):
                first[o["report"]] = o["edits"][0]["replacements"][0]
    reps = sorted(r for r, a in audit.items() if a.get("reword_c") and a.get("edit1_span"))
    by = {}
    for r in reps:
        by.setdefault(int(r.split("/")[0]), []).append(r)
    os.makedirs(f"{H}/reword/tasks", exist_ok=True)
    retry = [int(x) for x in sys.argv[sys.argv.index("--retry") + 1:]] if "--retry" in sys.argv else []
    index = json.load(open(f"{H}/reword/tasks/index.json")) if retry else {}
    groups = [(f"task_r{rid}", [rid]) for rid in retry] if retry else \
        [(f"task_{k // 2:02d}", sorted(by)[k:k + 2]) for k in range(0, len(by), 2)]
    for name, rids in groups:
        parts, keys = [f"# Rewording task {name}"], []
        for rid in rids:
            for r in by[rid]:
                cfg = r.split("/")[1]
                e1 = first.get(r, {})
                parts.append(f"\n\n## REPORT {r}\n\nSPAN: {audit[r]['edit1_span']}\n\nEDIT 1: {e1.get('old', '')} -> "
                             f"{e1.get('new', '')}\n\n<<<REPORT\n{open(f'{H}/versions/{rid}/{cfg}/v0.md').read()}\nREPORT>>>")
                keys.append(r)
        open(f"{H}/reword/tasks/{name}.md", "w").write("".join(parts) + "\n")
        index[name] = keys
    json.dump(index, open(f"{H}/reword/tasks/index.json", "w"), indent=1)
    print(f"{sum(map(len, index.values()))} reports in {len(index)} tasks")


def cmd_apply():
    sys.path.insert(0, os.path.dirname(__file__))
    import certify as c  # noqa: E402  (loads RoBERTa-large MNLI)
    audit = json.load(open(f"{H}/ladder_audit.json"))["reports"]
    want = {r for keys in json.load(open(f"{H}/reword/tasks/index.json")).values() for r in keys}
    got, problems = {}, []
    for f in sorted(glob.glob("data/llm_cache/opus/reword_v2_heldout/task_*.jsonl")):
        for n, line in enumerate(open(f), 1):
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"{os.path.basename(f)}:{n} bad JSON")
                continue
            if o.get("report") in want and isinstance(o.get("rw"), str):
                got[o["report"]] = o
    res = {}
    for r in sorted(want):
        rid, cfg = r.split("/")
        d = f"{H}/versions/{rid}/{cfg}"
        v0 = open(f"{d}/v0.md").read()
        o = got.get(r)
        if o is None:
            res[f"{r}/rw_c2"] = res[f"{r}/pp_c2"] = {"ok": False, "missing": True}
            continue
        span = audit[r]["edit1_span"]
        if v0.count(span) == 1:
            open(f"{d}/rw_c2.md", "w").write(v0.replace(span, o["rw"]))
            a, b = span, o["rw"]
            num_ok, neg_ok = c.nums(a) == c.nums(b), len(c.NEG.findall(a)) == len(c.NEG.findall(b))
            e = c.entail([(a, b), (b, a)])
            res[f"{r}/rw_c2"] = {"ok": num_ok and neg_ok and min(e) >= c.THR, "num_ok": num_ok, "neg_ok": neg_ok,
                                 "ent": [round(x, 3) for x in e]}
        else:
            res[f"{r}/rw_c2"] = {"ok": False, "span_not_unique": v0.count(span)}
        pp = o.get("pp")
        if not isinstance(pp, str) or not pp:   # held-out: the whole-text paraphrase is not asked for (DECISIONS)
            res[f"{r}/pp_c2"] = {"ok": False, "skipped": True}
            continue
        open(f"{d}/pp_c2.md", "w").write(pp)
        num_ok = c.nums(v0) == c.nums(pp)
        neg_ok = abs(len(c.NEG.findall(v0)) - len(c.NEG.findall(pp))) <= 2
        fwd, bwd = c.windowed(c.sents(v0), c.sents(pp)), c.windowed(c.sents(pp), c.sents(v0))
        res[f"{r}/pp_c2"] = {"ok": num_ok and neg_ok and min(fwd, bwd) >= 0.90, "num_ok": num_ok, "neg_ok": neg_ok,
                             "cover": [round(fwd, 3), round(bwd, 3)]}
    summ = {}
    for w in ("rw_c2", "pp_c2"):
        rows = [v for k, v in res.items() if k.endswith("/" + w) and not v.get("skipped")]
        if not rows:
            summ[w] = {"n": 0, "skipped": True}
            continue
        summ[w] = {"n": len(rows), "pass_rate": round(float(np.mean([x["ok"] for x in rows])), 3),
                   "num_ok": round(float(np.mean([x.get("num_ok", False) for x in rows])), 3),
                   "neg_ok": round(float(np.mean([x.get("neg_ok", False) for x in rows])), 3)}
    json.dump({"prompt": "reword_v2", "certifier": "code/certify.py (unchanged)", "threshold": c.THR, "summary": summ,
               "problems": problems, "items": res}, open(f"{H}/reword/certify_reword.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"tasks": cmd_tasks, "apply": cmd_apply}[sys.argv[1]]()
