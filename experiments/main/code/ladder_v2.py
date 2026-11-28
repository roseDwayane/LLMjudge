"""Dev ladder v2 (E3): nested edits at the coded frequencies + meaning-keeping rewritten versions.

Versions per report, written to pilot_dev/versions_v2/<rid>/<cfg>/<name>.md:
  v0 intact, v1-v3 nested edits (Claude = opus edit_v2),
  rw_c  same-span rewording of edit 1's span (Claude),     rw_q same-span rewording (Qwen2.5-3B, qwen_reword_span.py)
  pp_c  whole-text paraphrase of the intact report (Claude), pp_q whole-text paraphrase (Qwen2.5-3B, qwen_paraphrase.py)
A failed edit truncates the ladder at the last good level. Writes pilot_dev/ladder_v2_audit.json. Run from the run dir.
"""
import glob
import json
import os
from collections import Counter

OUT = "pilot_dev/versions_v2"


def locate(text, old):
    i = text.find(old)
    if not old or i < 0 or text.find(old, i + 1) >= 0:
        return None
    return (i, i + len(old))


def apply(text, spans):
    for a, b, new in sorted(spans, key=lambda x: -x[0]):
        text = text[:a] + new + text[b:]
    return text


def read_jsonl(path):
    meta, rows = None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "_meta" in o:
            meta = o["_meta"]
        else:
            rows.append(o)
    return meta, rows


def main():
    audit, applied, failed, writers = {}, Counter(), Counter(), set()
    for f in sorted(glob.glob("data/llm_cache/opus/edit_v2/review_*.jsonl")):
        meta, rows = read_jsonl(f)
        writers.add((meta or {}).get("model"))
        for o in rows:
            rid, cfg = o["report"].split("/")
            intact = open(f"data/metasyn/github/generation_results/{cfg}/review_{rid}/report.md").read()
            d = f"{OUT}/{rid}/{cfg}"
            os.makedirs(d, exist_ok=True)
            open(f"{d}/v0.md", "w").write(intact)
            spans, status, level = [], [], 0
            for e in o.get("edits", [])[:3]:
                reps, ok = [], True
                for r in e.get("replacements", []):
                    s = locate(intact, r.get("old", ""))
                    if s is None or any(not (s[1] <= a or s[0] >= b) for a, b, _ in spans + reps):
                        ok = False
                        break
                    reps.append((s[0], s[1], r.get("new", "")))
                if not ok or not reps or apply(intact, spans + reps) == apply(intact, spans):
                    status.append({"kind": e.get("kind"), "ok": False})
                    failed[e.get("kind")] += 1
                    break
                spans += reps
                level += 1
                open(f"{d}/v{level}.md", "w").write(apply(intact, spans))
                status.append({"kind": e.get("kind"), "ok": True, "what": e.get("what")})
                applied[e.get("kind")] += 1
            rw = o.get("reword") or {}
            rw_ok = False
            if level >= 1 and rw.get("old"):
                s = locate(intact, rw["old"])
                if s is not None and rw.get("new") and rw["new"] != rw["old"]:
                    open(f"{d}/rw_c.md", "w").write(apply(intact, [(s[0], s[1], rw["new"])]))
                    rw_ok = True
            audit[o["report"]] = {"levels": level, "edits": status, "reword_c": rw_ok,
                                  "edit1_span": rw.get("old") if rw_ok else None, "skipped": o.get("skipped", [])}
    # Claude paraphrases
    n_pp_c = 0
    for f in sorted(glob.glob("data/llm_cache/opus/paraphrase_v1/review_*.jsonl")):
        meta, rows = read_jsonl(f)
        for o in rows:
            rid, cfg = o["report"].split("/")
            if o.get("text") and os.path.isdir(f"{OUT}/{rid}/{cfg}"):
                open(f"{OUT}/{rid}/{cfg}/pp_c.md", "w").write(o["text"])
                n_pp_c += 1
    # Qwen paraphrases and span rewordings (local)
    n_pp_q = n_rw_q = 0
    for f in glob.glob("data/llm_cache/qwen25-3b/paraphrase_v1/*.md"):
        rid, cfg = os.path.basename(f)[:-3].split("__")
        if os.path.isdir(f"{OUT}/{rid}/{cfg}"):
            open(f"{OUT}/{rid}/{cfg}/pp_q.md", "w").write(open(f).read())
            n_pp_q += 1
    rq = "data/llm_cache/qwen25-3b/reword_span_v1/rewordings.json"
    if os.path.exists(rq):
        for key, new in json.load(open(rq)).items():
            rid, cfg = key.split("__")
            a = audit.get(f"{rid}/{cfg}")
            if not a or not a["edit1_span"] or not new:
                continue
            intact = open(f"{OUT}/{rid}/{cfg}/v0.md").read()
            s = locate(intact, a["edit1_span"])
            if s is not None and new.strip() != a["edit1_span"].strip():
                open(f"{OUT}/{rid}/{cfg}/rw_q.md", "w").write(apply(intact, [(s[0], s[1], new.strip())]))
                n_rw_q += 1
    tried = sum(applied.values()) + sum(failed.values())
    summary = {"writer_models": sorted(w for w in writers if w), "reports": len(audit),
               "levels_hist": dict(Counter(a["levels"] for a in audit.values())),
               "edit_pass_rate": round(sum(applied.values()) / max(1, tried), 4),
               "applied_by_kind": dict(applied), "failed_by_kind": dict(failed),
               "reword_c": sum(a["reword_c"] for a in audit.values()), "pp_c": n_pp_c, "pp_q": n_pp_q, "rw_q": n_rw_q}
    json.dump({"summary": summary, "reports": audit}, open("pilot_dev/ladder_v2_audit.json", "w"), indent=1,
              ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
