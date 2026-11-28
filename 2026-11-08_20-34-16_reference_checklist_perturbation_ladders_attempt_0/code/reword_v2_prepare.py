"""DV10, step 1: tasks for the one committed adjustment of the rewording checkpoint (prompt reword_v2), on the ladder v2
reports (the real-mix ladder that decides C1's ladder condition). Per report: edit 1's span (the same span rw_c
reworded), edit 1's change (for scale) and the intact report. Two reviews per task file.

usage: python code/reword_v2_prepare.py   (run dir) -> pilot_dev/reword_v2/tasks/task_XX.md + index.json
       python code/reword_v2_prepare.py --retry RID [RID ...]   one task per review (task_r<RID>), for a writer stopped
                                                                  by a safety filter; added to index.json
"""
import glob
import json
import os
import sys

P = "pilot_dev"


def main():
    audit = json.load(open(f"{P}/ladder_v2_audit.json"))["reports"]
    first = {}
    for f in glob.glob("data/llm_cache/opus/edit_v2/review_*.jsonl"):
        for line in open(f):
            o = json.loads(line) if line.strip() else {}
            if o.get("report") and o.get("edits"):
                first[o["report"]] = o["edits"][0]["replacements"][0]
    reps = sorted(r for r, a in audit.items() if a.get("reword_c") and a.get("edit1_span"))
    by = {}
    for r in reps:
        by.setdefault(int(r.split("/")[0]), []).append(r)
    os.makedirs(f"{P}/reword_v2/tasks", exist_ok=True)
    retry = [int(x) for x in sys.argv[sys.argv.index("--retry") + 1:]] if "--retry" in sys.argv else []
    index = json.load(open(f"{P}/reword_v2/tasks/index.json")) if retry else {}
    groups = [(f"task_r{rid}", [rid]) for rid in retry] if retry else \
        [(f"task_{k // 2:02d}", sorted(by)[k:k + 2]) for k in range(0, len(by), 2)]
    for name, rids in groups:
        parts, keys = [f"# Rewording task {name}"], []
        for rid in rids:
            for r in by[rid]:
                cfg = r.split("/")[1]
                e1 = first.get(r, {})
                parts.append(f"\n\n## REPORT {r}\n\nSPAN: {audit[r]['edit1_span']}\n\nEDIT 1: {e1.get('old', '')} -> "
                             f"{e1.get('new', '')}\n\n<<<REPORT\n{open(f'{P}/versions_v2/{rid}/{cfg}/v0.md').read()}\nREPORT>>>")
                keys.append(r)
        open(f"{P}/reword_v2/tasks/{name}.md", "w").write("".join(parts) + "\n")
        index[name] = keys
    json.dump(index, open(f"{P}/reword_v2/tasks/index.json", "w"), indent=1)
    print(f"{sum(map(len, index.values()))} reports in {len(index)} tasks")


if __name__ == "__main__":
    main()
