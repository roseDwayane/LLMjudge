"""Dev ladder v3, step 1: checklist v2 (= v1 + numeric N items) and the edit tasks for edit_v3.

Checklist v2: pilot_dev/checklists_v2/<rid>.json = checklists_v1 items + Q items (numeric_items_v1's N1.. renamed Q1.., so they cannot be read as the judgement N) from pilot_dev/checklist_numeric_v1.json
("Number: <quantity> = <value>").
Edit tasks v3: the edit_v2 task files with the checklist inserted after the reference and 6 kinds per report: the 4 kinds
edit_v2 drew (same order) + 2 more drawn at the coded frequencies (edit_plan_v2 weights), because v3's stricter targeting
(an edit must change the report's agreement with a checklist item) leaves fewer kinds that fit a report.

usage: python code/ladder_v3_prepare.py   (run dir)
Writes pilot_dev/checklists_v2/, pilot_dev/edit_tasks_v3/review_<rid>.md, pilot_dev/edit_plan_v3.json.
"""
import json
import os
import random
import re

P = "pilot_dev"


def checklist_v2():
    num = json.load(open(f"{P}/checklist_numeric_v1.json"))
    os.makedirs(f"{P}/checklists_v2", exist_ok=True)
    out = {}
    for f in sorted(os.listdir(f"{P}/checklists_v1")):
        rid = f[:-5]
        c = json.load(open(f"{P}/checklists_v1/{f}"))
        items = c["items"] + [{"item": "Q" + n["item"].lstrip("N"), "kind": "number", "text": f"Number: {n['quantity']} = {n['value']}",
                               "quantity": n["quantity"], "value": n["value"], "source": n.get("source")}
                              for n in num["items"].get(rid, [])]
        c.update(items=items, source=c["source"] + "; Q items: opus numeric_items_v1 from the reference text")
        json.dump(c, open(f"{P}/checklists_v2/{f}", "w"), indent=1, ensure_ascii=False)
        out[int(rid)] = items
    return out


def main():
    cls = checklist_v2()
    plan = json.load(open(f"{P}/edit_plan_v2.json"))
    w = plan["weights"]
    rng = random.Random(20261025)
    assigned = {}
    os.makedirs(f"{P}/edit_tasks_v3", exist_ok=True)
    for rid, items in sorted(cls.items()):
        s = open(f"{P}/edit_tasks_v2/review_{rid}.md").read()
        s = s.replace("# Edit task v2", "# Edit task v3", 1)
        block = "\n\nChecklist (the reference's content; every edit targets one of these items):\n\n" + \
            "\n".join(f"- {it['item']}: {it['text']}" for it in items) + "\n"
        i = s.index("\n## REPORT")
        s = s[:i].rstrip() + block + s[i:]

        def kinds(m):
            rep = m.group(1)
            k4 = plan["assigned"][rep]
            pool = [k for k in w if k not in k4]
            extra = []
            while len(extra) < 2 and pool:
                k = rng.choices(pool, weights=[w[p] for p in pool])[0]
                extra.append(k)
                pool.remove(k)
            assigned[rep] = k4 + extra
            return f"## REPORT {rep}\n\nKinds in order of preference: {', '.join(k4 + extra)}"
        s, n = re.subn(r"## REPORT (\S+)\n\nKinds in order of preference: [^\n]*", kinds, s)
        assert n == 12, (rid, n)
        open(f"{P}/edit_tasks_v3/review_{rid}.md", "w").write(s)
    json.dump({"weights": w, "source": plan["source"] + "; 2 extra kinds per report (v3)", "assigned": assigned},
              open(f"{P}/edit_plan_v3.json", "w"), indent=1)
    print(f"{len(cls)} checklists v2 (Q items: {sum(1 for v in cls.values() for x in v if x['item'][0] == 'Q')}), "
          f"{len(assigned)} reports")


if __name__ == "__main__":
    main()
