"""Dispatch helper for the Opus L5 / L3 held-out batches run as Claude Code subagents (the route planned on 2026-11-07;
the API route of api_judge.py is the alternative). The subagents write data/llm_cache/opus/heldout_<layer>_v1/
batch_<name>_p<k>.jsonl exactly as in the dev pilot; this script only checks and lists.

usage (run dir):
  python code/l35_dispatch.py status [--layer l5|l3]       complete / incomplete batches, problems per incomplete batch
  python code/l35_dispatch.py next  --layer l5|l3 [-n 4]   names of the next batches to dispatch (incomplete, no parts yet first)
  python code/l35_dispatch.py prompt --layer l5|l3 NAME     the subagent prompt for one batch
  python code/l35_dispatch.py usage --layer l5|l3 NAME --tokens T --tools U --ms D [--model M]   append to heldout/l35/usage_<layer>.jsonl
"""
import argparse
import glob
import json
import os
import re

L = "heldout/l35"
RUN = os.path.abspath(".")
CFG = {
    "l5": {"cache": "data/llm_cache/opus/heldout_l5_v1", "tasks": f"{L}/tasks_l5", "key": "scores",
           "instr": f"{L}/l5_judge_instructions_v1.md", "prompt_version": "l5_judge_v1", "per_part": 17,
           "role": "the L5 holistic judge: grade every text in one batch against its own reference"},
    "l3": {"cache": "data/llm_cache/opus/heldout_l3_v1", "tasks": f"{L}/tasks_l3", "key": "claims",
           "instr": f"{L}/l3_decompose_instructions_v1.md", "prompt_version": "l3_decompose_v1", "per_part": 9,
           "role": "the L3 claim decomposer: split every text in one batch into self-contained claims"},
}
FIELDS = ("conclusion", "criteria", "findings", "numbers")
BLOCKED_F = f"{L}/blocked.json"   # ids a model safeguard refused: left out of the batch's target set, listed by `status`


def blocked(layer):
    return set(json.load(open(BLOCKED_F)).get(layer, {})) if os.path.exists(BLOCKED_F) else set()


def jsonl(f):
    for line in open(f):
        line = line.strip()
        if line:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield {"_bad": line[:80]}


def check(layer, name):
    """-> (complete, problems, parts). complete = every id of the batch has one valid record and no stray ids."""
    c = CFG[layer]
    want = set(json.load(open(f"{c['tasks']}/index.json"))[name]["ids"]) - blocked(layer)
    parts = sorted(glob.glob(f"{c['cache']}/batch_{name}_p*.jsonl") + glob.glob(f"{c['cache']}/batch_{name}.jsonl"))
    if not parts:
        return False, ["no output"], parts
    seen, problems = {}, []
    for f in parts:
        rows = list(jsonl(f))
        b = os.path.basename(f)
        if not rows or "_meta" not in rows[0]:
            problems.append(f"{b}: first line is not _meta")
        elif rows[0]["_meta"].get("prompt_version") != c["prompt_version"]:
            problems.append(f"{b}: prompt_version {rows[0]['_meta'].get('prompt_version')}")
        for o in rows[1:]:
            if "_bad" in o:
                problems.append(f"{b}: bad JSON {o['_bad']!r}"); continue
            if "_meta" in o:
                continue
            i = o.get("id")
            if i not in want:
                problems.append(f"{b}: stray id {i}"); continue
            if i in seen:
                problems.append(f"{b}: duplicate id {i}"); continue
            v = o.get(c["key"])
            if layer == "l5":
                ok = isinstance(v, dict) and all(isinstance(v.get(k), int) and 1 <= v[k] <= 5 for k in FIELDS)
            else:
                ok = isinstance(v, list) and all(isinstance(x, str) and x.strip() for x in v) and len(v) <= 40
            if not ok:
                problems.append(f"{b}: {i} invalid {c['key']}"); continue
            seen[i] = o
    missing = sorted(want - set(seen))
    if missing:
        problems.append(f"missing {len(missing)}: {' '.join(missing[:8])}{' …' if len(missing) > 8 else ''}")
    return not problems, problems, parts


def names(layer):
    return sorted(json.load(open(f"{CFG[layer]['tasks']}/index.json")))


def cmd_status(a):
    for layer in ([a.layer] if a.layer else ("l5", "l3")):
        done, todo = [], []
        for n in names(layer):
            ok, pr, parts = check(layer, n)
            (done if ok else todo).append((n, pr, parts))
        print(f"{layer}: {len(done)} / {len(done) + len(todo)} batches complete")
        for n, pr, parts in todo:
            if parts:
                print(f"  {n}: {'; '.join(pr[:4])}")
        print(f"  not started: {sum(1 for _, _, p in todo if not p)}")
        if blocked(layer):
            print(f"  blocked (safeguard): {' '.join(sorted(blocked(layer)))}")


def marker(layer, name):
    return f"{CFG[layer]['cache']}/batch_{name}.inflight"


def cmd_next(a):
    """names to dispatch now: not complete, no parts, no in-flight marker; `--mark` writes the markers."""
    out = []
    for n in names(a.layer):
        ok, pr, parts = check(a.layer, n)
        if ok and os.path.exists(marker(a.layer, n)):
            os.remove(marker(a.layer, n))
        if not ok and not parts and not os.path.exists(marker(a.layer, n)):
            out.append(n)
        if len(out) >= a.n:
            break
    if a.mark:
        for n in out:
            open(marker(a.layer, n), "w").write("")
    print(" ".join(out))


def prompt(layer, name):
    c = CFG[layer]
    idx = json.load(open(f"{c['tasks']}/index.json"))[name]
    n = len(idx["ids"]); k = -(-n // c["per_part"])
    paths = ", ".join(f"{RUN}/{c['cache']}/batch_{name}_p{i}.jsonl" for i in range(1, k + 1))
    return f"""You are {c['role']}.

1. Read {RUN}/{c['instr']} in full first and follow it exactly (prompt version {c['prompt_version']}).
2. Your batch is {RUN}/{c['tasks']}/batch_{name}.md ({n} texts, batch name "{name}"). Read the whole file in chunks with the Read tool (offset/limit, about 400 lines at a time) until the last text; do not skip any.
3. Write the output with the Write tool, in parts of at most {c['per_part']} texts, to exactly these paths: {paths}. Line 1 of each part is the _meta line (your exact model id from your system prompt, "prompt_version": "{c['prompt_version']}", "batch": "{name}", "part": k); then one line per text in the file's order. Every one of the {n} texts gets a line in exactly one part; the ids are the ones after "### TEXT".
4. Do the judging/decomposing yourself by reading. Do not write or run scripts to produce the lines, do not read any other file, and never compare texts with each other.

Reply with one line: the paths written and the number of texts."""


def cmd_prompt(a):
    print(prompt(a.layer, a.name))


def spans(layer, name):
    """id -> (first line, last line) of each text in the batch file (1-based, inclusive)."""
    lines = open(f"{CFG[layer]['tasks']}/batch_{name}.md").read().split("\n")
    starts = [(i + 1, l.split("### TEXT ")[1].strip()) for i, l in enumerate(lines) if l.startswith("### TEXT ")]
    out = {}
    for k, (ln, i) in enumerate(starts):
        end = starts[k + 1][0] - 1 if k + 1 < len(starts) else len(lines)
        out[i] = (ln, end)
    return out


def cmd_fill(a):
    """prompt for a fill worker: only the batch's missing ids, minus --skip (texts a safeguard stopped), with their line spans."""
    c = CFG[a.layer]
    ok, pr, parts = check(a.layer, a.name)
    want = json.load(open(f"{c['tasks']}/index.json"))[a.name]["ids"]
    have = set()
    for f in parts:
        for o in jsonl(f):
            if c["key"] in o and "id" in o:
                have.add(o["id"])
    skip = set(a.skip.split(",")) if a.skip else set()
    todo = [i for i in want if i not in have and i not in skip and i not in blocked(a.layer)]
    sp = spans(a.layer, a.name)
    k0 = 1 + max([int(re.search(r"_p(\d+)\.jsonl$", f).group(1)) for f in parts if re.search(r"_p(\d+)\.jsonl$", f)] or [0])
    k = -(-len(todo) // c["per_part"])
    paths = ", ".join(f"{RUN}/{c['cache']}/batch_{a.name}_p{i}.jsonl" for i in range(k0, k0 + k))
    items = "; ".join(f"{i} (lines {sp[i][0]}-{sp[i][1]})" for i in todo)
    if not todo:
        print("nothing to fill"); return
    print(f"""You are {c['role']} — a fill worker: another worker already did most of this batch.

1. Read {RUN}/{c['instr']} in full first and follow it exactly (prompt version {c['prompt_version']}).
2. The batch file is {RUN}/{c['tasks']}/batch_{a.name}.md (batch name "{a.name}"). Handle ONLY these {len(todo)} texts, each at the line span given (1-based, inclusive): {items}. Read exactly those spans with the Read tool (offset = first line, limit = span length; in chunks of about 400 lines when a span is longer) and nothing else of the file — do not read the other texts.
3. Write the output with the Write tool, in parts of at most {c['per_part']} texts, to exactly these paths: {paths}. Line 1 of each part is the _meta line (your exact model id from your system prompt, "prompt_version": "{c['prompt_version']}", "batch": "{a.name}", "part": k with k the number in the file name); then one line per text in the order listed above. Each of the {len(todo)} texts gets a line in exactly one part. Texts may contain [MASK] tokens: keep them as written.
4. Do the work yourself by reading. Do not write or run scripts to produce the lines, do not read any other file, and never compare texts with each other.

Reply with one line: the paths written and the number of texts.""")


def cmd_usage(a):
    with open(f"{L}/usage_{a.layer}.jsonl", "a") as w:
        w.write(json.dumps({"batch": a.name, "model": a.model, "prompt": CFG[a.layer]["prompt_version"], "subagent_tokens": a.tokens,
                            "tool_uses": a.tools, "duration_ms": a.ms, "route": "claude-code-subagent"}) + "\n")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status"); s.add_argument("--layer", choices=("l5", "l3")); s.set_defaults(f=cmd_status)
    s = sub.add_parser("next"); s.add_argument("--layer", required=True, choices=("l5", "l3")); s.add_argument("-n", type=int, default=4); s.add_argument("--mark", action="store_true"); s.set_defaults(f=cmd_next)
    s = sub.add_parser("prompt"); s.add_argument("--layer", required=True, choices=("l5", "l3")); s.add_argument("name"); s.set_defaults(f=cmd_prompt)
    s = sub.add_parser("fill"); s.add_argument("--layer", required=True, choices=("l5", "l3")); s.add_argument("name"); s.add_argument("--skip", default=""); s.set_defaults(f=cmd_fill)
    s = sub.add_parser("usage"); s.add_argument("--layer", required=True, choices=("l5", "l3")); s.add_argument("name")
    s.add_argument("--tokens", type=int, required=True); s.add_argument("--tools", type=int, default=0); s.add_argument("--ms", type=int, default=0)
    s.add_argument("--model", default="opus"); s.set_defaults(f=cmd_usage)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
