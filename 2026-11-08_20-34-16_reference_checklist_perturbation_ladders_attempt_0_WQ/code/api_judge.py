"""Post-hoc judge runs through provider APIs (decided 2026-11-07; nothing here decides C1).

The frozen prompts were written for Claude Code subagents that read a batch file and Write a JSONL file. Through an
API the same instructions go in as the system prompt with ONE change, recorded in every output's _meta: the "Output"
paragraph asks for the JSON Lines in the reply instead of a written file. The batch files are the frozen ones
(heldout/judge/tasks/batch_XX.md for the checklist; heldout/l35/tasks/*.md for L5 / L3, built by code/heldout_l35_prepare.py).
Outputs land in data/llm_cache/<judge>/<task>/batch_<name>.jsonl in the same shape as Opus's cache, so
code/heldout_score.py (J_DIR), code/reliability_reads.py and the three table scripts read them unchanged.

  python code/api_judge.py models                                  what each key can see (names only)
  python code/api_judge.py trial --judge astra --task checklist --n 2 [--budget 20]
                                                                    n batches synchronously; tokens, cost, parse rate
  python code/api_judge.py run   --judge argon --task checklist [--limit K] [--sync]
                                                                    every batch not yet cached, resumable; the
                                                                    provider's batch API by default (OpenAI Batch,
                                                                    Gemini batch mode), --sync = one call per batch
  python code/api_judge.py resend --judge astra --task checklist      the texts a batch returned incomplete, once
                                                                    (-> batch_<name>r.jsonl), as the frozen rules allow
Keys: <run>/.env (OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY). Presence is reported, values never printed.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

from dotenv import dotenv_values

ENV = dotenv_values(".env")
JUDGES = {
    "astra": {"provider": "openai", "model": "gpt-6-astra", "label": "GPT-6 Astra"},
    "argon": {"provider": "gemini", "model": "gemini-4-argon", "label": "Gemini 4 Argon"},
    "opus": {"provider": "anthropic", "model": "claude-opus-5", "label": "Claude Opus"},
}
TASKS = {
    "checklist": {"prompt": "../2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0/pilot_dev/checklist_instructions_v2.md",
                  "prompt_version": "l4_checklist_v2", "tasks": "heldout/judge/tasks", "index": "heldout/judge/tasks/index.json",
                  "cache": "heldout_checklist_v2", "line_key": "j"},
    "l5": {"prompt": "../2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0/pilot_dev/l5_judge_instructions_v1.md",
           "prompt_version": "l5_judge_v1", "tasks": "heldout/l35/tasks_l5", "index": "heldout/l35/tasks_l5/index.json",
           "cache": "heldout_l5_v1", "line_key": "scores"},
    "l3": {"prompt": "../2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0/pilot_dev/l3_decompose_instructions_v1.md",
           "prompt_version": "l3_decompose_v1", "tasks": "heldout/l35/tasks_l3", "index": "heldout/l35/tasks_l3/index.json",
           "cache": "heldout_l3_v1", "line_key": "claims"},
}
# list prices, USD per 1M tokens (input, output); filled from the providers' price pages on 2026-11-08, see trial.json
PRICE = {"gpt-6-astra": (10.0, 50.0), "gemini-4-argon": (2.0, 10.0), "claude-opus-5": (5.0, 25.0)}  # standard; batch = half (Argon doubles 2026-12-01)
OUTPUT_NOTE = ("API adaptation (post hoc, 2026-11-08): the frozen instructions' Output section asked for a file written with "
               "the Write tool; through the API the same JSON Lines are returned in the reply, nothing else changed.")


def system_prompt(task):
    """the frozen instructions with their Output paragraph adapted for a reply instead of a written file."""
    s = open(TASKS[task]["prompt"], encoding="utf-8").read()
    head, _, out = s.partition("\n## Output\n")
    pv = TASKS[task]["prompt_version"]
    if task == "checklist":
        new = (f"## Output\nReply with JSON Lines only - valid JSON per line, no fences, no prose:\n"
               f"- line 1: {{\"_meta\": {{\"model\": \"<your exact model id>\", \"prompt_version\": \"{pv}\", \"batch\": \"<batch name>\"}}}}\n"
               f"- then one line per text, in the file's order: {{\"id\": \"<id>\", \"j\": {{\"D0\": \"S|X|N\", \"C1\": \"...\", ..., \"F1\": \"...\", ...}}}}\n"
               f"  with every item of that text's checklist present.\n\nEvery text in the batch must get a line.\n")
    elif task == "l5":
        new = (f"## Output\nReply with JSON Lines only - valid JSON per line, no fences, no prose:\n"
               f"- line 1: {{\"_meta\": {{\"model\": \"<your exact model id>\", \"prompt_version\": \"{pv}\", \"batch\": \"<batch name>\"}}}}\n"
               f"- then one line per text, in the file's order: {{\"id\": \"<id>\", \"scores\": {{\"conclusion\": n, \"criteria\": n, \"findings\": n, \"numbers\": n}}, \"why\": \"<at most 25 words on the lowest field>\"}}\n\n"
               f"Every text in the batch must get a line.\n")
    else:
        new = (f"## Output\nReply with JSON Lines only - valid JSON per line, no fences, no prose:\n"
               f"- line 1: {{\"_meta\": {{\"model\": \"<your exact model id>\", \"prompt_version\": \"{pv}\", \"batch\": \"<batch name>\"}}}}\n"
               f"- then one line per text, in the file's order: {{\"id\": \"<id>\", \"claims\": [\"<claim>\", \"<claim>\", ...]}}\n\n"
               f"Every text in the batch must get a line.\n")
    head = head.replace("Read the whole file in\nchunks (Read with offset/limit, about 400 lines at a time); do not stop before the last text.",
                        "The whole batch is given below; do not stop before the last text.")
    head = head.replace("Read the\nwhole file in chunks (Read with offset/limit, about 400 lines at a time); do not stop before the last text.",
                        "The whole batch is given below; do not stop before the last text.")
    head = re.sub(r"Read the whole file in chunks \(Read with offset/limit, about 400 lines at a time\); do not stop before the last text\.",
                  "The whole batch is given below; do not stop before the last text.", head)
    return head + "\n" + new


def user_prompt(task, name):
    body = open(f"{TASKS[task]['tasks']}/batch_{name}.md", encoding="utf-8").read()
    return f"Batch name: {name}\n\n{body}"


# ---------- providers ----------
def call_openai(model, system, user):
    import openai
    c = openai.OpenAI(api_key=ENV.get("OPENAI_API_KEY"), timeout=1800, max_retries=2)
    r = c.responses.create(model=model, instructions=system, input=user, max_output_tokens=32000)
    text = r.output_text
    u = r.usage
    return text, {"in": u.input_tokens, "out": u.output_tokens, "reasoning": getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", None)}, r.model


def call_gemini(model, system, user):
    from google import genai
    from google.genai import types
    g = genai.Client(api_key=ENV.get("GEMINI_API_KEY"))
    r = g.models.generate_content(model=model, contents=user,
                                  config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=32000, temperature=0))
    u = r.usage_metadata
    return r.text or "", {"in": u.prompt_token_count, "out": u.candidates_token_count, "reasoning": getattr(u, "thoughts_token_count", None)}, getattr(r, "model_version", model)


def call_anthropic(model, system, user):
    import anthropic
    a = anthropic.Anthropic(api_key=ENV.get("ANTHROPIC_API_KEY"), timeout=1800, max_retries=2)
    with a.messages.stream(model=model, max_tokens=32000, system=system, messages=[{"role": "user", "content": user}],
                           extra_body={"thinking": {"type": "adaptive"}}) as st:
        r = st.get_final_message()
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "reasoning": None}, r.model


CALL = {"openai": call_openai, "gemini": call_gemini, "anthropic": call_anthropic}


# ---------- parsing ----------
def parse_jsonl(text, task, expected_ids, items=None):
    """-> (lines, problems). lines: list of dicts starting with _meta; missing / malformed texts listed."""
    key = TASKS[task]["line_key"]
    lines, got, problems = [], {}, []
    text = re.sub(r"^```(?:json|jsonl)?\s*|\s*```$", "", text.strip(), flags=re.M)
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            o = json.loads(raw)
        except json.JSONDecodeError:
            problems.append(f"bad line: {raw[:60]}")
            continue
        if "_meta" in o:
            continue
        if o.get("id") in expected_ids and key in o:
            got[o["id"]] = o
    for tid in expected_ids:
        o = got.get(tid)
        if o is None:
            problems.append(f"{tid}: missing")
        elif task == "checklist" and items:
            bad = [k for k in items[tid] if o["j"].get(k) not in ("S", "X", "N")]
            if bad:
                problems.append(f"{tid}: items {bad[:4]}")
    return [got[t] for t in expected_ids if t in got], problems


def write_cache(judge, task, name, model_id, lines, suffix=""):
    d = f"data/llm_cache/{judge}/{TASKS[task]['cache']}"
    os.makedirs(d, exist_ok=True)
    f = f"{d}/batch_{name}{suffix}.jsonl"
    with open(f, "w") as w:
        w.write(json.dumps({"_meta": {"model": model_id, "prompt_version": TASKS[task]["prompt_version"], "batch": f"heldout_{name}",
                                      "route": "api", "note": OUTPUT_NOTE}}) + "\n")
        for o in lines:
            w.write(json.dumps(o, ensure_ascii=False) + "\n")
    return f


def cost(model, use):
    pi, po = PRICE.get(model, (None, None))
    if pi is None or use.get("in") is None:
        return None
    return use["in"] / 1e6 * pi + (use.get("out") or 0) / 1e6 * po


# ---------- commands ----------
def cmd_models(a):
    for k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        print(f"{k}: {'set' if (ENV.get(k) or '').strip() else 'EMPTY'}")
    try:
        import openai
        ids = sorted(m.id for m in openai.OpenAI(api_key=ENV.get("OPENAI_API_KEY")).models.list())
        print("openai:", [m for m in ids if re.search(r"gpt-6|gpt-5\.[4-6]", m)])
    except Exception as e:
        print("openai ERR", type(e).__name__, str(e)[:160])
    try:
        from google import genai
        gc = genai.Client(api_key=ENV.get("GEMINI_API_KEY"))     # keep the client alive while the pager is read
        ids = sorted(m.name for m in gc.models.list())
        print("gemini:", [m for m in ids if re.search(r"gemini-4|gemini-3\.[58]-flash", m)])
    except Exception as e:
        print("gemini ERR", type(e).__name__, str(e)[:160])
    try:
        import anthropic
        ids = sorted(m.id for m in anthropic.Anthropic(api_key=ENV.get("ANTHROPIC_API_KEY")).models.list(limit=100))
        print("anthropic:", [m for m in ids if "opus" in m])
    except Exception as e:
        print("anthropic ERR", type(e).__name__, str(e)[:160])


def one_batch(judge, task, name, index, log):
    J = JUDGES[judge]
    t0 = time.time()
    text, use, model_id = CALL[J["provider"]](J["model"], system_prompt(task), user_prompt(task, name))
    ids = index[name]["ids"]
    lines, problems = parse_jsonl(text, task, ids, index[name].get("items"))
    f = write_cache(judge, task, name, model_id, lines)
    rec = {"batch": name, "model": model_id, "seconds": round(time.time() - t0), "usage": use, "cost_usd": cost(J["model"], use),
           "texts": len(ids), "parsed": len(lines), "problems": problems[:10], "n_problems": len(problems), "file": f}
    with open(log, "a") as w:
        w.write(json.dumps(rec) + "\n")
    if problems:
        open(f"{os.path.dirname(f)}/batch_{name}.raw.txt", "w").write(text)
    return rec


def cmd_trial(a):
    index = json.load(open(TASKS[a.task]["index"]))
    names = sorted(index)[: a.n]
    os.makedirs("data/batch", exist_ok=True)
    log = f"data/batch/trial_{a.judge}_{a.task}.jsonl"
    spent = 0.0
    for name in names:
        rec = one_batch(a.judge, a.task, name, index, log)
        spent += rec["cost_usd"] or 0
        print(json.dumps({k: rec[k] for k in ("batch", "model", "seconds", "usage", "cost_usd", "texts", "parsed", "n_problems", "problems")}, ensure_ascii=False))
        if spent > a.budget:
            print(f"budget {a.budget} USD reached"); break
    print(f"trial done: {len(names)} batches, cost {spent:.2f} USD (None = price unknown)")


def cmd_run(a):
    index = json.load(open(TASKS[a.task]["index"]))
    d = f"data/llm_cache/{a.judge}/{TASKS[a.task]['cache']}"
    todo = [n for n in sorted(index) if not os.path.exists(f"{d}/batch_{n}.jsonl")]
    if a.limit:
        todo = todo[: a.limit]
    log = f"data/batch/run_{a.judge}_{a.task}.jsonl"
    print(f"{len(todo)} batches to run for {a.judge}/{a.task} ({'sync' if a.sync else 'batch api'})")
    if a.sync or JUDGES[a.judge]["provider"] == "anthropic":
        for n in todo:
            rec = one_batch(a.judge, a.task, n, index, log)
            print(n, rec["seconds"], "s", rec["usage"], "problems", rec["n_problems"], flush=True)
        return
    if JUDGES[a.judge]["provider"] == "openai":
        run_openai_batch(a, index, todo, log)
    else:
        run_gemini_batch(a, index, todo, log)


def run_openai_batch(a, index, todo, log):
    """OpenAI Batch API on /v1/responses: one input file per <= 50 batches; poll; write caches."""
    import openai
    c = openai.OpenAI(api_key=ENV.get("OPENAI_API_KEY"), timeout=600)
    J = JUDGES[a.judge]; system = system_prompt(a.task)
    man_f = f"data/batch/openai_{a.judge}_{a.task}.json"
    man = json.load(open(man_f)) if os.path.exists(man_f) else {"jobs": []}
    pending = [j for j in man["jobs"] if j.get("status") not in ("done",)]
    if not pending and todo:
        for i in range(0, len(todo), 50):
            chunk = todo[i:i + 50]
            lines = [json.dumps({"custom_id": n, "method": "POST", "url": "/v1/responses",
                                 "body": {"model": J["model"], "instructions": system, "input": user_prompt(a.task, n), "max_output_tokens": 32000}}) for n in chunk]
            p = f"data/batch/openai_{a.judge}_{a.task}_{i//50:02d}.jsonl"
            open(p, "w").write("\n".join(lines) + "\n")
            up = c.files.create(file=open(p, "rb"), purpose="batch")
            b = c.batches.create(input_file_id=up.id, endpoint="/v1/responses", completion_window="24h")
            man["jobs"].append({"id": b.id, "names": chunk, "status": b.status})
            json.dump(man, open(man_f, "w"), indent=1)
            print("submitted", b.id, len(chunk), "batches")
        pending = man["jobs"]
    for job in pending:
        while True:
            b = c.batches.retrieve(job["id"])
            print(job["id"], b.status, b.request_counts, flush=True)
            if b.status in ("completed", "failed", "expired", "cancelled"):
                break
            time.sleep(120)
        job["status"] = b.status
        if b.status == "completed" and b.output_file_id:
            content = c.files.content(b.output_file_id).text
            for raw in content.splitlines():
                o = json.loads(raw); n = o["custom_id"]
                body = (o.get("response") or {}).get("body") or {}
                text = "".join(part.get("text", "") for item in body.get("output", []) if item.get("type") == "message"
                               for part in item.get("content", []) if part.get("type") == "output_text")
                use = body.get("usage") or {}
                lines, problems = parse_jsonl(text, a.task, index[n]["ids"], index[n].get("items"))
                f = write_cache(a.judge, a.task, n, body.get("model", J["model"]), lines)
                if problems:
                    open(f"{os.path.dirname(f)}/batch_{n}.raw.txt", "w").write(text)
                rec = {"batch": n, "model": body.get("model"), "usage": {"in": use.get("input_tokens"), "out": use.get("output_tokens")},
                       "texts": len(index[n]["ids"]), "parsed": len(lines), "n_problems": len(problems), "problems": problems[:10], "job": job["id"]}
                open(log, "a").write(json.dumps(rec) + "\n")
            job["status"] = "done"
        json.dump(man, open(man_f, "w"), indent=1)


def run_gemini_batch(a, index, todo, log):
    """Gemini batch mode (inline requests); poll; write caches. Falls back to sync when the batch API refuses."""
    from google import genai
    from google.genai import types
    g = genai.Client(api_key=ENV.get("GEMINI_API_KEY"))
    J = JUDGES[a.judge]; system = system_prompt(a.task)
    man_f = f"data/batch/gemini_{a.judge}_{a.task}.json"
    man = json.load(open(man_f)) if os.path.exists(man_f) else {"jobs": []}
    pending = [j for j in man["jobs"] if j.get("status") != "done"]
    if not pending and todo:
        for i in range(0, len(todo), 40):
            chunk = todo[i:i + 40]
            reqs = [{"contents": [{"role": "user", "parts": [{"text": user_prompt(a.task, n)}]}],
                     "config": {"system_instruction": system, "max_output_tokens": 32000, "temperature": 0}} for n in chunk]
            job = g.batches.create(model=J["model"], src=reqs, config=types.CreateBatchJobConfig(display_name=f"{a.judge}_{a.task}_{i//40:02d}"))
            man["jobs"].append({"name": job.name, "names": chunk, "status": str(job.state)})
            json.dump(man, open(man_f, "w"), indent=1)
            print("submitted", job.name, len(chunk), "batches")
        pending = man["jobs"]
    for job in pending:
        while True:
            b = g.batches.get(name=job["name"])
            st = str(b.state)
            print(job["name"], st, flush=True)
            if any(x in st for x in ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")):
                break
            time.sleep(120)
        job["status"] = st
        if "SUCCEEDED" in st:
            resps = b.dest.inlined_responses if b.dest else []
            for n, r in zip(job["names"], resps):
                resp = r.response
                text = resp.text if resp else ""
                um = getattr(resp, "usage_metadata", None)
                use = {"in": getattr(um, "prompt_token_count", None), "out": getattr(um, "candidates_token_count", None)}
                lines, problems = parse_jsonl(text or "", a.task, index[n]["ids"], index[n].get("items"))
                f = write_cache(a.judge, a.task, n, getattr(resp, "model_version", J["model"]), lines)
                if problems:
                    open(f"{os.path.dirname(f)}/batch_{n}.raw.txt", "w").write(text or str(r.error))
                rec = {"batch": n, "usage": use, "texts": len(index[n]["ids"]), "parsed": len(lines), "n_problems": len(problems), "problems": problems[:10], "job": job["name"]}
                open(log, "a").write(json.dumps(rec) + "\n")
            job["status"] = "done"
        json.dump(man, open(man_f, "w"), indent=1)


def cmd_resend(a):
    """every batch whose cache misses texts or items: resend those texts once as batch_<name>r (frozen rule: one resend)."""
    index = json.load(open(TASKS[a.task]["index"]))
    d = f"data/llm_cache/{a.judge}/{TASKS[a.task]['cache']}"
    key = TASKS[a.task]["line_key"]
    J = JUDGES[a.judge]; system = system_prompt(a.task)
    log = f"data/batch/resend_{a.judge}_{a.task}.jsonl"
    for n in sorted(index):
        f = f"{d}/batch_{n}.jsonl"
        if not os.path.exists(f) or os.path.exists(f"{d}/batch_{n}r.jsonl"):
            continue
        got = {}
        for raw in open(f):
            o = json.loads(raw)
            if "id" in o:
                got[o["id"]] = o
        items = index[n].get("items") or {}
        bad = [t for t in index[n]["ids"] if t not in got or key not in got[t]
               or (a.task == "checklist" and any(got[t]["j"].get(k) not in ("S", "X", "N") for k in items[t]))]
        if not bad:
            continue
        body = open(f"{TASKS[a.task]['tasks']}/batch_{n}.md", encoding="utf-8").read()
        blocks = body.split("### TEXT ")
        keep = [blocks[0]] + [b for b in blocks[1:] if b.split("\n", 1)[0].strip() in bad]
        user = f"Batch name: {n}r (resend of the texts batch {n} left incomplete)\n\n" + "### TEXT ".join(keep)
        text, use, model_id = CALL[J["provider"]](J["model"], system, user)
        lines, problems = parse_jsonl(text, a.task, bad, items)
        write_cache(a.judge, a.task, n, model_id, lines, suffix="r")
        rec = {"batch": n + "r", "resent": bad, "parsed": len(lines), "n_problems": len(problems), "problems": problems[:10], "usage": use}
        open(log, "a").write(json.dumps(rec) + "\n")
        print(n, "resent", len(bad), "parsed", len(lines), "problems", len(problems))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models")
    p = sub.add_parser("trial"); p.add_argument("--judge", required=True, choices=JUDGES); p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--n", type=int, default=2); p.add_argument("--budget", type=float, default=20.0)
    p = sub.add_parser("run"); p.add_argument("--judge", required=True, choices=JUDGES); p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--limit", type=int); p.add_argument("--sync", action="store_true")
    p = sub.add_parser("resend"); p.add_argument("--judge", required=True, choices=JUDGES); p.add_argument("--task", required=True, choices=TASKS)
    a = ap.parse_args()
    {"models": cmd_models, "trial": cmd_trial, "run": cmd_run, "resend": cmd_resend}[a.cmd](a)


if __name__ == "__main__":
    main()
