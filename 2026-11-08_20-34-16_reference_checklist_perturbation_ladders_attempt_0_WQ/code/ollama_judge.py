"""Post-hoc open-weight judges on the person's remote Ollama (RTX 5090, 32 GB); decided 2026-11-13, see DECISIONS.md.

Same frozen tasks and prompts as code/api_judge.py (checklist = l4_checklist_v2, holistic = l5_judge_v1), the same
2026-11-08 adaptation of the Output paragraph, and two more changes, recorded in every output's _meta:
  - ONE text per call (the frozen batches hold 20 / 34): the batch file is cut at '### TEXT <id>' and each text is sent
    alone under its batch's header, so no text is read beside another;
  - the reply is held to a JSON schema (Ollama 'format'): for the checklist every item of that text's checklist with
    S / X / N, for L5 the four fields with 1-5 and 'why'. The schema fixes the shape of the reply, not the verdicts.
Settings (all models): thinking off, temperature 0, seed 0, num_ctx 16384 (32768 for the few texts estimated not to
fit, run after the others so the model reloads once), num_predict 1024 (one resend at 4096 when a reply hits the limit).
A reply whose prompt_eval_count comes within 64 tokens of num_ctx is treated as possibly truncated and resent at 32768.
Nothing runs on this Mac but HTTP requests; the models run on the remote server.

Outputs land in data/llm_cache/<judge>/<cache>/ like the API judges':
  _texts.jsonl          one line per judged text (verdicts, raw reply, tokens, seconds, settings), append-only, resumable
  batch_<name>.jsonl    assembled per frozen batch once all of its texts are in (same shape as Opus / Astra / Argon)

  python code/ollama_judge.py ping                                 server version, which of the five models are present
  python code/ollama_judge.py smoke [--judge J ...]                3 texts per task per model (incl. the longest) -> data/batch/ollama_smoke/
  python code/ollama_judge.py run --judge J|all --task checklist|l5|both [--limit N]     resumable
  python code/ollama_judge.py status                               done / total, parse rate, s per text, ETA
  python code/ollama_judge.py assemble [--judge J]                 (run does this itself) batch files from _texts.jsonl
URL: OLLAMA_URL in <run>/.env (or the environment).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_judge import ENV, TASKS, system_prompt as frozen_system_prompt  # noqa: E402

URL = (os.environ.get("OLLAMA_URL") or ENV.get("OLLAMA_URL") or "").rstrip("/")
# order = the order 'run --judge all' takes them (small to large; one model in VRAM at a time)
JUDGES = {
    "gemma4_e4b": {"model": "gemma4:e4b", "label": "Gemma 4 E4B"},
    "qwen35_9b": {"model": "qwen3.5:9b", "label": "Qwen 3.5 9B"},
    "gemma4_12b": {"model": "gemma4:12b", "label": "Gemma 4 12B"},
    "qwen38_27b": {"model": "qwen3.8:latest", "label": "Qwen 3.8 27B"},
    "gemma4_31b": {"model": "gemma4:31b", "label": "Gemma 4 31B"},
}
CTX, CTX_BIG, PREDICT, PREDICT_BIG = 16384, 32768, 1024, 4096
OPTIONS = {"temperature": 0, "seed": 0}
HDR = {"Content-Type": "application/json", "User-Agent": "ollama-judge/1.0"}  # the proxy refuses Python-urllib's default agent
ROUTE_NOTE = ("Open-weight post hoc judge (2026-11-13): frozen prompt with the 2026-11-08 Output adaptation; one text per "
              "call instead of the frozen batch; reply held to a JSON schema; thinking off, temperature 0, seed 0.")


# ---------- prompts ----------
def system_prompt(task):
    s = frozen_system_prompt(task)
    head, _, _ = s.partition("\n## Output\n")
    head += ("\n\nIn this run each request holds ONE text of a batch, given below on its own; judge it as described.\n")
    if task == "checklist":
        out = ("## Output\nReply with one JSON object only, no fences, no prose: "
               "{\"id\": \"<id>\", \"j\": {\"D0\": \"S|X|N\", \"C1\": \"...\", ..., \"F1\": \"...\", ...}} "
               "with every item of the text's checklist present.\n")
    else:
        out = ("## Output\nReply with one JSON object only, no fences, no prose: "
               "{\"id\": \"<id>\", \"scores\": {\"conclusion\": n, \"criteria\": n, \"findings\": n, \"numbers\": n}, "
               "\"why\": \"<at most 25 words on the lowest field>\"}\n")
    return head + "\n" + out


def schema(task, tid, items=None):
    if task == "checklist":
        j = {"type": "object", "properties": {k: {"type": "string", "enum": ["S", "X", "N"]} for k in items},
             "required": list(items), "additionalProperties": False}
        return {"type": "object", "properties": {"id": {"type": "string", "enum": [tid]}, "j": j}, "required": ["id", "j"]}
    sc = {"type": "object", "properties": {f: {"type": "integer", "enum": [1, 2, 3, 4, 5]}
                                           for f in ("conclusion", "criteria", "findings", "numbers")},
          "required": ["conclusion", "criteria", "findings", "numbers"], "additionalProperties": False}
    return {"type": "object", "properties": {"id": {"type": "string", "enum": [tid]}, "scores": sc, "why": {"type": "string"}},
            "required": ["id", "scores", "why"]}


_split_cache = {}


def texts_of(task, name):
    """-> (header line, {id: section}) of one frozen batch file."""
    key = (task, name)
    if key not in _split_cache:
        s = open(f"{TASKS[task]['tasks']}/batch_{name}.md", encoding="utf-8").read()
        head, *parts = re.split(r"\n(?=### TEXT )", s)
        header = head.strip().splitlines()[0]
        header = re.sub(r"\((\d+) texts", "(1 text of this batch", header)
        secs = {}
        for p in parts:
            tid = p.split("\n", 1)[0].replace("### TEXT", "").strip()
            secs.setdefault(tid, p.strip())
        _split_cache.clear()
        _split_cache[key] = (header, secs)
    return _split_cache[key]


def user_prompt(task, name, tid):
    header, secs = texts_of(task, name)
    return f"Batch name: {name} (text {tid})\n\n{header}\n\n{secs[tid]}\n"


def est_tokens(task, name, tid):
    # measured 2026-11-13 on the longest texts: 4.6-4.7 characters per token under both tokenizers; 4 keeps a margin
    return (len(system_prompt(task)) + len(user_prompt(task, name, tid))) / 4.0


# ---------- server ----------
def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_stream(path, body, timeout=1800):
    """streamed reply (the server sits behind a proxy that cuts silent connections after 100 s): content joined,
    the final chunk's counters kept."""
    body = dict(body, stream=True)
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers=HDR)
    parts, last = [], {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            if not raw.strip():
                continue
            o = json.loads(raw)
            if o.get("error"):
                raise ConnectionError(o["error"])
            parts.append((o.get("message") or {}).get("content", ""))
            last = o
    if not last.get("done"):
        # the stream ended without its final chunk (connection dropped, 2026-11-16 K00475): a transport failure, retried
        raise ConnectionError("stream ended before done")
    last["message"] = {"role": "assistant", "content": "".join(parts)}
    return last


def unload(judge):
    """free the VRAM after a judge (the server keeps models for 24 h whatever the request asks); gemma4:31b is left
    alone because another workload on the server uses the same model."""
    m = JUDGES[judge]["model"]
    if m != "gemma4:31b":
        try:
            post("/api/generate", {"model": m, "keep_alive": 0}, timeout=120)
        except Exception as e:
            print(f"  unload {m}: {type(e).__name__}", flush=True)


def get(path):
    with urllib.request.urlopen(urllib.request.Request(URL + path, headers=HDR), timeout=30) as r:
        return json.loads(r.read())


def chat(model, task, name, tid, items, ctx, predict):
    body = {"model": model, "think": False, "keep_alive": "30m",
            "format": schema(task, tid, items),
            "options": dict(OPTIONS, num_ctx=ctx, num_predict=predict),
            "messages": [{"role": "system", "content": system_prompt(task)},
                         {"role": "user", "content": user_prompt(task, name, tid)}]}
    t0 = time.time()
    for attempt in range(5):
        try:
            r = post_stream("/api/chat", body)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))
            print(f"  retry {tid} after {type(e).__name__}: {str(e)[:80]}", flush=True)
    return r, time.time() - t0


def parse(task, tid, text, items):
    """-> (line or None, problem or None)"""
    try:
        o = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    except json.JSONDecodeError:
        return None, "bad json"
    if task == "checklist":
        j = o.get("j") or {}
        bad = [k for k in items if j.get(k) not in ("S", "X", "N")]
        if bad:
            return None, f"items {bad[:4]}"
        return {"id": tid, "j": {k: j[k] for k in items}}, None
    s = o.get("scores") or {}
    bad = [f for f in ("conclusion", "criteria", "findings", "numbers") if s.get(f) not in (1, 2, 3, 4, 5)]
    if bad:
        return None, f"fields {bad}"
    return {"id": tid, "scores": {f: s[f] for f in ("conclusion", "criteria", "findings", "numbers")}, "why": o.get("why", "")}, None


def judge_one(judge, task, name, tid, items, ctx):
    model = JUDGES[judge]["model"]
    r, sec = chat(model, task, name, tid, items, ctx, PREDICT)
    resent = []
    if r.get("done_reason") == "length":
        resent.append("length")
        r, sec2 = chat(model, task, name, tid, items, ctx, PREDICT_BIG); sec += sec2
    if ctx < CTX_BIG and (r.get("prompt_eval_count") or 0) + 64 >= ctx:
        resent.append("ctx")
        ctx = CTX_BIG
        r, sec2 = chat(model, task, name, tid, items, ctx, PREDICT); sec += sec2
    text = (r.get("message") or {}).get("content", "")
    line, problem = parse(task, tid, text, items)
    return {"id": tid, "batch": name, "line": line, "problem": problem, "raw": text if problem else None,
            "in": r.get("prompt_eval_count"), "out": r.get("eval_count"), "sec": round(sec, 2),
            "done_reason": r.get("done_reason"), "num_ctx": ctx,
            "srv": {k: round((r.get(k) or 0) / 1e9, 2) for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")}, "resent": resent, "model": r.get("model", model),
            "t": time.strftime("%Y-%m-%dT%H:%M:%S")}


# ---------- run ----------
def cache_dir(judge, task):
    return f"data/llm_cache/{judge}/{TASKS[task]['cache']}"


def done_ids(judge, task):
    f = f"{cache_dir(judge, task)}/_texts.jsonl"
    out = {}
    if os.path.exists(f):
        for l in open(f):
            try:
                o = json.loads(l)
            except json.JSONDecodeError:   # a line cut by a stop in mid-write; that text is judged again
                continue
            if o.get("problem") and o.get("done_reason") is None:
                continue   # a reply cut in transport (no final chunk), not the model's answer; judged again
            out[o["id"]] = o
    return out


def todo_list(judge, task):
    index = json.load(open(TASKS[task]["index"]))
    done = done_ids(judge, task)
    small, big = [], []
    for name, b in index.items():
        for tid in b["ids"]:
            if tid in done:
                continue
            items = (b.get("items") or {}).get(tid)
            (big if est_tokens(task, name, tid) + PREDICT > CTX else small).append((name, tid, items))
    return index, small, big


def assemble(judge, task):
    index = json.load(open(TASKS[task]["index"]))
    done = done_ids(judge, task)
    d = cache_dir(judge, task)
    n = 0
    for name, b in index.items():
        if not all(t in done for t in b["ids"]):
            continue
        lines = [done[t]["line"] for t in b["ids"] if done[t]["line"]]
        models = sorted({done[t]["model"] for t in b["ids"]})
        with open(f"{d}/batch_{name}.jsonl", "w") as w:
            w.write(json.dumps({"_meta": {"model": ",".join(models), "prompt_version": TASKS[task]["prompt_version"],
                                          "batch": f"heldout_{name}", "route": "ollama", "note": ROUTE_NOTE,
                                          "missing": [t for t in b["ids"] if not done[t]["line"]]}}) + "\n")
            for o in lines:
                w.write(json.dumps(o, ensure_ascii=False) + "\n")
        n += 1
    return n


def cmd_run(a):
    judges = list(JUDGES) if a.judge == "all" else [a.judge]
    tasks = ["checklist", "l5"] if a.task == "both" else [a.task]
    for judge in judges:
        for task in tasks:
            index, small, big = todo_list(judge, task)
            queue = [(x, CTX) for x in small] + [(x, CTX_BIG) for x in big]
            if a.limit:
                queue = queue[:a.limit]
            d = cache_dir(judge, task)
            os.makedirs(d, exist_ok=True)
            print(f"== {judge} {task}: {len(queue)} to judge ({len(big)} at num_ctx {CTX_BIG})", flush=True)
            t0, k = time.time(), 0
            with open(f"{d}/_texts.jsonl", "a") as w:
                for (name, tid, items), ctx in queue:
                    o = judge_one(judge, task, name, tid, items, ctx)
                    w.write(json.dumps(o, ensure_ascii=False) + "\n"); w.flush()
                    k += 1
                    if o["problem"] or k % 50 == 0 or k == len(queue):
                        rate = (time.time() - t0) / k
                        print(f"  {k}/{len(queue)} {rate:.1f} s/text, ETA {rate * (len(queue) - k) / 3600:.1f} h"
                              + (f"  [{tid}: {o['problem']}]" if o["problem"] else ""), flush=True)
            print(f"   assembled {assemble(judge, task)} batch files", flush=True)
        unload(judge)


def cmd_status(a):
    for judge in JUDGES:
        for task in ("checklist", "l5"):
            index = json.load(open(TASKS[task]["index"]))
            total = sum(len(b["ids"]) for b in index.values())
            done = done_ids(judge, task)
            if not done:
                print(f"{judge:12s} {task:9s} 0/{total}")
                continue
            ok = sum(1 for o in done.values() if o["line"])
            secs = [o["sec"] for o in done.values()]
            rate = sum(secs) / len(secs)
            print(f"{judge:12s} {task:9s} {len(done)}/{total}  parsed {ok / len(done):.3f}  {rate:.1f} s/text  "
                  f"left {rate * (total - len(done)) / 3600:.1f} h")


def cmd_ping(a):
    print("url set:", bool(URL), "| version:", get("/api/version").get("version"))
    have = {m["name"] for m in get("/api/tags")["models"]}
    for j, J in JUDGES.items():
        print(f"  {j:12s} {J['model']:16s} {'present' if J['model'] in have else 'MISSING'}")
    print("loaded now:", [m["name"] for m in get("/api/ps").get("models", [])])


def cmd_smoke(a):
    out = "data/batch/ollama_smoke"
    os.makedirs(out, exist_ok=True)
    judges = a.judge or list(JUDGES)
    for task in ("checklist", "l5"):
        index = json.load(open(TASKS[task]["index"]))
        allt = [(n, t, (b.get("items") or {}).get(t)) for n, b in index.items() for t in b["ids"]]
        longest = max(allt, key=lambda x: est_tokens(task, x[0], x[1]))
        picks = [allt[0], allt[len(allt) // 2], longest]
        for judge in judges:
            rows = []
            for name, tid, items in picks:
                ctx = CTX_BIG if est_tokens(task, name, tid) + PREDICT > CTX else CTX
                o = judge_one(judge, task, name, tid, items, ctx)
                rows.append(o)
                print(f"{judge:12s} {task:9s} {tid} ctx {o['num_ctx']} in {o['in']} out {o['out']} {o['sec']:.1f}s "
                      f"srv {o['srv']} {o['done_reason']} resent {o['resent']} -> {'ok' if o['line'] else o['problem']}", flush=True)
            with open(f"{out}/{judge}_{task}.json", "w") as w:
                json.dump(rows, w, ensure_ascii=False, indent=1)


def main():
    if not URL:
        sys.exit("OLLAMA_URL is not set (put it in <run>/.env)")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    s = sub.add_parser("smoke"); s.add_argument("--judge", nargs="*", choices=JUDGES)
    r = sub.add_parser("run"); r.add_argument("--judge", required=True, choices=list(JUDGES) + ["all"])
    r.add_argument("--task", required=True, choices=["checklist", "l5", "both"]); r.add_argument("--limit", type=int)
    sub.add_parser("status")
    s = sub.add_parser("assemble"); s.add_argument("--judge", choices=JUDGES)
    a = p.parse_args()
    if a.cmd == "assemble":
        for j in ([a.judge] if a.judge else JUDGES):
            for t in ("checklist", "l5"):
                print(j, t, assemble(j, t))
        return
    {"ping": cmd_ping, "smoke": cmd_smoke, "run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
