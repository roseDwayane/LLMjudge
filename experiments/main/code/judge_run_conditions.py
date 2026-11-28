"""The conditions under which each of the eight judges read the held-out texts (asked 2026-11-19, core round 2, review
item 12). Post hoc documentation: no model is called, no score is computed. Every cell carries its source.

Three kinds of cell:
  counted   read here from the judges' caches, the frozen batch indexes and the run logs (texts judged, texts per call,
            model ids as the caches record them, time stamps the open-weight runner wrote, token usage);
  code      a constant parsed (not imported, so no key file is read) from code/api_judge.py / code/ollama_judge.py;
  recorded  a statement of DECISIONS.md, pilot_dev/DECISIONS.md or a log, quoted with the entry it comes from.
A cell that none of these can fill says "not recorded".
-> heldout/posthoc/judge_run_conditions.json.  Run from the run dir: python code/judge_run_conditions.py
"""
import ast
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, "code")
import heldout_score as hs  # noqa: E402

H = "heldout"
OUT = f"{H}/posthoc/judge_run_conditions.json"
COMM = ("opus", "astra", "argon")
OPEN = ("gemma4_e4b", "qwen35_9b", "gemma4_12b", "qwen38_27b", "gemma4_31b")
TASKS = {"checklist": {"cache": "heldout_checklist_v2", "index": f"{H}/judge/tasks/index.json", "prompt_version": "l4_checklist_v2"},
         "holistic": {"cache": "heldout_l5_v1", "index": f"{H}/l35/tasks_l5/index.json", "prompt_version": "l5_judge_v1"}}
NR = "not recorded"


def consts(path, names):
    """module-level literal assignments of a script, without importing it."""
    out = {}
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            if isinstance(tg, ast.Name) and tg.id in names:
                out[tg.id] = ast.literal_eval(node.value)
            elif isinstance(tg, ast.Tuple) and all(isinstance(e, ast.Name) for e in tg.elts) and any(e.id in names for e in tg.elts):
                for e, v in zip(tg.elts, ast.literal_eval(node.value)):
                    out[e.id] = v
    return out


def cell(value, source):
    return {"value": value, "source": source}


def cache_facts(judge, task):
    """what the cache of one judge and task holds."""
    t = TASKS[task]
    d = f"data/llm_cache/{judge}/{t['cache']}"
    index = json.load(open(t["index"]))
    want = {u for b in index.values() for u in b["ids"]}
    files = sorted(f for f in glob.glob(f"{d}/batch_*.jsonl"))
    models, versions, routes, got = set(), set(), set(), set()
    for f in files:
        for o in hs.jsonl(f):
            if "_meta" in o:
                models.add(o["_meta"].get("model")); versions.add(o["_meta"].get("prompt_version")); routes.add(o["_meta"].get("route"))
            elif o.get("id") in want and ("j" in o or "scores" in o):
                got.add(o["id"])
    stem = lambda f: os.path.basename(f)[6:-6]   # noqa: E731
    resends = sorted(stem(f) for f in files if stem(f).endswith("r") and stem(f)[:-1] in index)
    parts = sum(1 for f in files if "_p" in stem(f))
    sizes = [len(b["ids"]) for b in index.values()]
    per_report = max(max(list(b["keys"].values()).count(k) for k in set(b["keys"].values())) for b in index.values())
    return {"dir": d, "files": len(files), "models": sorted(m for m in models if m), "prompt_versions": sorted(v for v in versions if v), "routes": sorted(r for r in routes if r),
            "texts_expected": len(want), "texts_with_an_answer": len(got), "resend_files": resends, "part_files": parts,
            "batches": len(index), "batch_size": {"min": min(sizes), "median": statistics.median(sizes), "max": max(sizes)},
            "max_versions_of_one_report_in_a_batch": per_report}


def api_usage(judge, task_key):
    """tokens of the provider runs: the last log record per batch (trial batches included)."""
    seen = {}
    for f in (f"data/batch/trial_{judge}_{task_key}.jsonl", f"data/batch/run_{judge}_{task_key}.jsonl"):
        if os.path.exists(f):
            for o in hs.jsonl(f):
                if o.get("parsed") is not None and o.get("usage"):
                    seen[o["batch"]] = o
    tin = sum(o["usage"].get("in") or 0 for o in seen.values()); tout = sum(o["usage"].get("out") or 0 for o in seen.values())
    n = sum(o["texts"] for o in seen.values())
    trial = [o for o in hs.jsonl(f"data/batch/trial_{judge}_{task_key}.jsonl")] if os.path.exists(f"data/batch/trial_{judge}_{task_key}.jsonl") else []
    return {"batches_logged": len(seen), "texts": n, "tokens_in": tin, "tokens_out": tout, "tokens_in_per_text": tin / n if n else None, "tokens_out_per_text": tout / n if n else None,
            "trial_reasoning_tokens_per_batch": [o["usage"].get("reasoning") for o in trial], "trial_seconds_per_batch": [o.get("seconds") for o in trial]}


def main():
    idmap = json.load(open(f"{H}/judge/map.json"))
    kinds = {}
    for m in idmap.values():
        k = "reference" if m["kind"] == "ref" else m["name"]
        kinds[k] = kinds.get(k, 0) + 1
    API = consts("code/api_judge.py", {"JUDGES", "PRICE"})
    OL = consts("code/ollama_judge.py", {"JUDGES", "OPTIONS", "CTX", "CTX_BIG", "PREDICT", "PREDICT_BIG"})
    api_src = open("code/api_judge.py", encoding="utf-8").read()
    ol_src = open("code/ollama_judge.py", encoding="utf-8").read()
    assert "max_output_tokens=32000)" in api_src and "max_output_tokens=32000, temperature=0)" in api_src and '"think": False' in ol_src

    res = {"post_hoc": "documentation of the judging runs, assembled 2026-11-19 (core round 2, review item 12) from the caches, the code and the decision logs; no model called, no score computed",
           "cell_format": "every cell is {value, source}; 'not recorded' = no cache, code line or log entry states it",
           "texts": {"total": len(idmap), "by_version": dict(sorted(kinds.items())),
                     "source": f"{H}/judge/map.json (the same 5,499 opaque ids for both formats and all eight judges)"},
           "second_run_design": cell("the second run (v0r) is the unchanged text of the original report (v0) entered a second time under its own opaque id; the batch builder treats it as a "
                                     "version of the report, so it never shares a batch with v0", "code/heldout_judge_prepare.py, code/checklist_iso.py, code/heldout_l35_prepare.py"),
           "judges": {}}

    usage_l5 = [o for o in hs.jsonl(f"{H}/l35/usage_l5.jsonl")]
    incidents = [o for o in hs.jsonl(f"{H}/l35/incidents_l5.jsonl")]
    for j in COMM + OPEN:
        cf = {t: cache_facts(j, t) for t in TASKS}
        o = {"formats": {}}
        for t in TASKS:
            c = cf[t]
            o["formats"][t] = {
                "model_id_in_cache_meta": cell(c["models"], f"_meta lines of {c['dir']}/batch_*.jsonl"),
                "prompt_version": cell(c["prompt_versions"], f"_meta lines of {c['dir']}/batch_*.jsonl"),
                "texts_judged": cell(c["texts_with_an_answer"], f"ids with an answer in {c['dir']}/batch_*.jsonl, of {c['texts_expected']} in {TASKS[t]['index']}"),
                "cache_files": cell({"files": c["files"], "resend_files": c["resend_files"], "part_files": c["part_files"]}, c["dir"]),
                "frozen_batches": cell({"batches": c["batches"], "texts_per_batch": c["batch_size"], "max_versions_of_one_report_in_a_batch": c["max_versions_of_one_report_in_a_batch"]}, TASKS[t]["index"])}
        if j == "opus":
            o["label"] = "Claude Opus"
            o["route"] = cell("Claude Code subagents: one subagent per frozen batch file, which reads the instruction file and the batch file and writes the answer file with the Write tool",
                              "pilot_dev/DECISIONS.md 2026-10-31 ('judged by Opus with the frozen checklist_instructions_v2, one batch per call'); code/l35_dispatch.py (the L5 subagent prompt); "
                              f"{H}/l35/usage_l5.jsonl ('route': 'claude-code-subagent')")
            o["model_id_as_called"] = cell("the subagents were started with the Claude Code model name 'opus'; each wrote its own model id, claude-opus-5-5, into the _meta line of its answer file",
                                           "pilot_dev/devgate/usage.jsonl ('model': 'opus'); _meta lines of the two caches; heldout/l35/usage_l5.jsonl ('model': 'claude-opus-5-5')")
            o["dates"] = cell({"checklist": "2026-10-31 to 2026-11-01 (two stops at the usage limit on 2026-11-01; complete 2026-11-01)",
                               "holistic": "decided 2026-11-07; incident and single-text retry records dated 2026-11-08; result registered 2026-11-09 05:59; start time " + NR},
                              "pilot_dev/DECISIONS.md 2026-10-31 and 2026-11-01 entries; heldout/l35/incidents_l5.jsonl, heldout/l35/blocked.json; logs/0-run/evidence_register.json EV10")
            o["texts_per_call"] = cell({"checklist": "one frozen batch per subagent (20 texts; the last batch may hold fewer)",
                                        "holistic": "one frozen batch per subagent (34 texts), answers written in parts of at most 17; a batch a safeguard stopped was completed by a fill worker or a single-text retry"},
                                       "heldout/judge/tasks/index.json, heldout/l35/tasks_l5/index.json; code/l35_dispatch.py (per_part 17, fill); heldout/l35/incidents_l5.jsonl")
            o["decoding"] = {"temperature": cell("cannot be set for a Claude Code subagent; " + NR, "latex/src/supp_tables.tex 'Models, checkpoints and frozen prompts' states the subagent defaults; no log holds a value"),
                             "seed": cell(NR, "no seed exists on this route"), "top_p": cell(NR, "subagent default"),
                             "reasoning_or_thinking": cell(NR, "subagent default; neither the caches nor the usage logs record it"),
                             "max_output_tokens": cell(NR, "subagent default")}
            o["quantisation"] = cell("not applicable (hosted model)", "-")
            o["second_run_vs_first"] = cell("the same text under another opaque id in another batch, so in another subagent call with other neighbouring texts; no seed, sampling not fixed: "
                                            "the shift mixes sampling variation with the effect of batch context", "code/heldout_judge_prepare.py; code/checklist_iso.py")
            o["resends_and_stops"] = cell({"checklist_resend_files": cf["checklist"]["resend_files"], "holistic_incidents_logged": len(incidents),
                                           "holistic_blocked_ids": len(json.load(open(f"{H}/l35/blocked.json")).get("l5", {}))},
                                          "data/llm_cache/opus/heldout_checklist_v2/batch_*r.jsonl; heldout/l35/incidents_l5.jsonl; heldout/l35/blocked.json")
            o["usage"] = cell({"holistic_subagent_tokens_total": sum(r["subagent_tokens"] for r in usage_l5), "holistic_usage_records": len(usage_l5),
                               "holistic_subagent_hours_total": sum(r.get("duration_ms", 0) for r in usage_l5) / 3.6e6,
                               "checklist_subagent_tokens": NR + " per batch for the held-out run (the development gate logged about 188 thousand tokens per 20-text batch)"},
                              "heldout/l35/usage_l5.jsonl; pilot_dev/devgate/usage.jsonl")
        elif j in ("astra", "argon"):
            J = API["JUDGES"][j]
            o["label"] = J["label"]
            o["route"] = cell(f"{J['provider']} API: two frozen batches per format synchronously as a trial, the rest through the provider's batch API; one frozen batch file per request; "
                              "the frozen instructions as system prompt with the Output paragraph changed to 'reply with JSON Lines' (channel deviation only)",
                              "code/api_judge.py (system_prompt, run_openai_batch / run_gemini_batch); DECISIONS.md 2026-11-10 entries (API trial, Layer A complete)")
            o["model_id_as_called"] = cell(J["model"], "code/api_judge.py JUDGES; the provider returned the same id (cache _meta)")
            o["dates"] = cell("2026-11-09 local time (trial, then the batch jobs, the same evening"
                              + ("; the driver log ends 'argon driver finished Mon Nov  9 20:47:38 PST 2026'" if j == "argon" else "; start and end times of the batch jobs " + NR + " in a file")
                              + "); results registered 2026-11-09 20:51. DECISIONS.md dates these entries 2026-11-10, a UTC stamp",
                              "logs/api_trial/*.log, logs/api_run/*.log; DECISIONS.md entry '2026-11-09 Dates'; logs/0-run/evidence_register.json EV12-EV17")
            o["texts_per_call"] = cell({"checklist": "one frozen batch per request (20 texts)", "holistic": "one frozen batch per request (34 texts)"}, "code/api_judge.py user_prompt; the two index files")
            if j == "astra":
                o["decoding"] = {"temperature": cell("not set in the call (provider default)", "code/api_judge.py call_openai / run_openai_batch: responses.create(model, instructions, input, max_output_tokens=32000)"),
                                 "seed": cell("not set in the call", "code/api_judge.py"), "top_p": cell("not set in the call (provider default)", "code/api_judge.py"),
                                 "reasoning_or_thinking": cell("no reasoning parameter in the call (provider default); the synchronous trial reported reasoning tokens in every batch, so reasoning was on; "
                                                               "the batch-API log keeps input and output tokens only", "code/api_judge.py; data/batch/trial_astra_*.jsonl 'usage.reasoning'; data/batch/run_astra_*.jsonl"),
                                 "max_output_tokens": cell(32000, "code/api_judge.py")}
            else:
                o["decoding"] = {"temperature": cell(0, "code/api_judge.py call_gemini / run_gemini_batch: temperature=0"),
                                 "seed": cell("not set in the call", "code/api_judge.py"), "top_p": cell("not set in the call (provider default)", "code/api_judge.py"),
                                 "reasoning_or_thinking": cell("no thinking parameter in the call (provider default); the trial's usage reports no thinking tokens (null)",
                                                               "code/api_judge.py; data/batch/trial_argon_*.jsonl 'usage.reasoning'"),
                                 "max_output_tokens": cell(32000, "code/api_judge.py")}
            o["quantisation"] = cell("not applicable (hosted model)", "-")
            o["second_run_vs_first"] = cell("the same text under another opaque id in another frozen batch, so in another request with other neighbouring texts; "
                                            + ("temperature at the provider default, no seed" if j == "astra" else "temperature 0, no seed"),
                                            "code/heldout_judge_prepare.py; code/api_judge.py")
            o["resends_and_stops"] = cell({"checklist_resend_files": cf["checklist"]["resend_files"]}, f"data/llm_cache/{j}/heldout_checklist_v2/batch_*r.jsonl; DECISIONS.md 'Layer A complete'")
            o["usage"] = cell({"checklist": api_usage(j, "checklist"), "holistic": api_usage(j, "l5"), "list_price_usd_per_1M_tokens_in_out": API["PRICE"][J["model"]],
                               "batch_price": "half the list price", "cost_recorded": {"astra": "about USD 190 (cap 300), trials included", "argon": "about USD 38 (cap 200), trials included"}[j]},
                              "data/batch/trial_*.jsonl, data/batch/run_*.jsonl (last record per batch); code/api_judge.py PRICE; DECISIONS.md 'Layer A complete'")
        else:
            J = OL["JUDGES"][j]
            o["label"] = J["label"]
            o["route"] = cell("the person's Ollama server (0.34.0, RTX 5090, 32 GB): one text per request, cut from its frozen batch file; frozen instructions with the 2026-11-08 Output adaptation; "
                              "the reply held to a JSON schema", "code/ollama_judge.py; DECISIONS.md 2026-11-13 'open-weight judge experiment: scope'")
            o["model_id_as_called"] = cell(J["model"], "code/ollama_judge.py JUDGES; 'model' of every line of _texts.jsonl")
            dates, secs = {}, {}
            for t in TASKS:
                rows = [r for r in hs.jsonl(f"data/llm_cache/{j}/{TASKS[t]['cache']}/_texts.jsonl") if r.get("id") and r.get("line")]
                last = {}
                for r in rows:
                    last[r["id"]] = r
                rows = list(last.values())
                ts = sorted(r["t"] for r in rows if r.get("t"))
                srv = [r["srv"]["total_duration"] for r in rows if (r.get("srv") or {}).get("total_duration")]
                dates[t] = {"first_text": ts[0], "last_text": ts[-1]}
                secs[t] = {"texts": len(rows), "server_seconds_per_text_median": statistics.median(srv), "server_seconds_per_text_mean": statistics.mean(srv),
                           "wall_seconds_per_text_median": statistics.median(r["sec"] for r in rows if r.get("sec") is not None),
                           "tokens_in_per_text_mean": statistics.mean(r["in"] for r in rows if r.get("in")), "tokens_out_per_text_mean": statistics.mean(r["out"] for r in rows if r.get("out")),
                           "num_ctx": sorted({r["num_ctx"] for r in rows}), "texts_resent": sum(1 for r in rows if r.get("resent")),
                           "done_reasons": {k: sum(1 for r in rows if r.get("done_reason") == k) for k in sorted({str(r.get("done_reason")) for r in rows})}}
            o["dates"] = cell(dates, "'t' (local time of the runner) of the kept line of each text in data/llm_cache/<judge>/<cache>/_texts.jsonl; run started 2026-11-13, paused, resumed 2026-11-14, complete 2026-11-19 (DECISIONS.md)")
            o["texts_per_call"] = cell({"checklist": 1, "holistic": 1}, "code/ollama_judge.py (user_prompt: one text under its batch's header)")
            o["decoding"] = {"temperature": cell(OL["OPTIONS"]["temperature"], "code/ollama_judge.py OPTIONS"), "seed": cell(OL["OPTIONS"]["seed"], "code/ollama_judge.py OPTIONS"),
                             "top_p": cell("not set in the request (the model's default on the server); " + NR, "code/ollama_judge.py"),
                             "reasoning_or_thinking": cell("off ('think': false)", "code/ollama_judge.py chat()"),
                             "num_ctx": cell(OL["CTX"], "code/ollama_judge.py CTX (no text needed the larger context)"),
                             "max_output_tokens": cell(f"num_predict {OL['PREDICT']}, one resend at {OL['PREDICT_BIG']} when a reply stops at the limit", "code/ollama_judge.py PREDICT, PREDICT_BIG"),
                             "reply_format": cell("JSON schema (Ollama 'format'): fixes the shape of the reply, not the verdicts", "code/ollama_judge.py schema()")}
            o["quantisation"] = cell("Q4_K_M", "DECISIONS.md 2026-11-13 'Models (person)': all Q4_K_M")
            o["parameters"] = cell({"gemma4_e4b": "7.5B (the tag pulled 2026-11-13)", "qwen35_9b": "9.7B", "gemma4_12b": NR + " (pulled 2026-11-13)", "qwen38_27b": "27.3B (qwen3.8:27b-q4_K_M)", "gemma4_31b": "31.3B"}[j],
                                   "DECISIONS.md 2026-11-13 'Models (person)' and 'Smoke test'")
            o["second_run_vs_first"] = cell("one text per request at temperature 0 and seed 0: the second run differs from the first only in the text's opaque id (in the prompt and in the reply schema) "
                                            "and in the batch name and header line it is sent under; its shift therefore measures sensitivity to an irrelevant prompt change plus server "
                                            "nondeterminism, not sampling variation", "code/ollama_judge.py user_prompt(), schema(); DECISIONS.md 2026-11-19 'Open-weight judges read', caveats")
            o["resends_and_stops"] = cell({t: {"texts_resent": secs[t]["texts_resent"], "done_reasons": secs[t]["done_reasons"]} for t in TASKS}, "_texts.jsonl ('resent', 'done_reason'); DECISIONS.md 2026-11-16, 2026-11-19")
            o["usage"] = cell(secs, "_texts.jsonl ('srv.total_duration' = the server's own time for the request, 'sec' = wall time at the client, 'in' / 'out' = token counts)")
        res["judges"][j] = o
    json.dump(res, open(OUT, "w"), indent=1)
    for j, o in res["judges"].items():
        f = o["formats"]
        print(f"{j:11s} {o['model_id_as_called']['value'] if isinstance(o['model_id_as_called']['value'], str) else ''}"[:60].ljust(60),
              f"checklist {f['checklist']['texts_judged']['value']} holistic {f['holistic']['texts_judged']['value']}  T={o['decoding']['temperature']['value']}  seed={o['decoding']['seed']['value']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
