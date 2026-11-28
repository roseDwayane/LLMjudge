"""Run code/ollama_judge.py on the shared RTX 5090 and give way to other workloads (2026-11-14).

The person paused the run twice by hand when other jobs took the GPU (gemma4:31b at a 131k context, qwen2.5:72b, and
load outside Ollama). This wrapper does the same without waiting for a person:
  wait  - every 5 min: free when a tiny probe call to the next judge's model returns with < 3 s of server compute
          (load time excluded) within 90 s of wall time. A model merely resident is not a reason to wait: the server
          keeps every model 24 h, and an idle resident model did not slow the run (2026-11-14, e4b at 0.9 s per text);
  run   - `ollama_judge.py run --judge all --task both` (resumable; done texts are skipped);
  yield - every 60 s while running: when the last 20 judged texts average more than 8 s two checks in a row, the run is stopped (the text in flight is simply redone later)
          and the wrapper goes back to waiting.
Every state change is one line in logs/ollama_autorun.log.

  caffeinate -i nohup python code/ollama_autorun.py >> logs/ollama_autorun.log 2>&1 &
"""
import glob
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ollama_judge as oj  # noqa: E402

PY = sys.executable
CMD = [PY, "-u", "code/ollama_judge.py", "run", "--judge", "all", "--task", "both"]
OUR_CTX = oj.CTX


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), msg, flush=True)


def foreign_models():
    try:
        return [f"{m['name']}@{m.get('context_length')}" for m in oj.get("/api/ps").get("models", [])
                if m.get("context_length") != OUR_CTX]
    except Exception as e:
        return [f"ps-error:{type(e).__name__}"]


def next_judge():
    for j in oj.JUDGES:
        for t in ("checklist", "l5"):
            index = json.load(open(oj.TASKS[t]["index"]))
            if len(oj.done_ids(j, t)) < sum(len(b["ids"]) for b in index.values()):
                return j
    return None


_idx = json.load(open(oj.TASKS["checklist"]["index"]))
_name = sorted(_idx)[0]
PROBE_TEXT = oj.user_prompt("checklist", _name, _idx[_name]["ids"][0])


def probe(judge):
    body = {"model": oj.JUDGES[judge]["model"], "think": False, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": OUR_CTX, "num_predict": 4},
            # a text of ordinary length (about 3,000 tokens): a two-word probe stayed fast while real texts took 30 s
            "messages": [{"role": "system", "content": oj.system_prompt("checklist")},
                         {"role": "user", "content": PROBE_TEXT}]}
    t0 = time.time()
    try:
        r = oj.post_stream("/api/chat", body, timeout=90)
    except Exception as e:
        return False, f"probe {type(e).__name__}"
    wall = time.time() - t0
    compute = ((r.get("total_duration") or 0) - (r.get("load_duration") or 0)) / 1e9
    return (compute < 3 and wall < 90), f"probe wall {wall:.1f}s compute {compute:.2f}s"


def judged_so_far():
    """(total texts judged over all caches, seconds of the newest 20 lines of the newest cache)"""
    files = glob.glob("data/llm_cache/*/*/_texts.jsonl")
    total = sum(1 for f in files for _ in open(f))
    if not files:
        return 0, []
    secs = []
    for l in open(max(files, key=os.path.getmtime)).read().splitlines()[-20:]:
        try:
            secs.append(json.loads(l)["sec"])
        except (json.JSONDecodeError, KeyError):
            pass
    return total, secs


def wait_free():
    while True:
        j = next_judge()
        if j is None:
            return None
        ok, why = probe(j)
        if ok:
            log(f"GPU free ({why}; other models resident: {foreign_models()}); starting at {j}")
            return j
        log(f"waiting: {why}; other models resident: {foreign_models()}")
        time.sleep(300)


def run_until_yield():
    t_start = time.time()
    p = subprocess.Popen(CMD, stdout=open("logs/ollama_run.log", "a"), stderr=subprocess.STDOUT)
    log(f"run started pid {p.pid}")
    slow, seen = 0, judged_so_far()[0]
    while True:
        time.sleep(60)
        if p.poll() is not None:
            log(f"run exited code {p.returncode}")
            return p.returncode
        fm = foreign_models()
        total, secs = judged_so_far()
        new = min(total - seen, len(secs))
        seen = total
        # only texts judged in this minute count; a minute with none is slow
        rate = (sum(secs[-new:]) / new) if new else None
        slow = slow + 1 if (new == 0 or rate > 8) else 0
        if slow >= 2:
            p.send_signal(signal.SIGTERM)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
            log(f"yielded: other models {fm}, last-20 rate {rate if rate is None else round(rate, 1)} s, "
                f"after {round((time.time() - t_start) / 60)} min")
            return "yield-short" if time.time() - t_start < 15 * 60 else "yield"


def main():
    log("autorun start")
    short = 0   # yields in a row after less than 15 min of running
    while True:
        if wait_free() is None:
            log("all judges done")
            return
        rc = run_until_yield()
        if rc == 0 and next_judge() is None:
            log("all judges done")
            return
        if rc == "yield-short":
            # back off (2026-11-16): overnight the other workload swapped models in and out, the probe passed in a gap,
            # and the run restarted and yielded every 2 min for 7 h, each restart reloading our model onto theirs
            short += 1
            pause = min(10 * 2 ** (short - 1), 60)
            log(f"short run #{short} in a row; backing off {pause} min")
            time.sleep(pause * 60)
        elif rc == "yield":
            short = 0
        elif rc != 0:
            log("run failed; waiting 5 min before trying again")
            time.sleep(300)


if __name__ == "__main__":
    main()
