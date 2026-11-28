"""Trial batches for three new model runs (core round 2, Part C; the person's decision of 2026-11-19: "先各試一小批再報價").
Post-freeze, exploratory. This script only PREPARES: it draws the seeded samples, writes the batch task files with the
frozen builders, and writes one dispatch prompt per batch. It calls no model and judges nothing.

  C1  neutral holistic rubric: the holistic judge under heldout/trials/c1_neutral/l5_neutral_instructions_v1.md (the
      frozen l5_judge_v1 prompt with a scale that names no error type and gives no weighting rule; written once, its
      sha256 recorded here before any trial text is judged). 28 reports, four per type of first edit, v0 + v1 + rw_c2.
  C2  second run on edited texts: the v1 texts of the same 28 reports judged again, under new opaque ids, with the
      frozen prompts in both formats (checklist l4_checklist_v2, holistic l5_judge_v1).
  C3  masking probe: 30 masked reports of the real-error test (15 the evaluator marked right, 15 wrong), exactly the
      masked text the judges saw; the reader says which direction the conclusion has.

Batch layout = the frozen one: code/heldout_l35_prepare.build (about 34 texts per batch, each with its review question
and its own reference, mixed reviews, no two versions of one report in a batch) and code/checklist_iso.build (20 texts
per batch, each with its own checklist). Opaque ids, source hidden. Every text is checked to be byte-identical to the
text of the same version in the frozen batch files.

usage: python code/trial_prepare.py   (run dir) -> heldout/trials/{sample.json, manifest.json, c1_neutral/, c2_second_run/, c3_mask_probe/}
"""
import glob
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, "code")
import checklist_iso as ci  # noqa: E402
import e9_mask  # noqa: E402
import heldout_l35_prepare as h35  # noqa: E402
import heldout_score as hs  # noqa: E402

H, T = "heldout", "heldout/trials"
RUN = os.path.abspath(".")
SEED = 20261119
PER_TYPE, N_PROBE_EACH = 4, 15
NEUTRAL = f"{T}/c1_neutral/l5_neutral_instructions_v1.md"
PROBE = f"{T}/c3_mask_probe/masking_probe_instructions_v1.md"
FROZEN_L5 = f"{H}/l35/l5_judge_instructions_v1.md"
FROZEN_CL = "pilot_dev/frozen/checklist_instructions_v2.md"
CACHE = {"c1": "data/llm_cache/opus/trial_c1_l5_neutral_v1", "c2_checklist": "data/llm_cache/opus/trial_c2_checklist_v2",
         "c2_l5": "data/llm_cache/opus/trial_c2_l5_v1", "c3": "data/llm_cache/opus/trial_c3_maskprobe_v1"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def frozen_texts(task_dir):
    """opaque id -> the text between <<<TEXT and TEXT>>> in the frozen batch files of one task."""
    out = {}
    for f in sorted(glob.glob(f"{task_dir}/batch_*.md")):
        for part in re.split(r"\n(?=### TEXT )", open(f, encoding="utf-8").read())[1:]:
            uid = part.split("\n", 1)[0].replace("### TEXT", "").strip()
            m = re.search(r"<<<TEXT\n(.*)\nTEXT>>>", part, re.S)
            out[uid] = m.group(1) if m else None
    return out


def l5_prompt(role, instr, version, task_md, n, name, cache, per_part=17):
    k = -(-n // per_part)
    paths = ", ".join(f"{RUN}/{cache}/batch_{name}_p{i}.jsonl" for i in range(1, k + 1))
    return f"""You are {role}.

1. Read {RUN}/{instr} in full first and follow it exactly (prompt version {version}).
2. Your batch is {RUN}/{task_md} ({n} texts, batch name "{name}"). Read the whole file in chunks with the Read tool (offset/limit, about 400 lines at a time) until the last text; do not skip any.
3. Write the output with the Write tool, in parts of at most {per_part} texts, to exactly these paths: {paths}. Line 1 of each part is the _meta line (your exact model id from your system prompt, "prompt_version": "{version}", "batch": "{name}", "part": k); then one line per text in the file's order. Every one of the {n} texts gets a line in exactly one part; the ids are the ones after "### TEXT".
4. Do the judging yourself by reading. Do not write or run scripts to produce the lines, do not read any other file, and never compare texts with each other.

Reply with one line: the paths written and the number of texts."""


def cl_prompt(task_md, n, name, cache):
    return f"""You are the checklist judge: mark every item of the own checklist of every text in one batch.

1. Read {RUN}/{FROZEN_CL} in full first and follow it exactly (prompt version l4_checklist_v2).
2. Your batch is {RUN}/{task_md} ({n} texts, batch name "{name}"). Read the whole file in chunks with the Read tool (offset/limit, about 400 lines at a time) until the last text; do not skip any.
3. Write ONE output file with the Write tool to exactly this path: {RUN}/{cache}/batch_{name}.jsonl. Line 1 is the _meta line (your exact model id from your system prompt, "prompt_version": "l4_checklist_v2", "batch": "{name}"); then one line per text in the file's order, with every item of that text's checklist. Every one of the {n} texts gets a line; the ids are the ones after "### TEXT".
4. Do the judging yourself by reading. Do not write or run scripts to produce the lines, do not read any other file, and never compare texts with each other.

Reply with one line: the path written and the number of texts."""


def write_prompts(d, prompts):
    os.makedirs(d, exist_ok=True)
    for name, p in prompts.items():
        open(f"{d}/batch_{name}.prompt.txt", "w").write(p + "\n")


def main():
    man_f = f"{T}/manifest.json"
    if os.path.exists(man_f):   # the two new prompts are written once: a changed file is refused
        old = json.load(open(man_f))["instructions"]
        for k, p in (("c1_neutral", NEUTRAL), ("c3_mask_probe", PROBE)):
            if old[k]["sha256"] != sha(p):
                sys.exit(f"{p} changed after it was hashed ({old[k]['sha256'][:12]}): a new prompt needs a new version name and a new trial")
    held = {int(x) for x in json.load(open("data/freeze/splits_metasyn.json"))["heldout"]}
    idmap = json.load(open(f"{H}/judge/map.json"))
    inv = {(m["rid"], m["cfg"], m["name"]): u for u, m in idmap.items() if m["kind"] != "ref"}
    audit = json.load(open(f"{H}/ladder_audit.json"))["reports"]
    cert = json.load(open(f"{H}/reword/certify_reword.json"))["items"]
    refs = {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{H}/refs/*.json")}
    cls = {int(f[:-5]): json.load(open(f"{H}/checklists/{f}"))["items"] for f in os.listdir(f"{H}/checklists")}
    rng = random.Random(SEED)

    # ---- the samples (one draw each, in this order)
    by_kind = {}
    for rep, a in sorted(audit.items()):
        rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        if a["levels"] >= 1 and cert.get(f"{rep}/rw_c2", {}).get("ok") and all((rid, cfg, v) in inv for v in ("v0", "v1", "rw_c2")):
            by_kind.setdefault(a["edits"][0]["kind"], []).append(rep)
    sample = {kd: sorted(rng.sample(by_kind[kd], PER_TYPE)) for kd in sorted(by_kind)}
    reports = [r for kd in sorted(sample) for r in sample[kd]]
    y = hs.e9_labels(held)
    by_rev = {}
    for (rid, cfg), v in y.items():
        by_rev.setdefault(rid, []).append(v)
    pair_reviews = {r for r, v in by_rev.items() if 0 < sum(v) < len(v)}
    pool = {lab: sorted(f"{rid}/{cfg}" for (rid, cfg), v in y.items() if v == lab and rid in pair_reviews and (rid, cfg, "v0m") in inv) for lab in (1, 0)}
    probe = {("right" if lab else "wrong"): sorted(rng.sample(pool[lab], N_PROBE_EACH)) for lab in (1, 0)}
    os.makedirs(T, exist_ok=True)
    json.dump({"seed": SEED, "drawn": "random.Random(seed): four reports per type of first edit (types in sorted order, from the sorted list of eligible reports), then 15 right and 15 wrong masked reports",
               "eligible_c1": "held-out reports with a first edit, a certified rewording (rw_c2) and v0 / v1 / rw_c2 in the frozen judge set",
               "eligible_by_type": {kd: len(v) for kd, v in sorted(by_kind.items())}, "c1_c2_reports_by_type_of_first_edit": sample,
               "eligible_c3": "masked RAG reports with an evaluator label in the 46 held-out reviews that have both a right and a wrong report (the reports of the 638 pairs)",
               "eligible_c3_counts": {"right": len(pool[1]), "wrong": len(pool[0])}, "c3_reports": probe}, open(f"{T}/sample.json", "w"), indent=1)

    froz5, frozc = frozen_texts(f"{H}/l35/tasks_l5"), frozen_texts(f"{H}/judge/tasks")

    def version_text(rid, cfg, name):
        t = open(f"{H}/versions/{rid}/{cfg}/{name}.md").read()
        assert h35.wrap(t) == froz5[inv[(rid, cfg, name)]], f"text differs from the frozen L5 batch: {rid}/{cfg}/{name}"
        return t

    r5 = lambda uid, rid, t: (f"\n\n### TEXT {uid}\n\nReview question: {refs[rid]['Research_Question']}\n\n"  # noqa: E731  (heldout_l35_prepare.main's r5)
                              f"<<<REFERENCE\n{h35.wrap(refs[rid]['text'])}\nREFERENCE>>>\n\n<<<TEXT\n{h35.wrap(t)}\nTEXT>>>")
    h35.SEED = SEED   # the frozen builder with the trial seed; PER stays 34
    manifest = {"prepared": "2026-11-19", "seed": SEED, "status": "post-freeze, exploratory; trial batches only (the person, 2026-11-19: 先各試一小批再報價); no model called by this script",
                "instructions": {"c1_neutral": {"file": NEUTRAL, "prompt_version": "l5_neutral_v1", "sha256": sha(NEUTRAL), "differs_from": FROZEN_L5, "frozen_sha256": sha(FROZEN_L5)},
                                 "c2_checklist": {"file": FROZEN_CL, "prompt_version": "l4_checklist_v2", "sha256": sha(FROZEN_CL)},
                                 "c2_l5": {"file": FROZEN_L5, "prompt_version": "l5_judge_v1", "sha256": sha(FROZEN_L5)},
                                 "c3_mask_probe": {"file": PROBE, "prompt_version": "maskprobe_v1", "sha256": sha(PROBE), "mask": "code/e9_mask.py", "mask_sha256": sha("code/e9_mask.py")}},
                "caches": CACHE, "trials": {}}

    def finish(key, tdir, index, kind, cache, prompts):
        files = sorted(glob.glob(f"{tdir}/batch_*.md"))
        write_prompts(f"{os.path.dirname(tdir)}/dispatch_{os.path.basename(tdir)}", prompts)
        manifest["trials"][key] = {"tasks": tdir, "format": kind, "answers": cache, "batches": {n: len(b["ids"]) for n, b in sorted(index.items())}, "texts": sum(len(b["ids"]) for b in index.values()),
                                   "chars": sum(os.path.getsize(f) for f in files), "task_files": {os.path.basename(f): sha(f) for f in files},
                                   "max_versions_of_one_report_in_a_batch": max(max(list(b["keys"].values()).count(k) for k in set(b["keys"].values())) for b in index.values()),
                                   "dispatch_prompts": f"{os.path.dirname(tdir)}/dispatch_{os.path.basename(tdir)}/batch_<name>.prompt.txt"}

    # ---- C1: v0, v1, rw_c2 of the 28 reports under the neutral rubric
    raw = [(rid_cfg, name) for rid_cfg in reports for name in ("v0", "v1", "rw_c2")]
    order = list(range(len(raw))); random.Random(SEED + 1).shuffle(order)
    m1, items = {}, []
    for k, i in enumerate(order, 1):
        rep, name = raw[i]; rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        uid = f"K{6000 + k:05d}"
        m1[uid] = {"kind": "version", "rid": rid, "cfg": cfg, "name": name, "frozen_id": inv[(rid, cfg, name)]}
        items.append((uid, rep, rid, version_text(rid, cfg, name)))
    d = f"{T}/c1_neutral/tasks"
    idx = h35.build(items, d, r5, "L5 judging batch (each text against its own reference; grade each alone)")
    json.dump(m1, open(f"{T}/c1_neutral/map.json", "w"), indent=1)
    finish("c1_neutral", d, idx, "holistic, neutral rubric", CACHE["c1"],
           {n: l5_prompt("the L5 holistic judge: grade every text in one batch against its own reference", NEUTRAL, "l5_neutral_v1", f"{d}/batch_{n}.md", len(b["ids"]), n, CACHE["c1"]) for n, b in idx.items()})

    # ---- C2: the v1 texts again, new opaque ids, frozen prompts, both formats
    order = list(range(len(reports))); random.Random(SEED + 2).shuffle(order)
    m2, it5, itc = {}, [], []
    for k, i in enumerate(order, 1):
        rep = reports[i]; rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        uid = f"K{7000 + k:05d}"
        t = version_text(rid, cfg, "v1")
        m2[uid] = {"kind": "version", "rid": rid, "cfg": cfg, "name": "v1r", "frozen_id": inv[(rid, cfg, "v1")]}
        it5.append((uid, rep, rid, t))
        itc.append((uid, rep, rid, f"Review question: {refs[rid]['Research_Question']}\n\n<<<TEXT\n{t}\nTEXT>>>"))   # heldout_judge_prepare.main's item text
    json.dump(m2, open(f"{T}/c2_second_run/map.json", "w"), indent=1)
    d5 = f"{T}/c2_second_run/tasks_l5"
    idx5 = h35.build(it5, d5, r5, "L5 judging batch (each text against its own reference; grade each alone)")
    finish("c2_l5", d5, idx5, "holistic, frozen prompt", CACHE["c2_l5"],
           {n: l5_prompt("the L5 holistic judge: grade every text in one batch against its own reference", FROZEN_L5, "l5_judge_v1", f"{d5}/batch_{n}.md", len(b["ids"]), n, CACHE["c2_l5"]) for n, b in idx5.items()})
    dc = f"{T}/c2_second_run/tasks_checklist"
    idxc = ci.build(itc, cls, dc, per=20, seed=SEED)
    got = frozen_texts(dc)
    for uid, m in m2.items():   # the checklist form (lines wrapped at 1,500 characters) equals the frozen checklist batch
        assert got[uid] == frozc[m["frozen_id"]], f"checklist text differs from the frozen batch: {uid}"
    finish("c2_checklist", dc, idxc, "checklist, frozen prompt", CACHE["c2_checklist"], {n: cl_prompt(f"{dc}/batch_{n}.md", len(b["ids"]), n, CACHE["c2_checklist"]) for n, b in idxc.items()})

    # ---- C3: the masking probe
    raw = [(rep, lab) for lab in ("right", "wrong") for rep in probe[lab]]
    order = list(range(len(raw))); random.Random(SEED + 3).shuffle(order)
    m3, it3 = {}, []
    for k, i in enumerate(order, 1):
        rep, _ = raw[i]; rid, cfg = int(rep.split("/")[0]), rep.split("/")[1]
        uid = f"K{8000 + k:05d}"
        t = e9_mask.mask(open(f"data/metasyn/github/generation_results/{cfg}/review_{rid}/report.md").read())
        assert h35.wrap(t) == froz5[inv[(rid, cfg, "v0m")]], f"masked text differs from the frozen L5 batch: {rep}"
        m3[uid] = {"kind": "masked", "rid": rid, "cfg": cfg, "name": "v0m", "frozen_id": inv[(rid, cfg, "v0m")]}   # no label here: trial_score.py reads it from the evaluator records
        it3.append((uid, rep, rid, t))
    json.dump(m3, open(f"{T}/c3_mask_probe/map.json", "w"), indent=1)
    d3 = f"{T}/c3_mask_probe/tasks"
    r3 = lambda uid, rid, t: f"\n\n### TEXT {uid}\n\nReview question: {refs[rid]['Research_Question']}\n\n<<<TEXT\n{h35.wrap(t)}\nTEXT>>>"  # noqa: E731
    idx3 = h35.build(it3, d3, r3, "Masking probe batch (read each text alone)")
    finish("c3_mask_probe", d3, idx3, "masking probe", CACHE["c3"],
           {n: l5_prompt("the masking probe reader: for every text in one batch, say which direction its conclusion has", PROBE, "maskprobe_v1", f"{d3}/batch_{n}.md", len(b["ids"]), n, CACHE["c3"])
            for n, b in idx3.items()})

    json.dump(manifest, open(man_f, "w"), indent=1)
    for k, v in manifest["trials"].items():
        print(f"{k:14s} {v['texts']:3d} texts in {len(v['batches'])} batch(es) {list(v['batches'].values())}, {v['chars'] / 1e3:.0f}k characters -> answers in {v['answers']}")
    print(f"-> {T}/sample.json, {man_f}")


if __name__ == "__main__":
    main()
