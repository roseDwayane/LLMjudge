"""The freeze specification of the second registration (E0, p-prereg): everything held-out scoring will use, fixed on
dev, with content hashes - the first registration's code/freeze_spec.py, re-aimed at the reference checklist (gen_6).

Builds prereg/dev_freeze.json and its readable view prereg/decision_rules.md. Every file it hashes lies inside this run:
the first registration's prompts, operators and dev results were copied into pilot_dev/frozen/ and code/ (byte for
byte). Rebuilding is allowed until exp_plan.py lock seals the JSON on p-prereg; after that a change is a deviation.

usage: python code/freeze_spec.py [--git-hash H]   (run dir) -> prereg/dev_freeze.json, prereg/decision_rules.md
  --git-hash H   record the commit that holds the freeze package; refused unless that commit holds every file the spec
                 hashes with the same content
"""
import glob
import hashlib
import json
import os
import subprocess
import sys

F = "pilot_dev/frozen"
FIRST = "2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0"

DECISIONS = {     # carried from the first registration (the person's decisions); the retake changes D-scope and D-primary
    "D-scope": "重新預先登錄 (the person, 2026-10-31, option c)",
    "D-primary": "檢查清單判 C1 (the second registration)",
    "D-ladder": "v3 加真實比例階梯 (the real-mix ladder decides; v3 an upper bound)",
    "D-models": "每家四個（GPT 6 Luna、6.1 Terra、6.1 Sol、6 Astra；Gemini 3.5 Flash-Lite、3.8 Flash、3.1 Pro、4 Argon）",
    "D-writer2": "GPT 和 Gemini 都改寫 (beside, when keys exist)",
    "D-hm": "兩個排序的第一名相同",
    "D-human": "人做的正確答案（標註的效果方向、原統合分析）",
    "D-sonnet42": "揭露",
    "D-judge-layers": "八個都跑檢查清單與 L5，L3、L4 每家只跑一個",
    "DV9": "Sonnet and Haiku judge the checklist on 14 drawn held-out reviews (prereg/judge_subset.json)",
}


def h(path):
    if os.path.isdir(path):
        d = hashlib.sha256()
        for f in sorted(glob.glob(f"{path}/**/*", recursive=True)):
            if os.path.isfile(f):
                d.update(f.encode())
                d.update(hashlib.sha256(open(f, "rb").read()).digest())
        return "dir:" + d.hexdigest()[:16]
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def ref(path, **kw):
    return {"file": path, "sha256": h(path), **kw}


def hashed_files(spec):
    out = set(spec["code"]["files"])

    def walk(x):
        if isinstance(x, dict):
            if "file" in x and "sha256" in x:
                out.add(x["file"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(spec)
    return sorted(out)


def committed(commit, rel):
    top = subprocess.run(["git", "rev-parse", "--show-prefix"], capture_output=True, text=True).stdout.strip()
    p = subprocess.run(["git", "show", f"{commit}:{top}{rel}"], capture_output=True)
    return hashlib.sha256(p.stdout).hexdigest()[:16] if p.returncode == 0 else None


def render(spec):
    """prereg/decision_rules.md: the rules a reader checks, restated from the JSON (the JSON is what is locked)."""
    t, d = spec["thresholds"], spec["decision_rule"]
    L = [f"# Decision rules — second registration ({spec['registration']['idea']})", "",
         f"Generated from `prereg/dev_freeze.json` by `code/freeze_spec.py`; the JSON is the locked file (p-prereg).", "",
         "## Prior registration", "", spec["prior_registration"]["text"], "",
         "| setting chosen after the first registration's dev pilot | why |", "|---|---|"]
    L += [f"| {c['what']} | {c['because']} |" for c in spec["prior_registration"]["changed"]]
    L += ["", "## Data", "", f"- MetaSyn splits: `{spec['splits']['file']}` (sha256 {spec['splits']['sha256']}): "
          f"{spec['splits']['dev']} dev / {spec['splits']['held_out']} held-out, seed {spec['splits']['seed']}; the "
          "held-out reviews were never scored in the first registration.",
          f"- Judge subset (Sonnet, Haiku): `{spec['judge_subset']['file']}` - {spec['judge_subset']['n']} held-out "
          "reviews, drawn before any held-out score.", "",
          "## Primary claim C1 (H1)", "", d["C1"], "", f"- Comparator: {d['comparator']}",
          f"- Decision set: {d['decision_set']}", f"- Judge: {d['judge']}", "", "Conditions:", "",
          f"1. E7 ladder: met when {t['E7_ladder']['met']}; refuted when {t['E7_ladder']['refuted']}.",
          f"2. E6 invariance: met when {t['E6_rewording']['invariant']}; refuted when {t['E6_rewording']['refuted']}; "
          f"undecided when {t['E6_rewording']['undecided']}.",
          f"3. E9 real errors: met when {t['E9_natural']['met']}; refuted when {t['E9_natural']['refuted']}; read once "
          "condition 1 is met (else a scope check).", "",
          f"Positive control (E5): {t['E5_positive_control']}", "",
          "Fixed readings beside C1 (never deciding):", ""]
    L += [f"- {r}" for r in d["fixed_readings"]]
    L += ["", "## Other tests", "", f"- C2 (H2, E8): {t['E8_C2']}", f"- C5 (H5, E10): {t['E10_C5']}", "",
          "## Estimates (no test)", "", spec["estimates"], "",
          "## Branch rule", ""] + [f"- {k}: {v}" for k, v in spec["branch_rule"].items() if isinstance(v, str)]
    L += ["", "## Dev gate (g-devgate, registered EV1)", "", spec["dev_gate"]["reading"], "",
          "## Staging", "", f"- At the freeze: {spec['staging']['at_freeze']}",
          f"- Later: {spec['staging']['later']['what']} {spec['staging']['later']['reading']}", "",
          "## Added by the venue criteria (readiness gaps)", ""]
    L += [f"- [{g}] {v}" for g, v in spec["added_by_venue_criteria"].items()]
    L += ["", f"Code: {len(spec['code']['files'])} files hashed; git hash: {spec['code']['git_hash'] or 'not yet committed'}."]
    return "\n".join(L) + "\n"


def main():
    pr = json.load(open("pilot_dev/devgate/results_devgate.json"))
    spec = {
        "schema": "scoring-layer-freeze/2",
        "status": "locked on p-prereg (exp_plan.py lock); git commit recorded separately in prereg/freeze_commit.json when made",
        "registration": {"number": 2, "idea": "reference_checklist_perturbation_ladders", "generation": "gen_6",
                         "first": FIRST, "first_commit": "ad33199"},
        "prior_registration": {
            "text": ("The first registration (run " + FIRST + ", commit ad33199, locked 2026-10-30) decided C1 by "
                     "tuple matching (L4). Its Stage 1 dev gate failed with every committed adjustment spent: two-run "
                     "tuple agreement 0.65 [0.61, 0.69] < 0.80, rewording ratios unbounded (one edit moved L4 by 0.004), "
                     "Claude whole-text paraphrases certified 0.887 < 0.90 (the first run's EV8-EV10). No held-out text "
                     "was scored. The person chose a new pre-registration with the reference checklist as the primary "
                     "layer (2026-10-31). This file is that second registration; every setting below that differs from "
                     "the first was chosen on the dev reviews after seeing the first one's dev results."),
            "changed": [
                {"what": "the checklist (CL) decides C1; L4 tuple matching is read beside",
                 "because": "L4 unstable on dev (0.65 < 0.80); the checklist separated ladder v3 at Delta_tau 0.408"},
                {"what": "invariance = signed shifts within +/- 0.02 (rewording and rerun), not a ratio to one edit",
                 "because": "one real-mix edit barely moves a layer, so the ratio was unbounded"},
                {"what": "whole-text paraphrases beside, certified only",
                 "because": "Claude paraphrases certified 0.887 < 0.90"},
                {"what": "deciding ladder = real-mix ladder on MetaSyn's 12 released configurations; ideate's Claude "
                         "reports and ladder v3 beside", "because": "no Claude-written report judged by Claude in the "
                                                                     "deciding contrast; v3 is built against the items"},
                {"what": "a dev gate before the lock", "because": "the checklist had not been measured on the real-mix "
                                                                  "ladder (registered result EV1 of this run)"},
            ],
            "first_run_evidence": ref("prereg/prior_run.json"),   # gen_6/prior_run.json (question-retake), copied
        },
        "decisions": DECISIONS,
        "splits": ref("data/freeze/splits_metasyn.json", dev=15, held_out=71, seed=20261024),
        "judge_subset": ref("prereg/judge_subset.json", n=len(json.load(open("prereg/judge_subset.json")).get("reviews", [])) or 14),
        "references": {"text": "the review's annotated fields rendered as plain sentences by a fixed template (no model)",
                       "builder": ref("code/pilot_prepare.py"), "second_reference": "the published abstract, read beside"},
        "scorers": {
            "L1": {"what": "ROUGE-L F1, stemmed", "code": ref("code/pilot_score.py")},
            "L2": {"what": "SPECTER2 greedy token-embedding F1 (primary); BGE-large-en-v1.5 sentence cosine beside",
                   "chosen_on": "dev ladder v2, level-1 discrimination (first registration)",
                   "evidence": ref(f"{F}/results_v2_hso.json"), "code": ref("code/pilot_score.py")},
            "L3": {"what": "claim-level entailment, both ways", "decompose_prompt": ref(f"{F}/l3_decompose_instructions_v1.md"),
                   "nli_model": "DeBERTa-v3-large MNLI", "premise": "windows of up to 3 sentences",
                   "retrieval": "top 5 windows by BGE-large-en-v1.5 cosine", "label_cut": 0.5,
                   "score": "F1 of entailed-reference-claim rate and entailed-text-claim rate; L3_net beside",
                   "code": ref("code/l35_dev_score.py"), "dev_result": ref(f"{F}/results_l3_dev.json")},
            "L4_tuple": {"what": "typed tuples by Claude extraction, greedy one-to-one matching, Jaccard",
                         "prompt": ref(f"{F}/extract_instructions_v2.md"), "threshold": 0.80, "extractor": "claude-opus-5-5",
                         "decides_C1": False, "status": "read beside; failed its dev checkpoint in the first registration",
                         "code": ref("code/pilot_score_v2.py")},
            "checklist": {"what": "reference checklist v2, S / X / N per item, every text judged alone; CL_net = (S - X) / K "
                                  "primary, CL_recall beside",
                          "items": {"D0": "MetaSyn's Effect_Direction annotation",
                                    "C, F": "Opus l4_extract_v2 tuples of the rendered reference",
                                    "Q": "numeric items, prompt numeric_items_v1"},
                          "item_prompt_extract": ref(f"{F}/extract_instructions_v2.md"),
                          "item_prompt_numeric": ref(f"{F}/numeric_items_instructions_v1.md"),
                          "judge_prompt": ref(f"{F}/checklist_instructions_v2.md"),
                          "builders": [ref("code/checklist_prepare.py"), ref("code/checklist_iso.py")],
                          "judge": "claude-opus-5-5", "decides_C1": True, "code": ref("code/checklist_score_v3.py")},
            "L5": {"what": "LLM judge, rubric 1-5 on conclusion, criteria, findings, numbers",
                   "prompt": ref(f"{F}/l5_judge_instructions_v1.md"), "judge": "claude-opus-5-5",
                   "score": "(mean of the four fields - 1) / 4", "code": ref("code/l35_dev_score.py"),
                   "dev_result": ref(f"{F}/results_l5_dev.json")},
        },
        "ladders": {
            "real_mix": {"role": "decides C1's ladder condition", "edit_prompt": ref(f"{F}/edit_instructions_v2.md"),
                         "kind_weights": ref(f"{F}/edit_plan_v2.json"), "weights_from": ref(f"{F}/errcode_freq.json"),
                         "builder": ref("code/ladder_v2.py"),
                         "arbitrable_split": {"prompt": ref("pilot_dev/devgate/editclass_instructions_v1.md"),
                                              "classifier": "claude-sonnet-5-5",
                                              "rule": "each edit classified from its replacements against the frozen "
                                                      "items before any text is judged"}},
            "v3_checklist_targeted": {"role": "read beside; an upper bound", "edit_prompt": ref(f"{F}/edit_instructions_v3.md"),
                                      "builder": ref("code/ladder_v3.py"), "tasks": ref("code/ladder_v3_prepare.py")},
            "levels": "v0 intact, v1-v3 nested edits; a failed edit truncates the ladder at the last good level",
            "rewordings": {"rw": "same-span rewording of edit 1's span (decides E6)",
                           "pp": "whole-text paraphrase of the intact report (beside, certified only)",
                           "prompt": ref(f"{F}/reword_instructions_v2.md"), "certify": ref("code/certify.py"),
                           "writer": "claude-opus-5-5", "rerun": "every intact report judged a second time in another "
                                                                  "call context"},
            "checkpoint": "edits >= 95 % and Claude same-span rewordings >= 90 % pass",
        },
        "rules": {
            "safety_filtered": "a review for which the edit writer is stopped by a safety filter twice is reported as "
                               "'no ladder': excluded from tau_x and every ladder reading, counted with the reason",
            "long_line_wrap": "every batch wraps lines longer than 1,500 characters",
            "batches": "isolated: each text with its own checklist, about 20 texts per batch, reviews mixed, no two "
                       "versions of one report (the rerun counts) in a batch, opaque shuffled ids; every batch checked "
                       "complete before scoring, a short batch sent back once, then reported",
            "retries": "at most two retries per model call; a text still unparsed is scored missing and counted",
        },
        "e9_mask": {"operator": ref("code/e9_mask.py"), "dev_check": ref(f"{F}/mask_check_dev.json"),
                    "applies_to": "unperturbed RAG reports in E9, every layer",
                    "scoring": "the checklist without D0 and without items whose value is a direction or a negation"},
        "thresholds": {
            "bootstrap": "cluster bootstrap over reviews, 10,000 resamples",
            "one_sided_95_lower_bound": "the 5th percentile of the bootstrap",
            "E7_ladder": {"met": "the one-sided 95 % lower bound of Delta_tau(CL - L2) >= 0.10",
                          "refuted": "its one-sided 95 % upper bound < 0.10"},
            "E6_rewording": {"invariant": "the 90 % intervals of D_rw (Claude certified same-span rewordings) and of D_re "
                                          "(the rerun) both lie within -0.02 to 0.02",
                             "refuted": "D_rw's 90 % interval lies entirely outside -0.02 to 0.02",
                             "undecided": "otherwise, including D_re outside the margin (the judge drifts)"},
            "E9_natural": {"met": "the one-sided 95 % lower bound of Delta_C(CL - L2) > 0",
                           "refuted": "its upper bound <= 0"},
            "E5_positive_control": "the oracle checklist's one-sided 95 % lower bound of tau_x must reach 0.10, else no "
                                   "ladder comparison is read (leaf L3)",
            "E8_C2": "Delta_tau(L3 - L2) on the same real-mix ladders: supported when its lower bound >= 0.10, refuted "
                     "when its upper bound < 0.10",
            "E10_C5": "AUC(L4 PICO slots) - AUC(L2) over 30 held-out CLEF TAR topics: supported when its lower bound "
                      ">= 0.05, refuted when its upper bound < 0.05",
        },
        "decision_rule": {
            "C1": "decided by the checklist (Opus): supported when E7 is met on the real-mix ladder, E6 is invariant and E9 "
                  "is met; refuted when E7 or E6 is refuted, or E9 is refuted once E7 is met; undecided otherwise",
            "comparator": "L2 = SPECTER2 token F1; BGE-large cosine a fixed reading beside",
            "decision_set": "held-out real-mix ladders of MetaSyn's 12 released configurations (GPT-, DeepSeek-, "
                            "GLM-written)",
            "judge": "claude-opus-5-5, every text judged alone",
            "fixed_readings": [
                "arbitrable vs other edits: when the others' upper bound lies below 0.10 the conclusion is scoped to "
                "errors the reference can arbitrate",
                "per edit kind; the checklist-targeted ladder v3 (an upper bound)",
                "BGE comparator, and the published abstract as reference: the conclusion names the comparator / the "
                "reference when the condition fails against it",
                "Sonnet 5.5 and Haiku 5.5 on the judge subset, GPT / Gemini judges when keys exist: the conclusion names "
                "Opus when the condition fails with another judge",
                "ideate's Claude-written reports added (stage 3)",
                "L4, L3 and L5 on the same versions: when L5 meets the condition with a higher Delta_tau than CL, the "
                "conclusion says a holistic judge followed the damage at least as well",
                "ties split half; E9 on deterministic labels only and without reviews the memorisation probe flags",
            ],
        },
        "estimates": ("C4 (H and M per layer on the same items; concordant / discordant / unclear by the rule fixed in "
                      "gen_6 step8), C6 (search and planning ladders, gates, survey arm), C7 (the ten models as checklist "
                      "and L5 judges, the 4 x 4 self-preference matrix, the checklist-vs-L5 own-family gap, noise, "
                      "memorisation), C9 (ten generators against ground truth), C10 (the fluency 2 x 2): precision "
                      "targets and readings as in gen_6/step8_hypothesis.md, never tested"),
        "branch_rule": {
            "B4": "E5's lower bound < 0.10",
            "B3": "not B4 and C1 not supported (refuted or undecided)",
            "B1": "C1 supported and concordant (E11's rule, D-hm): the score first by tau_x on the real-mix ladder is first "
                  "by agreement with human-made answers (H), and no pair of scores is ordered oppositely with both 90 % "
                  "intervals clear",
            "B2": "C1 supported and not concordant",
            "H": "within-review pair AUC against the annotated effect direction on unperturbed held-out reports",
            "scores_ranked": ["L1", "L2", "L3", "L4_tuple", "checklist", "L5"],
        },
        "dev_gate": {"result": ref("pilot_dev/devgate/results_devgate.json"), "registered": "EV1 (last-link, identical)",
                     "reading": (f"Dev (14 reviews, 1,003 texts): Delta_tau(CL - L2) {pr['ladder']['delta_tau']['mean']:.3f} "
                                 f"[{pr['ladder']['delta_tau']['lo']:.3f}, {pr['ladder']['delta_tau']['hi']:.3f}] (90 %); "
                                 f"D_rw {pr['invariance']['D_rw']['mean']:.3f}, D_re {pr['invariance']['D_re']['mean']:.3f}; "
                                 f"item agreement {pr['two_run_item_agreement']['mean']:.3f}; oracle index "
                                 f"{pr['oracle']['index']:.2f}. Every reading fixed in advance passed; the supported "
                                 "branch is reachable, its point estimate near the 0.15 the rule needs. No rule was "
                                 "changed by the gate.")},
        "models": {
            "claude-opus-5-5": {"roles": ["edit and rewording writer", "checklist judge (decides C1)", "L4_tuple extractor",
                                          "L3 decomposer", "L5 judge"], "first_access": "2026-10-24"},
            "claude-sonnet-5-5": {"roles": ["checklist judge on the subset (beside)", "edit classifier (dev gate)"],
                                  "first_access": "2026-10-24"},
            "claude-haiku-5-5": {"roles": ["checklist judge on the subset (beside)"], "first_access": "2026-10-24"},
            "access": "Claude Code subagents (the Agent tool); one batch file per call",
            "decoding": "the subagent defaults (temperature cannot be set), recorded as such; rerun variation is measured",
            "retries": "at most two per batch"},
        "models_planned": {"claude": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
                           "gpt": ["GPT 6 Luna", "GPT 6.1 Terra", "GPT 6.1 Sol", "GPT 6 Astra"],
                           "gemini": ["Gemini 3.5 Flash-Lite", "Gemini 3.8 Flash", "Gemini 3.1 Pro", "Gemini 4 Argon"],
                           "source": "D-models (human, 2026-10-30)"},
        "judges_by_layer": {"checklist": "Claude (Opus all; Sonnet, Haiku on the subset) + all eight GPT / Gemini models",
                            "L5": "Claude (Opus) + all eight GPT / Gemini models",
                            "L3_decomposition": "Claude (Opus) + one GPT and one Gemini model",
                            "L4_tuple_extraction": "Claude (Opus) + one GPT and one Gemini model",
                            "one_per_family_rule": "the family's model with the highest checklist item agreement with "
                                                   "Opus on dev; ties to the cheaper"},
        "staging": {
            "at_freeze": "Claude only: every score that decides C1, C2, C5 or the branch is computed by the Claude models "
                         "of `models`; E6 on the Claude (Opus) writer",
            "later": {"what": "GPT and Gemini, when their keys exist: judges per D-judge-layers and rewriters per "
                              "D-writer2, with the same frozen prompts, batches, thresholds and code.",
                      "reading": "Reported beside the Claude scores; they never decide C1, C2, C5 or the branch.",
                      "models_api": None, "writers_api": None},
        },
        "added_by_venue_criteria": {
            "RG8": "E14 widened (no new experiment, no hypothesis): item publication dates per split from E0's "
                   "data/freeze/item_dates.csv and the main contrasts on items published after each model's stated "
                   "training cutoff where any exist; required by the venue criteria (S1 §05 row 10)",
        },
        "code": {"files": {f: h(f) for f in sorted(glob.glob("code/*.py"))}, "git_hash": None},
    }
    if "--git-hash" in sys.argv:
        commit = sys.argv[sys.argv.index("--git-hash") + 1]
        bad = [f for f in hashed_files(spec) if committed(commit, f) != h(f)]
        if bad:
            sys.exit(f"commit {commit} does not hold these files as they are now: {bad[:5]}")
        spec["code"]["git_hash"] = commit
    os.makedirs("prereg", exist_ok=True)
    json.dump(spec, open("prereg/dev_freeze.json", "w"), indent=1, ensure_ascii=False)
    open("prereg/decision_rules.md", "w").write(render(spec))
    print(f"prereg/dev_freeze.json + decision_rules.md written; {len(hashed_files(spec))} files hashed; git hash: "
          f"{spec['code']['git_hash'] or 'none yet'}")


if __name__ == "__main__":
    main()
