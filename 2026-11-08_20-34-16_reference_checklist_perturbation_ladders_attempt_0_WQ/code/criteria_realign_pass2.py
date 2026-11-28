"""Criteria round 2, realigned to story/storyline.md rev 22 (2026-11-08): Methods M1-M6, Results A / B / C each in four
parts + the closing verdict, figures 1-5 and tables 1-3. Edits criteria/criteria.json in place (a copy is kept as
criteria.pre_story_<stamp>.json); run `criteria_tools.py validate`, `sync-gaps` and `outline-render` after it.
Subsection ids of pass 1 that disappear get an outline deviation; fused blocks that lose their subsection get a
dropped-block deviation. usage: python3 criteria/realign_pass2.py   (run dir)
"""
import json
import shutil
import time

P = "criteria/criteria.json"
c = json.load(open(P))
shutil.copy(P, f"criteria/criteria.pre_story_{time.strftime('%Y%m%d_%H%M')}.json")
TODAY = "2026-11-08"
N2 = "stage 2, node 8905a9d9"
N6 = "stage 6, node 0f1227f4"
N1 = "stage 1, node 8acee19c"
POST = "post hoc (decided 2026-11-07, not run yet: planned stage 5, E20)"


def sub(id_, title, block, function, claim, moves, evidence, words, exemplar, figures=(), tables=(), function_note=None, status="ready"):
    d = {"id": id_, "title": title, "title_final": True, "block": block, "function": function, "claim": claim,
         "moves": list(moves), "evidence": list(evidence), "figures": list(figures), "tables": list(tables), "words": words,
         "exemplar": exemplar, "status": status}
    if function_note:
        d["function_note"] = function_note
    return d


X53, X41, X32, X6 = "xieetal2026 §5.3", "xieetal2026 §4.1", "xieetal2026 §3.2", "xieetal2026 §6"
Y_ROB = "yangetal2026 §Reproduction and update of established clinical evidence"
H23 = "huangetal2026 §2.3"
C_MAN = "chellietal2024 §Systematic Review on LLMs: Article Retrieval"
C_STAT = "chellietal2024 §Comparison of LLMs Results"

# ---------------- Methods: six sections of the storyline (ids S3.1-S3.6 kept) ----------------
methods = [
    sub("S3.1", "Study design: who judges whom, with what, read how", "M6", "evaluation-protocol",
        "Three test materials from MetaSyn's human-checked fields are scored by five layers and read in three senses; only Opus's checklist marks decide the claim under the frozen rule, the rest is read beside.",
        ["one paragraph per element of Figure 1: data, materials, layers, judges, readings, rule", "name the registered judge and the two added after the claim was scored", "say which parts are post hoc"],
        ["E0", "E1", f"{N2}: the design as run"], 250, X41, figures=["F1"]),
    sub("S3.2", "Data and the reference answers", "M1", "data-description",
        "MetaSyn's 86 reviews with human-checked fields give a reference text per review; 840 AI-written reports of 12 configurations on the 70 held-out reviews with a ladder are the texts judged.",
        ["reviews, fields, reference rendering, the 15 / 71 split and the no-ladder reviews", "the reports: configurations and counts", "what the evaluator record supplies (E9 labels)"],
        ["E0", f"{N1}: splits and freeze", f"{N2}: 840 reports on 70 reviews"], 300, "xieetal2026 §3.5", tables=["TS8"]),
    sub("S3.3", "Five score layers and who judges which", "M4", "quantity-definition",
        "L1 word overlap, L2 embedding similarity (the comparator), L3 claim-level entailment, L4 the reference checklist and L5 a holistic LLM judge, with the judge roster per layer and the checklist formula.",
        ["one short paragraph per layer, formula for the checklist net score", "the judge roster: Opus registered; GPT-6 Astra and Gemini 4 Argon post hoc", "batching and isolation of the judging"],
        ["E1", "E2", f"{N1}: frozen layers", f"{N2}: Opus judged all 5,499 texts"], 420, X41, tables=["TS7"]),
    sub("S3.4", "Test materials: ladders, rewordings with a second run, real-error pairs", "M3", "manipulation",
        "Up to three injected errors per report drawn at the rates real reports disagree with the annotation; certified same-span rewordings and a second judging run; 638 real-error pairs in 46 reviews with direction cues masked.",
        ["ladder construction and certification counts", "rewording certification and the rerun", "the real-error pairs and the masking"],
        ["E3", "E4", f"{N2}: 840 ladders, 797 certified rewordings, 638 pairs"], 350, C_MAN),
    sub("S3.5", "How the scores are read: three senses and the frozen decision rule", "M8", "statistics",
        "Concordance with injected errors, signed shift under rewording and rerun, and agreement with the answers are each defined with their intervals; the claim's three conditions and margins were fixed before any held-out score.",
        ["definitions with the formula sandwich for concordance", "review-level bootstrap, one-sided bounds, margins 0.10 and 0.02 and 0", "the item-level readings added after the claim was scored, marked post hoc"],
        ["E5", "E6", "E7", "E9", "H1", f"{N2}: the frozen rule applied"], 350, C_STAT),
    sub("S3.6", "Registration history and deviations", None, "pre-specification",
        "A first registration failed its dev gate and never scored held-out; the second froze the checklist as the deciding score; deviations after the freeze and what was not run are listed.",
        ["first registration and its dev result", "the freeze commit, the dev gate", "post-freeze choices, post hoc additions, the not-run list with costs"],
        ["E0", f"{N1}: dev gate", f"{N2}: freeze commit 56c6bea", f"{N6}: item dates"], 200, None, tables=["TS10", "TS6"]),
]

# ---------------- Results A / B / C + verdict ----------------
A = [
    sub("S5.1", "A0 · Materials, positive control and the layer-by-judge table", "R1", "manipulation-check",
        "The oracle checklist reaches a concordance of 0.389, so the ladders can show a gain of the pre-set size; Table 1 gives every layer's and judge's score by ladder level.",
        ["positive control first", "materials counts", "the table: mean per level, drop, share below"],
        ["E5", "H1", f"{N2}: oracle tau_x; levels_table.json"], 180, X32, tables=["T1"]),
    sub("S5.2", "A1 · Layer effect: only the checklist moves with the edits", "R3", "other",
        "Word overlap and the two embedding similarities do not move along the ladder; the checklist falls 0.41 SD by the third edit; entailment and the holistic judge are pending.",
        ["ladder curves in SD units (Figure 2a)", "pending layers named as pending"],
        ["E7", "H1", f"{N2}: levels by layer", POST], 160, X6, figures=["F2"], function_note="descriptive comparison of the five layers on one axis"),
    sub("S5.3", "A2 · Judge effect and the registered test", "R2", "main-result",
        "With Opus as judge the checklist's concordance is 0.172 against 0.020 for embedding similarity, a gain of 0.152 with lower bound 0.131, so the ladder condition is met; the other judges' cells are pending.",
        ["the registered pair of cells and its one-sided bound against 0.10", "per-review spread (Figure 2b)", "other judges pending, never deciding"],
        ["E7", "H1", f"{N2}: delta_tau(CL - L2)", POST], 220, X53),
    sub("S5.4", "A3 · Which kinds of error the checklist follows", "R4", "mechanism",
        "The gain is largest for reversed conclusions and flipped criteria and near zero or small for omitted findings and changed numbers, the most frequent kinds; item detection rates say the same; estimates beside the test.",
        ["per-kind gains with intervals (Figure 2c)", "detection rates per kind", "arbitrable vs other, per family", "other judges pending"],
        ["E7", "H1", f"{N2}: per-kind, arbitrable vs other, per family; reliability_opus.json", POST], 260, X53),
]
B = [
    sub("S6.1", "B0 · The invariance table and the registered reading", "R5", "robustness",
        "Certified rewordings shifted the checklist by -0.0002 and a second run by -0.0004 on average, both within the 0.02 band, so the invariance condition is met; Table 2 gives every layer and judge.",
        ["table first: signed shift, per-text shift, texts unchanged, the one-edit fall for scale", "the registered reading"],
        ["E6", "H1", f"{N2}: D_rw, D_re; invariance_table.json"], 170, Y_ROB, tables=["T2"]),
    sub("S6.2", "B1 · Layer effect: still on average, not within one report", "R3", "other",
        "The no-LLM layers return the same number; a single checklist text moves 0.026 under rewording and 0.030 under a second run, as much as its fall at one injected error.",
        ["Figure 3a", "the per-text shift against the one-edit fall"],
        ["E6", "H1", f"{N2}: invariance_table.json; scores_l12_reword.json"], 170, X6, figures=["F3"], function_note="descriptive comparison of the layers' stability"),
    sub("S6.3", "B2 · Judge effect: test-retest per judge", "R3", "other",
        "Judged by Opus 0.65 of reworded and 0.63 of re-judged texts kept exactly their score; the other judges' scatters are pending; the rewordings were written and judged by Claude.",
        ["Figure 3b", "the rewriter caveat (must 4)", "other judges pending"],
        ["E6", "H1", f"{N2}: invariance_per_text.json", POST], 130, X6, function_note="test-retest per judge"),
    sub("S6.4", "B3 · Which items move", "R3", "other",
        "Between runs 0.027 of item marks changed and under rewording 0.026, barely below the 0.030 on items no edit hit; the conclusion-direction item moves most, the criteria items least.",
        ["item change rates by group (Figure 3c)", "the untargeted-item rate as the noise reference"],
        ["E6", "H1", f"{N2}: reliability_opus.json; invariance_table.json"], 130, X6, function_note="item-level noise by item group"),
]
C = [
    sub("S7.1", "C0 · The agreement table and the registered reading", "R2", "main-result",
        "Over 638 pairs in 46 reviews the checklist ranked the correct report higher in 0.513 of a review's pairs and embedding similarity in 0.484, a difference of 0.029 whose interval contains 0; Table 3 gives every layer and judge.",
        ["table first", "the registered reading and its interval (must 7)"],
        ["E9", "H1", f"{N2}: delta_C(CL - L2) on masked RAG pairs; agreement_table.json"], 180, H23, tables=["T3"]),
    sub("S7.2", "C1 · Layer effect: no layer separates the real wrong-direction reports from chance", "R3", "other",
        "Every scored layer's share lies between 0.453 and 0.513 with intervals containing one half; whether the checklist beats embedding similarity is undecided.",
        ["Figure 4a", "pending layers"],
        ["E9", "H1", f"{N2}: agreement_table.json", POST], 150, X6, figures=["F4"], function_note="descriptive comparison of the layers against chance"),
    sub("S7.3", "C2 · Judge effect per review", "R3", "other",
        "The checklist's share exceeded embedding similarity's in 0.57 of the 46 reviews; the other judges' shares are pending and never decide the claim.",
        ["Figure 4b", "pending judges"],
        ["E9", "H1", f"{N2}: per-review C", POST], 100, X6, function_note="per-review comparison per judge"),
    sub("S7.4", "C3 · Which answer: from no language model to another model's label", "R3", "other",
        "Against answers that need no language model the checklist is near perfect (0.993 on the reference itself, 0.001 false stated on absent numbers); against the evaluator's direction label it is moderate (kappa 0.38) and on the real-error pairs near chance.",
        ["four answers ordered by how they were made (Figure 4c)", "both-LLM caveat on the direction item"],
        ["E9", f"{N2}: reference_self_check_S; reliability_opus.json numbers and direction"], 200, X6, function_note="the checklist against four answer keys ordered by provenance"),
    sub("S7.5", "The verdict: undecided, the advantage shown on the ladder only", "R2", "main-result",
        "By the frozen rule the claim is undecided: the ladder and invariance conditions were met, the real-error condition was neither met nor refuted (Figure 5).",
        ["the three conditions against their thresholds in one figure", "one sentence of verdict, nothing new"],
        ["E5", "E6", "E7", "E9", "H1", f"{N2}: the C1 verdict"], 110, X53, figures=["F5"]),
]
disc = [
    sub("S9.1", "What the results say", "D1", "interpretation",
        "A checklist judge follows injected errors that reverse or flip what the reference says, holds its mean under rewording, and is not shown to beat embedding similarity on real wrong-direction reports.",
        ["the three results in the order of Results A, B, C", "what the per-text noise means for a single report"],
        ["H1", f"{N2}: the C1 verdict and readings"], 190, "yangetal2026 §Discussion"),
    sub("S9.3", "Blind spots: what the ladder and the real-error test cannot see", "D2", "relation-to-prior",
        "Omitted findings and changed numbers escape the checklist, the real-error labels are an LLM's reading, and one rewriter wrote every rewording; earlier evaluations share these blind spots.",
        ["relate to MetaSyn's evaluator agreement and to perturbation tests of judges", "name the rivals left open"],
        ["H1", f"{N2}: per-kind gains; direction agreement"], 170, "yangetal2026 §Discussion"),
    sub("S9.4", "Which score to use", "D3", "practical-guidance",
        "For a comparison of systems averaged over many reports the checklist is the better signal of injected damage; for a verdict on one report neither score is shown to suffice.",
        ["the recommendation scoped to what was tested", "cost note in one sentence"],
        ["H1", f"{N2}: the C1 verdict and readings"], 130, "chellietal2024 §Discussion"),
    sub("S9.5", "Limitations", "D4", "limitations",
        "The must-say limitations: first registration, Claude as writer and judge, one judge at the freeze, one reference form, the real-error test's scope and labels, batch resends, no human item check, memorisation.",
        ["one short paragraph per limitation L1-L7 of the storyline"],
        ["H1", f"{N2}: the C1 verdict and readings", f"{N6}: item dates"], 300, "xieetal2026 §8"),
    sub("S9.6", "What would change the conclusion", "D5", "future-work",
        "A larger real-error set with human labels, rewordings by another model family, and the pending judges and layers would each move one condition or one caveat.",
        ["each item tied to the condition or caveat it would move"],
        ["H1", f"{N2}: the C1 verdict and readings", POST], 120, "huangetal2026 §3"),
]

sec_by = {s["id"]: s for s in c["sections"]}
sec_by["S3"]["subsections"] = methods; sec_by["S3"]["words"] = sum(s["words"] for s in methods)
sec_by["S3"]["title"] = "Methods"; sec_by["S3"]["purpose"] = "the storyline's six Methods sections M1-M6"
# Results: S5 = A, S6 = B, S7 = C (+ verdict)
S5 = sec_by["S5"]
S5.update({"title": "Results A · Does the score follow injected errors?", "words": sum(s["words"] for s in A), "subsections": A,
           "purpose": "Results A of the storyline: A0 table, A1 layer effect, A2 judge effect and the registered test, A3 kinds of error"})
S6 = {"id": "S6", "title": "Results B · Does the score hold still when it should?", "kind": "body", "family": "results",
      "words": sum(s["words"] for s in B), "purpose": "Results B of the storyline: B0 table, B1 layer, B2 judge, B3 items",
      "evidence": ["E6"], "figures": [], "tables": [], "exemplar": None, "subsections": B}
S7 = {"id": "S7", "title": "Results C · Does the score agree with the annotated answers?", "kind": "body", "family": "results",
      "words": sum(s["words"] for s in C), "purpose": "Results C of the storyline: C0 table, C1 layer, C2 judge, C3 which answer, and the closing verdict",
      "evidence": ["E9", "E5", "E6", "E7"], "figures": [], "tables": [], "exemplar": None, "subsections": C}
sec_by["S9"]["subsections"] = disc; sec_by["S9"]["words"] = sum(s["words"] for s in disc)
order = ["S0", "S1", "S2", "S3", "S5", "S6", "S7", "S9", "S10", "S11"]
new_sections = []
for sid in order:
    s = sec_by.get(sid) or {"S6": S6, "S7": S7}[sid]
    if s.get("subsections"):
        s["figures"] = sorted({f for ss in s["subsections"] for f in ss.get("figures", [])})
        s["tables"] = sorted({t for ss in s["subsections"] for t in ss.get("tables", [])})
    new_sections.append(s)
c["sections"] = new_sections

# ---------------- figures and tables ----------------
c["figures"]["slots"] = [
    {"id": "F1", "placement": "main", "section": "S3", "plot_type": "schematic", "status": "schematic", "render": "auto",
     "shows": "(a) the question: one sentence of an AI report in four versions (original, reworded, reversed conclusion, finding omitted) and what embedding similarity and the checklist give each; (b) study design: human-checked fields and AI reports feed three test materials, scored by five layers with their judges, read in three senses, decided by the frozen rule; post hoc parts dashed",
     "evidence": "Methods 1 (M1) and the concept figure of the storyline", "brief_hint": "two panels; panel (b) = data -> materials -> layers (who judges which) -> readings -> rule; registered solid, post hoc dashed"},
    {"id": "F2", "placement": "main", "section": "S5", "plot_type": "line", "status": "ready",
     "shows": "Results A composite: (a) per layer, mean change from the intact report by ladder level in SD of intact scores; (b) per held-out review, concordance of the checklist (one marker per judge) and of embedding similarity; (c) per kind of injected error, the checklist's gain over embedding similarity per judge; unrun layers and judges hollow",
     "evidence": f"{N2}: E7_ladder per_review, beside.per_edit_kind; heldout/levels_table.json; draft story/figs/results_design/draw_results_A_v2.py"},
    {"id": "F3", "placement": "main", "section": "S6", "plot_type": "scatter", "status": "ready",
     "shows": "Results B composite: (a) per layer, mean signed shift under rewording (upper) and second run (lower) against the 0.02 band; (b) per judge, score on the original against score on the reworded text and on the second run; (c) item change rates by item group under rewording and between runs; unrun hollow",
     "evidence": f"{N2}: E6_invariance; heldout/invariance_table.json, invariance_per_text.json; draft draw_results_B.py"},
    {"id": "F4", "placement": "main", "section": "S7", "plot_type": "forest", "status": "ready",
     "shows": "Results C composite: (a) per layer, share of real-error pairs with the correct report higher against chance; (b) per review, that share for the checklist (per judge) and embedding similarity; (c) the checklist's agreement with four answers ordered by how the answer was made; unrun hollow",
     "evidence": f"{N2}: E9_real_errors per_review; heldout/agreement_table.json; reliability_opus.json; draft draw_results_C.py"},
    {"id": "F5", "placement": "main", "section": "S7", "plot_type": "forest", "status": "ready",
     "shows": "The three conditions of the claim and the positive control against their pre-set thresholds; only the real-error condition's interval contains its threshold",
     "evidence": f"{N2}: E5_oracle, E7_ladder, E6_invariance, E9_real_errors with thresholds"},
]
c["figures"]["target_main"] = 5; c["figures"]["target_supplementary"] = 0
keep_ts = {t["id"]: t for t in c["tables"]["slots"]}
c["tables"]["slots"] = [
    {"id": "T1", "placement": "main", "section": "S5", "plot_type": "table-like", "status": "ready",
     "shows": "Score by ladder level on the held-out reports with the full ladder, one row per layer and judge: mean and SD per level v0-v3, mean drop v0-v3, share of reports with v3 below v0 (ties in brackets); unrun rows empty",
     "evidence": f"{N2}: heldout/levels_table.json (code/levels_table.py)"},
    {"id": "T2", "placement": "main", "section": "S6", "plot_type": "table-like", "status": "ready",
     "shows": "Invariance by layer and judge: mean signed shift with 90% interval under certified rewordings and under the second run, mean absolute shift per text, share of texts unchanged, and for scale the mean fall at the first edit; unrun rows empty",
     "evidence": f"{N2}: heldout/invariance_table.json (code/invariance_table.py)"},
    {"id": "T3", "placement": "main", "section": "S7", "plot_type": "table-like", "status": "ready",
     "shows": "Agreement with the answers made from the annotated fields by layer and judge: share of real-error pairs with the correct report higher with 90% interval, reviews above one half, difference from embedding similarity; for checklist judges the reference read against itself, absent numbers marked stated, and the conclusion item against MetaSyn's evaluator; unrun rows empty",
     "evidence": f"{N2}: heldout/agreement_table.json (code/agreement_table.py); reliability_opus.json"},
    {**keep_ts["TS6"], "section": "S3"}, {**keep_ts["TS7"], "section": "S3"}, {**keep_ts["TS8"], "section": "S3"},
    {**keep_ts["TS10"], "section": "S3", "shows": "Every registered test, reading and stage that was not run, with its reason and estimated cost; the post hoc additions marked as pending until run"},
]

# ---------------- readiness gap for the post hoc runs ----------------
if not any(g["id"] == "RG16" for g in c["readiness_gaps"]):
    c["readiness_gaps"].append({
        "id": "RG16", "what": "the post hoc judges and layers the storyline reports beside the claim: GPT-6 Astra and Gemini 4 Argon as checklist and L5 judges, Opus L5, L3 (Opus decomposition + MNLI) on the frozen held-out batches, with the three tables and the item readings per judge",
        "why": "every Results section shows a layer-by-judge grid; the empty cells are 18 pending facts of the storyline (RA2.2, RB2.1, RC2.1 and the pending tokens of R1.2, RC1.1, RA3.2, RB3.1, RC3.1)",
        "tag": "PIPELINE", "supply_by": "E20 in the re-purposed stage 5 (code/api_judge.py; code/heldout_l35_prepare.py)",
        "severity": "advisory", "source": "pipeline: storyline rev 22 pending facts", "needs": "experiment",
        "est_cost": "about USD 500-700 at list batch prices (Astra ~19M + 17M input tokens, Argon the same, Opus L5 + L3) plus ~6 h MNLI on MPS",
        "raised": "pass2", "state": "open", "decision": None, "closed_by": None, "slots": ["F2", "F3", "F4", "T1", "T2", "T3"], "addressed_in": None})

# ---------------- deviations ----------------
dv = c["deviations"]
nid = max(int(d["id"][2:]) for d in dv) + 1
def add_dev(change, target, reason, block=None):
    global nid
    dv.append({"id": f"DV{nid}", "kind": "outline", "change": change, "target": target, "block": block, "reason": reason, "by": "criteria", "at": TODAY})
    nid += 1
# M6 reinstated for S3.1: drop its old dropped-block deviation
c["deviations"] = [d for d in dv if not (d["change"] == "dropped-block" and d["target"] == "M6")]; dv = c["deviations"]
add_dev("dropped-block", "M2", "the judge roster is part of the five-layer section S3.3 (quantity-definition); no separate model section in the storyline's six Methods sections")
add_dev("dropped-block", "M9", "compute, cost and release move to the Statements section and the supplementary not-run table; the storyline's Methods has six sections without an implementation one")
add_dev("other", "S3.7", "pass-1 subsection S3.7 (statistics) merged into S3.5 (how the scores are read), following storyline Methods 5")
add_dev("other", "S3.8", "pass-1 subsection S3.8 (compute, cost, release) merged into the Statements section S11.1 and table TS10, following the storyline")
add_dev("added-subsection", "S3.6", "registration history and deviations is the storyline's Methods 6; the fused structure has no pre-specification block with an exemplar")
add_dev("reordered", "S3", "Methods follow the storyline order M1 design, M2 data, M3 layers, M4 materials, M5 readings and rule, M6 registration history")
add_dev("other", "S5.5", "pass-1 subsection S5.5 (per-kind gains) is now S5.4 A3; ids within Results were reassigned to the storyline's A0-A3 parts")
add_dev("other", "S5.6", "pass-1 subsection S5.6 (real errors) is now Results C section S7.1-S7.3")
add_dev("other", "S5.7", "pass-1 subsection S5.7 (the verdict) is now S7.5, the closing paragraph after Results C")
add_dev("other", "S5.9", "pass-1 subsection S5.9 (omitted findings, changed numbers) is reported inside S5.4 A3 (per kind), as the storyline's R5.2 and RA3.1")
add_dev("other", "S5.10", "pass-1 subsection S5.10 (not run, memorisation) moved to Methods 6 (S3.6, M6.notrun) and Limitations (S9.5, L7), following storyline rev 21")
add_dev("reordered", "S5", "Results are three sections A, B, C, each table -> layer effect -> judge effect -> third axis, plus the verdict, following the storyline's structure map")

c["pass2_realigned"] = {"to": "story/storyline.md rev 22", "at": TODAY, "by": "criteria"}
json.dump(c, open(P, "w"), indent=1, ensure_ascii=False)
print("sections", [(s["id"], len(s.get("subsections", [])), s["words"]) for s in c["sections"]])
print("figures", [f["id"] for f in c["figures"]["slots"]], "tables", [t["id"] for t in c["tables"]["slots"]], "deviations", len(c["deviations"]))
