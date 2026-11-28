# LLMjudge

Research code and results for a study of **what an LLM judge's score actually responds to** when it grades
automatically generated evidence syntheses (meta-analysis style reports).

We inject graded, meaning-changing errors into generated reports (*perturbation ladders*: reversed conclusions,
flipped inclusion criteria, negated or omitted findings, changed numbers, …) alongside meaning-preserving rewordings,
and measure how each scoring layer reacts:

- lexical and embedding similarity, and sentence-level NLI (local DeBERTa-v3-large)
- a **reference-anchored checklist** (each reference criterion, finding, effect direction and number judged
  supported / contradicted / absent)
- a **holistic LLM judge** score

Judges: Claude Opus, GPT-6 Astra and Gemini 4 Argon, plus five open-weight judges served through Ollama (Gemma 4
e4b / 12b / 31b, Qwen 3.5 9b, Qwen 3.8 27b). The data is MetaSyn reports from several research-agent pipelines.

## Repository layout

The run folders keep the layout the research pipeline wrote. Scripts and the evidence register refer to files by
relative path, so the folders are **not** renamed or reorganised.

| Folder | What it is |
|---|---|
| `2026-11-08_…_perturbation_ladders_attempt_0/` | **Main run.** `idea.md` (research question), `experiment_plan.json`, `prereg/` (pre-registered decision rules and frozen development set), `code/` (all pipeline and analysis scripts), `heldout/*.json` (registered results per judge), `heldout/posthoc/` (post hoc readings, layers C–H), `plot_*.py` (figures). |
| `2026-11-08_…_perturbation_ladders_attempt_0_WQ/` | A fork of the main run, taken before the open-weight-judge readings of 2026-11-19, with its own manuscript line. Only its code and plan are tracked. |
| `research_agent_validation_v2_research/` | The literature review behind the ideas: search protocol, screening, state-of-the-art review, gap analysis, references (`.bib`). |
| `research_agent_validation_v2.json` | The list of candidate research ideas generated from that review. |

### Main entry points (main run, `code/`)

| Step | Scripts |
|---|---|
| Build held-out ladders and rewordings | `heldout_build.py`, `ladder_v3.py`, `heldout_reword.py`, `reword_v2_*.py`, `certify.py` |
| Similarity baselines (L1/L2) | `heldout_l2.py`, `heldout_l2_reword.py` |
| Checklist and holistic judges | `checklist_prepare.py`, `heldout_judge_prepare.py`, `heldout_l35_*.py`, `api_judge.py`, `ollama_judge.py`, `ollama_autorun.py` |
| Registered claim C1 | `heldout_score.py`, `levels_table.py`, `agreement_table.py`, `invariance_table.py`, `reliability_reads.py` |
| Post hoc readings | `posthoc_c.py` … `posthoc_h.py`, `open_judges_summary.py`, `judge_run_conditions.py` |

## What is not in this repository

The working folders (about 1.9 GB) also hold material that is not published here, through an allowlist
`.gitignore`: API keys, model input/output caches and logs, MetaSyn-derived report texts and ladder versions,
copyrighted paper PDFs and full texts from the literature review, manuscript drafts, and review correspondence.
Because of that, the scripts here document the method but cannot be re-run end to end from this repository alone.

To track a new file, add an explicit `!path` line to `.gitignore` after checking it is safe to publish.

## License

MIT. See [LICENSE](LICENSE).
