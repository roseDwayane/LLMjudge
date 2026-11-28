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

```
LLMjudge/
├── experiments/
│   ├── main/          main experiment: code, pre-registration, prompts, results
│   └── wq_fork/       a fork of the main experiment
├── literature/        the literature review and the idea list behind the study
├── paper/             final manuscript PDFs              (local only)
└── reviews/           review comments and hand-over bundles (local only)
```

### `experiments/main/`: the main experiment

Every script is run **from this folder** (`cd experiments/main && python code/<script>.py …`). Paths inside the
scripts are relative to it, so the names of its subfolders are kept as the pipeline wrote them.

| Path | Contents |
|---|---|
| `idea.md`, `experiment_plan.json` | Research question, hypotheses and the experiment plan |
| `prereg/` | Pre-registered decision rules, frozen development set, judge subset |
| `prompts/` | The judge prompts: reference checklist, L3 claim decomposition, L5 holistic judge |
| `code/` | All pipeline and analysis scripts (see below) |
| `heldout/*.json` | Registered results per judge (claim C1, levels, agreement, invariance, reliability) |
| `heldout/posthoc/` | Post hoc readings, layers C–H |
| `plot_panels.py`, `plot_style.py`, `auto_plot_aggregator.py` | Figure code |
| `data/`, `pilot_dev/`, `heldout/<subfolders>/`, `figures/`, `latex/`, `core/`, `logs/`, … | Inputs, caches, figures, manuscript sources and working records (local only) |
| `_archive/` | Earlier PDF versions, page renders, pre-change backups, earlier review rounds (local only) |

| Step | Scripts in `code/` |
|---|---|
| Build held-out ladders and rewordings | `heldout_build.py`, `ladder_v3.py`, `heldout_reword.py`, `reword_v2_*.py`, `certify.py` |
| Similarity baselines (L1/L2) | `heldout_l2.py`, `heldout_l2_reword.py` |
| Checklist and holistic judges | `checklist_prepare.py`, `heldout_judge_prepare.py`, `heldout_l35_*.py`, `api_judge.py`, `ollama_judge.py`, `ollama_autorun.py` |
| Registered claim C1 | `heldout_score.py`, `levels_table.py`, `agreement_table.py`, `invariance_table.py`, `reliability_reads.py` |
| Post hoc readings | `posthoc_c.py` … `posthoc_h.py`, `open_judges_summary.py`, `judge_run_conditions.py` |

`code/api_judge.py` still points to the prompts at their original location in an earlier run
(`../2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0/pilot_dev/…`). The same three files are in
`prompts/`, unchanged.

### `experiments/wq_fork/`

A fork of the main experiment taken before the open-weight-judge readings of 2026-11-19, with its own manuscript
line. Same internal layout; only its code and plan are tracked.

### `literature/`

`review/` holds the search protocol, screening, state-of-the-art review, gap analysis and references (`.bib`).
`ideas.json` is the list of candidate research ideas generated from that review.

## Old and new names

Working records (`DECISIONS.md`, `core/STATUS.md`, the review bundles) were written before this layout and use the old
names.

| Old name | New name |
|---|---|
| `2026-11-08_20-34-16_reference_checklist_perturbation_ladders_attempt_0/` | `experiments/main/` |
| `2026-11-08_20-34-16_reference_checklist_perturbation_ladders_attempt_0_WQ/` | `experiments/wq_fork/` |
| `research_agent_validation_v2_research/` | `literature/review/` |
| `research_agent_validation_v2.json` | `literature/ideas.json` |
| `feedback/` | `reviews/` |
| `<run>_journal_final.pdf`, `<run>_conference_draft.pdf`, `journal_round2_2026-11-20.pdf` | `paper/journal_final.pdf`, `paper/conference_draft.pdf`, `paper/journal_round2_2026-11-20.pdf` |
| `<run>_WQ_journal_final.pdf` | `paper/wq_journal_final.pdf` |
| `<run>_journal_final.v1–v8.pdf`, `_journal_reflection*.pdf` | `experiments/main/_archive/pdf_versions/` (run prefix dropped) |
| `<run>_journal_final_imgs/`, `_pages/` | `experiments/main/_archive/journal_final_imgs/`, `journal_final_pages/` |
| `_merge_backup_*`, `latex.before_*`, `*.before_*.json`, `*.bak_unicode` | `<experiment>/_archive/` |
| `review_*.v1/.v2.*`, `review_comparison_v*.txt` | `experiments/main/_archive/review_rounds/` |

## What is not in this repository

The working folders (about 1.9 GB) also hold material that is not published here, through an allowlist
`.gitignore`: API keys, model input/output caches and logs, MetaSyn-derived report texts and ladder versions,
copyrighted paper PDFs and full texts from the literature review, manuscript drafts, and review correspondence.
Because of that, the scripts here document the method but cannot be re-run end to end from this repository alone.

To track a new file, add an explicit `!path` line to `.gitignore` after checking it is safe to publish.

## License

MIT. See [LICENSE](LICENSE).
