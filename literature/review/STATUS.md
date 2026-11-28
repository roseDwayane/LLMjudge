<!-- generated from _state/ledger.jsonl (`ideate_tools.py status`) - do not edit -->
# STATUS — Stage-wise validation of an agentic LLM literature-to-research-plan pipeline: evaluating literature search, literature synthesis and research planning

## Literature search (A1–A5)

**Next:** the search block is complete — A6 fulltext.

| Unit | State | Counts | Audit |
|---|---|---|---|
| A1.p | ✔ done | PCC · 6 axes · 11 criteria | step1_protocol.md §0-§3 |
| A1.q | ✔ done | 11 queries · 11 known items · probe ok | step1_protocol.md §4 (Boolean and flat forms side by side) |
| A1.v | ✔ done | 4 venues | step0_session_config.json |
| A1.e | ✔ done | approved-with-notes after 2 round(s) | step1_protocol_evaluation.md |
| A2.s | ✔ done | 18 instances | step2_search_summary.md, 'Per query' table |
| A2.m | ✔ done | 3058 records → 1889 papers · dense-only 45 | step2_search_summary.md |
| A2.c | ✔ done | 3 round(s), the last: ok 9 · replan 0 · accept-weak 2 | step2_relevance_check.md |
| A3.b | ✔ done | 2083 candidates · OpenAlex 1909 · SNIP 972 | step3_bibliometrics.json |
| A3.g | ✔ done | 9 excluded mechanically | step3_screening_results.md, exclusions by reason |
| A3 | ✔ done | 682 included (T1 48 · T2 170 · T3 196 · T4 268) · 1401 excluded · 4 read again | step3_screening_results.md: exclusions by reason, the composite 2.5-3.5 band, th |
| A5 | ✔ done | 2 round(s), 194 additions {'backward': 40, 'cocitation': 36, 'forward': 16, 'similar': 8} | step2b_snowball_papers.json rounds[] (status, thresholds, truncation per route); |
| A4.k | ✔ done | 682 active keys of 682 | step4_citation_keys.md |
| A4.b | ✔ done | 682 entries · 421 from Crossref | step4_bib_metadata.json (source and reason per key) |

## Funnel

| Stage | Records |
|---|---|
| identified · arxiv | 549 (of 2688 reported) |
| identified · openalex | 610 (of 12304 reported) |
| identified · pubmed | 547 (of 19071 reported) |
| identified · scopus | 522 (of 5329 reported) |
| identified · semantic_scholar | 900 (of 649457 reported) |
| after deduplication | 1889 |
| added by the snowball | 194 |
| excluded mechanically | 9 |
| excluded · DUP | 7 |
| excluded · EX1 | 48 |
| excluded · EX1+EX3 | 1 |
| excluded · EX2 | 106 |
| excluded · EX3 | 126 |
| excluded · EX3+EX1 | 2 |
| excluded · EX4 | 13 |
| excluded · EX5 | 234 |
| excluded · FLOOR | 1 |
| excluded · IN1 | 537 |
| excluded · IN1+EX1 | 3 |
| excluded · IN1+EX2 | 1 |
| excluded · IN1+EX3 | 24 |
| excluded · IN1+IN5 | 6 |
| excluded · IN1+IN6 | 25 |
| excluded · IN2+IN3 | 1 |
| excluded · IN5+IN6 | 1 |
| excluded · IN6 | 3 |
| excluded · SCORE | 252 |
| excluded · X-REC | 1 |
| **included** | **682** |

## Caveats (7; must disclose 3)

- **accept-weak** [A2.c] (must disclose): Q15: 29% on-anchor only because Semantic Scholar's flat search ignores the anchor name and returned 50 generic LLM papers (of 215,486); the Boolean engines answered exactly (OpenAlex 9/9, arXiv 6/6, S
- **accept-weak** [A2.c] (must disclose): Q16: 27% on-anchor for the same reason as Q15 (Semantic Scholar flat noise); the Boolean engines answered exactly (OpenAlex 7/7) with the IdeaBench / ResearchAgent / SciMON papers
- **known-item-missing** [A2.c] (must disclose): Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena: domain-general judge study (IN5's general branch); a rigor variant must AND every search axis, so no query can reach it; expected through A5's b
- **abstract-fill-partial** [A3.b]: Semantic Scholar abstracts unavailable after 100 of 106 record(s): Error: Rate limit exceeded (429). Wait ~30s and retry, or reduce limit.
- **abstract-fill** [A3.b]: 147 record(s) had no abstract: 1 filled from OpenAlex, 26 from Semantic Scholar, 120 judged on the title
- **no-metadata** [A3.b]: 174 candidate(s) have no OpenAlex record: impact scored neutral (3.0)
- **refs-sparse** [A5]: only 249/580 included papers have OpenAlex reference lists: backward counts are thin

## Literature fusion (A6–B3.5)

**Next:** the fusion block is complete — the planning block takes a question (`question-next`).

| Unit | State | Counts | Audit |
|---|---|---|---|
| A7.D | ✔ done | 682 records (33 full text, 0 ineligible) · 2160 units · 748 rows | knowledge/decon/<key>.json (quotes with where); decon-check |
| A7.A1 | ✔ done | 865 concepts (25 method families) · 149 overrides · 183 set aside | knowledge/alignment.json vocab; knowledge/_work/A7A/terms.json |
| A7.A2 | ✔ done | 1671 units placed (1396 by judgement) | knowledge/alignment.json coords; coords_suggest.json |
| A7.A3 | ✔ done | 38 concept Points | point_candidates.json; knowledge/points/ |
| B1 | ✔ done | 60 verdicts (16 affordable) · own data 4 | lens.json |
| A7.X1 | ✔ done | 430 candidates · 395 cut | knowledge/collision_candidates.json |
| A7.X2 | ✔ done | 685 relations · 37 conflict · 171 on premises · 162 independent | knowledge/collisions.jsonl |
| B3.c | ✔ done | 30 lens relations | knowledge/collisions.jsonl |
| B3 | ✔ done | 23 gaps (2 contradiction moves) · 1 set aside | step7_gap_analysis.md |
| A7.R1 | ✔ done | 9 Lines · 19 findings Points | knowledge/lines/, knowledge/points/ |
| A7.R2 | ✔ done | 6 Planes · 682 papers placed | knowledge/planes/, _MANIFEST.md |
| A7.R3 | ✔ done | 1 descriptive Body | knowledge/body/ |
| B2 | ✔ done | synthesis over 6 themes | step6_sota_review.md |
| B3.5 | ✔ done | 12 ready of 12 (target 5) · 0 abandoned | questions/ |
| F.9 | ✔ done | index: 12 ready / target 5 | questions/index.json |

### Fusion caveats (3)

- **abstract-heavy** [A7.D]: 649 of 682 papers were read from the abstract only
- **candidates-cut** [A7.X1]: 395 collision candidates were cut at the depth cap
- **incommensurable-open** [A7.X2]: incommensurable collisions not yet resolved by a vocabulary revision: ['X0673']
