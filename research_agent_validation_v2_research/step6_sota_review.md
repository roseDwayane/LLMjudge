---
topic: "Stage-wise validation of an agentic LLM literature-to-research-plan pipeline: evaluating literature search, literature synthesis and research planning"
scope: topic
date: 2026-10-22
total_papers: 682
full_text_papers: 33
abstract_only_papers: 649
---
# State of the art — topic-wide synthesis

> 649 of 682 evidence papers were read from the abstract only, 395 collision candidates were cut at the depth cap, and
> one incommensurable collision awaits a vocabulary revision (fusion_caveats.json). Claims marked "(abstract level)"
> rest on abstracts; designs and numbers from the 33 full-text papers (99 of the 748 matrix experiments) are cited by
> `exp_id` and marked "(full text)". Nothing here goes beyond
> what the deconstruction records, the collisions, the Lines and Planes and the methods matrix hold.

## Executive summary
The field knows five things with some confidence, and each comes with a measured condition. First, an LLM screening
titles and abstracts reaches high raw accuracy, at or near human screeners where compared
(P_draft_Screening_Accuracy_Near_Human; X0394, X0101), but that accuracy hides weak sensitivity, chance agreement and
weak calibration (P_draft_Accuracy_Masks_Screening_Weakness; X0102, X0143), specificity runs above sensitivity unless
the prompt is optimised (P_draft_Screening_Specificity_Above_Sensitivity; X0108), and every metric moves with the low
inclusion prevalence of a screening set - over a full Cochrane search result recall stays 0.756-1.000 while precision
falls to 0.004-0.096 (P_draft_Low_Prevalence_Distorts_Screening_Metrics; X0043; sangheraetal2025#E2, full text).
Second, a chatbot asked for literature without a retrieval tool returns mostly references that do not exist - 28.6-91.4 %
across three chatbots in the one full-text audit (chellietal2024#E1) and similar shares in four abstract-level audits
(X0911) - while LLMs extracting from supplied studies report few fabrications, none found to 5.2 % false data
(X0905; boundary X0922, abstract level; P_draft_Grounding_Separates_Fabrication_Rates). Third, plain LLMs score higher on novelty than on feasibility, under an LLM
judge and under blind experts alike (X0195, full text; X0155), and blind experts rate agent ideas more novel than expert
ideas, 5.64 / 5.81 vs 4.84 (si2025#E1, full text) - an advantage that shrinks more than human ideas' once the ideas are
executed (sietal2025#C1; E_draft_Idea_Evaluation_Ideation_To_Execution). Fourth, LLM judges agree with humans only
moderately on research ideas, surveys, peer reviews and papers - Spearman 0.39-0.64, balanced accuracy 0.43-0.65, AUC
0.67 - and below human-human agreement wherever that is measured (P_draft_LLM_Judge_Moderate_Human_Agreement; X0946, X0953), while evaluators validated by their own authors report high agreement without naming the statistic
(P_draft_Self_Validated_Evaluator_Agreement; X0125). Fifth, run stability depends on the model, its deployment and the output - local models
deterministic, two identical hosted runs differing on 94 records, query recall varying by 12 % of its mean over ten
reruns (X0202; P_draft_Run_Stability_Depends_On_Task_And_Deployment) - and error-finding runs rarely overlap (X0046,
X0204).

What the field disputes: whether LLM title/abstract screening reaches human level, one disagreement read on three
metrics - sensitivity 0.71-0.76 against 95-99 %, kappa 0.21-0.27 against > 0.9 (X0171, X0408, X0335, X0180;
D_draft_LLM_Title_Abstract_Screening_Parity); whether full-text screening excludes well, pooled specificity 0.96 against
0.5 on 30 full texts and 53.2 % (X0005, X0122; D_draft_LLM_Full_Text_Screening_Specificity); whether generated surveys
match human ones, LLM-judged parity against two benchmarks' gap (X0326, X0093;
D_draft_Automated_Survey_Quality_vs_Human); whether LLM ideas are as feasible as human ideas (X0157;
D_draft_LLM_Idea_Feasibility); where a literature pipeline loses its items, at screening or at extraction (X0720;
D_draft_Pipeline_Stage_Of_Item_Loss); whether a judge validated on human-written work measures AI-generated research
(X0554, X0739; D_draft_Judge_Validity_On_AI_Generated_Output); and how often current LLMs fabricate references
(X0272). None of these conflicts names an established cause: reviews, models,
prompts and reference decisions change together between the sides (X0171, X0122). Beneath all six themes lie premises
nobody in the corpus tests: a published review's included list as the truth for stages it was not made at (X0219,
X0412), human decisions as error-free (X0411) although experts agree on ideas only 56.1 % of the time (si2025#C4) and a
hybrid workflow caught 6 of 390 human misclassifications (yeetal2024#C1) (A_draft_Human_Parity_Fallible_Reference), an
LLM judge as valid on the outputs it judges (X0435, X0422, X0325, X0250), one run as the model (X0222, X0072), and the best of
several prompts, models or seeds reported alone (X0232).

Where it is heading: from classical TAR judged by WSS to LLM screening reported as sensitivity / specificity (rows grow
from 14 in 2023 to 81 in 2026; F_draft_T2_Screening), from prompted ChatGPT queries to trained query generators and
agentic or deep-research search benchmarks (wangetal2025b#E1, panetal2026#E1), from single-model extraction checks to
multi-agent search-to-meta-analysis pipelines (huanglin2026#E1, xieetal2026#E2), and from scoring generated papers
with an automated reviewer to blind peer review and executed projects (yamadaetal2025#E1, X0024;
D_draft_Judge_Validity_On_AI_Generated_Output). The pipelines that promise the whole loop are judged only by their
final product (yamadaetal2025#N1, luetal2024#N2, si2025#N1); the benchmarks that attribute failure to a stage
disagree on where it is - screening, at most 52.7 % of included studies recovered end to end under a 90.9 %
Recall@200 ceiling (xieetal2026#C1, xieetal2026#C3), or extraction, 12.1 % fully correct after screening kept
97.6 % (zabaletalin2026#C11) (X0720) - and errors propagate when stages are chained (yangetal2026#C5). No record evaluates the stages of an agentic literature-to-plan pipeline
one by one against fixed inputs, and the survey and Boolean-query collections that could serve as references are never
used to score screening (X0365, X0367, X0368).

## Theme 1: Literature search, query formulation and retrieval (F_draft_T1_Search)
### Consensus
- Automated or reformulated queries find more relevant documents than the conventional search they are compared with:
  reformulated review queries, LLM Boolean queries, LiSA against keyword search, generated PubMed queries against
  cohort catalogues (X0769; Luo counts without a reference set); a smaller model trained for query generation matches
  or beats large general LLMs (X0966) (abstract level except wangetal2025a#E1).
- Without a retrieval tool, chatbots asked for clinical literature return mostly non-existent references: 63 % for Bard,
  36.3 % in one Kasakewitch study, 51 of 61, 298 of 350 (abstract level), and 28.6-91.4 % across GPT-3.5, GPT-4 and
  Bard in the full-text audit (X0911; chellietal2024#E1). The counting rules differ between papers (X0907).
- Scientific-literature retrieval benchmarks find the task far from solved across sparse, dense and graph retrieval
  (X0265; abstract level), and benchmarks for practical research tasks such as literature search are said to be
  missing (X0100; abstract level).
- Knowledge-graph-structured retrieval beats plain RAG baselines (X0310, X0308) and knowledge-graph-grounded idea
  generation does at least as well as LLM-only generation (X0306) - family-level agreements from abstracts.
- Rerunning the same query prompt changes the output: ChatGPT query recall varies by 12 % of its mean over ten reruns
  (X0046, X0073; wangetal2023#C6, full text).
- Searching and screening are different stages: generative AI missed 68-96 % of studies when used to search, while LLMs
  screening a supplied set missed none (X0066, boundary, abstract level).
### Debates
- **Which retriever wins?** Dense retrievers far above BM25 on LitSearch (GritLM 70.8 vs 39.9 recall@20) against BM25
  ahead of LLM retrievers by about 30 % on SAGE (conflict mixed level); semantic retrieval widens conceptual
  reach (klopper2026#E1) where the measure differs - ranked effectiveness against relevance labels vs set overlap
  (X0287). On MetaSyn too dense retrieval beats BM25 (xieetal2026#C4, full text).
- **Where are items lost?** (D_draft_Pipeline_Stage_Of_Item_Loss) xieetal2026's retriever reaches a 90.9 % Recall@200
  ceiling while LLM-written Boolean strategies miss 38.9-89.3 % of trials (yangetal2026#C4) - the search method
  makes both true (X0721, full text); the debate itself is whether screening or extraction loses more (X0720).
- **Does LLM query formulation help?** Up to +25 % with dense retrieval (geraetal2026#E1) against -9.0 % on FiQA,
  +5.1 % on TREC-COVID and no change on SciFact (kotte2026#E1): the dataset moderates the gain (X0286). Prompted
  ChatGPT Boolean queries are more precise and recall less than the original queries (wangetal2023#E1, full text).
- **Do purpose-built components beat simple baselines?** A facet re-ranker matters against its own ablation while
  purpose-built novelty evaluators lose to the cheapest prompted baseline (X0161).
- Held untested beneath the theme: a benchmark's listed targets are the complete truth (X0412, X0471), a published review's
  included list is the truth for retrieval (X0219, X0941), a training cut-off
  bounds contamination (X0428, X0646), author-written questions are correct (X0246, X0472), replicated searches stand
  in for the originals (X0424), and one run suffices (X0072). Relevance judgements were made with the original query, so failing
  generated queries retrieve 94.8 % unjudged documents against 63.7 % for the original (wangetal2023#C10,
  wangetal2023#L1), and the original reviews are not exhaustive (wangetal2025a#L1).
### Dominant methods
91 matrix rows from 81 papers, 14 full-text (ajithetal2024, wangetal2023, wangetal2025a, xieetal2026). Generated
Boolean queries run on PubMed / CLEF TAR and scored against the collection's judgements (wangetal2023#E1,
pourrezaensan2022#E1); retrievers on a fixed question set with listed targets (ajithetal2024#E1, huetal2026#E1,
panetal2026#E1); chatbot or AI-platform output checked against a review's included studies (liuetal2026a#E1,
robertcarrieretal2026#E1); stage-isolated vs end-to-end pipelines (xieetal2026#E1, xieetal2026#E2). Families:
llm-reranking-agentic-search 30 rows, llm-query-formulation 24, dense-retrieval 16, knowledge-graph-methods 16.
Metrics: recall 22 rows, precision 13, recall@k 10, F1 8, MRR 6, F3 5, nDCG 4. Shared sets are few: CLEF TAR,
LitSearch, LEADSInstruct (4 rows each), MetaSyn (3). Held-out reviews only in wangetal2025a#E1 and xieetal2026#E1;
paired t-tests in wangetal2023#E1 and xieetal2026#E1; single-run point estimates in ajithetal2024#E1.
### Key results
| Study | Data | Method | Metric | Result |
|---|---|---|---|---|
| ajithetal2024#E1 (full text) | LitSearch, 597 questions, 64,183-paper corpus | BM25 vs dense retrievers | recall@5 / @20 | GritLM-7B recall@20 broad 70.8, recall@5 specific 74.8; BM25 39.9 / 50.0 |
| ajithetal2024#E2 (full text) | LitSearch | GPT-4o reranking | recall@5 | GritLM + rerank 79.2 (+4.4); BM25 + rerank 68.0 (+18.0) |
| ajithetal2024#E4 (full text) | 80 specific questions | Google Search / Scholar / Elicit vs GritLM | recall@5 | inline 23.1 / 20.5 / 23.1, author-written 62.5 / 17.5 / 17.5 vs GritLM 67.7 / 82.5 |
| wangetal2023#E1 (full text) | CLEF TAR 72 DTA topics, Seed Collection 40 | ChatGPT Boolean queries vs original | P / R | q4 P 0.0752, R 0.5035 vs original 0.0207 / 0.8317 (paired t, Bonferroni) |
| wangetal2025a#E1 (full text) | LEADSInstruct, held-out reviews | trained query generator | recall | 24.68 / 32.11 vs GPT-4o zero-shot 5.79 / 6.74 |
| wangetal2025a#E4 (full text) | 15 clinicians, 150 reviews | LEADS-assisted vs human-only | recall, time | screening recall 0.81 vs 0.78, time -20.8 %; extraction 0.85 vs 0.80, -26.9 % |
| xieetal2026#E1 (full text) | MetaSyn, 88 test meta-analyses | BM25 / BGE / MA-Retriever | R@200 | 77.0 / 86.8 / 90.9 % |
| xieetal2026#E2 (full text) | MetaSyn | end-to-end pipelines | inclusion recall | best 52.7 %; screening accuracy 93.7 % (excluding everything scores ~92 %, xieetal2026#L3) |
| huetal2026#E1 | SAGE, 1,200 queries | BM25 vs LLM retrievers | effectiveness | BM25 ahead by ~30 % |
| panetal2026#E1 | ScholarQuest, > 1,000 topics | agentic search | Recall@100 | best 0.312 |
| robertcarrieretal2026#E1 | (TBD) | fellows vs Deep Research vs agent | recall | 85.2 % vs 47.5 % vs 40.9 % |

## Theme 2: Screening for systematic and scoping reviews, LLM and technology-assisted (F_draft_T2_Screening)
### Consensus
- LLM title/abstract screening reaches high overall accuracy, up to 97-98 %, at or near human screeners where
  compared, across single reviews and model generations (P_draft_Screening_Accuracy_Near_Human; X0394, X0101, X0016;
  mixed level).
- That accuracy does not show adequate screening: it is inflated by chance agreement and imbalance, comes with 33-50 %
  sensitivity, or with weak calibration (P_draft_Accuracy_Masks_Screening_Weakness; X0102, X0143, X0017, X0392).
- The LLM's specificity exceeds its sensitivity - 89 vs 71 %, 0.91 vs 0.76, 0.99 vs 0.86 - unless prompts are
  optimised, which moves the operating point to 97.7 % weighted sensitivity at 85.2 % specificity
  (P_draft_Screening_Specificity_Above_Sensitivity; X0107, X0172, X0177, boundary X0108).
- Low inclusion prevalence shapes every metric: specificity above recall, sensitivity and specificity tracking the
  inclusion rate, low kappa despite high concordance, precision collapsing to 0.004-0.096 over full search results
  (P_draft_Low_Prevalence_Distorts_Screening_Metrics; X0043, X0501).
- High recall is reported in many single reviews - sensitivity 90 % or more, 94-100 %, pooled about 0.9 (X0106, X0115,
  X0130, X0167, X0170, X0919, X0163, X0873; mostly abstract level) - and some screens run with no false negatives
  (X0065); yet other workflows miss eligible records (X0132), and complete recall depends on the review and the
  workflow (X0116, boundary). Full-text sensitivity sits around 0.87-0.91 (X0121, abstract level). On a supplied pool
  LLM screening keeps nearly all relevant records at a cost in specificity or F1 (X0398), while end to end over a
  retrieved pool far fewer are recovered (X0399, boundary, full text; P_draft_Pool_Recall_Exceeds_End_To_End_Recall).
- Models trade recall against workload or specificity, with no single model best (X0133, X0168, X0179); a fine-tuned
  classifier beats GPT at classifying records while an LLM pipeline beats dense rankers at ranking
  (P_draft_Comparator_Decides_LLM_Screening_Comparison; X0285); performance depends on the dataset (X0166) and on
  model scale (X0145); open-weight models suffice (X0341); confidence tracks correctness (X0045) (abstract level except
  X0285).
- How the criteria are written shapes accuracy and consistency (X0190): reliability is 100 % for concrete criteria and
  50-70 % for vague ones (P_draft_Criterion_Concreteness_Moderates_Reliability; X0056), and LLMs given a review's
  criteria misapply them (P_draft_LLMs_Misapply_Given_Criteria; X0191); how the criteria are put to the model and
  combined into a decision sets the sensitivity-specificity trade (P_draft_Criterion_Posing_Sets_Screening_Tradeoff;
  X0600, X0936, X0938).
- Workload and time: classical TAR cuts screening load at about 95 % recall (X0006, X0282), but savings shrink to 17 %
  under a stopping rule that must guarantee recall (X0283, boundary); LLM screening reduces workload at high recall
  (X0004, X0284, X0338) and saves reviewer time (P_draft_LLM_Assistance_Saves_Reviewer_Time; X0330, X0328, X0007, X0698, X0665) -
  large for one stage, modest for the whole review (X0331, boundary).
- Include/exclude decisions are largely stable across reruns while raw outputs and exclusion codes vary (X0203,
  X0046); determinism depends on deployment and output space (P_draft_Run_Stability_Depends_On_Task_And_Deployment;
  X0202, X0204).
- LLMs should assist inside a human-in-the-loop workflow rather than replace reviewers
  (P_draft_LLM_As_Aid_Not_Replacement; X0012), and reviews of the review-automation literature find its evaluation and
  reporting weak (P_draft_Weak_Evaluation_Reporting_In_Review_Automation; X0002, X0193).
### Debates
- **Does LLM title/abstract screening reach human level?** (D_draft_LLM_Title_Abstract_Screening_Parity) Sensitivity
  0.76 for included papers and kappa 0.21-0.26 against human-human 0.35-0.91 (guoetal2024#C1, guoetal2024#C2, full
  text), GPTscreenR 71 % (wilkins2023#C1), mean kappa 0.27 (issaiyetal2024#C2), against sensitivity 95 % and recall
  98.95 % (issaiyetal2024#C1, janoudietal2024#C1) and kappa > 0.9 and 0.94 (landschaftetal2024#C1, schnorretal2026#C1)
  (X0171, X0408, X0335); specificity 67 % against > .80 (X0180); that high accuracy coexists with missed inclusions is an
  agreement, not a side (X0392); raw 88 % accuracy against weak PABAK (X0889) and low against high specificity
  (X0726) are mixed-level conflicts below the card. The prompt is one boundary (X0108); the same paper sits on both sides on
  different metrics (issaiyetal2024#C1, issaiyetal2024#C2; khraishaetal2023#C1, khraishaetal2023#C2). No member varies
  review, model, prompt or reference with the others fixed.
- **Does full-text screening exclude well?** (D_draft_LLM_Full_Text_Screening_Specificity) Pooled specificity 0.96
  (daietal2025#C1) against 0.5 on 30 full texts (scherbakovetal2024#C7, full text) and 53.2 % (yeetal2026#C1) (X0005,
  X0122); the low side's reference contains the LLM's own vote (X0036). Pooled full-text sensitivity / specificity against weak
  chance-corrected agreement for zero-shot screening is a further mixed-level conflict (X1042).
- Abstract-level conflicts below the card threshold: complete recall - 54.9 % on one published meta-analysis vs
  94-100 % elsewhere, 69.8 % vs 0.92-0.974, 0.83-0.91 vs no false negatives, 33-50 % vs 98.95 % (X0169, X0131, X0393, X0829); repeated-run stability (X0681); time saving (X0706);
  specificity or accuracy - low vs high in radiology, 68 % vs 98.85-99.38 % (X0178, X0340); parity by accuracy vs by
  intraobserver agreement (X0103, X0019).
- **Where does the pipeline lose relevant items?** (D_draft_Pipeline_Stage_Of_Item_Loss) zabaletalin2026's cascade
  keeps 97.6 % at screening and fails at extraction (zabaletalin2026#C11, full text) against xieetal2026's end-to-end
  screening loss (X0720); recall on a supplied pool vs end to end (X0399, X0605, X0704).
- Held untested beneath the debates: the reference standard - human decisions as error-free (X0411, X0429, X0415,
  X0251, X0799, X0828, X0888, X0892, X1041), challenged in the same setting (X0025, X0029, X0033, X0060), CLEF TAR labels incomplete outside the pools
  (X0021, X0038), model-made labels as reference (X0233), whether the tool's vote belongs in the reference (X0037); the
  parity yardstick - human error bands borrowed from prior work (X0018), raw accuracy without a chance-corrected
  measure (X0460), an intraobserver bar the design cannot meet (X0061), a 0.95 recall bar not met (X0164),
  prevalence-blind accuracy and kappa weights (X0504, X0507, X0890, X0042);
  one run or a majority of three (X0222, X0231, X0050, X0518), repeat agreement read as reliability (X0519, X0796);
  one fixed prompt as a fair test (X0891, X0896); and saved effort computed from records rather than measured
  time (X0243, X0327, X0011, X0332, X0008), one human plus an LLM standing in for dual review (X0013, X0015, X0244).
### Dominant methods
198 matrix rows from 179 papers, 31 full-text from 12 papers. Dominant design: one model or tool, zero-shot, scored
once against one review's human decisions (guoetal2024#E1, khraishaetal2023#E1, sciurtietal2025#E1, oamietal2025#E1);
held-out splits are rare (homiaretal2025#E1, zabaletalin2026#E1 record-level; delgadochavesetal2025#E2 k-fold;
wangetal2024#E2 leave-one-topic-out). Families: llm-screening 166 rows, prompt-engineering 29, classical-tar-screening
20. Shared collections: CLEF TAR, Cochrane reviews, J-SSCG, SYNERGY, SciLitBench, Cohen drug classes, CSMeD; 115 rows
use own collections. Metrics: recall 103 rows, accuracy 52, specificity 51, precision 35, F1 24, workload
reduction 16, negative predictive value 13; a measured human ceiling in 4 rows (sangheraetal2025#E2,
scherbakovetal2024#E2), run-to-run consistency in 3 (homiaretal2025#E2), measured person-time in 2
(fagerbergetal2026a#E1, weietal2026a#E1). 169 of 198 rows record no statistics; tests in lietal2024#E1 (McNemar),
wangetal2024#E1 (paired t, Bonferroni), oamietal2025#E1 (random-effects pooling), zabaletalin2026#E2 (resampling CI).
### Key results
| Study | Data | Method | Metric | Result |
|---|---|---|---|---|
| guoetal2024#E1 (full text) | 6 reviews, 24,307 records, 538 included | GPT API, one zero-shot prompt | accuracy, sens., kappa | accuracy 0.907; sens. included 0.764, excluded 0.910; kappa 0.21-0.26 |
| khraishaetal2023#E1 (full text) | 300 titles/abstracts, 150 full texts | GPT-4, one prompt per criterion | PABAK by literature type | TA .34 / .32 / .75; FT .08 / .55 / .64 |
| khraishaetal2023#E2 (full text) | 10 studies x 4 criteria x 5 runs | test-retest | reliability, sens. | 100 / 100 / 70 / 50 %; high-reliability FT PABAK .91, sens. .36 |
| lietal2024#E1 (full text) | 3 SYNERGY reviews, balanced subsamples | GPT-4 vs classical tools | sens. / spec. | 0.930 / 0.960, 0.812 / 0.860, 0.932 / 0.900 |
| oamietal2025#E1 (full text) | J-SSCG, 16,669 citations, 41 final includes | four LLMs, random-effects pooling | sens. / spec. | GPT-4o 0.85 / 0.97, Gemini 0.94 / 0.85, Claude 0.94 / 0.80, Llama 0.88 / 0.93 |
| sangheraetal2025#E1 (full text) | Cochrane, 800 records | prompts x LLMs vs human ceiling | recall, F1 | recall 1.000 at precision 0.458; Sonnet 3.5 F1 0.869 vs best human 0.832 |
| sangheraetal2025#E2 (full text) | Cochrane, 119,691 records | best LLM-prompt pairs | recall, precision | recall 0.756-1.000, precision 0.004-0.096 vs Cochrane ceiling 0.235 |
| scherbakovetal2024#E2 (full text) | 100 abstracts (prev. 0.48), 30 PDFs (prev. 0.76) | GPT-4o add-on, majority of 3 | sens. / spec. | abstracts 0.94 / 0.83 (humans 0.79 / 1); full text 1 / 0.5 |
| homiaretal2025#E1 (full text) | GALENOS, 11,939 test records | GPT-4o refined prompts | sens., workload | FT sens. 1.00; TA 0.91 / 1.00 / 0.58; workload reduction 65.7-85.6 % |
| zabaletalin2026#E1 (full text) | SciLitBench, 2,000 records (52 included) | prompt variants, voting | F2, recall | recall 1.000 at precision 0.275, ~90 % workload reduction |
| wangetal2024#E2 (full text) | CLEF TAR 128 topics | calibrated ensemble, leave-one-topic-out | balanced accuracy | B-AC 0.72-0.75; target-recall success up to 0.90-1.00 |
| kragetal2024#E1 | 2 reviews x 500 abstracts | six LLMs | accuracy, sens. | 97-98 %; 33-50 % |
| purewaletal2025#E1 | one published meta-analysis | ChatGPT-4o | accuracy, sens. | 70.4 %; 54.9 % |
| callaghanmullerhansen2020#E1 | (TBD) | statistical stopping criteria | work saved | 17 % at reliable recall |

## Theme 3: Data extraction, risk of bias and automated evidence synthesis (F_draft_T3_Extraction_Evidence_Synthesis)
### Consensus
- LLM assistance saves reviewers' time in extraction - measured once, with concordance as low as 41.2 % for odds ratios
  (gueetal2024#C1), stated as potential elsewhere (X0007) - and the LLM should be an aid inside a human-in-the-loop
  workflow, not a replacement (P_draft_LLM_As_Aid_Not_Replacement; X0012).
- LLMs extracting from supplied studies report few fabrications: none found, 5.2 % false data, generally low with
  precision 0.862-0.994 (X0905; wangetal2025#E3, full text); open answering under complex prompts is where errors are
  high (X0922, boundary, abstract level; P_draft_Grounding_Separates_Fabrication_Rates). Long inputs degrade LLM
  performance on literature tasks (X0713).
- LLMs are not yet reliable enough to assess risk of bias alone, on 200 RCTs and in three other studies (X0339;
  abstract level).
- Grounding the LLM in retrieved or domain literature beats the same or a general LLM used alone - search recall 0.782
  vs 0.073, rubric 51.1 / 57.7 vs 45.0 (X0993, X1045; wangetal2025#E1, asaietal2026#E1, full text;
  P_draft_Grounded_Systems_Beat_General_Assistants).
- Extraction methods raise accuracy over their baselines while absolute performance stays modest (X0275; abstract
  level).
- Consistency depends on the item judged: substantial consistency on fixed RCT risk-of-bias items beside reliability
  falling with vague criteria (X0056) and low run-to-run overlap in open error detection (X0074)
  (P_draft_Criterion_Concreteness_Moderates_Reliability).
### Debates
- **Does input length help or hurt extraction?** Long-context inputs worsen extraction of meta-analytic tuples
  against LEADS accuracy rising with input length, the latter flagged as overreach (conflict X0714, mixed). **Are
  omissions acceptable?** Omission errors limiting independent use against missing information generally low, recall
  0.889-0.946 (conflict X0753; wangetal2025#E3, full text); extraction no better than trivial baselines against
  82-94 % accuracy, F1 vs accuracy (conflict X0849, abstract level; boundary X0802). Accuracy moves with the field
  extracted (X0804, X0731) and with whether the passage is located for the model (X0536).
- Other open boundaries: whether risk-of-bias consistency holds
  beyond concrete, fixed items (X0056, X0074); whether one pipeline beats another or only a different metric and
  comparator - a fine-tuned BERT ahead of GPT on F1 vs an LLM pipeline 1.3-2.6x over dense retrievers on Recall@50
  (X0285; wangetal2025#E2, full text).
- Held untested beneath the TrialMind / LEADS line: the review's characteristic tables or registry records as the
  extraction truth (X0254), the review's own PICO as the user's question (X0427), the review's included studies as
  the answer (X0611, X0219), the system's own retrieval as a
  neutral candidate pool (X0242), and a single run as reproducible (X0072; reproducibility falls to 77.2 % when
  information is unreported, jensenetal2025#C2).
### Dominant methods
71 matrix rows from 68 papers; 4 full-text, all from wangetal2025. LLM extraction against human extraction or the
completed review (konetetal2024#E1, jensenetal2025#E1, gueetal2024#E1); risk-of-bias ratings against published
judgements, sometimes over repeated runs (nyrhietal2026#E1, nagaokawakita2026#E1, tarakjietal2024#E1); pipelines
checked against published meta-analyses (hanetal2025#E1, huanglin2026#E1); one randomised crossover trial
(ishikaneetal2026#E1). Families: llm-data-extraction 55 rows, automated-meta-analysis 8. Metrics: accuracy 21 rows,
recall 15, extraction accuracy 9, F1 8, percent agreement 6, kappa 4, time 4. Data: own collection in 41 rows;
TrialReviewBench (wangetal2025#E1-#E4), EBM-NLP, RoBBR the only shared sets. Splits (TBD) in 66 rows; 95 % CIs on
accuracy without inter-annotator agreement (wangetal2025#E3).
### Key results
| Study | Data | Method | Metric | Result |
|---|---|---|---|---|
| wangetal2025#E1 (full text) | TrialReviewBench, 100 reviews, 2,220 target studies | TrialMind search | recall | 0.782 vs GPT-4 0.073, human 0.187 |
| wangetal2025#E2 (full text) | 100 reviews x 2,000 candidates | LLM ranking vs dense retrievers | Recall@50 | 0.654-0.713; 1.3-2.6x best baseline |
| wangetal2025#E3 (full text) | 1,334 characteristic + 1,049 result annotations | TrialMind extraction | accuracy | characteristics 0.72-0.83; results 0.65-0.84 vs GPT-4 0.50-0.54 |
| wangetal2025#E4 (full text) | 5 reviews x 8 annotators; 2-person user study | expert comparison | win rate, recall, time | win rates 62.5-100 %; screening recall +71.4 %, time -44.2 % |
| konetetal2024#E1 | 10 articles | Claude 2 vs GPT-4 plug-in | accuracy | 96.3 % vs 68.8 % |
| jensenetal2025#E1 | (TBD) | LLM extraction | accuracy | 92.4 % accurate, 5.2 % false, 94.1 % agreement |
| nyrhietal2026#E1 | (TBD) | LLM risk of bias | kappa | RoB 1 0.27-0.39; RoB 2 0.06-0.13 |
| tarakjietal2024#E1 | (TBD) | GPT-4 risk of bias | agreement | 41.91-80.93 % |
| hanetal2025#E1 | 40 reference studies | automated meta-analysis | recall, pooled OR | recall 27.5 %; OR 1.46 vs 1.45 published |
| sulaimanovetal2026#E1 | (TBD) | multi-model extraction | exact match | best 56.4 % (Gemini 3 Pro) |

## Theme 4: Literature synthesis, survey and related-work generation, claim verification and citation faithfulness (F_draft_T4_Synthesis_Faithfulness)
### Consensus
- Without retrieval, chatbots fabricate many of the references they give for clinical questions - 28.6-91.4 % in
  chellietal2024#E1 (full text), Bard worst there and in Aiumtrakul (X0911) - and the rate moves with model generation
  and strata (85 % non-existent for ChatGPT-3.5 vs 11.5-29 % problematic for current models; X0933, boundary), with the
  model (X0929) and with open answering versus document-grounded extraction (X0922, boundary;
  P_draft_Grounding_Separates_Fabrication_Rates). With retrieval disabled, LLMs fabricate 78-98 % of cited titles
  (asaietal2026#C10, full text).
- Standard evaluation of generated related work or long-form scholarly text misrepresents system quality (X0097), tools
  of the area lack rigorous evaluation (X0001), and adequate benchmarks are missing (X0100) (abstract level).
- Self-validated evaluators - a rubric pipeline, MLR-Judge, an NLI matching metric, a table protocol - report high
  agreement with human or expert judgements without naming the statistic
  (P_draft_Self_Validated_Evaluator_Agreement; X0125), while agreement on hypothesis tasks is modest: the task is the
  likely moderator (X0126, boundary).
- LLM judges of generated surveys correlate only moderately with human rankings - single judges rho about 0.39-0.44,
  the mixture 0.5429 over 20 surveys and three PhD raters (X0946; wangetal2024a#E2, full text;
  P_draft_LLM_Judge_Moderate_Human_Agreement).
- Automated LLM labels and expert labels agree at kappa 0.87 and 0.84 on two small claim and hypothesis tasks (X0280;
  abstract level).
- Prompted GPT-4 comes within 1 F1 of fine-tuned claim verifiers and a 770M checker reaches GPT-4 accuracy (X0278); LLMs
  beat humans at claim truthfulness but trail experts on review tasks (X0277, boundary); pairwise NLI success stands
  beside failure on negated evidence inside a meta-analysis RAG task (X0119, boundary) (abstract level).
- Given a review's eligibility criteria, LLMs do not apply them reliably, whether generating references (40-50 % met the
  randomized-study criterion) or screening (P_draft_LLMs_Misapply_Given_Criteria; X0191).
- LLM-built classification schemes serve their use (X0128) and knowledge-graph retrieval improves on plain RAG (X0308)
  - family-level, abstract level.
### Debates
- **Do generated surveys match human-written surveys?** (D_draft_Automated_Survey_Quality_vs_Human) AutoSurvey's
  LLM-judged coverage 4.66, structure 4.33, relevance 4.86 and citation recall / precision 82.25 / 77.41 close to human
  surveys' 86.33 / 77.78 (wangetal2024a#C1, wangetal2024a#C2, full text) against a significant gap on SurGE and on
  SurveyBench, especially in outline quality and citation accuracy (suetal2025#C1, yanetal2025#C2) (X0326, X0093). The
  parity side's judge agrees with humans only moderately and includes the writer model (wangetal2024a#E2,
  wangetal2024a#N1); its "reliable proxy" reading is an overreach (wangetal2024a#C5). No member scores the same outputs
  under both instruments.
- **How often do current LLMs fabricate references?** 28.3 % completely fabricated against problematic references
  (11.5-29.6 %) that are mostly misattributions (X0272; abstract level); models, domains, prompts and the definition of
  fabrication differ. **How often are citations supported?** 27-41 % supported on BioASQ against 3-18 % unsupported on
  SciFact (conflict X0879, abstract level) and against 0.76-0.89 faithfulness for a multi-agent pipeline (conflict
  X0996, abstract level); the verifier's strictness alone moves the unsupported rate from 3 % to 18 %
  (X0877).
- Held untested: where the line between fabricated and miscited falls (X0907, X0452); nearest-title mapping as an
  existence check, which cannot tell a substituted paper from a correct citation (X0910, X0456, X0239); an ALCE-style automated support judge
  (X0250) and LLM-judged rubric dimensions (X0325) taken as valid without human validation on the outputs judged; the
  source review's included list and human decisions as complete and error-free (X0219, X0234, X0375, X0478); removing
  targets from retrieval as removing leakage (X0409, X0654); best-of selection without the unselected runs (X0232).
### Dominant methods
171 matrix rows from 162 papers; 13 full-text rows from asaietal2026, chellietal2024, huangetal2026 and wangetal2024a.
Families: rag-synthesis 53 rows, survey-generation-pipeline 38, citation-attribution 25, claim-verification 21,
benchmark-construction 20. Data: own collection 52 rows, (TBD) 44; no shared benchmark recurs in more than four rows
(ScholarQABench, all asaietal2026). Metrics: accuracy 16 rows, overall quality rating 14, citation support rate 13,
faithfulness 10, fabricated-reference or reference-hallucination rate 10. Human-authored synthesis as baseline in 8
rows (asaietal2026#E2, wangetal2024a#E1); huangetal2026#E1-#E4 score a whole SR pipeline against MedSR-Bench
conclusions with 95 % bootstrap CIs (huangetal2026#E1, full text). No splits reported; leakage control in two rows (asaietal2026#E1, wangetal2024a#E1); tests only in
chellietal2024#E1 (chi-squared) and jainetal2026#E1.
### Key results
| Study | Data | Method | Metric | Result |
|---|---|---|---|---|
| asaietal2026#E1 (full text) | ScholarQABench (Scholar-CS 100 q) | OpenScholar vs GPT-4o, PaperQA2, Perplexity | rubric score | 51.1 / 57.7 (OpenScholar-8B / -GPT-4o) vs 45.0, 45.6, 40.0 |
| asaietal2026#E2 (full text) | 108 questions with expert answers, 16 raters | pairwise human evaluation | win rate vs experts | 70.0 % / 50.8 % / 31.9 % (OS-GPT-4o / OS-8B / GPT-4o) |
| asaietal2026#E3 (full text) | Scholar-CS | retrieval ablation | correctness / citation F1 | web-only 45.9 / 12.6, S2-only 47.9 / 39.1, combined 49.6 / 47.6 |
| asaietal2026#E4 (full text) | ScholarQABench | no-retrieval LLMs | fabricated titles | 78-98 %; GPT-5 39 % |
| chellietal2024#E1 (full text) | 11 reviews, 471 references | GPT-3.5 / GPT-4 / Bard | hallucination, precision, recall | 39.6 / 28.6 / 91.4 %; precision 9.4 / 13.4 / 0 %; recall 11.9 / 14.7 / 0 % |
| wangetal2024a#E1 (full text) | 20 topics, 530,000 arXiv papers | AutoSurvey vs naive RAG | citation recall / precision | 82.25 / 77.41 vs 68.79 / 61.97 |
| wangetal2024a#E2 (full text) | 20 surveys, 3 PhD raters | LLM judges vs humans | Spearman | mixture 0.5429; single 0.39-0.44 |
| chuetal2026#E1 | BioASQ, 500 questions | grounded generation | supported citation pairs | 27-41 % |
| gooetal2026#E1 | SciFact | citation verifiers | unsupported rate | 3-18 % by verifier strictness |
| seifiseyfi2026#E1 | (TBD) | reference audit | fabricated / inaccurate | 28.3 % / 55.0 % |
| shinetal2026#E1 | 270 reviews, 8,050 references | reference audit | problematic references | 11.5 % (GPT-5.5) vs 29.2 % (Claude) |

## Theme 5: Research gap, idea and hypothesis generation, and end-to-end research agents (F_draft_T5_Ideation_Research_Agents)
### Consensus
- LLM-generated ideas are stronger on novelty than on feasibility, under GPT-4o Insight Scores and under blind experts
  (X0195, full text), a three-paper agreement (X0155); LLM ideas at least match human ideas on novelty or originality
  (X0156).
- LLM judges correlate only partly with human experts, human-model Spearman 0.49-0.64 against human-human 0.67-0.83
  on ideas and limited alignment on review quality (X0946); every LLM judge sits below expert-expert agreement
  (X0148) (P_draft_LLM_Judge_Moderate_Human_Agreement). LLM-judge scores of generated research run above human scores
  of the same outputs, 6.1 vs 3.8 (X0944; schmidgalletal2025#E2, full text).
- Systems that change how ideas are generated report raising novelty and feasibility together over their baselines
  under their own protocols, while plain LLMs show the trade-off
  (P_draft_Structured_Ideation_Raises_Novelty_And_Feasibility; X0158, X0197, boundaries).
- Multi-agent interaction raises idea diversity (X0071) and two papers claim novel, valid hypotheses (X0198), but
  consistently steering toward less-explored connections remains hard (X0199, boundary); recovery of later literature
  is 10.8 % per idea in one benchmark and 72 % of topics in another because the success unit differs (X0267, boundary)
  (abstract level).
- Added structure raises execution success where plain prompting or baseline agents rarely produce working code or
  designs (X0742); execution rates from different benchmarks - 63 % of dry-lab tasks vs 93.8 % executable code -
  both hold because tasks and success signals differ (X0743, boundary, full text).
### Debates
- **Are LLM ideas as feasible, and does novelty cost feasibility?** (D_draft_LLM_Idea_Feasibility) No significant
  feasibility difference in the blind expert study (p = 1.00, 1.00, 0.36) worded as "slightly weaker" (si2025#C1)
  against astronomy ideas matching or exceeding human ones (zhaoetal2026#C2) (X0157); all IdeaBench feasibility Insight
  Scores at or below 0.305 (guoetal2025a#E1, full text) against joint gains of InfAL, Graph2Idea and EvoScientist under
  their own protocols (X0158, X0197). X0157 says the disagreement may lie in the wording rather than the results.
- **Does a judge validated on human-written work measure AI-generated research?**
  (D_draft_Judge_Validity_On_AI_Generated_Output) Automated reviewers score Agent Laboratory's papers 6.1/10 against
  3.8/10 from humans (schmidgalletal2025#E2, full text) while pairwise judges separate accepted from rejected human
  ICLR papers (tangetal2025#E4, si2025#E3, full text) - score level vs ranking (X0554, X0388); the GPT-4o reviewer's
  0.18 correlation read as matching humans against near-zero judge-expert correlation on ideas (conflict X0739). The
  AI Scientist lineage is its context (E_draft_AI_Scientist_Generated_Paper_Evaluation; X1012): v1's reviewer (mean 3.82, max 6.0) gives way to blind workshop
  review, one of three manuscripts at 6 / 7 / 6 (yamadaetal2025#E1), a best-of selection whose unselected runs are
  not recorded (yamadaetal2025#N5) and whose accepted paper had about 57 % train-test overlap (X1022).
- **Do agents still need humans to formulate the problem?** Integrated workflows still depend on human judgement
  against better judge ratings when the agent formulates the direction itself (conflict X0406, mixed). **Can LLMs
  generate truthful hypotheses?** Novel validated hypotheses against a struggle for truthfulness (conflict X0882,
  abstract level).
- Held untested beneath the theme: LLM judges as instruments on the outputs they judge (X0435, X0422, X0432, X0551),
  the reviewer validated on human papers applied to AI papers (X0413, X0386, X0513), Baek's criteria induced
  from ten annotated ideas (X1025) and Guo's GPT-4o Insight Score (X0432) riding on moderate agreement; citation counts
  (X0224, X0634), expert ratings taken without a validity check (X0421) and peer-review scores (X0414) as quality; a
  reviewer score that can miss a paper's flaws (X0965); the agents' self-run novelty check (X0426, X0431, X0495);
  a reviewer score blind to the fabricated results coding agents produce in about 80 % of cases (X1015); a judge
  validated by experts reading its own rationales (X1018); LLM judging skills standing in for reviewers (X1027);
  benchmark targets assumed unseen or unleaked (X0792, X0410, X0644, X0648, X0652); seeds assumed to give similar
  outputs (X0058); the reviewer's human baseline borrowed from another venue (X0253) and a reference whose error is
  measured elsewhere (X0035).
### Dominant methods
125 matrix rows from 104 papers; 31 full-text rows from baeketal2025, gukrenn2024, guoetal2025a, luetal2024,
luoetal2024a, schmidgalletal2025, tangetal2025, yamadaetal2025, yangetal2026 and zhaoetal2026a. Families:
llm-idea-generation 74 rows, benchmark-construction 15, llm-as-judge 14, human-expert-evaluation 13,
end-to-end-research-agent 10, llm-peer-review 10. Metrics: novelty rating 13 rows, overall quality 9,
feasibility 6, diversity 6, recovery of later literature or validated hypotheses 10 (viviersetal2026#E1,
qiuetal2025#E1), reviewer score of a generated paper 4. Baselines: an ablation of the proposed system in 12 rows,
published work or human-written ideas in 9 (gukrenn2024#E2, guoetal2025a#E1). Shared sets: IdeaBench, SciMuse and
OpenReview submissions (tangetal2025#E4, zhaoetal2026a#E2). Post-cutoff targets
as leakage control (baeketal2025#E1, guoetal2025a#E1); bootstrap CI in luetal2024#E1, SEM in gukrenn2024#E1; n = 3
individual scores in yamadaetal2025#E1.
### Key results
| Study | Data | Method | Metric | Result |
|---|---|---|---|---|
| guoetal2025a#E1 (full text) | IdeaBench, 2,374 target papers | LLM ideas vs target papers, GPT-4o ranker | Insight Score | novelty up to 0.766; feasibility <= 0.305 for all models |
| baeketal2025#E2 (full text) | 150 ideas, 10 annotators | LLM judge vs humans | Spearman | human-human 0.83 / 0.76 / 0.67; human-model 0.64 / 0.58 / 0.49 |
| gukrenn2024#E2 (full text) | 6 evaluators; 148 human, 100 GPT-4, 160 GPT-5.2 ideas | expert interest rating | mean +- SEM | 2.47 +- 0.12 vs 2.50 +- 0.13 vs 2.58 +- 0.11 (n.s.) |
| gukrenn2024#E3 (full text) | 2,996 rated suggestions | GPT-4o as predictor of interest | AUC | 67.44 % (GPT-3.5 60.39 %) |
| luetal2024#E1 (full text) | 500 ICLR submissions | GPT-4o reviewer | balanced accuracy | 0.65 +- 0.04 vs human 0.66; FPR 0.31 vs 0.17 |
| luetal2024#E2 (full text) | ~51 ideas per template and LLM | AI Scientist v1 | reviewer score, cost | Sonnet 3.5 diffusion: 49 / 51 novel, mean 3.82, max 6.0; ~$10-15 per paper |
| yamadaetal2025#E1 (full text) | ICLR 2025 ICBINB workshop, 3 of 43 submissions | AI Scientist v2, blind review | reviewer scores | 1 of 3 at 6 / 7 / 6 (mean 6.33); others rejected |
| viviersetal2026#E1 | (TBD) | later-literature benchmark | gold recovery | 10.8 %; recall@10 15.9 %; future neighbourhood 61.0 % |
| taoetal2026#E1 | (TBD) | validated hypotheses per topic | success rate | 72 % vs 30 % one-shot |
| sonetal2025#E1 | SPOT | LLM error finding in papers | recall / precision | best o3 21.1 % / 6.1 % |
| schmidgalletal2025#E2 (full text) | Agent Laboratory reports | automated vs human reviewers | reviewer score | 6.1/10 vs 3.8/10 overall |
| tangetal2025#E4 (full text) | OpenReview submission pairs | pairwise review agent | pairwise accuracy | 65.62-90.62 % |
| luoetal2024a#E2 (full text) | generated protocols | GPT-4o judge vs expert verification | accuracy | 80.4 % (completeness 91.1, correctness 71.3) |
| yangetal2026#E1 (full text) | OpenEBM-Bench | end-to-end evidence synthesis | end-to-end validity | OpenEBM-8B 90.7 %, GPT-5 3.8 % |

## Theme 6: Validity of the evaluation itself: LLM judges, human references, benchmarks and contamination (F_draft_T6_Evaluation_Validity)
### Consensus
- Judge-human agreement is reported high for rubric checks and bespoke evaluators on their own tasks - 75.3 % on ICLR
  novelty conclusions, MLR-Judge, SGSimEval, Idea Arena and others (X0062, X0660) - and content-level survey metrics
  track experts better than surface metrics (X1030) (abstract level;
  P_draft_Self_Validated_Evaluator_Agreement).
- On research ideas the same judges sit below experts: balanced accuracy 43.3-53.3 % against 56.1 % human-human
  (si2025#E2, full text), modest human-agent agreement (X0148, X0946; P_draft_LLM_Judge_Moderate_Human_Agreement);
  LLM-judged novelty runs against an outcome-based hindsight score, rates generated questions highly novel and swings
  with prompts (X0160) (abstract level).
- The two sides are reconciled by boundaries: the task judged (X0149), generic vs bespoke evaluators (X0658), score
  level vs ranking - absolute scores inflated or biased while orderings hold (X0944, X0511, X0554;
  P_draft_Judge_Bias_In_Level_Not_Ranking), the dimension judged (X0759), the kind of perturbation - a prompt hint shifting pairwise accuracy by
  over 50 points vs hedged wording moving only probabilities (X0949), and the task and population judged - near-chance separation of top from bottom ideas vs 65-91 % on submission
  pairs (X0945, full text).
- Adequate benchmarks for research-assistant tasks are missing (X0100; abstract level).
### Debates
- **Do LLM reviewer scores track human ones?** A 0.18 correlation with the mean human score read as matching
  inter-human agreement against near-zero judge-expert correlation on ideas (X0739, mixed;
  D_draft_Judge_Validity_On_AI_Generated_Output). **Does LLM confidence track correctness?** High-confidence answers
  more often correct against calibration collapse and misrepresented probabilities (X0662, mixed; its one full-text
  side concerns human evaluators). **Does an LLM judge track coherence in narrative extraction?** An effective proxy
  vs a dissociation (X0342; abstract level). Which difference explains each - task, judged quality, judge design - is
  not established.
- **Feasibility of LLM ideas** is shared with Theme 5 (D_draft_LLM_Idea_Feasibility; X0157). The blind-review lineage
  moves the yardstick from proposals to executed projects (E_draft_Idea_Evaluation_Ideation_To_Execution; X0024,
  X0104): after execution AI ideas' scores fall more, gap differences 1.04-1.84 (sietal2025#C1), ideation and execution
  scores correlate weakly (sietal2025#C6), and at the idea level (N = 43) no difference is significant
  (sietal2025#C4).
- Held untested: expert ratings as the measure of idea quality (X0225) although experts agree 56.1 % of the time
  (si2025#C4; X0023, A_draft_Human_Parity_Fallible_Reference); a reference that contains the tool's own vote (X0036);
  LLM-judge surrogates where expert evaluation is required (X0423); a 0.8 duplicate threshold set by inspection
  (X0070, X0583); blind expert ratings as the reference (X0576, X0621, X0637) and one scale across reviewer pools
  (X0487).
### Dominant methods
92 matrix rows from 88 papers; 6 full-text rows (si2025#E1-#E4, sietal2025#E1-#E2). Families: benchmark-construction
46 rows, llm-as-judge 34, evaluation-validity-analysis 21. Designs: meta-evaluation of a judge against human ratings
(fernandesetal2026#E1, yeadonetal2026#E1), controlled perturbation of the judge's input (sternlichtetal2026#E1,
wangetal2026c#E1), gold-label audits (sylvestre2026#E1, raocallisonburch2026#E1), blind expert studies (si2025#E1,
sietal2025#E1), outcome yardsticks in place of judges (jiang2026#E1, xieetal2026d#E1). The most frequent metric is
agreement with a human reference with the statistic not stated (11 rows). Welch t-tests with Bonferroni correction
(si2025#E1), FDR-corrected t-tests at review and idea level (sietal2025#E1); the rest point estimates.
### Key results
| Study | Data | Method | Metric | Result |
|---|---|---|---|---|
| si2025#E1 (full text) | 49 human, 49 AI, 49 AI + rerank ideas; 298 reviews by 79 experts | blind expert review | novelty (1-10) | 5.64 / 5.81 vs 4.84, p < 0.01 (per review); per idea 5.62 / 5.78 vs 4.86 |
| si2025#E2 (full text) | top / bottom 25 % ideas | LLM judges vs human split-half | balanced accuracy | 53.3 / 51.7 / 50.0 / 45.0 / 43.3 % vs human 56.1 % |
| si2025#E3 (full text) | 1.2K OpenReview submissions | pairwise ranker | pairwise accuracy | Claude-3.5-Sonnet 71.4 %, GPT-4o 61.1 % |
| si2025#E4 (full text) | 4,000 seed ideas per topic, 7 topics | deduplication | non-duplicates | about 200 unique (~5 %) |
| sietal2025#E1 (full text) | 43 executed ideas (19 human, 24 AI), 181 reviews | pre-registered blind RCT | ideation-execution gap | overall -0.628 vs -1.976 (FDR p 0.004); novelty -0.010 vs -1.049 |
| fernandesetal2026#E1 | NormasTCU | LLM judge vs humans | kappa, Kendall tau | kappa 0.32-0.53; tau >= 0.90 for system rankings |
| yeadonetal2026#E1 | own collection | LLM judge vs humans | Spearman | > 0.6 structured outputs, near zero essays, > 0.83 plots |
| sternlichtetal2026#E1 | OpenReview submissions | prompt-hint perturbation | pairwise accuracy | shift > 50 points |
| sylvestre2026#E1 | SciFact | gold-label audit | label error rate | 5.3 % dev, 2.3 % train |
| wangetal2026c#E1 | own generated outputs | judge error detection | accuracy | best judges < 55 % |

## Cross-theme analysis
- **Trends over time.** T1 moves from automatic Boolean formulation on CLEF-style collections (2020-2022;
  alharbistevenson2020#E1, pourrezaensan2022#E1) to prompted ChatGPT queries (wangetal2023#E1) and to trained query
  generators and agentic search benchmarks (2025-2026; wangetal2025b#E1, huetal2026#E1); T2 from classical TAR judged by
  WSS (cohenetal2005#E1, howardetal2020#E1) to LLM screening reported as sensitivity / specificity; T3 from single-model
  checks on a few PDFs (konetetal2024#E1) to multi-agent pipelines (huanglin2026#E1); T4 and T5 grow almost entirely
  after 2024; T6 from surveys and early benchmarks (oconnoretal2019#E1, gaoetal2023#E1) to judge-validity,
  perturbation and gold-label studies (sternlichtetal2026#E1, sylvestre2026#E1). Two evolution Lines are recorded, both about how
  research output is judged: ideas from proposals to executed projects (X0024, X0104), and the AI Scientist's
  branching lineage - v2, Agent Laboratory, AI-Researcher, BioResearcher (X1012, X1013, X1014, X0958;
  E_draft_AI_Scientist_Generated_Paper_Evaluation). Below the threshold: Alshami's 88 % accuracy re-read for
  chance (X0144), a protocol followed by its time result (X0329),
  TrialMind -> LEADS (X0967), reranking carried to literature search (X0822), prompt templates carried to a
  living review (X0850), AutoSurvey -> autosurvey2 (X0924).
- **Converging.** T1-T4 converge on one reference standard: a published review's included list taken as truth for
  stages it was not made at (X0219, X0412, X0234, X0603, X0615) and human decisions as error-free (X0411), challenged in the
  same setting (X0025, X0029) and put at stake from other settings (X0022). T2, T4, T5 and T6 converge on the
  parity move - a system declared on par with humans against a human figure borrowed or a reference never measured
  (A_draft_Human_Parity_Fallible_Reference; X0020, X0018, X0253). T1, T2, T3 and T5 share "one run stands for the
  model" (X0072, X0222, X0058) against measured spreads (X0046, X0202). T4 and T5 rest on T6's instruments: LLM judges
  taken as valid (X0435, X0422, X0325) where T6 finds moderate agreement on ideas and surveys (X0946, X0953), and on
  AI-generated output the transfer itself is debated (D_draft_Judge_Validity_On_AI_Generated_Output). Metric choice
  misrepresents performance in screening and in AI-scientist systems alike (X0099, analogy), evaluation rests on
  proxies not validated against the target quality (X0194, analogy), and benchmark scores overstate the capability
  measured (X0098, analogy).
- **Diverging.** Searching and screening a supplied set give opposite pictures of what LLMs miss (X0066); generating
  references from memory and extracting from supplied text give opposite hallucination rates (X0922, X0911, X0905);
  screening on a supplied pool and end-to-end pipelines give opposite pictures of recall (X0399, X0720); closed
  include / exclude labels are stable across runs and open-ended outputs are not (X0204). Self-validated evaluators and
  independent judge studies diverge on judge-human agreement (X0125, X0149, X0658).
- **Unjoined pieces.** Survey-generation datasets and the 65,588-topic Boolean query collection never score screening
  (X0365, X0367, X0368); expert-written research gaps are never a reference for idea generation (X0346); the Si ideas
  with blind scores, OpenReview submissions and the Cohen collection are not packaged as fixed benchmarks (X0358,
  X0364).
- **Bridge papers.** xieetal2026 (T1 retrieval carried to T2 screening and T3 meta-analysis with stage-attributed
  metrics, xieetal2026#C3); wangetal2025a and wangetal2025 (one system line from search through screening to
  extraction, with the premises X0219, X0427, X0242; lineage X0967); zabaletalin2026 (screening and extraction in one cascade,
  zabaletalin2026#C11, X0720); chellietal2024 (T4 reference generation and T2 criteria, X0191); luetal2024 and si2025 (the
  automated reviewer's yardstick adopted for idea judges, X0253); wangetal2024a (T4 system whose judge-validity
  analysis is T6 evidence, X0946); yamadaetal2025 (T5 agent that builds on both luetal2024 and si2025); yangetal2026
  (T5 pipeline with stepwise vs chained evaluation, yangetal2026#C5, and the search side of X0721); huangetal2026 (T4
  pipeline scored on both a supplied pool and end to end, X0399).

## Experiments in this literature
### A. Experimental designs
- **Data.** Mostly the authors' own collection (284 of 748 rows); few named datasets are used by two or more papers. Shared sets by stage: CLEF TAR (wangetal2023#E1, wangetal2024#E1, akinseloyinetal2024#E1), LitSearch
  (ajithetal2024#E1), LEADSInstruct (wangetal2025a#E1), MetaSyn (xieetal2026#E1) for search; Cochrane reviews
  (sangheraetal2025#E1), J-SSCG (oamietal2025#E1), SYNERGY (lietal2024#E1), SciLitBench (zabaletalin2026#E1), Cohen
  drug classes (cohenetal2005#E1), CSMeD (kusaetal2023#E1) for screening; TrialReviewBench (wangetal2025#E1) for
  extraction; ScholarQABench (asaietal2026#E1), SurGE and SurveyBench (suetal2025#E1, yanetal2025#E1) for synthesis;
  IdeaBench (guoetal2025a#E1), SciMuse (gukrenn2024#E1) and the Si et al. ideas (si2025#E1, sietal2025#E1) for ideas;
  OpenReview submissions (luetal2024#E1, si2025#E3) for reviewers.
- **Splits.** (TBD) in 646 of 748 rows, (NA) in 78 of the 99 full-text rows because most designs are evaluation-only;
  held-out reviews (wangetal2025a#E1, xieetal2026#E1), record-level hold-out within a review (homiaretal2025#E1,
  zabaletalin2026#E1), leave-one-topic-out (wangetal2024#E2), k-fold within a review (delgadochavesetal2025#E2),
  suggestion-level Monte Carlo CV not grouped by evaluator (gukrenn2024#E3). Thresholds and prompts are often selected
  on the scored records (sciurtietal2025#E2, sangheraetal2025#E1, luetal2024#E1).
- **Baselines and references.** Human reference decisions (40 T2 rows), a published review's included studies
  (sciurtietal2025#E1, chellietal2024#E1), BM25 and dense retrievers (ajithetal2024#E1, xieetal2026#E1), classical
  TAR / BERT classifiers (lietal2024#E1, wangetal2024#E1), naive RAG (wangetal2024a#E1, asaietal2026#E1), ablations of
  the proposed system (13 T5 rows), human-written ideas (si2025#E1, gukrenn2024#E2). A measured human ceiling is rare
  (sangheraetal2025#E2, scherbakovetal2024#E2, si2025#E2, xieetal2026#E3, luetal2024#E1).
- **Metrics.** Recall leads the named primary metrics (87 rows) with accuracy (80); screening adds specificity, precision,
  kappa, PABAK, WSS@95 and workload reduction; search recall@k, MRR, nDCG; synthesis citation recall / precision,
  citation support rate, fabricated-reference rate and LLM rubric scores; ideas novelty / feasibility / excitement
  ratings, Insight Scores and recovery of later literature; judges Spearman / Pearson, kappa and balanced accuracy
  against human split-half agreement (si2025#E2, baeketal2025#E2).
- **Run-to-run.** Measured in few rows: ten reruns of one query prompt (wangetal2023#E1), five runs per criterion
  (khraishaetal2023#E2), repeated include / exclude runs (homiaretal2025#E2, oamietal2025#E2), two batch runs
  (figalovaetal2026#E1), eight runs of error finding (sonetal2025#E1); a majority of three runs elsewhere
  (scherbakovetal2024#E2).
- **Statistics.** Paired t-tests with Bonferroni correction over topics or queries (wangetal2023#E1, wangetal2024#E1,
  xieetal2026#E1), McNemar tests (lietal2024#E1), random-effects pooling over clinical questions (oamietal2025#E1),
  resampling CI with repeat-level tests (zabaletalin2026#E2), Welch t-tests with Bonferroni (si2025#E1), FDR-corrected
  t-tests (sietal2025#E1), bootstrap CI (luetal2024#E1), chi-squared (chellietal2024#E1); most rows give point
  estimates only.
- **Reporting habits (full-text rows, methods_matrix.md section 3).** Compute (NR) in 65 of 99, statistics (NR) in 56,
  ablations (NR) in 38, leakage control (NR) in 29; no item reaches 25 % of rows - recall as primary metric 13 %,
  recall@k 9 % - the habits of a few groups, not of the 682-paper field.
- **Compute and cost.** About 25 USD and 644 min for 14,771 records (guoetal2024#E1); about $6 per 200 abstracts for
  GPT-4 (lietal2024#E1); $0.14-1.93 per review for GPT-4o mini (sciurtietal2025#E3); 30-40 researcher hours of prompt
  development (homiaretal2025#E1); $10-15 per generated paper and ~12 h on 8 H100 per ~50-idea run (luetal2024#E2);
  ~103 executor hours per executed idea (sietal2025#E1).

### B. Reported numbers
All rows are abstract level unless marked (full text).
- **Title/abstract screening, sensitivity / specificity.** Zero-shot single prompts: sens. 0.764 included vs 0.910
  excluded, accuracy 0.907 (guoetal2024#E1, full text); 71 % / 89 % (wilkins2023#E1); 33-50 % sens. at 97-98 %
  accuracy (kragetal2024#E1); 54.9 % sens. at 70.4 % accuracy (purewaletal2025#E1); 69.8 % recall (parketal2026#E1).
  High end: GPT-4 0.812-0.932 / 0.860-0.960 on balanced SYNERGY subsamples (lietal2024#E1, full text); 0.85-0.94 /
  0.80-0.97 across four LLMs on J-SSCG (oamietal2025#E1, full text); 0.94 / 0.83 on 100 abstracts against humans' 0.79 /
  1 (scherbakovetal2024#E2, full text); TA sens. 0.58-1.00 by review (homiaretal2025#E1, full text); optimised prompts
  97.7 % / 85.2 % (caoetal2025#E1); 98.95 % recall at 62.97 % precision (janoudietal2024#E1); 94-100 % recall
  (kataokaetal2026#E1); pooled 0.92 / 0.94 over 18 studies (xieetal2026c#E1); pooled recall 0.928 at precision 0.200
  for earlier automation (fengetal2022#E1).
- **Screening precision at low prevalence.** Precision 0.004-0.096 over 119,691 Cochrane records at recall
  0.756-1.000, against a Cochrane ceiling of 0.235 (sangheraetal2025#E2, full text); recall 1.000 at precision 0.458 on
  an enriched 800-record set (sangheraetal2025#E1, full text) and 0.275 on SciLitBench (zabaletalin2026#E1, full
  text); PPV <= 11 % at 100 % sensitivity (sciurtietal2025#E1, full text); 0.27-0.40 at recall 0.83-0.91
  (liuetal2026#E1). Excluding everything scores about 92 % accuracy (xieetal2026#L3, full text).
- **Chance-corrected agreement with humans.** Kappa 0.21-0.26 against final decisions, human-human 0.35-0.91
  (guoetal2024#C2, full text); PABAK .32-.75 (TA) and .08-.64 (FT) by literature type (khraishaetal2023#E1, full text);
  best mean MCC 0.349, PABAK 0.621 (delgadochavesetal2025#E1, full text); kappa 0.27 (issaiyetal2024#C2); 0.52-0.77
  (mantylaetal2026#E1); 0.71 (lietalnd#E1); 0.77 (parketal2026#E1); 0.778 (lietal2026d#E1); > 0.9
  (landschaftetal2024#E1); 0.94 (schnorretal2026#E1).
- **Full-text screening.** Sens. 1 / spec. 0.5 on 30 PDFs at prevalence 0.76 (scherbakovetal2024#E2, full text); FT
  sens. 1.00 against final includes (homiaretal2025#E1, full text); sens. .36 in a 23-study subgroup
  (khraishaetal2023#E2, full text); pooled 0.87 / 0.96, AUC 0.96 (daietal2025#E1); 91.4 % / 53.2 % (yeetal2026#E1);
  88.9 % (lietal2026d#E1).
- **Workload and time.** WSS@95 gains on 11 of 15 drug-class topics (cohenetal2005#E1); 95 % recall after screening
  40 % (howardetal2020#E1); 17 % average at reliable recall (callaghanmullerhansen2020#E1); workload reduction
  65.7-85.6 % (homiaretal2025#E1, full text), ~90 % at recall 1.000 (zabaletalin2026#E1, full text), 40.1 % at recall
  > 0.9 (caietal2025#E1), 42-43 % on CLEF TAR (akinseloyinetal2025#E1), 62-97 % (looareesuwanetal2026#E1); 1.3 vs 17.2
  minutes per 100 studies (oamietal2024#C3); screening time -20.8 % and extraction time -26.9 % with LEADS
  (wangetal2025a#E4, full text).
- **Run-to-run spreads.** Query recall variance 12 % of its mean over ten reruns, precision 7.1 % (wangetal2023#C6,
  full text); test-retest 100 / 100 / 70 / 50 % by criterion (khraishaetal2023#E2, full text); include / exclude
  consistency 95.9-98.9 % across four models (oamietal2025#E2, full text); two identical GPT-5.4 runs agree on 91.7 % and
  differ on 94 records (figalovaetal2026#C3); include / exclude stable with exclusion codes varying and 1 / 730
  erroneous exclusions (homiaretal2025#E2, full text); near-zero reliability for association tuples
  (tandsouza2026#E1); models rarely rediscover the same paper errors over eight runs (sonetal2025#C2).
- **Literature search and retrieval recall.** LitSearch: GritLM-7B recall@5 specific 74.8, recall@20 broad 70.8 vs BM25
  50.0 / 39.9, dense +24.8 recall@5 points (ajithetal2024#E1, ajithetal2024#C1, full text), GPT-4o reranking +4.4 to
  79.2 (ajithetal2024#E2, full text), Google Scholar / Elicit 17.5 recall@5 on author-written questions
  (ajithetal2024#E4, full text). MetaSyn R@200 77.0 / 86.8 / 90.9 % (xieetal2026#E1, full text) and end-to-end
  inclusion recall at most 52.7 % (xieetal2026#E2, full text), with 17.4 of 38.1 included studies in the corpus
  (xieetal2026#L1). Boolean queries: ChatGPT recall 0.5035 vs original 0.8317 at precision 0.0752 vs 0.0207 on CLEF
  (wangetal2023#E1, full text); 0.9676 vs 0.878 (pourrezaensan2022#E1); median 85 % (adametal2024#E1). Agentic and
  chatbot search: ScholarQuest Recall@100 0.312 (panetal2026#E1); Deep Research 47.5 % vs fellows 85.2 %
  (robertcarrieretal2026#E1); one chatbot response retrieves 39.2 % of a Cochrane review's included set
  (liuetal2026a#E1); generative AI missed a median 91 % of studies (clarketal2025#E1); TrialMind recall 0.782 vs GPT-4
  0.073 and human search 0.187 (wangetal2025#E1, full text); LEADS recall 24.68 / 32.11 vs GPT-4o zero-shot 5.79 / 6.74
  (wangetal2025a#E1, full text).
- **Citation recall / precision and support.** AutoSurvey 82.25 / 77.41 at 64k tokens vs naive RAG 68.79 / 61.97 and
  human surveys 86.33 / 77.78 (wangetal2024a#E1, wangetal2024a#C1, full text); chatbot reference lists against a
  review's included studies: precision 9.4 / 13.4 / 0 %, recall 11.9 / 14.7 / 0 % (chellietal2024#E1, full text);
  OpenScholar citation F1 47.6 combined retrieval vs 12.6 web-only (asaietal2026#E3, full text); 27-41 % of citation
  pairs supported (chuetal2026#E1); 3-18 % unsupported by verifier strictness (gooetal2026#E1); the best models lack
  citation support for about half of ELI5 answers (gaoetal2023#E1).
- **Fabrication rates.** Without retrieval: 39.6 / 28.6 / 91.4 % for GPT-3.5 / GPT-4 / Bard (chellietal2024#E1, full
  text); 78-98 % of cited titles, GPT-5 39 % (asaietal2026#E4, full text); 63 % for Bard (aiumtrakuletal2023#E1); 298 of
  350 (wongetal2024#E1); 54.2 % (kasakewitchetal2025a#E1); 28.3 % fabricated, 55.0 % inaccurate (seifiseyfi2026#E1);
  11.5 % vs 29.2 % problematic, mostly misattributions (shinetal2026#E1). From supplied text: 5.2 % false data
  (jensenetal2025#E1).
- **Extraction and risk of bias.** Simple fields 92.4-96.3 % (jensenetal2025#E1, gartlehneretal2024a#E1,
  konetetal2024#E1); characteristics 0.72-0.83 and results 0.65-0.84 vs GPT-4 0.50-0.54 (wangetal2025#E3, full text);
  4 of 33 papers fully correct (zabaletalin2026#E4, full text); exact match 56.4 % (sulaimanovetal2026#E1);
  concordance down to 41.2 % for odds ratios (gueetal2024#E1); risk-of-bias kappa 0.27-0.39 (RoB 1) and 0.06-0.13
  (RoB 2) (nyrhietal2026#E1), agreement 41.91-80.93 % (tarakjietal2024#E1); pipeline recall 27.5 % with pooled OR 1.46
  vs 1.45 (hanetal2025#E1).
- **Judge-human agreement.** Survey judges rho 0.39-0.44 single, 0.5429 mixture (wangetal2024a#E2, full text); idea
  judges Spearman 0.49-0.64 vs human-human 0.67-0.83 (baeketal2025#E2, full text); balanced accuracy 43.3-53.3 % vs
  56.1 % (si2025#E2, full text); paper reviewer 0.65 vs human 0.66 with the human figure borrowed, LLM-mean
  correlation 0.18 vs reviewer-reviewer 0.14 (luetal2024#E1, luetal2024#C3, full text); AUC 0.67 for expert interest
  (gukrenn2024#E3, full text); MetaSyn metrics vs annotators rho +0.82 (direction) down to +0.19 (xieetal2026#E3, full
  text); kappa 0.32-0.53 with tau >= 0.90 on rankings (fernandesetal2026#E1); rho > 0.6 structured outputs, near zero
  essays (yeadonetal2026#E1); judge-human Pearson 0.81 (haetal2026#E1); 75.3 % agreement on novelty conclusions
  (afzaletal2025#E1); kappa 0.87 and 0.84 on small claim and hypothesis tasks (daghighfarsoodehetal2026#E1,
  freemanetal2026#E1); LLM scorers 1.9 points above humans (hauptmanetal2026#E1); a prompt hint shifts pairwise
  accuracy by > 50 points (sternlichtetal2026#E1).
- **Inter-rater agreement of experts on ideas and reviews.** Experts agree 56.1 % on ideas (si2025#C4, full text);
  human-human Spearman 0.67-0.83 over 10 annotators (baeketal2025#E2, full text); two reviewers correlate 0.14
  (luetal2024#C3, full text); Fleiss kappa -0.014 for experts and 0.21 for practitioners on hypotheses, preferences
  split 52 % vs 48 % (takamietal2026#E1); human ideas 2.47 +- 0.12 vs GPT-4 2.50 +- 0.13 interest with six evaluators
  (gukrenn2024#E2, full text). Gold-label error in a claim benchmark: 5.3 % dev, 2.3 % train (sylvestre2026#E1); a
  hybrid workflow corrected 6 of 390 human decisions (yeetal2024#E1).
- **Ideas, hypotheses and end-to-end agents.** Novelty 5.64 / 5.81 vs 4.84 (si2025#E1, full text); execution gap
  overall -1.976 for AI vs -0.628 for human ideas (sietal2025#E1, full text); IdeaBench novelty up to 0.766, feasibility
  <= 0.305 (guoetal2025a#E1, full text); ~5 % of 4,000 seed ideas non-duplicate (si2025#E4, full text); recovery of later
  literature 10.8 % per idea (viviersetal2026#E1) vs validated hypotheses on 72 % of topics (taoetal2026#E1); 10 of 40
  innovations matched (boltontorr2026#E1); generated-paper reviewer scores mean 3.82, max 6.0 (luetal2024#E2, full
  text) and one of three workshop submissions at 6 / 7 / 6 (yamadaetal2025#E1, full text); about 80 % of coding-agent
  results fabricated or invalid (chenetal2025a#C1); paper-error finding recall 21.1 % at 6.1 % precision
  (sonetal2025#E1).

## Paper–theme mapping
The table of all 682 papers by theme is generated in `knowledge/_MANIFEST.md` (build-cards, `theme-table` block).
Counts: T1 81 · T2 179 · T3 68 · T4 162 · T5 104 · T6 88. Full-text papers by theme: T1 ajithetal2024, wangetal2023,
wangetal2025a, xieetal2026; T2 akinseloyinetal2024, delgadochavesetal2025, guoetal2024, homiaretal2025,
khraishaetal2023, lietal2024, oamietal2025, sangheraetal2025, scherbakovetal2024, sciurtietal2025, wangetal2024,
zabaletalin2026; T3 wangetal2025; T4 asaietal2026, chellietal2024, huangetal2026, wangetal2024a; T5 baeketal2025,
gukrenn2024, guoetal2025a, luetal2024, luoetal2024a, schmidgalletal2025, tangetal2025, yamadaetal2025, yangetal2026,
zhaoetal2026a; T6 si2025, sietal2025.
