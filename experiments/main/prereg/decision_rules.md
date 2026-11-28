# Decision rules — second registration (reference_checklist_perturbation_ladders)

Generated from `prereg/dev_freeze.json` by `code/freeze_spec.py`; the JSON is the locked file (p-prereg).

## Prior registration

The first registration (run 2026-10-24_01-07-36_scoring_layer_perturbation_ladders_attempt_0, commit ad33199, locked 2026-10-30) decided C1 by tuple matching (L4). Its Stage 1 dev gate failed with every committed adjustment spent: two-run tuple agreement 0.65 [0.61, 0.69] < 0.80, rewording ratios unbounded (one edit moved L4 by 0.004), Claude whole-text paraphrases certified 0.887 < 0.90 (the first run's EV8-EV10). No held-out text was scored. The person chose a new pre-registration with the reference checklist as the primary layer (2026-10-31). This file is that second registration; every setting below that differs from the first was chosen on the dev reviews after seeing the first one's dev results.

| setting chosen after the first registration's dev pilot | why |
|---|---|
| the checklist (CL) decides C1; L4 tuple matching is read beside | L4 unstable on dev (0.65 < 0.80); the checklist separated ladder v3 at Delta_tau 0.408 |
| invariance = signed shifts within +/- 0.02 (rewording and rerun), not a ratio to one edit | one real-mix edit barely moves a layer, so the ratio was unbounded |
| whole-text paraphrases beside, certified only | Claude paraphrases certified 0.887 < 0.90 |
| deciding ladder = real-mix ladder on MetaSyn's 12 released configurations; ideate's Claude reports and ladder v3 beside | no Claude-written report judged by Claude in the deciding contrast; v3 is built against the items |
| a dev gate before the lock | the checklist had not been measured on the real-mix ladder (registered result EV1 of this run) |

## Data

- MetaSyn splits: `data/freeze/splits_metasyn.json` (sha256 f71c6214255bc497): 15 dev / 71 held-out, seed 20261024; the held-out reviews were never scored in the first registration.
- Judge subset (Sonnet, Haiku): `prereg/judge_subset.json` - 14 held-out reviews, drawn before any held-out score.

## Primary claim C1 (H1)

decided by the checklist (Opus): supported when E7 is met on the real-mix ladder, E6 is invariant and E9 is met; refuted when E7 or E6 is refuted, or E9 is refuted once E7 is met; undecided otherwise

- Comparator: L2 = SPECTER2 token F1; BGE-large cosine a fixed reading beside
- Decision set: held-out real-mix ladders of MetaSyn's 12 released configurations (GPT-, DeepSeek-, GLM-written)
- Judge: claude-opus-5-5, every text judged alone

Conditions:

1. E7 ladder: met when the one-sided 95 % lower bound of Delta_tau(CL - L2) >= 0.10; refuted when its one-sided 95 % upper bound < 0.10.
2. E6 invariance: met when the 90 % intervals of D_rw (Claude certified same-span rewordings) and of D_re (the rerun) both lie within -0.02 to 0.02; refuted when D_rw's 90 % interval lies entirely outside -0.02 to 0.02; undecided when otherwise, including D_re outside the margin (the judge drifts).
3. E9 real errors: met when the one-sided 95 % lower bound of Delta_C(CL - L2) > 0; refuted when its upper bound <= 0; read once condition 1 is met (else a scope check).

Positive control (E5): the oracle checklist's one-sided 95 % lower bound of tau_x must reach 0.10, else no ladder comparison is read (leaf L3)

Fixed readings beside C1 (never deciding):

- arbitrable vs other edits: when the others' upper bound lies below 0.10 the conclusion is scoped to errors the reference can arbitrate
- per edit kind; the checklist-targeted ladder v3 (an upper bound)
- BGE comparator, and the published abstract as reference: the conclusion names the comparator / the reference when the condition fails against it
- Sonnet 5.5 and Haiku 5.5 on the judge subset, GPT / Gemini judges when keys exist: the conclusion names Opus when the condition fails with another judge
- ideate's Claude-written reports added (stage 3)
- L4, L3 and L5 on the same versions: when L5 meets the condition with a higher Delta_tau than CL, the conclusion says a holistic judge followed the damage at least as well
- ties split half; E9 on deterministic labels only and without reviews the memorisation probe flags

## Other tests

- C2 (H2, E8): Delta_tau(L3 - L2) on the same real-mix ladders: supported when its lower bound >= 0.10, refuted when its upper bound < 0.10
- C5 (H5, E10): AUC(L4 PICO slots) - AUC(L2) over 30 held-out CLEF TAR topics: supported when its lower bound >= 0.05, refuted when its upper bound < 0.05

## Estimates (no test)

C4 (H and M per layer on the same items; concordant / discordant / unclear by the rule fixed in gen_6 step8), C6 (search and planning ladders, gates, survey arm), C7 (the ten models as checklist and L5 judges, the 4 x 4 self-preference matrix, the checklist-vs-L5 own-family gap, noise, memorisation), C9 (ten generators against ground truth), C10 (the fluency 2 x 2): precision targets and readings as in gen_6/step8_hypothesis.md, never tested

## Branch rule

- B4: E5's lower bound < 0.10
- B3: not B4 and C1 not supported (refuted or undecided)
- B1: C1 supported and concordant (E11's rule, D-hm): the score first by tau_x on the real-mix ladder is first by agreement with human-made answers (H), and no pair of scores is ordered oppositely with both 90 % intervals clear
- B2: C1 supported and not concordant
- H: within-review pair AUC against the annotated effect direction on unperturbed held-out reports

## Dev gate (g-devgate, registered EV1)

Dev (14 reviews, 1,003 texts): Delta_tau(CL - L2) 0.169 [0.143, 0.199] (90 %); D_rw 0.008, D_re 0.005; item agreement 0.965; oracle index 0.36. Every reading fixed in advance passed; the supported branch is reachable, its point estimate near the 0.15 the rule needs. No rule was changed by the gate.

## Staging

- At the freeze: Claude only: every score that decides C1, C2, C5 or the branch is computed by the Claude models of `models`; E6 on the Claude (Opus) writer
- Later: GPT and Gemini, when their keys exist: judges per D-judge-layers and rewriters per D-writer2, with the same frozen prompts, batches, thresholds and code. Reported beside the Claude scores; they never decide C1, C2, C5 or the branch.

## Added by the venue criteria (readiness gaps)

- [RG8] E14 widened (no new experiment, no hypothesis): item publication dates per split from E0's data/freeze/item_dates.csv and the main contrasts on items published after each model's stated training cutoff where any exist; required by the venue criteria (S1 §05 row 10)

Code: 18 files hashed; git hash: not yet committed.
