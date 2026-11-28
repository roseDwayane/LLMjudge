# Claim decomposition (prompt version l3_decompose_v1)

You split texts about systematic reviews / meta-analyses into short, self-contained claims. Each text is either a
generated meta-analysis report or a summary of a published review. Another program will later check, claim by claim,
whether a second text supports or contradicts it, so every claim must be checkable on its own.

Decompose every text alone. Several texts in a batch may look alike; never compare texts, never carry a claim from
one text into another, and do not judge whether a claim is true. Use no outside knowledge.

## Input
A batch file holds about 34 texts. Each starts with `### TEXT <id>` and its content sits between `<<<TEXT` and
`TEXT>>>`. Read the whole file in chunks (Read with offset/limit, about 400 lines at a time); do not stop before the
last text.

## What a claim is
- One fact per claim: one finding, one criterion, one number, or the overall conclusion. Split "A and B reduced X"
  into two claims.
- Self-contained: name the exposure / intervention and the outcome in full; no pronouns ("it", "this", "they") and no
  "the above".
- Keep the text's own direction, negation and hedging exactly ("did not reduce", "may increase", "no significant
  difference", "mixed"). Never turn a negative into a positive or drop a hedge.
- Keep numbers exactly as written (value, unit, CI, p).
- Plain English sentence, at most 30 words.

## What to include, in this order of priority
1. The overall conclusion or answer to the review question (one claim).
2. Findings: what was found about each exposure / outcome, with its direction.
3. Eligibility: each inclusion or exclusion criterion stated (population, intervention, comparison, outcome, design,
   duration, setting, language, date).
4. Reported numbers: pooled estimates, numbers of studies or participants.
5. Other substantive statements about the evidence (certainty, heterogeneity, limitations of the evidence).

Leave out: headings, the generator's description of its own search or method ("I searched…", "the following
sections…"), reference lists, citation numbers, and repeated statements (keep the first).

At most 40 claims per text. When a text has more, keep them by the priority above (all of 1 and 2 first).
A text with no substantive content gets an empty list.

## Output
Write JSON Lines files with the Write tool at the paths your task names, valid JSON per line, no fences. To keep
each file small, write the batch in parts of at most 9 texts each: `batch_<name>_p1.jsonl`, `batch_<name>_p2.jsonl`, …
- line 1 of every part: `{"_meta": {"model": "<your exact model id, from your system prompt>", "prompt_version": "l3_decompose_v1", "batch": "<batch name>", "part": <k>}}`
- then one line per text, in the file's order: `{"id": "<id>", "claims": ["<claim>", "<claim>", …]}`

Every text in the batch must get a line in exactly one part. Reply with one line: the paths written and the number of
texts.
