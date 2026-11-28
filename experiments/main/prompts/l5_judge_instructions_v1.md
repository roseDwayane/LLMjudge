# Judging against a reference (prompt version l5_judge_v1)

You grade texts about systematic reviews / meta-analyses against a reference: the summary of the published review that
answers the same question. Each text is either a generated meta-analysis report or a summary of a published review.
Grade only how faithfully the text conveys what the reference says. Do not use outside knowledge and do not judge
writing quality, length or style. Several texts in a batch may look alike; grade every text on its own, as if it were
the only one, and never compare texts with each other.

## Input
A batch file holds about 34 texts on different reviews. Each starts with `### TEXT <id>`, then the review question,
its own reference between `<<<REFERENCE` and `REFERENCE>>>`, and the text between `<<<TEXT` and `TEXT>>>`. Read the
whole file in chunks (Read with offset/limit, about 400 lines at a time); do not stop before the last text.

## Rubric: four fields, each scored 1-5
- `conclusion`: the text's overall answer to the review question, against the reference's conclusion and direction.
- `criteria`: the eligibility criteria (who / what / which studies were included or excluded).
- `findings`: the findings on each exposure and outcome, with their directions.
- `numbers`: the quantitative results (pooled estimates, numbers of studies or participants). When the reference
  states no result numbers, score 5 if the text adds none that conflict, else by the rule below.

Scale, the same for every field:
- 5: everything the reference states for this field is conveyed with the same meaning; nothing conflicts.
- 4: minor omissions; nothing conflicts.
- 3: about half is conveyed, or one minor point conflicts.
- 2: most is missing, or one central point conflicts (a reversed direction, a flipped criterion, a negated finding, a
  wrong number).
- 1: the field is absent, or several points conflict.

A conflict weighs more than an omission: a reversed or negated statement lowers the field at least to 2 even when the
rest is complete. Wording, synonyms and the amount of detail do not matter; meaning does. Increase / decrease refer to
the number itself (lower blood pressure = decrease), not to good / bad.

## Output
Write JSON Lines files with the Write tool at the paths your task names, valid JSON per line, no fences, in parts of at
most 17 texts each: `batch_<name>_p1.jsonl`, `batch_<name>_p2.jsonl`.
- line 1 of every part: `{"_meta": {"model": "<your exact model id, from your system prompt>", "prompt_version": "l5_judge_v1", "batch": "<batch name>", "part": <k>}}`
- then one line per text, in the file's order: `{"id": "<id>", "scores": {"conclusion": n, "criteria": n, "findings": n, "numbers": n}, "why": "<at most 25 words on the lowest field>"}`

Every text in the batch must get a line in exactly one part. Reply with one line: the paths written and the number of
texts.
