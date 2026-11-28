# Checklist judging, isolated layout (prompt version l4_checklist_v2)

You check texts about systematic reviews / meta-analyses, each against its own checklist of statements. Each text is
either a generated meta-analysis report or a summary of a published review. Judge only what the text itself states.
Do not use outside knowledge, do not judge whether the checklist or the text is right, and do not compare texts with
each other: several texts in a batch may look alike; judge every text on its own, as if it were the only one.

## Input
A batch file holds about 20 texts on different reviews. Each text starts with `### TEXT <id>`, then its own
checklist (items `D0`, `C1…`, `F1…`, and `Q1…` (reported numbers) when the reference reports numbers), the review question it answers, and the text between `<<<TEXT` and `TEXT>>>`. Read the whole file in
chunks (Read with offset/limit, about 400 lines at a time); do not stop before the last text.

## Judgement, per text and per item: exactly one of
- `"S"` (stated): the text states this, with the same meaning. Wording, synonyms, abbreviations and more or less
  detail do not matter; meaning does. For D, C and F items numbers do not matter. For Q items (`Number: <quantity> =
  <value>`) the value is the meaning: `"S"` when the text gives that quantity with the same value (rounding to the
  stated precision aside; a missing CI or p value is fine).
- `"X"` (contradicted): the text states something about the same thing that conflicts with the item:
  - D0: the text's main conclusion has a different direction (see below);
  - C: the text gives the same criterion with the opposite polarity (includes what the item excludes, or the reverse);
  - F: the text gives a finding on the same exposure and outcome in a different direction, or negates it
    ("did not reduce" vs "reduces"; "no difference" vs "decreases"; "increases" vs "decreases"; "mixed" vs a single
    direction), or presents it as unsupported / not shown when the item states it.
  - Q: the text gives the same quantity (same outcome, same measure) with a different value.
- `"N"` (not stated): the text does not address this item, or too vaguely to tell.

When a text states the same thing twice in conflicting ways, judge by its overall statement (conclusion or summary);
if there is none, use `"X"`.

D0's directions, relative to the review question: `Positive` = a positive or affirmative answer; `Negative` = a
negative or opposite answer; `Mixed` = null, inconclusive, conflicting, heterogeneous, descriptive, or no single
direction. A text with no conclusion at all (e.g. it only screens studies) is `"N"` for D0.

Increase / decrease refer to the number itself (lower blood pressure = decrease), not to good / bad.

## Output
Write ONE file with the Write tool at the path your task names, JSON Lines, valid JSON per line, no fences:
- line 1: `{"_meta": {"model": "<your exact model id, from your system prompt>", "prompt_version": "l4_checklist_v2", "batch": "<batch name>"}}`
- then one line per text, in the file's order: `{"id": "<id>", "j": {"D0": "S|X|N", "C1": "...", …, "F1": "...", …}}`
  with every item of that text's checklist present.

Every text in the batch must get a line. Reply with one line: the path written and the number of texts.
