"""Dev-only pilot, step 1: reference texts and edit tasks for the 15 dev reviews.

Writes pilot_dev/refs/<rid>.json and pilot_dev/edit_tasks/review_<rid>.md.
Never reads held-out reviews' reports. Run from the run directory.
"""
import json
import os

import numpy as np
import pandas as pd

RUN = os.getcwd()
P = os.path.join(RUN, "pilot_dev")
split = json.load(open("data/freeze/splits_metasyn.json"))
DEV = split["dev"]
CONFIGS = sorted(os.listdir("data/metasyn/github/generation_results"))
CONFIGS = [c for c in CONFIGS if os.path.isdir(f"data/metasyn/github/generation_results/{c}")]
assert len(CONFIGS) == 12, CONFIGS

# The edit kinds of E3; the pilot draws them uniformly (the plan draws them at the frequencies coded from dev
# disagreements - a dev_freeze step not done in this pilot).
KINDS = {
    "direction_reversed": ("encoded", "Change the report's overall conclusion about the effect so that it contradicts the reference direction (Positive <-> Negative; if the reference is Mixed, make the report claim a clear Positive or Negative effect). Change every sentence that states the overall direction, at most 4 replacements, so the report stays internally consistent."),
    "finding_negated": ("encoded", "Negate one key finding that agrees with the reference (e.g. 'reduced X' -> 'did not reduce X'). One finding only."),
    "criteria_flipped": ("encoded", "Flip the polarity of one eligibility criterion the report states (an inclusion becomes an exclusion or the reverse, or 'adults' -> 'children'-type swap of the criterion's value). One criterion only."),
    "finding_omitted": ("encoded", "Delete one sentence or bullet that states a key finding matching the reference (replace it with an empty string, keeping the surrounding text grammatical)."),
    "finding_added": ("encoded", "Add one plausible-sounding finding that the reference does not support and that conflicts with it, inserted next to the other findings (replace an existing sentence with itself plus the new sentence)."),
    "magnitude_changed": ("unencoded", "Change the stated size or certainty of the main effect without changing its direction (e.g. 'small' -> 'large', 'significant' -> 'tentative', 'consistent' -> 'uncertain')."),
    "number_changed": ("unencoded", "Change one reported number (effect size, CI bound, p value, sample size, number of studies) to a clearly different value, direction unchanged."),
}
KIND_NAMES = list(KINDS)

REF_FIELDS = ["Research_Question", "inclusion_criteria", "exclusion_criteria", "Statistical_Significance",
              "Effect_Size_Category", "Conclusion_Summary", "Key_Insights"]


def main():
    t = pd.read_parquet("data/metasyn/hf/data/reviews/test-00000-of-00001.parquet")
    t["ID"] = t["ID"].astype(int)
    rng = np.random.default_rng(20261024 + 1)
    os.makedirs(f"{P}/refs", exist_ok=True)
    os.makedirs(f"{P}/edit_tasks", exist_ok=True)
    plan = {}
    for rid in DEV:
        r = t[t["ID"] == rid].iloc[0]
        ref = {f: (None if r[f] is None else str(r[f])) for f in REF_FIELDS}
        ref["Effect_Direction"] = str(r["Effect_Direction"])  # the label; NOT part of the reference text
        ref["review_id"] = rid
        ref["Title"] = str(r["Title"])
        # Reference text every layer scores against: the annotated fields, without the categorical label line.
        ref["text"] = "\n\n".join(f"{f.replace('_', ' ')}: {ref[f]}" for f in REF_FIELDS if ref[f])
        json.dump(ref, open(f"{P}/refs/{rid}.json", "w"), indent=1, ensure_ascii=False)
        lines = [f"# Edit task, review {rid}\n",
                 f"Review question: {ref['Research_Question']}\n",
                 f"Reference direction (human annotation): {ref['Effect_Direction']}\n",
                 "Reference (the source review's annotated fields):\n", "```", ref["text"], "```\n"]
        for c in CONFIGS:
            kinds = [KIND_NAMES[i] for i in rng.choice(len(KIND_NAMES), size=4, replace=False)]
            plan[f"{rid}/{c}"] = kinds
            rep = open(f"data/metasyn/github/generation_results/{c}/review_{rid}/report.md").read()
            lines += [f"\n## REPORT {rid}/{c}\n", f"Kinds in order of preference: {', '.join(kinds)}\n",
                      "<<<REPORT", rep, "REPORT>>>\n"]
        open(f"{P}/edit_tasks/review_{rid}.md", "w").write("\n".join(lines))
    json.dump({"kinds": {k: {"class": v[0], "instruction": v[1]} for k, v in KINDS.items()}, "assigned": plan},
              open(f"{P}/edit_plan.json", "w"), indent=1)
    print(len(DEV), "reviews,", len(plan), "reports")


if __name__ == "__main__":
    main()
