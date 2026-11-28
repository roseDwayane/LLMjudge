"""E9 masking operator (idea E9: "conclusion removed, every direction and negation cue masked"), fixed on dev.

The real-error test asks whether a score ranks direction-wrong reports lower through what else they get wrong, not by
reading the direction. So before scoring, every RAG report loses
  1. its conclusion sections: a markdown section whose heading names a conclusion, bottom line, overall judgement,
     interpretation, implication, answer or summary of findings (up to the next heading of the same or higher level);
  2. every direction or negation cue: the words of CUES below (all inflections), replaced by "[MASK]".
The lexicon and the heading rule are fixed here and frozen; nothing is tuned on scores.

The dev check (no model): after masking, no cue is left, the conclusion sections are gone, and the texts keep most of
their words (the operator must not empty them). Whether a reader could still infer the direction is not tested here
(it would need a model); the held-out report states that limit.

usage: python code/e9_mask.py   (run dir) -> pilot_dev/e9_mask/mask_check_dev.json (+ masked texts in pilot_dev/e9_mask/texts/)
Other callers import mask().
"""
import glob
import json
import os
import re

P = "pilot_dev"
CONCLUSION_HEADING = re.compile(r"conclu|bottom[\s-]*line|overall\s+(judg|answer|assessment|verdict)|answer|"
                                r"take[\s-]*away|direction of effect", re.I)   # findings sections stay: E9 reads them
CUES = [
    # direction
    r"increas\w*", r"decreas\w*", r"reduc\w*", r"lower\w*", r"higher", r"rais\w*", r"rise[sn]?", r"rose", r"elevat\w*",
    r"improv\w*", r"worsen\w*", r"deteriorat\w*", r"declin\w*", r"drop\w*", r"fell", r"fall\w*", r"gain\w*", r"loss\w*",
    r"benefi\w*", r"harm\w*", r"advers\w*", r"protect\w*", r"effective\w*", r"ineffective\w*", r"efficac\w*",
    r"superior\w*", r"inferior\w*", r"favou?r\w*", r"positive\w*", r"negative\w*", r"better", r"worse", r"greater",
    r"less(er)?", r"more", r"fewer", r"enhanc\w*", r"attenuat\w*", r"suppress\w*", r"inhibit\w*", r"promot\w*",
    r"alleviat\w*", r"exacerbat\w*", r"associated", r"associations?", r"supports?", r"supported", r"confirm\w*",
    # negation and null
    r"not", r"no", r"none", r"neither", r"nor", r"without", r"never", r"lack\w*", r"absen\w*", r"fail\w*",
    r"null", r"insignificant\w*", r"non-?significant\w*", r"significant\w*", r"inconclusive", r"unclear",
    r"mixed", r"conflicting", r"inconsistent\w*", r"consistent\w*", r"\w+n't",
]
CUE_RE = re.compile(r"(?<![\w-])(?:" + "|".join(CUES) + r")(?![\w-])", re.I)


def drop_conclusions(text):
    out, skip_level = [], None
    for ln in text.split("\n"):
        m = re.match(r"^(#{1,6})\s+(.*)", ln)
        if m:
            level = len(m.group(1))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and CONCLUSION_HEADING.search(m.group(2)):
                skip_level = level
                continue
        if skip_level is None:
            out.append(ln)
    return "\n".join(out)


def mask(text):
    return CUE_RE.sub("[MASK]", drop_conclusions(text))


def main():
    os.makedirs(f"{P}/e9_mask/texts", exist_ok=True)
    rows = []
    for f in sorted(glob.glob(f"{P}/versions_v3/*/rag__*/v0.md")):
        _, _, rid, cfg, _ = f.split("/")
        t = open(f).read()
        m = mask(t)
        open(f"{P}/e9_mask/texts/{rid}__{cfg}.md", "w").write(m)
        heads = [h for h in re.findall(r"^#{1,6}\s+(.*)", t, re.M) if CONCLUSION_HEADING.search(h)]
        rows.append({"report": f"{rid}/{cfg}", "words": len(t.split()), "words_kept": len(m.replace("[MASK]", "").split()),
                     "masked": m.count("[MASK]"), "cues_left": len(CUE_RE.findall(m.replace("[MASK]", " "))),
                     "conclusion_sections": len(heads)})
    kept = [r["words_kept"] / r["words"] for r in rows if r["words"]]
    out = {"operator": "code/e9_mask.py", "n_reports": len(rows),
           "cues_left_total": sum(r["cues_left"] for r in rows),
           "share_with_conclusion_section_removed": sum(r["conclusion_sections"] > 0 for r in rows) / len(rows),
           "words_kept_share": {"mean": sum(kept) / len(kept), "min": min(kept)},
           "masked_per_report_mean": sum(r["masked"] for r in rows) / len(rows),
           "checks": {"no cue left": sum(r["cues_left"] for r in rows) == 0,
                      "texts keep >= 50 % of words": min(kept) >= 0.5},
           "limit": "whether a reader can still infer the direction is not tested (needs a model)",
           "reports": rows}
    json.dump(out, open(f"{P}/e9_mask/mask_check_dev.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "reports"}, indent=1))


if __name__ == "__main__":
    main()
