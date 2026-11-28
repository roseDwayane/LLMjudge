"""Final data figures of the reference-checklist study (plot stage, Claude Code edition) - round 2, 2026-11-19.

Eight judges are drawn together in every figure (the person's decisions of 2026-11-19, core handoff rev 82):
three commercial (Claude Opus, GPT-6 Astra, Gemini 4 Argon) and five open-weight (Gemma 4 e4b / 12b / 31b,
Qwen 3.5 9b, Qwen 3.8 27b). ONE encoding of the judges, the same in every figure: a marker and a colour per
judge, commercial judges filled (three blues, Opus the darkest), open-weight judges hollow (Gemma vermillion, Qwen
green) on a light grey ground, always in the same left-to-right (or top-to-bottom) order. The format - reference
checklist (L4) or holistic score (L5) - is never a colour: it is the row or the cell, named in words.

Data (read only; nothing is typed in, every plotted value is read from these files):
  heldout/posthoc/layer_h.json      EV28: H1/H2 matched excess (first error against the rewording of the same
                                    passage) and pooled excess with the 0.05 margin, H5 standardised effect, H8 the
                                    pre-specified rule per judge, H9 real-error pairs on the reduced fields
  heldout/posthoc/layer_e.json, layer_e_open.json   EV20 / EV24: concordance gain per error type, per judge
  heldout/levels_table.json         EV7: score change by ladder level, 90% review-level interval per level
  heldout/invariance_table.json     EV8: signed shifts under rewording / second run, item marks changed
  heldout/agreement_table.json      EV9: real-error pair shares of the scores no judge reads, answer keys
  heldout/results_c1[_<judge>].json, heldout/l35/results_l5_<judge>.json, results_l3_opus.json   concordances
No experiment_data.npy exists in this run (the experiments were not run by a tree search).
Words: "pre-specified" (never preregistered), error "type", "scores" (not layers), "test reviews", labels from the
names table of core/handoff/plot.json; no private codes (D0, F, Q, C are spelled out).
Run from the run dir: PY auto_plot_aggregator.py [--only F2,F5] [--check-determinism]
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import plot_style as ps
import plot_panels as pp

VS = ps.apply_venue_style("criteria/criteria.json")   # no criteria.json: core/structure.json -> the arXiv page, 165.1 mm, floor 7 pt

# ----------------------------------------------------------------------------------------------------------- data
H = json.load(open("heldout/posthoc/layer_h.json"))
LT = json.load(open("heldout/levels_table.json"))
IT = json.load(open("heldout/invariance_table.json"))
AT = json.load(open("heldout/agreement_table.json"))
LE = {**json.load(open("heldout/posthoc/layer_e.json"))["judges"], **json.load(open("heldout/posthoc/layer_e_open.json"))["judges"]}
R3 = json.load(open("heldout/l35/results_l3_opus.json"))

# the eight judges, in the order they are drawn everywhere: commercial, then open-weight by family and size
JUDGES = [("opus", "Claude Opus", "commercial"), ("astra", "GPT-6 Astra", "commercial"), ("argon", "Gemini 4 Argon", "commercial"),
          ("gemma4_e4b", "Gemma 4 e4b", "open"), ("gemma4_12b", "Gemma 4 12b", "open"), ("gemma4_31b", "Gemma 4 31b", "open"),
          ("qwen35_9b", "Qwen 3.5 9b", "open"), ("qwen38_27b", "Qwen 3.8 27b", "open")]
JK = [j for j, _, _ in JUDGES]
JNAME = {j: n for j, n, _ in JUDGES}
assert set(JK) == set(H["judges"]), "the judges of layer_h.json are not the eight drawn here"
RJ = {j: json.load(open("heldout/results_c1.json" if j == "opus" else f"heldout/results_c1_{j}.json")) for j in JK}
R5J = {j: json.load(open(f"heldout/l35/results_l5_{j}.json")) for j in JK}

# names (core/handoff/plot.json names table)
CL, HO = "reference checklist (L4)", "holistic score (L5)"
L1, BGE, L2, L3 = "word overlap (L1, ROUGE-L)", "BGE cosine (L2)", "embedding similarity (L2, SPECTER2)", "claim level entailment (L3, Opus)"
NOJ = [(L1, "L1_rougeL"), (BGE, "L2_bge_cos"), (L2, "L2_specter_tokF1"), (L3, "L3_nli_opus")]   # scores no judge marks
NOJ_SHORT = {L1: "word overlap (ROUGE-L)", BGE: "BGE cosine", L2: "embedding similarity (SPECTER2)", L3: "claim level entailment (Opus)"}
RW, RE = "same-span rewording", "second judging run"
LEVELS = ["v0", "v1", "v2", "v3"]
LEVEL_LABELS = ["original\nreport", "one\nedit", "two\nedits", "three\nedits"]
TYPE = {"direction_reversed": "reversed\nconclusion", "criteria_flipped": "flipped\ncriterion", "finding_negated": "negated\nfinding",
        "finding_added": "added\nfinding", "magnitude_changed": "changed\nmagnitude", "number_changed": "changed\nnumber",
        "finding_omitted": "omitted\nfinding"}
H2 = H["H2_margin_reading"]
MARGIN = H2["margin"]
# error types from the largest to the smallest matched excess (mean over the eight judges and the two formats)
TYPES = sorted(TYPE, key=lambda t: -np.mean([H2["cells"][f"{w}/{j}"][t]["matched"]["diff"] for w in ("L4", "L5") for j in JK]))

# ONE style table. Judges: commercial = the three blues of the earlier figures (Opus, whose checklist marks decide
# the claim, the darkest), filled; open-weight = hollow markers, Gemma vermillion, Qwen green. The scores no judge
# marks are greys with markers no judge uses. Second channel everywhere: the marker (and filled / hollow).
_BLUES = ps.ramp(4)[1:]                       # light -> dark; Opus = PALETTE["blue_main"]
_VERM, _GREEN = ps.CATEGORICAL[1], ps.CATEGORICAL[3]
STYLE = pp.series_styles({
    "Claude Opus": {"color": _BLUES[2], "marker": "o", "linestyle": "-", "hatch": ""},
    "GPT-6 Astra": {"color": _BLUES[1], "marker": "s", "linestyle": "-", "hatch": ""},
    "Gemini 4 Argon": {"color": _BLUES[0], "marker": "^", "linestyle": "-", "hatch": ""},
    "Gemma 4 e4b": {"color": _VERM, "marker": "v", "linestyle": "--", "hatch": ""},
    "Gemma 4 12b": {"color": _VERM, "marker": "D", "linestyle": "--", "hatch": ""},
    "Gemma 4 31b": {"color": _VERM, "marker": "p", "linestyle": "--", "hatch": ""},
    "Qwen 3.5 9b": {"color": _GREEN, "marker": "<", "linestyle": "--", "hatch": ""},
    "Qwen 3.8 27b": {"color": _GREEN, "marker": ">", "linestyle": "--", "hatch": ""},
    L1: {"color": ps.PALETTE["grey_mid"], "marker": "P", "linestyle": "-.", "hatch": ""},
    BGE: {"color": ps.PALETTE["grey_dark"], "marker": "X", "linestyle": ":", "hatch": ""},
    L2: {"color": ps.PALETTE["neutral"], "marker": "*", "linestyle": (0, (5, 1)), "hatch": ""},
    L3: {"color": "#000000", "marker": "d", "linestyle": (0, (1, 1)), "hatch": ""},
})
HOLLOW = {n for _, n, g in JUDGES if g == "open"}
SHADE = "#EFEFEF"                             # the ground behind the open-weight judges (a pure grey)
GREY, DARK = ps.PALETTE["grey_mid"], ps.PALETTE["grey_dark"]
FS = float(plt.rcParams["font.size"])         # 8 pt
SMALL = FS - 1                                # 7 pt = the floor of core/structure.json; nothing is drawn smaller
JX = dict(zip(JK, [0.0, 1.0, 2.0, 3.7, 4.7, 5.7, 6.9, 7.9]))    # a judge's place inside a group: commercial | Gemma | Qwen
PITCH = 10.0                                  # distance between two groups of eight


def mkw(name, ms=4.2):
    """Marker keywords of a series: filled with a thin black edge, or hollow (open-weight judges)."""
    st = STYLE[name]
    if name in HOLLOW:
        return {"marker": st["marker"], "mfc": "white", "mec": st["color"], "mew": 0.9, "ms": ms}
    return {"marker": st["marker"], "mfc": st["color"], "mec": "black", "mew": 0.4, "ms": ms + (1.6 if st["marker"] == "*" else 0)}


def stroke(name):
    c = STYLE[name]["color"]
    return GREY if c == ps.PALETTE["neutral"] else c    # a 1 pt line in the light neutral grey cannot be seen on white


def mark(ax, name, pos, est, lo=None, hi=None, *, horizontal=False, ms=4.2, z=3, lw=1.0):
    """One estimate with its interval as ONE Line2D (interval + marker), vertical by default."""
    lo, hi = (est if v is None else v for v in (lo, hi))
    a, b = [pos, pos, pos], [lo, est, hi]
    x, y = (b, a) if horizontal else (a, b)
    return ax.plot(x, y, color=stroke(name), lw=lw, ls="-", solid_capstyle="butt", markevery=[1], zorder=z, **mkw(name, ms))[0]


def stat(d, key="mean"):
    return d[key], d.get("lo"), d.get("hi")


def judge_groups(ax, labels, get, *, check=None, refs=(), nojudge=None, ms=4.2):
    """Groups along x (one per label), the eight judges inside each group in the fixed order, the open-weight
    judges on a grey ground. get(g, judge key) -> (estimate, lo, hi). check(g, judge key) -> a value drawn as a
    short grey dash behind the mark (the pooled excess). refs = [(y, line style, width)]. nojudge = {group index:
    [(series name, (est, lo, hi)), ...]}: a group of scores no judge marks, in place of the eight judges."""
    nojudge = nojudge or {}
    for g in range(len(labels)):
        x0 = g * PITCH
        if g:
            ax.axvline(x0 - 1.05, color=ps.PALETTE["neutral"], lw=0.6, zorder=0.5)
        if g in nojudge:
            n = len(nojudge[g])
            for k, (name, (e, lo, hi)) in enumerate(nojudge[g]):
                mark(ax, name, x0 + (k + 0.5) * 7.9 / n, e, lo, hi, ms=ms + 0.4)
            continue
        ax.axvspan(x0 + JX[JK[3]] - 0.55, x0 + JX[JK[-1]] + 0.55, color=SHADE, lw=0, zorder=0)
        for j in JK:
            e, lo, hi = get(g, j)
            if check is not None:
                c = check(g, j)
                ax.plot([x0 + JX[j] - 0.42, x0 + JX[j] + 0.42], [c, c], color=GREY, lw=1.3, solid_capstyle="butt", zorder=2.5)
            mark(ax, JNAME[j], x0 + JX[j], e, lo, hi, ms=ms)
    for y, ls, lw in refs:
        ax.axhline(y, color="black" if ls == "-" else DARK, lw=lw, ls=ls, zorder=1)
    ax.set_xlim(-1.05, (len(labels) - 1) * PITCH + 8.95)
    ax.set_xticks([g * PITCH + 3.95 for g in range(len(labels))], labels)
    ax.tick_params(axis="x", length=0)
    ps.style_axes(ax)


def legend_strip(fig, ax, row_mm, nojudge=False):
    """The one legend of the judges, the same in every figure: a line for the commercial judges, a line for the
    open-weight judges, and (when the figure draws them) a line for the scores no judge marks. ax = the spacer
    row that keeps the room; the lines are placed in figure coordinates over the full width of the figure."""
    ax.axis("off")
    h = lambda n, lab=None: Line2D([], [], color=stroke(n), lw=1.0, ls="-", label=lab or n, **mkw(n, 4.6))
    rows = [("commercial judges", [h(n) for _, n, g in JUDGES if g == "commercial"]),
            ("open-weight judges", [Patch(facecolor=SHADE, edgecolor="none", label="(grey ground)")] + [h(n) for _, n, g in JUDGES if g == "open"])]
    if nojudge:
        rows.append(("no judge", [h(n, NOJ_SHORT[n]) for n, _ in NOJ]))
    W, Hh = fig.get_size_inches() * 25.4
    for i, (head, handles) in enumerate(rows):
        y = 1.0 - (1.2 + (i + 0.5) * (row_mm - 2.4) / len(rows)) / Hh
        fig.text(1.2 / W, y, head, ha="left", va="center", fontsize=SMALL, fontweight="bold")
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(26.5 / W, y), bbox_transform=fig.transFigure, ncol=len(handles),
                   frameon=False, fontsize=SMALL, handlelength=1.5, handletextpad=0.35, columnspacing=1.1, borderaxespad=0.0, borderpad=0.0)


def mm(v):
    return v / 25.4


def title(ax, s):
    ax.set_title(s, loc="left", fontsize=SMALL, pad=3)


def type_labels(counts=None, unit=""):
    return [TYPE[t] + (f"\n({counts[t]} {unit})" if counts else "") for t in TYPES]


# ---------------------------------------------------------------------------------------------------------- F2
def fig_F2():
    """Judged scores fall as errors accumulate while similarity scores stay flat, and the response is concentrated
    in two error types. (a) change from the original by ladder level, checklist and holistic score, eight judges,
    with the scores no judge marks; (b) holistic against checklist concordance, one point per judge; (c) concordance
    gain over embedding similarity by error type; (d) THE MAP: matched excess by error type with the 0.05 margin,
    the pooled excess as a grey dash."""
    fig = plt.figure(figsize=(VS["W2"], mm(192)), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=[13.5, 54, 45, 79.5])
    legend_strip(fig, fig.add_subplot(gs[0]), 13.5, nojudge=True)

    top = gs[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, 0.86], wspace=0.04)
    a1 = fig.add_subplot(top[0]); a2 = fig.add_subplot(top[1], sharey=a1); b = fig.add_subplot(top[2])
    x = np.arange(4.0)
    for ax, way, what in ((a1, "L4_checklist", CL), (a2, "L5_holistic", HO)):
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        for name, key in NOJ:
            r = LT["rows"][key]
            ax.plot(x, [r["change_in_sd_v0"][lv] for lv in LEVELS], color=stroke(name), ls=STYLE[name]["linestyle"], lw=1.1,
                    zorder=2, **mkw(name, 3.6))
        for i, j in enumerate(JK):
            r = LT["rows"][f"{way}_{j}"]
            xx = x + (i - 3.5) * 0.045 * (x > 0)                 # the judges side by side at each level, so the intervals can be read
            m = np.array([r["change_in_sd_v0"][lv] for lv in LEVELS])
            lo = np.array([r["change_in_sd_v0_lo"][lv] for lv in LEVELS]); hi = np.array([r["change_in_sd_v0_hi"][lv] for lv in LEVELS])
            ax.vlines(xx[1:], lo[1:], hi[1:], color=stroke(JNAME[j]), lw=0.8, zorder=2.5)
            ax.plot(xx, m, color=stroke(JNAME[j]), ls=STYLE[JNAME[j]]["linestyle"], lw=1.1, zorder=3, **mkw(JNAME[j], 3.8))
        ax.set_xticks(x, LEVEL_LABELS)
        ax.set_xlim(-0.25, 3.35)
        ps.style_axes(ax)
        title(ax, what)
    a1.set_ylabel("score change from the original\n(SD of the original report scores)")
    a1.set_yticks([0, -0.25, -0.5, -0.75])
    a2.tick_params(labelleft=False)

    b.plot([0, 1], [0, 1], color=DARK, lw=0.9, ls=":", zorder=1)
    for j in JK:
        cx, cy = RJ[j]["E7_ladder"]["tau_x_CL"], R5J[j]["E7_reading"]["tau_x"]
        b.plot([cx["lo"], cx["hi"], np.nan, cx["mean"], cx["mean"], cx["mean"]], [cy["mean"], cy["mean"], np.nan, cy["lo"], cy["mean"], cy["hi"]],
               color=stroke(JNAME[j]), lw=1.0, solid_capstyle="butt", markevery=[4], zorder=3, **mkw(JNAME[j], 4.6))
    b.set_xlim(0.05, 0.40); b.set_ylim(0.05, 0.40); b.set_box_aspect(1)
    b.set_xticks([0.1, 0.2, 0.3, 0.4]); b.set_yticks([0.1, 0.2, 0.3, 0.4])
    ps.style_axes(b)
    b.set_xlabel("checklist concordance with\nthe number of injected errors\n"
                 f"(mean of {RJ['opus']['E7_ladder']['tau_x_CL']['n']} test reviews;\ndotted: equal)")
    b.set_ylabel("holistic score concordance")

    # (c) concordance gain over embedding similarity by error type
    cg = gs[2].subgridspec(2, 1, hspace=0.06)
    c1 = fig.add_subplot(cg[0]); c2 = fig.add_subplot(cg[1], sharex=c1, sharey=c1)
    rev = {t: LE["opus"]["E2_per_edit_kind"][t]["reviews"] for t in TYPES}
    for ax, key in ((c1, "L4_gain_vs_L2"), (c2, "L5_gain_vs_L2")):
        judge_groups(ax, [TYPE[t].replace("\n", " ") + f"\n({rev[t]} reviews)" for t in TYPES], lambda g, j: stat(LE[j]["E2_per_edit_kind"][TYPES[g]][key]),
                     refs=[(0.0, "-", 0.6)], ms=3.8)
    c1.tick_params(labelbottom=False)
    c1.set_ylabel("checklist"); c2.set_ylabel("holistic")
    title(c1, "concordance gain over embedding similarity by error type (90% intervals)")

    # (d) the map: matched excess by error type, the pooled excess as the check
    dg = gs[3].subgridspec(2, 1, hspace=0.06)
    d1 = fig.add_subplot(dg[0]); d2 = fig.add_subplot(dg[1], sharex=d1, sharey=d1)
    npair = H["matched_pairs_by_type"]
    for ax, way in ((d1, "L4"), (d2, "L5")):
        cell = lambda g, j: H2["cells"][f"{way}/{j}"][TYPES[g]]
        judge_groups(ax, type_labels(npair, "pairs"), lambda g, j: stat(cell(g, j)["matched"], "diff"),
                     check=lambda g, j: cell(g, j)["pooled"]["diff"], refs=[(0.0, "-", 0.6), (MARGIN, (0, (4, 2)), 0.9)])
    d1.tick_params(labelbottom=False)
    d1.set_ylim(-0.5, 1.05); d1.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    d1.set_ylabel("checklist: matched excess"); d2.set_ylabel("holistic: matched excess")
    title(d1, f"matched excess by error type: a report with its first error against the rewording of the same passage, share of the "
              f"{H['matched_pairs']} pairs\nscoring lower minus share scoring higher (90% intervals)")
    d1.legend(handles=[Line2D([], [], color=DARK, lw=0.9, ls=(0, (4, 2)), label=f"margin {MARGIN} (set after the results were seen)"),
                       Line2D([], [], color=GREY, lw=1.3, label="pooled excess (check): fall share at all steps of the type\nminus the fall share of the rewordings")],
              loc="upper right", fontsize=SMALL, handlelength=1.8, borderaxespad=0.2, labelspacing=0.3)
    for ax, letter in zip((a1, b, c1, d1), "abcd"):
        pp.panel_label(ax, letter)
    return fig


# ---------------------------------------------------------------------------------------------------------- F3
def fig_F3():
    """Every score holds still on average, but single texts do not. (a) mean signed shift under the certified
    rewordings and between two judging runs against the pre-specified band, eight judges x two formats and the
    scores no judge marks; (b) standardised effect by error type (layer_h H5, all steps); (c) share of the
    checklist item marks that changed, by item class."""
    rows, band = IT["rows"], IT["margin"]
    fig = plt.figure(figsize=(VS["W2"], mm(178)), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=[13.5, 42, 70, 52.5])
    legend_strip(fig, fig.add_subplot(gs[0]), 13.5, nojudge=True)

    a = fig.add_subplot(gs[1])
    cells = [("L4_checklist", "rewording"), ("L4_checklist", "second_run"), ("L5_holistic", "rewording"), ("L5_holistic", "second_run")]
    nj = [(f"{n}", stat(rows[k]["rewording"]["signed"])) for n, k in NOJ] + [(f"{n}", stat(rows[k]["second_run"]["signed"])) for n, k in NOJ]
    judge_groups(a, [f"checklist:\n{RW}", f"checklist:\n{RE}", f"holistic:\n{RW}", f"holistic:\n{RE}",
                     "no judge: rewording (left four),\nsecond run (right four)"],
                 lambda g, j: stat(rows[f"{cells[g][0]}_{j}"][cells[g][1]]["signed"]),
                 refs=[(0.0, "-", 0.6), (-band, (0, (4, 2)), 0.9), (band, (0, (4, 2)), 0.9)], nojudge={4: nj})
    a.set_ylim(-0.03, 0.03)
    a.set_ylabel("mean signed shift of the\nscore, original − changed")
    title(a, f"mean shift against the pre-specified ±{band} band (dashed); 90% intervals, {IT['reviews']} test reviews; "
             "bare marker = exactly 0 by construction")

    h5 = H["H5_standardised_effect"]["cells"]
    bg = gs[2].subgridspec(2, 1, hspace=0.06)
    b1 = fig.add_subplot(bg[0]); b2 = fig.add_subplot(bg[1], sharex=b1, sharey=b1)
    nstep = H["steps_by_type"]
    for ax, way in ((b1, "L4"), (b2, "L5")):
        judge_groups(ax, type_labels(nstep, "steps"), lambda g, j: stat(h5[f"{way}/{j}"]["all_steps"]["by_type"][TYPES[g]], "effect"),
                     refs=[(0.0, "-", 0.6), (1.0, (0, (4, 2)), 0.9)])
    b1.tick_params(labelbottom=False)
    b1.set_ylabel("checklist:\nstandardised effect"); b2.set_ylabel("holistic:\nstandardised effect")
    title(b1, "standardised effect by error type: mean fall of the score at an error step divided by the SD of its shifts under rewording "
              "(90% intervals)")
    b1.legend(handles=[Line2D([], [], color=DARK, lw=0.9, ls=(0, (4, 2)), label="1 = one SD of the shifts of single texts under rewording")],
              loc="upper right", fontsize=SMALL, handlelength=1.8, borderaxespad=0.2)

    gk = [("D", "conclusion item"), ("F", "finding items"), ("Q", "number items"), ("C", "criterion items"), ("all", "all items")]
    cg = gs[3].subgridspec(2, 1, hspace=0.06)
    c1 = fig.add_subplot(cg[0]); c2 = fig.add_subplot(cg[1], sharex=c1, sharey=c1)
    for ax, cond in ((c1, "items_changed_rewording"), (c2, "items_changed_second_run")):
        judge_groups(ax, [l for _, l in gk], lambda g, j: stat(rows[f"L4_checklist_{j}"][cond][gk[g][0]], "rate"))
    c1.tick_params(labelbottom=False)
    c1.set_ylim(0, None)
    c1.set_ylabel("under\nrewording"); c2.set_ylabel("between two\njudging runs")
    title(c1, "share of a judge's checklist item marks that changed, by item class (90% intervals)")
    for ax, letter in zip((a, b1, c1), "abc"):
        pp.panel_label(ax, letter)
    return fig


# ---------------------------------------------------------------------------------------------------------- F4
def fig_F4():
    """On pairs of real reports the full holistic score ranks the right report higher beyond chance under six of
    the eight judges, and not on the fields that the reduced checklist reads. (a) share of a review's real-error
    pairs in which the right report scores higher: full holistic, reduced holistic, reduced checklist per judge
    (layer_h H9), and the scores no judge marks (agreement_table.json); one half = chance. (b) each checklist
    judge's marks against three answers fixed without that judge."""
    S2 = H["H9_table_material"]["table_S2_real_error_pairs_reduced_holistic"]["rows"]
    fig = plt.figure(figsize=(VS["W2"], mm(126)), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[13.5, 62, 50.5])
    legend_strip(fig, fig.add_subplot(gs[0]), 13.5, nojudge=True)

    a = fig.add_subplot(gs[1])
    keys = ["holistic_all_four_fields", "reduced_holistic_criteria_numbers", "reduced_checklist"]
    nj = [(n, stat(AT["rows"][k]["C"])) for n, k in NOJ]
    n3 = AT["rows"]["L3_nli_opus"]["C"]["n"]
    judge_groups(a, ["full holistic score\n(all four ratings)", "reduced holistic score\n(criteria and numbers\nratings only)",
                     "reduced checklist\n(criterion and number\nitems only)", f"no judge: similarity scores,\nentailment ({n3} reviews)"],
                 lambda g, j: stat(S2[j][keys[g]]["C"]), refs=[(0.5, "-", 0.8)], nojudge={3: nj}, ms=4.6)
    a.set_ylabel("share of a review's real-error pairs\nin which the right report scores higher")
    title(a, f"{AT['pairs']} pairs of real reports in {AT['reviews_with_pairs']} test reviews, the right report by MetaSyn's evaluator; "
             "90% intervals; line: one half")

    b = fig.add_subplot(gs[2])

    def answer(g, j):
        k = AT[f"answer_keys_{j}"]
        if g == 0:
            nk = k["numbers"]["any|absent"]
            return 1 - nk["rate"], 1 - nk["hi"], 1 - nk["lo"]
        return (k["reference_vs_itself_S"], None, None) if g == 1 else (k["direction_vs_evaluator"]["agreement"], None, None)
    judge_groups(b, ["numbers absent from the report\nnot marked stated\n(regex on the report)",
                     "reference judged against itself\nmarked stated\n(annotated fields)",
                     "conclusion item agrees with\nMetaSyn's evaluator\n(another model's label)"], answer, ms=4.6)
    b.set_ylim(0.55, 1.03)
    b.set_ylabel("agreement of a checklist\njudge's marks with the answer")
    title(b, "item level checks of the checklist marks (90% interval where stored)")
    for ax, letter in zip((a, b), "ab"):
        pp.panel_label(ax, letter)
    return fig


# ---------------------------------------------------------------------------------------------------------- F5
def fig_F5():
    """The pre-specified conditions against their thresholds for the eight judges (layer_h H8: the frozen rule read
    on each judge's checklist marks). Only the Opus row decides the claim: it is the top row, in bold, above the
    dashed line; the seven rows below are exploratory. Text is 8 pt or larger: the appendix includes this figure at
    0.92 of the line width, where 8 pt prints at 7.4 pt."""
    h8 = H["H8_registered_rule_per_judge"]
    rw = h8["rows"]
    assert rw["opus"]["decides_the_claim"] and not any(rw[j].get("decides_the_claim") for j in JK[1:])
    T8, L9 = 8.0, 9.0                                   # tick / annotation size, label size
    word = lambda s: s.split(" (")[0]                   # "undecided (scope check: ...)" -> "undecided"
    cells = [   # title, per judge [(stat, lane)], outcome per judge, threshold line, band, xlim, x label
        ("positive control: threshold 0.10", lambda j: [(rw[j]["E5_oracle_tau"], 0)], lambda j: "met" if rw[j]["E5_gate_passes"] else "not met",
         0.10, None, (0.0, 0.56), "concordance with the number of injected errors\nof an oracle that follows them"),
        ("ladder test: threshold 0.10", lambda j: [(rw[j]["E7"]["delta_tau"], 0)], lambda j: word(rw[j]["E7"]["outcome"]),
         0.10, None, (0.0, 0.29), "concordance gain of the checklist\nover embedding similarity"),
        ("rewording test: band ±0.02", lambda j: [(rw[j]["E6"]["D_rw"], -0.17), (rw[j]["E6"]["D_re"], 0.17)], lambda j: word(rw[j]["E6"]["outcome"]),
         0.0, IT["margin"], (-0.03, 0.046), f"mean signed shift of the checklist score,\noriginal − changed (upper: {RW};\nlower, smaller: {RE})"),
        ("real-error test: threshold 0", lambda j: [(rw[j]["E9"]["delta_C"], 0)], lambda j: word(rw[j]["E9"]["outcome"]),
         0.0, None, (-0.15, 0.24), "gain of the checklist over embedding similarity\nin the share of real-error pairs in which\nthe right report scores higher"),
    ]
    fig = plt.figure(figsize=(VS["W2"], mm(136)), layout="constrained")
    gs = fig.add_gridspec(2, 2, wspace=0.05, hspace=0.07)
    axes = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    for k, (ax, (ttl, get, outcome, ref, band, xlim, xlabel)) in enumerate(zip(axes, cells)):
        ax.axhspan(2.5, 7.5, color=SHADE, lw=0, zorder=0)
        for v in ((-band, band) if band else (ref,)):           # the threshold line(s) of the cell
            ax.axvline(v, color="black", lw=0.7, zorder=1)
        for i, j in enumerate(JK):
            for s, lane in get(j):
                mark(ax, JNAME[j], i + lane, s["mean"], s["lo"], s["hi"], horizontal=True, ms=4.8 if lane <= 0 else 3.6, lw=1.1)
            ax.annotate(outcome(j), xy=(1, i), xycoords=ax.get_yaxis_transform(), xytext=(-2, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=T8, fontweight="bold" if i == 0 else "normal")
        ax.axhline(0.5, color=DARK, lw=0.9, ls=(0, (5, 1)), zorder=1.5)       # above: the row that decides; below: exploratory
        ax.set_xlim(*xlim); ax.set_ylim(7.6, -0.6)
        ax.set_yticks(range(8), [JNAME[j] for j in JK] if k % 2 == 0 else [""] * 8)
        if k % 2 == 0:
            ax.get_yticklabels()[0].set_fontweight("bold")
        ax.tick_params(axis="y", length=0, labelsize=T8, labelleft=k % 2 == 0)
        ax.tick_params(axis="x", labelsize=T8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.grid(axis="x", linestyle=":", alpha=0.4); ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, fontsize=L9)
        ax.set_title(ttl, loc="left", fontsize=L9, pad=3)
    fig.supxlabel(f"90% intervals; {rw['opus']['E7']['delta_tau']['n']} test reviews ({rw['opus']['E9']['delta_C']['n']} for the real-error test). "
                  "At the right of each row: the outcome under the pre-specified rule.\n"
                  "Top row, bold: Claude Opus, the only row that decides the pre-specified claim.\n"
                  "Below the dashed line: exploratory (grey ground: open-weight judges).",
                  fontsize=T8)
    for ax, letter in zip(axes, "abcd"):
        pp.panel_label(ax, letter, fontsize=10)
    return fig


FIGS = {"F2": ("F2_results_a_follows_errors", fig_F2), "F3": ("F3_results_b_holds_still", fig_F3),
        "F4": ("F4_results_c_matches_answers", fig_F4), "F5": ("F5_conditions_vs_thresholds", fig_F5)}

if __name__ == "__main__":
    raise SystemExit(ps.run_figures(FIGS))
