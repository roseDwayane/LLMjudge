"""Final data figures of the reference-checklist study (plot stage, Claude Code edition).

Data: the registered out-of-tree result files copied into this run (DECISIONS.md, core/facts_spec.json,
logs/0-run/evidence_register.json):
  heldout/results_c1.json        positive control / ladder / rewording / real-error readings, per-review concordances,
                                 concordance gain per kind of injected error (EV1..)
  heldout/levels_table.json      score by ladder level (715 full ladders) with the 90% review-level band per level (EV7)
  heldout/invariance_table.json  signed shifts under rewording / second run, item change rates (EV8)
  heldout/invariance_per_text.json  per-text (original, changed) score pairs for the checklist
  heldout/agreement_table.json   real-error pair share per layer and per review, answer keys (EV9)
  heldout/l35/results_l5_opus.json, results_l3_opus.json  the holistic LLM judge (L5) and claim-level entailment (L3),
                                 both judged by Opus on the held-out texts AFTER the claim was scored (EV10, EV11)
No experiment_data.npy exists in this run (the experiments were not run by a tree search). Nothing is typed in:
every number is read from these files. L3 and L5 are drawn as data in their own post hoc style (reddish purple,
dashed, labelled "read after the claim") and never carry a decision mark. The two further judges (GPT-6 Astra,
Gemini 4 Argon; heldout/results_c1_<judge>.json, l35/results_l5_<judge>.json, the *_astra / *_argon table rows,
EV12..EV17) were run after the claim was scored: they are data with their own markers (square, triangle), labelled
"read after the claim", and never carry a decision mark either.
Run from the run dir: PY auto_plot_aggregator.py [--only F2,F5] [--check-determinism]
"""
import json

import numpy as np
import matplotlib.pyplot as plt
import plot_style as ps
import plot_panels as pp

VS = ps.apply_venue_style("criteria/criteria.json")   # no criteria.json: core/structure.json -> house defaults, no print sizing

# ----------------------------------------------------------------------------------------------------------- data
R = json.load(open("heldout/results_c1.json"))
LT = json.load(open("heldout/levels_table.json"))
IT = json.load(open("heldout/invariance_table.json"))
PT = json.load(open("heldout/invariance_per_text.json"))
AT = json.load(open("heldout/agreement_table.json"))
R5 = json.load(open("heldout/l35/results_l5_opus.json"))
R3 = json.load(open("heldout/l35/results_l3_opus.json"))
JUDGES = [("opus", "Claude Opus", "o"), ("astra", "GPT-6 Astra", "s"), ("argon", "Gemini 4 Argon", "^")]
RJ = {"opus": R, **{j: json.load(open(f"heldout/results_c1_{j}.json")) for j in ("astra", "argon")}}
LE = json.load(open("heldout/posthoc/layer_e.json"))["judges"]      # holistic against checklist, head to head (EV20, post hoc)
LF = json.load(open("heldout/posthoc/layer_f.json"))                # one step at a time against a rewording (EV22, post hoc)
R5J = {"opus": R5, **{j: json.load(open(f"heldout/l35/results_l5_{j}.json")) for j in ("astra", "argon")}}

# names (core/handoff/plot.json names table): the legend's words
CL = "reference checklist (L4, Opus)"
L2 = "embedding similarity (L2, SPECTER2)"
L1 = "word overlap (L1, ROUGE-L)"
BGE = "BGE cosine (L2)"
L3 = "claim-level entailment (L3, Opus)"
L5 = "holistic LLM judge (L5, Opus)"
POST = "read after the claim"                 # the post hoc tag on every L3 / L5 label
RW = "same-span rewording"
RE = "second judging run"
LEVELS = ["v0", "v1", "v2", "v3"]
LEVEL_LABELS = ["original\nreport", "one\nedit", "two\nedits", "three\nedits"]
KIND = {"direction_reversed": "reversed conclusion", "criteria_flipped": "flipped criterion", "finding_negated": "negated finding",
        "finding_added": "added finding", "magnitude_changed": "changed magnitude", "number_changed": "changed number",
        "finding_omitted": "omitted finding"}
LAYER_KEY = {L1: "L1_rougeL", L2: "L2_specter_tokF1", BGE: "L2_bge_cos", CL: "L4_checklist_opus",
             L3: "L3_nli_opus", L5: "L5_holistic_opus"}
REGISTERED = [CL, L2, BGE, L1]                 # the layers the claim's rule names, top row first
POST_HOC = [L5, L3]                            # read after the claim was scored: beside, never deciding

# ONE style table. Roles: ours = the reference checklist (the condition the hypothesis is about); baseline = embedding
# similarity (the pre-registered comparator). Word overlap and BGE cosine are categories the hypothesis says nothing
# about. The post hoc layers share one colour family (reddish purple, CATEGORICAL), a dashed line and their own
# markers, so they read as one group beside the registered layers and never as a decision. The two invariance
# conditions are a second family (never in one Axes with the layers).
STYLE = pp.series_styles({CL: "ours", L2: "baseline", L1: None, BGE: None})
PURPLE = ps.CATEGORICAL[2]
STYLE[L5] = {"color": PURPLE, "marker": "o", "linestyle": (0, (5, 1)), "hatch": ""}     # marker = the judge (Opus), as everywhere
STYLE[L3] = {"color": PURPLE, "marker": "X", "linestyle": (0, (1, 1)), "hatch": ""}     # dotted: not one of the holistic lines
STYLE.update(pp.series_styles({RW: None, RE: None}, avoid={k: STYLE[k] for k in (CL, L2, L1, BGE)}))
GREY = ps.PALETTE["grey_mid"]
SMALL = plt.rcParams["font.size"] - 1          # 7 pt = the floor of core/structure.json; nothing is drawn smaller


def short(name):
    return name                             # the judge stays in the label: every judged row names its judge


def row_label(name):
    """Row / legend label; L3 and L5 carry the post hoc tag on a second line."""
    return short(name)          # the post hoc rows sit below the dashed divider; the x label says so


def jlabel(j):
    """Legend word of a judge: the two judges run after the claim was scored carry the post hoc tag."""
    name = {k: n for k, n, _ in JUDGES}[j]
    return name if j == "opus" else f"{name}, {POST}"


# checklist marks by judge: one colour (the checklist's), the marker is the judge
# (three blues, dark to light: Opus, whose marks decide the claim, is the checklist's own colour)
JBLUE = dict(zip(("argon", "astra", "opus"), ps.ramp(4)[1:]))
JSTYLE = {jlabel(j): {**STYLE[CL], "marker": m, "color": JBLUE[j]} for j, _, m in JUDGES}
J5STYLE = {j: {**STYLE[L5], "marker": m} for j, _, m in JUDGES}     # the holistic judge by judging model


def judge_handles():
    return [plt.Line2D([], [], marker=m, color=STYLE[CL]["color"], markeredgecolor="black", markeredgewidth=0.4,
                       linestyle="none", markersize=5, label=jlabel(j)) for j, _, m in JUDGES]


def judge_rows(prefix, post_name):
    """(label, table key, style) of the two added judges for one layer, for the post hoc block of a row panel."""
    st = JSTYLE if prefix == "L4_checklist" else None
    return [(f"{post_name} by {n}", f"{prefix}_{j}", (st[jlabel(j)] if st else J5STYLE[j])) for j, n, _ in JUDGES[1:]]


POST_ROWS = ([(row_label(L5), LAYER_KEY[L5], STYLE[L5])] + judge_rows("L5_holistic", "holistic judge (L5)")
             + [(row_label(L3), LAYER_KEY[L3], STYLE[L3])] + judge_rows("L4_checklist", "checklist (L4)"))


def post_hoc_divider(ax, y):
    """A dashed rule between the registered rows (above) and the post hoc rows (below, each labelled "read after the claim")."""
    ax.axhline(y, color=ps.PALETTE["grey_dark"], lw=0.9, ls=(0, (5, 1)), zorder=0.6)


def two_rows(height, top_ratios=(1.1, 1.0), hr=(1.15, 1.0)):
    fig = plt.figure(figsize=(VS["W2"], height), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=list(top_ratios), height_ratios=list(hr))
    return fig, fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])


# ---------------------------------------------------------------------------------------------------------- F2
def fig_F2():
    """Results A (holistic against checklist): (a) mean change from the intact report by ladder level, in SD of the
    intact scores - the layers no LLM reads, entailment, and the checklist and the holistic score under each judge
    (90% review-level band for the Opus rows); (b) per held-out review, the holistic score's concordance against the
    checklist's, one marker per judge; (c) per kind of injected error, each judged score's concordance gain over
    embedding similarity, one marker per judge (heldout/posthoc/layer_e.json); (d) per kind of injected error, the
    excess of each judged score's fall share at a step over its fall share under a certified rewording, one marker per
    judge (heldout/posthoc/layer_f.json, F2_one_step; 90% interval, reviews resampled; all of (d) is post hoc)."""
    fig = plt.figure(figsize=(VS["W2"], 6.4), layout="constrained")   # 163 mm: the page also has to hold the caption
    gs0 = fig.add_gridspec(3, 2, width_ratios=[1.65, 1.0], height_ratios=[1.15, 1.0, 0.82])
    a, b, c, d = fig.add_subplot(gs0[0, 0]), fig.add_subplot(gs0[0, 1]), fig.add_subplot(gs0[1, :]), fig.add_subplot(gs0[2, :])
    x = np.arange(4)

    def curve(key, lab, st, band):
        r = LT["rows"][key]
        m = [r["change_in_sd_v0"][lv] for lv in LEVELS]
        lo = [r["change_in_sd_v0_lo"][lv] for lv in LEVELS]; hi = [r["change_in_sd_v0_hi"][lv] for lv in LEVELS]
        pp.dose_curve(a, x, m, lo=lo, hi=hi, label=lab, style={lab: st}, zero_line=True, band=band)
    for name in (L1, BGE, L2):
        curve(LAYER_KEY[name], short(name), STYLE[name], False)
    curve(LAYER_KEY[L3], "claim-level entailment (L3)", STYLE[L3], False)
    for jd, nm, _ in reversed(JUDGES):          # Opus last: its markers lie on top of the other judges'
        curve(f"L4_checklist_{jd}", f"checklist (L4), {nm.split()[-1]}", JSTYLE[jlabel(jd)], jd == "opus")
    for jd, nm, _ in reversed(JUDGES):
        curve(f"L5_holistic_{jd}", f"holistic score (L5), {nm.split()[-1]}", J5STYLE[jd], jd == "opus")
    a.set_xticks(x, LEVEL_LABELS)
    a.set_ylabel("score change from the original\n(SD of the original-report scores)")
    a.set_ylim(-1.45, 0.08)
    hh, ll = a.get_legend_handles_labels()
    order = list(range(4)) + [6, 5, 4, 9, 8, 7]   # layers, then each judged score as Opus, Astra, Argon
    a.legend([hh[i] for i in order], [ll[i] for i in order], loc="lower left", fontsize=SMALL, handlelength=2.4,
             labelspacing=0.2, ncol=2, columnspacing=1.0)
    a.set_title(f"{LT['reports_full_ladder']} reports with the full ladder, {LT['reviews_with_ladder']} reviews; "
                "90% band for the Opus rows", loc="left", fontsize=SMALL)

    xs, ys, gs, above, n_rev = [], [], [], [], 0
    for jd, _, _ in JUDGES:
        p4 = RJ[jd]["E7_ladder"]["per_review"]; p5 = R5J[jd]["E7_reading"]["per_review"]
        rr = sorted(set(p4) & set(p5), key=int); n_rev = len(rr)
        t4 = np.array([p4[r]["tau_CL"] for r in rr]); t5 = np.array([p5[r]["tau_CL"] for r in rr])
        xs.append(t4); ys.append(t5); gs += [jlabel(jd)] * len(rr); above.append(int((t5 > t4).sum()))
    pp.scatter_fit(b, np.concatenate(xs), np.concatenate(ys), identity=True, groups=np.array(gs), style=JSTYLE,
                   annotate=False, legend=False)
    b.set_xlabel("concordance of the reference\nchecklist (L4), per review;\n"
                 f"holistic above in {above[0]} / {above[1]} / {above[2]}\nof {n_rev} reviews\n(Opus / Astra / Argon)")
    b.set_ylabel("concordance of the holistic\nscore (L5), per review")
    b.legend(handles=[plt.Line2D([], [], marker=m, color=JBLUE[jd], markeredgecolor="black", markeredgewidth=0.4, linestyle="none",
                                 markersize=4.5, label=nm.split()[-1]) for jd, nm, m in JUDGES],
             loc="lower right", fontsize=SMALL, handletextpad=0.2, borderpad=0.3, labelspacing=0.2)

    pk = R["beside"]["per_edit_kind"]
    kinds = sorted(pk, key=lambda k: -pk[k]["mean"])
    labels = [f"{KIND[k]} ({pk[k]['n']} reviews)" for k in kinds]
    spec = c.get_subplotspec(); c.remove()
    sub = spec.subgridspec(1, 2, wspace=0.06)
    c = fig.add_subplot(sub[0]); c2 = fig.add_subplot(sub[1], sharey=c)
    for ax, key, what, sty in ((c, "L4_gain_vs_L2", "reference checklist (L4)", JSTYLE),
                               (c2, "L5_gain_vs_L2", "holistic score (L5)", {jlabel(jd): J5STYLE[jd] for jd, _, _ in JUDGES})):
        q = [LE[jd]["E2_per_edit_kind"] for jd, _, _ in JUDGES]
        est = [[v[k][key]["mean"] for v in q] for k in kinds]
        lo = [[v[k][key]["lo"] for v in q] for k in kinds]; hi = [[v[k][key]["hi"] for v in q] for k in kinds]
        pp.interval_rows(ax, est, lo, hi, labels, [jlabel(jd) for jd, _, _ in JUDGES], style=sty, ref=0.0,
                         show_labels=ax is c, legend=False)
        ax.set_xlim(-0.35, 1.55)
        ax.set_xlabel(f"concordance gain of the {what}\nover embedding similarity, per kind (90% interval)")
    c.set_title("ladders cut by kind; judges' markers as in (b); Astra and Argon, and every holistic row, read after the claim",
                loc="left", fontsize=SMALL)
    # (d) one step at a time: fall share of the steps of a kind minus the fall share of the certified rewordings
    f2 = LF["F2_one_step"]
    dlabels = [f"{KIND[k]} ({LF['steps_by_kind'][k]} steps)" for k in kinds]
    spec = d.get_subplotspec(); d.remove()
    sub = spec.subgridspec(1, 2, wspace=0.06)
    d = fig.add_subplot(sub[0]); d2 = fig.add_subplot(sub[1], sharey=d)
    for ax, way, what, sty in ((d, "L4", "reference checklist (L4)", JSTYLE),
                               (d2, "L5", "holistic score (L5)", {jlabel(jd): J5STYLE[jd] for jd, _, _ in JUDGES})):
        q = [f2[f"{way}/{jd}"]["per_kind"] for jd, _, _ in JUDGES]
        est = [[v[k]["falls_minus_rewording_falls"]["diff"] for v in q] for k in kinds]
        lo = [[v[k]["falls_minus_rewording_falls"]["lo"] for v in q] for k in kinds]
        hi = [[v[k]["falls_minus_rewording_falls"]["hi"] for v in q] for k in kinds]
        pp.interval_rows(ax, est, lo, hi, dlabels, [jlabel(jd) for jd, _, _ in JUDGES], style=sty, ref=0.0,
                         show_labels=ax is d, legend=False)
        ax.set_xlim(-0.2, 0.8)
        ax.set_xlabel(f"fall share of the {what} at a step\nminus its fall share under a rewording")
    d.set_title(f"one step at a time, {LF['steps']:,} steps against {LF['rewordings_certified']} certified rewordings; "
                "90% intervals; every row read after the claim", loc="left", fontsize=SMALL)
    for ax, letter in zip((a, b, c, d), "abcd"):
        pp.panel_label(ax, letter)
    return fig


# ---------------------------------------------------------------------------------------------------------- F3
def fig_F3():
    """Results B: (a) per layer, mean signed shift under the certified rewordings (upper marker) and the second
    judging run (lower marker) against the ±0.02 band, the post hoc layers below a divider; (b) score on the original
    against the score on the reworded text and on the second run (Opus); (c) per item group, share of marks that changed."""
    rows = IT["rows"]; band = IT["margin"]
    fig, a, b, c = two_rows(5.8, (1.3, 1.0), (1.2, 1.0))

    keys = [(row_label(n), LAYER_KEY[n]) for n in REGISTERED] + [(l, k) for l, k, _ in POST_ROWS]
    est, lo, hi = [], [], []
    for _, key in keys:
        r = rows[key]
        est.append([r[cond]["signed"]["mean"] for cond in ("rewording", "second_run")])
        lo.append([r[cond]["signed"]["lo"] for cond in ("rewording", "second_run")])
        hi.append([r[cond]["signed"]["hi"] for cond in ("rewording", "second_run")])
    a.axvspan(-band, band, color=ps.PALETTE["red_1"], alpha=0.35, zorder=0, lw=0)
    a.set_xlim(-0.03, 0.03)
    pp.interval_rows(a, est, lo, hi, [l for l, _ in keys], [RW, RE], style=STYLE, ref=0.0)
    post_hoc_divider(a, len(REGISTERED) - 0.5)
    a.set_xlabel(f"mean signed shift of the score, original − changed; shaded: the ±{band} registered band\n"
                 "(90% interval; a bare marker = exactly 0 by construction;\nrows below the dashed line: read after the claim)")

    # (b) signal against noise, in SD of each score's intact reports (layer_e.json E4, from the registered tables)
    lim = 0.45
    b.plot([0, lim], [0, lim], color=ps.PALETTE["grey_dark"], lw=0.9, ls=":", zorder=1)
    for jd, nm, mk in JUDGES:
        for lay, st, tag in (("L4", JSTYLE[jlabel(jd)], "checklist"), ("L5", J5STYLE[jd], "holistic")):
            e4 = LE[jd]["E4_steadiness_for_scale"][lay]
            b.plot([e4["abs_shift_rewording_in_sd"]], [e4["fall_one_edit_in_sd"]], marker=st["marker"], color=st["color"],
                   markeredgecolor="black", markeredgewidth=0.4, markersize=6.5, linestyle="none", zorder=3)
    b.set_xlim(0, lim); b.set_ylim(0, lim); b.set_box_aspect(1)
    ps.style_axes(b)
    hb = [plt.Line2D([], [], marker="o", color=STYLE[CL]["color"], markeredgecolor="black", markeredgewidth=0.4, linestyle="none", markersize=5.5, label="checklist (L4)"),
          plt.Line2D([], [], marker="o", color=STYLE[L5]["color"], markeredgecolor="black", markeredgewidth=0.4, linestyle="none", markersize=5.5, label="holistic score (L5)")]
    b.legend(handles=hb, loc="upper left", fontsize=SMALL, handletextpad=0.2)
    b.set_xlabel("mean |shift| of a single text\nunder a rewording (SD of intact\nscores); marker = judge as in (c)")
    b.set_ylabel("mean fall at one injected\nerror (SD of intact scores)")

    gk = [("D", "conclusion item (D0)"), ("F", "finding items (F)"), ("Q", "number items (Q)"), ("C", "criteria items (C)"), ("all", "all items")]
    spec = c.get_subplotspec(); c.remove()
    sub = spec.subgridspec(1, 2, wspace=0.06)
    c = fig.add_subplot(sub[0]); c2 = fig.add_subplot(sub[1], sharey=c)
    for ax, cond, what in ((c, "items_changed_rewording", "under the certified rewordings"), (c2, "items_changed_second_run", "between two judging runs")):
        rj = [rows[f"L4_checklist_{j}"][cond] for j, _, _ in JUDGES]
        est = [[q[g]["rate"] for q in rj] for g, _ in gk]
        lo = [[q[g]["lo"] for q in rj] for g, _ in gk]; hi = [[q[g]["hi"] for q in rj] for g, _ in gk]
        pp.interval_rows(ax, est, lo, hi, [l for _, l in gk], [jlabel(j) for j, _, _ in JUDGES], style=JSTYLE, ref=None,
                         show_labels=ax is c, legend=ax is c)
        ax.set_xlim(0, 0.15)
        ax.set_xlabel(f"share of a judge's item marks that changed\n{what} (90% interval)")
    for ax, letter in zip((a, b, c), "abc"):
        pp.panel_label(ax, letter)
    return fig


# ---------------------------------------------------------------------------------------------------------- F4
def fig_F4():
    """Results C: (a) per layer, the share of a review's real-error pairs in which the correct report scores higher,
    against chance, the post hoc layers below a divider; (b) per held-out review with pairs, that share for the
    checklist (Opus) and for embedding similarity; (c) the checklist's agreement with four answers ordered by how the
    answer was made."""
    rows = AT["rows"]
    fig, a, b, c = two_rows(5.7, (1.05, 1.0), (1.9, 1.0))

    keys = [(row_label(n), LAYER_KEY[n], STYLE[n]) for n in REGISTERED] + POST_ROWS
    C = [rows[k]["C"] for _, k, _ in keys]
    for jd, nm, _ in JUDGES:                    # the holistic score on the fields the reduced checklist reads (layer E)
        keys.append((f"holistic (L5), criteria + numbers only, {nm.split()[-1]}", None, J5STYLE[jd]))
        C.append(LE[jd]["E3_real_error_pairs"]["L5_criteria_numbers_only"]["C"])
    labels = [l + (f" ({C[i]['n']} reviews)" if C[i]["n"] != AT["reviews_with_pairs"] else "")
              for i, (l, _, _) in enumerate(keys)]
    a.set_xlim(0.3, 0.76)
    pp.forest(a, [s["mean"] for s in C], [s["lo"] for s in C], [s["hi"] for s in C], labels,
              colors=[st for _, _, st in keys], ref=0.5)
    post_hoc_divider(a, len(REGISTERED) - 0.5)
    a.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7])
    a.set_xlabel(f"share of a review's real-error pairs in which the correct\nreport scores higher ({AT['reviews_with_pairs']} reviews, "
                 f"{AT['pairs']} pairs; 90% interval;\nvertical line: chance; rows below the dashed line: read after the claim)")

    per = AT["per_review"]
    rid = sorted(per, key=int)
    c4 = {jd: np.array([per[r][f"L4_checklist_{jd}"] for r in rid]) for jd, _, _ in JUDGES}
    c5 = {jd: np.array([per[r][f"L5_holistic_{jd}"] for r in rid]) for jd, _, _ in JUDGES}
    pp.scatter_fit(b, np.concatenate([c4[jd] for jd, _, _ in JUDGES]), np.concatenate([c5[jd] for jd, _, _ in JUDGES]), identity=True,
                   groups=np.repeat([jlabel(jd) for jd, _, _ in JUDGES], len(rid)), style=JSTYLE, annotate=False, legend=False)
    b.axhline(0.5, color=ps.PALETTE["grey_dark"], lw=0.8, ls=":"); b.axvline(0.5, color=ps.PALETTE["grey_dark"], lw=0.8, ls=":")
    higher = " / ".join(str(int((c5[jd] > c4[jd]).sum())) for jd, _, _ in JUDGES)
    b.set_xlabel(f"share for the reduced\nchecklist (L4); holistic\nhigher in {higher}\nof {len(rid)} reviews\n(Opus / Astra / Argon;\nmarkers as in c)")
    b.set_ylabel("share for the holistic\nscore (L5)")

    est, lo, hi = [[], [], [], []], [[], [], [], []], [[], [], [], []]
    for j, _, _ in JUDGES:
        keys = AT[f"answer_keys_{j}"]; nk = keys["numbers"]["any|absent"]; dv = keys["direction_vs_evaluator"]; cc = rows[f"L4_checklist_{j}"]["C"]
        for i, (e, l, h) in enumerate([(1 - nk["rate"], 1 - nk["hi"], 1 - nk["lo"]), (keys["reference_vs_itself_S"], None, None),
                                       (dv["agreement"], None, None), (cc["mean"], cc["lo"], cc["hi"])]):
            est[i].append(e); lo[i].append(l); hi[i].append(h)
    labels = ["numbers absent from the report not marked stated (regex on the report)",
              "reference judged against itself marked stated (annotated fields)",
              "conclusion item agrees with MetaSyn's evaluator (another model's label)",
              "real-error pairs: the correct report scores higher (evaluator's labels)"]
    c.set_xlim(0.0, 1.05)
    pp.interval_rows(c, est, lo, hi, labels, [jlabel(j) for j, _, _ in JUDGES], style=JSTYLE, ref=None)
    c.axvline(0.5, ymin=0.0, ymax=0.2, color=ps.PALETTE["grey_dark"], lw=0.8, ls=":")     # chance applies to the pairs row only
    c.set_xlabel("agreement of each checklist judge's marks with the answer\n(90% interval where stored; dotted line, last row: chance)")
    for ax, letter in zip((a, b, c), "abc"):
        pp.panel_label(ax, letter)
    return fig


# ---------------------------------------------------------------------------------------------------------- F5
def fig_F5():
    """The three conditions of the claim and the positive control against their pre-set thresholds (Results C).
    The registered rows carry the decision mark (green diamond = met, red triangle = undecided); the holistic judge
    (L5) and claim-level entailment (L3), read after the claim was scored, sit below a dashed divider in their own
    style and never carry a decision mark."""
    e5, e7, e6, e9 = R["E5_oracle"], R["E7_ladder"], R["E6_invariance"], R["E9_real_errors"]
    A5, A3 = AT["rows"]["L5_holistic_opus"], AT["rows"]["L3_nli_opus"]
    m7, m6 = e7["verdict"] == "met", e6["verdict"] == "met"
    met5 = e5["passes (lower bound >= 0.10)"]
    # decision mark of a registered row: a diamond, green when met and red when undecided (the cell title says which);
    # triangles and squares are judges everywhere in the paper, so no outcome is drawn as one
    role = lambda ok: {**ps.ROLE_STYLE["positive" if ok else "contrast"], "marker": "D"}
    P5, P3 = "holistic judge (L5) by Claude Opus", "claim-level entailment (L3, Opus)"
    cells = [   # title, rows [(label, stat, style)], n registered rows, ref, band, xlim, x label
        (f"positive control — threshold 0.10: {'met' if met5 else 'not met'}",
         [("oracle that follows the injected errors", e5["tau_x"], role(met5))], 1, 0.10, None, (0.0, 0.5),
         f"concordance with the number of injected errors\n(90% interval, {e5['tau_x']['n']} held-out reviews)"),
        (f"ladder test — threshold 0.10: {'met' if m7 else 'undecided'}",
         [("checklist (L4) by Claude Opus", e7["delta_tau"], role(m7)),
          (f"{P5}", R5["E7_reading"]["delta_tau_vs_L2"], STYLE[L5]),
          *[(f"holistic judge (L5) by {n}", R5J[j]["E7_reading"]["delta_tau_vs_L2"], J5STYLE[j]) for j, n, _ in JUDGES[1:]],
          (f"{P3}", R3["E7_reading"]["delta_tau_vs_L2"], STYLE[L3]),
          *[(f"checklist (L4) by {n}", RJ[j]["E7_ladder"]["delta_tau"], JSTYLE[jlabel(j)]) for j, n, _ in JUDGES[1:]]],
         1, 0.10, None, (-0.02, 0.4),
         f"concordance gain over embedding similarity\n(90% interval, {e7['delta_tau']['n']} held-out reviews)"),
        (f"rewording test — band ±0.02: {'met' if m6 else 'undecided'}",
         [(f"checklist (L4) by Claude Opus: {RW}", e6["D_rw"], role(m6)),
          (f"checklist (L4) by Claude Opus: {RE}", e6["D_re"], role(m6)),
          (f"{P5}: {RW}", R5["E6_reading"]["D_rw"], STYLE[L5]),
          *[(f"holistic judge (L5) by {n}: {RW}", R5J[j]["E6_reading"]["D_rw"], J5STYLE[j]) for j, n, _ in JUDGES[1:]],
          (f"{P3}: {RW}", R3["E6_reading"]["D_rw"], STYLE[L3]),
          *[(f"checklist (L4) by {n}: {RW}", RJ[j]["E6_invariance"]["D_rw"], JSTYLE[jlabel(j)]) for j, n, _ in JUDGES[1:]]],
         2, 0.0, 0.02, (-0.03, 0.03),
         f"mean signed shift of the score, original − changed\n(90% interval, {e6['D_rw']['n']} held-out reviews; second-run shifts of the\n"
         "layers read after the claim: Figure 3a)"),
        ("real-error test — threshold 0: interval contains it, undecided",
         [("checklist (L4) by Claude Opus", e9["delta_C"], role(False)),
          (f"{P5}", A5["delta_C_vs_L2"], STYLE[L5]),
          *[(f"holistic judge (L5) by {n}", AT["rows"][f"L5_holistic_{j}"]["delta_C_vs_L2"], J5STYLE[j]) for j, n, _ in JUDGES[1:]],
          (f"{P3} ({A3['delta_C_vs_L2']['n']} reviews)", A3["delta_C_vs_L2"], STYLE[L3]),
          *[(f"checklist (L4) by {n}", RJ[j]["E9_real_errors"]["delta_C"], JSTYLE[jlabel(j)]) for j, n, _ in JUDGES[1:]]],
         1, 0.0, None, (-0.15, 0.3),
         f"gain over embedding similarity in the share of a review's real-error pairs\n"
         f"in which the correct report scores higher (90% interval, {e9['delta_C']['n']} held-out reviews)"),
    ]
    fig = plt.figure(figsize=(VS["W2"], 6.3), layout="constrained")
    gs = fig.add_gridspec(4, 1, height_ratios=(1.5, 7, 8, 7))
    axes = [fig.add_subplot(gs[i, 0]) for i in range(4)]
    for ax, (title, rws, n_reg, ref, band, xlim, xlabel) in zip(axes, cells):
        ax.set_xlim(*xlim)
        if band:
            ax.axvspan(-band, band, color=ps.PALETTE["red_1"], alpha=0.35, zorder=0, lw=0)
        pp.forest(ax, [s["mean"] for _, s, _ in rws], [s["lo"] for _, s, _ in rws], [s["hi"] for _, s, _ in rws],
                  [l for l, _, _ in rws], colors=[st for _, _, st in rws], ref=ref)
        if len(rws) > n_reg:
            post_hoc_divider(ax, n_reg - 0.5)
        ax.set_title(title, fontsize=SMALL, loc="left")
        ax.set_xlabel(xlabel + (";\nrows below the dashed line: read after the claim" if len(rws) > n_reg else ""))
    for ax, letter in zip(axes, "abcd"):
        pp.panel_label(ax, letter)
    return fig


FIGS = {"F2": ("F2_results_a_follows_errors", fig_F2), "F3": ("F3_results_b_holds_still", fig_F3),
        "F4": ("F4_results_c_matches_answers", fig_F4), "F5": ("F5_conditions_vs_thresholds", fig_F5)}

if __name__ == "__main__":
    raise SystemExit(ps.run_figures(FIGS))
