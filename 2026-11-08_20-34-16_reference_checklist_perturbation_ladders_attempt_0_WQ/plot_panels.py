#!/usr/bin/env python3
"""plot_panels.py — panel templates for the data figures (ai-scientist-plot).

The plot stage copies this file next to plot_style.py in the run directory. Each function draws ONE panel into the
Axes it is given; the aggregator fetches the data and lays the panels out (rules: references/data-figure-style.md,
forms: references/figure-forms.md, pictures: references/panel-gallery/):

    import plot_style as ps, plot_panels as pp
    VS = ps.apply_venue_style("criteria/criteria.json")
    def fig_F2():
        fig, axes = plt.subplots(1, 2, figsize=(VS["W2"], 2.6))
        pp.dose_curve(axes[0], levels, dL_in_band, label="in-band noise", color="ours")
        pp.dose_curve(axes[0], levels, dL_off_band, label="off-band noise", color="baseline"); axes[0].legend()
        pp.forest(axes[1], est, lo, hi, names); pp.panel_label(axes[0], "a"); pp.panel_label(axes[1], "b")
        return fig

Defaults already follow the rules, so a panel drawn with them passes `paper_bridge.py figure-gate`:
  colour   `color=` / `colors=` take a role name ("ours", "baseline", "contrast", "positive"), a PALETTE key, a
           style dict from ps.categorical(n), or a hex colour from ps.ramp(n). A role brings its second channel
           (line style, marker, hatch) with it. Several series without colours get ps.categorical(n) - never a
           role colour, a role is a claim. One series without a colour is drawn as "ours". Colours that bring
           no second channel (PALETTE keys, hex, one colour for several series) get one by position: the first
           marker / line style / hatch of the pools (o s ^ D v ..., - -- -. : ...) that no other series of the
           same call - and, for dose_curve and wave_ci, no earlier series on the same Axes - uses. So two
           series never differ by colour alone. Thin strokes of the light-grey "baseline" role (lines, CI bands,
           bare points) are drawn in grey_mid - #CFCECE vanishes on white; fills and marker faces keep it.
  style    one table for the whole aggregator, so a marker never changes meaning between figures:
           STYLE = pp.series_styles({"in-band noise": "ours", "off-band noise": "baseline", "notch": "grey_dark"})
           then style=STYLE (looked up by label) or style=STYLE[name] in dose_curve, wave_ci and
           interval_rows, and colors=[STYLE[n] for n in names] in the other templates.
  units    statistics over several units show the units: strip_ci and paired_slope always, violin_points a seeded
           sample inside the density outline (groups above ~100 units), dose_curve on request.
  CI       95% CI = 1.96 * SEM across units (NaN ignored) unless ci= is given: half-widths, or (lo, hi). The
           run's own interval (bootstrap, model-based) goes in as lo= / hi= absolute bounds (dose_curve, wave_ci;
           forest and interval_rows take only bounds). A bound that does not exist (one unit, NaN) is not drawn
           and not printed - never shown as a zero-width interval.
  text     nothing smaller than rcParams["font.size"] - 1; sizes follow rcParams, so set them through
           ps.apply_venue_style, not here.
  random   only ps.rng(seed) (jitter, the sample of units).
  labels   annotated_heatmap fits its column labels to the panel as finally laid out (wrap, slant, vertical,
           numbered key); grouped_bars(orient="h" / "auto") prints its values upright at the bar ends.
Axis limits stay with the caller: grouped_bars does not decide where the value axis starts; it only moves a limit
outwards on the side where it prints values or the legend.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the plot_style copied beside this file, not another one on the path
import plot_style as ps  # noqa: E402

if not hasattr(ps, "ROLE_STYLE"):
    raise ImportError(f"plot_panels needs the plot_style.py copied with it; found an older one at {ps.__file__}")

_INK = "#000000"
_UNIT_GREY = ps.PALETTE["grey_mid"]     # individual units behind a mean; L* 50, clear of ours (33) and black
_CHANNELS = {"marker": ps._MARKERS, "linestyle": ps._LINESTYLES, "hatch": ps._HATCHES}
_STROKE = {ps.SEMANTIC["baseline"]: ps.PALETTE["grey_mid"]}   # a 1 pt line or a 20% band in L* 83 grey cannot be seen on white


# ── shared helpers ──
def _rc(key):
    import matplotlib as mpl
    return mpl.rcParams[key]


def _fs(delta: float = -1) -> float:
    """Annotation size: the base size + delta, never under base - 1 (the venue floor is base - 1)."""
    return float(_rc("font.size")) + max(delta, -1)


def _k() -> float:
    """Mark scale: 1 at the 9 pt of a column-width figure, larger on the enlarged 16 pt canvas."""
    return float(_rc("font.size")) / 9.0


def _hex(c) -> str:
    from matplotlib.colors import to_hex
    return to_hex(c).upper()


def _one_style(spec) -> dict:
    """What the spec itself fixes: a role or a ps.categorical dict brings its second channel, a bare colour only "color"."""
    if isinstance(spec, dict):
        return {**spec, "color": _hex(spec["color"])}
    if isinstance(spec, str) and spec in ps.ROLE_STYLE:
        return dict(ps.ROLE_STYLE[spec])
    if isinstance(spec, str) and spec in ps.SEMANTIC:
        return {"color": ps.SEMANTIC[spec]}
    if isinstance(spec, str) and spec in ps.PALETTE:
        return {"color": ps.PALETTE[spec]}
    return {"color": _hex(spec)}


def _styles(colors, n: int, single="ours", vary: bool = True, taken: dict = None) -> list:
    """n style dicts {"color", "marker", "linestyle", "hatch"} from the caller's colours (see the module docstring).
    Channels a spec does not fix are filled from the pools, skipping values another series already uses, so every
    series differs from the others in marker, line style AND hatch (each panel reads only one of them). Equal
    specs in a list get equal styles. vary=False (position already separates the series: strip_ci groups,
    forest rows): one colour for all n is one style for all n. taken = {channel: values} already used on the Axes
    by earlier calls: skipped as well."""
    if colors is None:
        if n != 1:
            return ps.categorical(n)
        colors = single
    one = isinstance(colors, (str, dict)) or (isinstance(colors, tuple) and len(colors) in (3, 4) and not isinstance(colors[0], (str, dict)))
    specs = [colors] * n if one else list(colors)
    if len(specs) != n:
        raise ValueError(f"{len(specs)} colours for {n} series")
    fixed = [_one_style(c) for c in specs]
    spread = one and vary                                         # one colour, several series: only the first keeps the spec's own channels
    if spread:
        fixed = fixed[:1] + [{"color": f["color"]} for f in fixed[1:]]
    used = {ch: {_hashable(f[ch]) for f in fixed if ch in f} | set((taken or {}).get(ch, ())) for ch in _CHANNELS}
    out, seen = [], {}
    for i, (c, f) in enumerate(zip(specs, fixed)):
        key = i if spread else repr(c)
        if key not in seen:
            st = dict(f)
            for ch, pool in _CHANNELS.items():
                if ch not in st:
                    st[ch] = next((v for v in pool if v not in used[ch]), pool[(i + len(used[ch])) % len(pool)])   # pool used up: cycle
                    used[ch].add(st[ch])
            seen[key] = st
        out.append(dict(seen[key]))
    return out


def _stroke(st: dict) -> str:
    """Colour for the thin marks of a style (lines, CI bands, points without an edge); fills use st["color"]."""
    return _STROKE.get(st["color"], st["color"])


def _hashable(v):
    """A channel value as a set member (a dash pattern given as a list becomes a tuple)."""
    return tuple(_hashable(u) for u in v) if isinstance(v, (list, tuple)) else v


def _on_axes(ax) -> list:
    """The series dose_curve / wave_ci have drawn on this Axes and that are still there: [{"line", "style", "auto"}]."""
    live = [e for e in getattr(ax, "_pp_series", []) if e["line"].axes is ax]
    ax._pp_series = live
    return live


def _taken(ax, skip=()) -> dict:
    """Markers, line styles and hatches the earlier series of this Axes use (without the entries in skip)."""
    return {ch: {_hashable(e["style"][ch]) for e in _on_axes(ax) if not any(e is k for k in skip) and ch in e["style"]}
            for ch in _CHANNELS}


def _make_way(ax, st: dict) -> None:
    """A series whose marker / line style is fixed (a role, a style dict, the caller's own) arrives on an Axes where
    an earlier series took the same one only by position: the earlier one moves to the next free value."""
    for e in _on_axes(ax):
        for ch in ("marker", "linestyle"):
            if ch in e.get("free", ()) and ch in e["style"] and ch in st and _hashable(e["style"][ch]) == _hashable(st[ch]):
                busy = _taken(ax, skip=[e])[ch] | {_hashable(st[ch])}
                e["style"][ch] = next((v for v in _CHANNELS[ch] if v not in busy), e["style"][ch])
                e["line"].set(**{ch: e["style"][ch]})


def _is_style(d) -> bool:
    return isinstance(d, dict) and "color" in d


def _spec(style, colors, labels, n: int, what: str):
    """The colour spec of n series from style= / color(s)=. style = one style dict, a list of them, or the
    aggregator's table {series label: style dict} (looked up by label)."""
    if style is None:
        return colors
    if colors is not None:
        raise ValueError(f"{what}: give style= or color(s)=, not both")
    if _is_style(style):
        return style
    if isinstance(style, dict):
        missing = [repr(s) for s in labels if s not in style]
        if missing:
            raise ValueError(f"{what}: no style for {', '.join(missing)} in the style table (it has {', '.join(map(repr, style))}); "
                             "the series label must be a key of the table, or pass style=TABLE[name]")
        return [style[s] for s in labels]
    style = list(style)
    if len(style) != n:
        raise ValueError(f"{what}: {len(style)} styles for {n} series")
    return style


def _channels_of(avoid) -> dict:
    """{channel: set of values} used by `avoid`: a style table {name: style}, one style dict, or a list of either."""
    out = {ch: set() for ch in _CHANNELS}
    for item in ([avoid] if isinstance(avoid, dict) else list(avoid or [])):
        for st in ([item] if _is_style(item) else list(item.values()) if isinstance(item, dict) else [item]):
            if not isinstance(st, dict):
                raise TypeError("series_styles: avoid= takes a style table {name: style}, a style dict, or a list of them")
            for ch in _CHANNELS:
                if ch in st:
                    out[ch].add(_hashable(st[ch]))
    return out


def series_styles(series, colors=None, *, avoid=None) -> dict:
    """The aggregator's ONE style table: {series name: {"color", "marker", "linestyle", "hatch"}}, every name with
    its own marker, line style and hatch. Define it once at the top and pass it to every figure (style=TABLE,
    style=TABLE[name], colors=[TABLE[n] for n in names]) so a series looks the same everywhere.
    series = {name: role name / PALETTE key / hex colour / (partial) style dict / None}, or a list of names
    with colors= (same values, one per name).
    One call = one FAMILY of series (the datasets; the decoders; the conditions with their roles). The None
    entries of a call are that family's unordered categories: the k-th of them takes the k-th colour of
    ps.categorical(number of None entries in THIS call) - six colours; a call with seven or more None entries
    gets the grey ladder for all of them and a UserWarning. A study with several families (4 datasets and 6
    decoders) therefore makes one call per family and merges the results into the one table:
        STYLE = pp.series_styles({"in-band": "ours", "off-band": "baseline"})          # roles first: they are fixed
        STYLE.update(pp.series_styles(DATASETS, avoid=STYLE))                           # categorical(4) colours
        STYLE.update(pp.series_styles(DECODERS, avoid=STYLE))                           # categorical(6) colours again
    avoid = the table built so far (or a style dict, or a list of them): the new entries keep clear of its
    markers, line styles and hatches, so two families drawn in one Axes never share one - the categorical COLOURS
    do repeat between families (there are only six), which is why the second channel must not.
    Which marker / line style / hatch an entry gets: a role keeps its ROLE_STYLE and a style dict the keys it
    has, whatever avoid says; every other entry - None entries included - takes, in the order of the table, the
    first pool value (o s ^ D v P X < > * h p; - -- -. : ...; none // .. xx ...) that no fixed entry, no earlier
    entry and nothing in avoid uses, also when two names share a colour. The pools are finite - 12 markers, 6
    line styles, 6 hatches. When avoid leaves none free, an entry repeats a value of the avoided table before
    one of its own call (a family stays distinct inside itself up to the pool size), and beyond that the values
    cycle. A table that needs more: pass as avoid= only the families that are drawn in the same Axes as the new
    one (avoid=[STYLE[k] for k in DATASETS]) instead of the whole table. So a None entry equals the ps.categorical(n) style of the same position only in a call that has
    nothing but None entries and no avoid= (a bare list): that call returns exactly ps.categorical(n)."""
    import warnings
    names = list(series)
    specs = [series[k] for k in names] if isinstance(series, dict) else ([None] * len(names) if colors is None else list(colors))
    if len(specs) != len(names):
        raise ValueError(f"series_styles: {len(specs)} colours for {len(names)} series")
    if len(set(names)) != len(names):
        raise ValueError("series_styles: a series name is listed twice")
    n_free = sum(c is None for c in specs)
    if n_free > len(ps.CATEGORICAL):
        warnings.warn(f"series_styles: {n_free} entries without a colour in one call - more than the {len(ps.CATEGORICAL)} categorical colours, "
                      "so ALL of them get the grey ladder. If they are several kinds of series (datasets, decoders, ...), make one call "
                      "per family and merge the tables: STYLE = pp.series_styles(DATASETS); STYLE.update(pp.series_styles(DECODERS, "
                      "avoid=STYLE)). One family of seven or more: give the entries colours yourself (ps.ramp(n), PALETTE keys) or "
                      "use small multiples", stacklevel=2)
    if n_free == len(specs) and avoid is None:
        return dict(zip(names, ps.categorical(len(names))))
    free = iter(ps.categorical(n_free))
    fixed = [{"color": next(free)["color"]} if c is None else _one_style(c) for c in specs]
    used = _channels_of(avoid)
    own = {ch: {_hashable(f[ch]) for f in fixed if ch in f} for ch in _CHANNELS}      # this call's family alone
    for ch in _CHANNELS:
        used[ch] |= own[ch]
    out = {}
    for i, (name, f) in enumerate(zip(names, fixed)):
        st = dict(f)
        for ch, pool in _CHANNELS.items():
            if ch not in st:                                      # pool used up with avoid: repeat a value of ANOTHER family before one of this family
                st[ch] = next((v for v in pool if v not in used[ch]), next((v for v in pool if v not in own[ch]), pool[i % len(pool)]))
                used[ch].add(st[ch])
                own[ch].add(st[ch])
        out[name] = st
    return out


def mean_ci(Y, axis: int = 0) -> tuple:
    """(mean, half-width of the 95% CI = 1.96 * SEM) across `axis`, NaN ignored; half-width NaN with fewer than 2 units."""
    import warnings
    Y = np.asarray(Y, dtype=float)
    n = np.sum(np.isfinite(Y), axis=axis)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(Y, axis=axis)
        h = 1.96 * np.nanstd(Y, axis=axis, ddof=1) / np.sqrt(n)
    return m, np.where(n > 1, h, np.nan)


def _bounds(ci, m, h, lo=None, hi=None, what: str = "ci") -> tuple:
    """(lo, hi) from the caller's bounds lo / hi (absolute, the shape of m; one of them alone = a one-sided
    interval), else from ci (half-widths with the shape of m, or (lo, hi)), else from the SEM half-width h."""
    m = np.asarray(m, dtype=float)
    if lo is not None or hi is not None:
        if ci is not None:
            raise ValueError(f"{what}: give ci= or lo= / hi=, not both")
        b = [np.full(m.shape, np.nan) if v is None else np.asarray(v, dtype=float) for v in (lo, hi)]
        if any(v.shape != m.shape for v in b):
            raise ValueError(f"{what}: lo / hi must have the shape of the mean {m.shape}, got {b[0].shape} and {b[1].shape}")
        return b[0], b[1]
    if ci is None:
        return m - h, m + h
    ci = np.asarray(ci, dtype=float)
    if ci.ndim == m.ndim + 1 and ci.shape[0] == 2:
        return ci[0], ci[1]
    return m - ci, m + ci


def _axes_width_pt(ax) -> float:
    return ax.bbox.width * 72.0 / ax.figure.dpi


def _axes_height_pt(ax) -> float:
    return ax.bbox.height * 72.0 / ax.figure.dpi


def _text_pt(ax, s, fs: float) -> float:
    """Width in points of s at size fs, measured with the figure's renderer (a per-character estimate is 30% off
    for digits and brackets, enough to rotate labels that fit)."""
    try:
        t = ax.text(0, 0, str(s), fontsize=fs)
        try:
            return t.get_window_extent(ax.figure._get_renderer()).width * 72.0 / ax.figure.dpi
        finally:
            t.remove()
    except Exception:
        return max(len(line) for line in str(s).split("\n")) * 0.55 * fs


def _set_xticklabels(ax, labels, rotate=None) -> None:
    """Category labels on x: horizontal when the widest fits its slot at the current axes width, else rotated 40
    degrees, or 90 when the slots are too narrow for slanted lines to clear each other."""
    labels = [str(s) for s in labels]
    fs = float(_rc("xtick.labelsize")) if not isinstance(_rc("xtick.labelsize"), str) else float(_rc("font.size"))
    widest = max((_text_pt(ax, s, fs) for s in labels), default=0.0)
    lo, hi = sorted(ax.get_xlim())
    slot = _axes_width_pt(ax) / max(hi - lo, 1e-9)                # points per category step
    if rotate is None:
        rotate = 0 if widest <= slot - 0.4 * fs else (40 if slot >= 1.9 * fs else 90)
    ax.set_xticklabels(labels, rotation=rotate, ha="right" if rotate else "center", va="center" if rotate == 90 else "top",
                       rotation_mode="anchor" if rotate else "default")


def _no_minus_zero(s: str) -> str:
    """"-0" / "-0.00" (a small negative value after rounding) -> "0" / "0.00"."""
    try:
        return s[1:] if s[:1] in "-+−" and float(s[1:]) == 0 else s
    except ValueError:
        return s


def _txt(s) -> str:
    """A formatted number as printed in a panel: no "-0.00", and the minus glyph of the tick labels beside it."""
    import re
    s = _no_minus_zero(str(s))
    return re.sub(r"-(?=[\d.])", "−", s) if _rc("axes.unicode_minus") else s


def _ink_caps(container):
    """matplotlib can leave the (never drawn) face of the cap markers on the default colour cycle, which the
    .fig.json record would list as an off-palette #1F77B4: give each cap face its own edge colour."""
    for cap in (container.lines[1] if container is not None else ()):
        cap.set_markerfacecolor(cap.get_markeredgecolor())
    return container


def _seg_caps(ax, x, y, err, horizontal: bool, half_pt: float, color, lw: float, zorder):
    """End caps as ONE LineCollection of strokes sized in points (2 * half_pt long) at the bounds that exist.
    matplotlib draws caps as "|" / "_" markers; every series then owns the same marker in its colour, and the
    record's grey-pair check can no longer tell that the series differ by their data marker."""
    from matplotlib.collections import LineCollection
    from matplotlib.transforms import Affine2D
    ends = []
    for side, sign in ((0, -1.0), (1, 1.0)):
        ok = np.isfinite(err[side]) & np.isfinite(x) & np.isfinite(y)
        ends += [(u + sign * e, v) if horizontal else (u, v + sign * e) for u, v, e in zip(x[ok], y[ok], err[side][ok])]
    if not ends or not half_pt > 0:
        return None
    seg = [(0.0, -half_pt), (0.0, half_pt)] if horizontal else [(-half_pt, 0.0), (half_pt, 0.0)]
    return ax.add_collection(LineCollection([seg], offsets=ends, offset_transform=ax.transData, colors=[color], linewidths=lw, zorder=zorder,
                                            transform=Affine2D().scale(1 / 72.0) + ax.figure.dpi_scale_trans, capstyle="butt"), autolim=False)


def _errorbar(ax, x, y, yerr=None, xerr=None, seg_caps: bool = False, **kw) -> list:
    """ax.errorbar that draws only the bounds that exist. err = half-widths (N,) or (2, N) = (minus, plus). A NaN
    half-width leaves that side without bar and cap: turned into 0 it would look like a perfectly precise
    estimate. seg_caps=True draws the caps with _seg_caps (templates whose series differ by marker).
    Returns the ErrorbarContainers (the first one holds the markers / line)."""
    key, err = ("yerr", yerr) if yerr is not None else ("xerr", xerr)
    x, y = np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(y, dtype=float))
    if err is None:
        return [_ink_caps(ax.errorbar(x, y, **kw))]
    err = np.asarray(err, dtype=float)
    err = np.array(np.broadcast_to(err if err.ndim == 2 else np.atleast_1d(err)[None], (2, len(x))))
    caps = None
    if seg_caps:
        cap = float(kw.pop("capsize", 0) or 0)
        thick = kw.pop("capthick", None)
        caps = _seg_caps(ax, x, y, err, key == "xerr", cap, kw.get("ecolor", kw.get("color", _INK)),
                         float(_rc("lines.markeredgewidth")) if thick is None else thick, kw.get("zorder", 2))
    both = np.isfinite(err).all(axis=0) & np.isfinite(x) & np.isfinite(y)
    out = [_ink_caps(ax.errorbar(x, y, **{key: np.where(both, err, np.nan)}, **kw))]
    out[0]._pp_caps = caps                                        # not part of the container: kept for a later restyle
    half_kw = {"ecolor": kw.get("ecolor", kw.get("color", _INK)), "elinewidth": kw.get("elinewidth", kw.get("lw", kw.get("linewidth"))),
               **{k: kw[k] for k in ("capsize", "capthick", "zorder") if k in kw}}
    for side in (0, 1):                                           # one bound only: half a bar with its one cap
        sel = np.isfinite(err[side]) & ~both & np.isfinite(x) & np.isfinite(y)
        if sel.any():
            half = np.zeros((2, int(sel.sum())))
            half[side] = err[side, sel]
            c = _ink_caps(ax.errorbar(x[sel], y[sel], **{key: half}, fmt="none", **half_kw))
            if len(c.lines[1]) == 2:
                c.lines[1][1 - side].remove()                     # caps come as (minus side, plus side)
            out.append(c)
    return out


def _hintervals(ax, est, y, lo, hi, st: dict, *, capsize: float = 0.0, label=None, zorder=3):
    """Points with horizontal intervals as ONE Line2D (interval and marker together) + caps: the series' marker
    then belongs to its stroke colour too, so the record sees that two series differ by marker even when the
    marker face has another colour than the stroke (the baseline role). A missing bound gives half an interval
    without cap; a point with no finite estimate is skipped. Returns the Line2D."""
    est, y, lo, hi = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (est, y, lo, hi))
    ok = np.isfinite(est) & np.isfinite(y)
    est, y, lo, hi = est[ok], y[ok], lo[ok], hi[ok]
    if ((lo > est) | (hi < est)).any():
        raise ValueError("an estimate lies outside its interval: lo / hi are absolute bounds (not half-widths) with lo <= estimate <= hi")
    xs = np.column_stack([np.where(np.isfinite(lo), lo, est), est, np.where(np.isfinite(hi), hi, est), np.full(len(est), np.nan)]).ravel()
    line, = ax.plot(xs, np.repeat(y, 4), color=_stroke(st), ls="-", lw=1.2 * _k(), solid_capstyle="butt", marker=st["marker"],
                    markevery=list(range(1, 4 * len(est), 4)), mfc=st["color"], mec=_INK, mew=0.4 * _k(), ms=4 * _k(), label=label, zorder=zorder)
    # thin caps (the marker edge width, as ax.errorbar gave them): at the 1.0 pt default two caps of an interval
    # narrower than the marker cover it, and a round marker reads as a square blob
    _seg_caps(ax, est, y, np.vstack([est - lo, hi - est]), True, capsize, _stroke(st), 0.4 * _k(), zorder)
    return line


def _legend(ax, **kw):
    return ax.legend(**{"frameon": False, "fontsize": _fs(-1), "loc": "best", "handlelength": 1.6, "borderaxespad": 0.3,
                        "labelspacing": 0.3, "columnspacing": 0.9, **kw})


def _head_room(ax, frac: float = 0.14) -> None:
    """Room above the data for one line of text inside the axes."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))


def _before_draw(ax, fn) -> None:
    """Call fn(renderer) just before every draw of this Axes: the layout engines have then given it its final
    size, and no child has been drawn yet - the only moment at which something sized against the Axes (a legend
    row) can still be changed. Legends and limits chosen when a template runs are chosen against the Axes as it
    is THEN, before long row labels, a colour bar or the neighbours take their share."""
    hooks = getattr(ax, "_pp_before_draw", None)
    if hooks is None:
        hooks = ax._pp_before_draw = []
        draw = ax.draw

        def _draw(renderer=None, *args, **kw):
            if renderer is not None and ax.get_visible():
                for h in list(hooks):
                    h(renderer)
            return draw(renderer, *args, **kw)

        ax.draw = _draw
    hooks.append(fn)


_ROW0 = -0.5                                                     # upper edge of the first row of a row panel (the y axis is inverted)


def _head_cover(ax, zero_line=None) -> None:
    """Keep the legend row of a row panel (the part of the inverted y axis above _ROW0) clear: a white cover over
    the grid and the reference line there (under the spines and the data), and `zero_line` (an axvline) ended at
    the first row. Both follow the limits at every draw - a sharey sibling, or the legend row itself, can change
    them after this panel was made. One cover per Axes."""
    from matplotlib.patches import Rectangle
    st = getattr(ax, "_pp_head", None)
    if st is None:
        cover = Rectangle((0, _ROW0), 1, 0, transform=ax.get_yaxis_transform(), facecolor="white", edgecolor="none", lw=0, zorder=1.5, visible=False)
        cover.set_in_layout(False)
        ax.add_artist(cover)
        st = ax._pp_head = {"cover": cover, "lines": []}

        def update(renderer):
            lo, hi = sorted(ax.get_ylim())
            head = lo < _ROW0 - 0.15 and ax.yaxis_inverted()     # a real legend row, not the sliver above thin bars
            st["cover"].set_visible(bool(head))
            if head:
                st["cover"].set_bounds(0, lo, 1, _ROW0 - lo)
            for ln in st["lines"]:
                ln.set_ydata([0, (hi - _ROW0) / (hi - lo) if head else 1])

        _before_draw(ax, update)
    if zero_line is not None:
        st["lines"].append(zero_line)


def _legend_row(ax, lk: dict, top_of, base_top: float, frac_of, cap: float, max_rows, what: str) -> None:
    """The in-axes legend row of a row panel, checked against the Axes as it is finally laid out. The template
    chose the number of columns and reserved the row when it ran; at every draw this
      - takes columns away while the legend is wider than the Axes (the entries are stacked instead and the
        reserved row grows: top_of(frac) is the upper y limit for a legend row of that share of the axes height),
      - then, in one column, breaks the labels that are still too long at spaces into 2 or 3 lines,
      - gives the row more height when the legend is higher than what was reserved,
      - and, when a label does not fit even so, or the legend would take more than `cap` of the axes height (or
        more than max_rows lines), removes the legend, gives the row back and warns: the handles are still on the
        Axes for ONE legend outside the panels (ax.get_legend_handles_labels() -> pp.legend_axis / fig.legend).
    Columns are only ever taken away and the legend is kept out of the layout, so repeated draws settle."""
    import warnings
    handles, labels = ax.get_legend_handles_labels()
    state = {"leg": ax.get_legend(), "ncol": int(lk.get("ncol", 1)), "labels": list(labels), "dropped": False}
    state["leg"].set_in_layout(False)                             # it lives inside the Axes; a too-wide one must not squeeze the panel
    fs = _fs(-1)

    def set_top(top):
        lo, hi = sorted(ax.get_ylim())
        if abs(lo - top) > 1e-9:
            ax.set_ylim(hi, top)

    def build(ncol, labs):
        leg = _legend(ax, handles=handles, labels=labs, **{**lk, "ncol": ncol})
        leg.set_in_layout(False)
        return leg

    def check(renderer):
        if state["dropped"]:
            warnings.warn(state["dropped"], stacklevel=2)        # at every draw, as long as it holds: finalize records the warnings of its own draws
            return
        leg = state["leg"]
        if leg is None or ax.get_legend() is not leg or not leg.get_visible():
            return                                                # the caller replaced or removed it: theirs now
        W, H = ax.bbox.width, ax.bbox.height
        if not (W > 0 and H > 0):
            return                                                # a failed layout: nothing to fit against
        px = ax.figure.dpi / 72.0
        ncol, labs, changed = state["ncol"], state["labels"], False
        box = leg.get_window_extent(renderer)
        while ncol > 1 and box.width > W:
            ncol, changed = ncol - 1, True
            leg = build(ncol, labs)
            box = leg.get_window_extent(renderer)
        if box.width > W and all("\n" not in s for s in labs):   # one column and still too wide: break the long labels at spaces
            words = [_Words(ax, s, fs) for s in labs]
            room = W / px - (box.width / px - max(w.width for w in words))      # for the text: the Axes less handle and padding
            fit = lambda w: next((r for r in (w.balanced(k) for k in (1, 2, 3)) if max(x for _, x in r) <= room), w.balanced(3))
            wrapped = ["\n".join(t for t, _ in fit(w)) for w in words]      # each label in as few lines as hold it
            if wrapped != labs:
                labs, changed = wrapped, True
                leg = build(ncol, labs)
                box = leg.get_window_extent(renderer)
        state["leg"], state["ncol"], state["labels"] = leg, ncol, labs
        lines = -(-len(labs) // ncol) if ncol > 1 else sum(s.count("\n") + 1 for s in labs)
        lo, hi = sorted(ax.get_ylim())
        have = (_ROW0 - lo) / (hi - lo) * H                      # the row reserved so far, in pixels
        need = box.height + 1.0 * px
        frac = None
        if changed or need > have:
            frac = max(frac_of(lines, H / px), need / H)
        if box.width > W or (frac is not None and frac > cap) or (max_rows and lines > max_rows):
            mm = 25.4 / ax.figure.dpi
            leg.remove()
            state["leg"] = None
            set_top(base_top)
            why = (f"an entry needs {box.width * mm:.0f} of the panel's {W * mm:.0f} mm" if box.width > W
                   else f"its {lines} lines take over {cap:.0%} of the panel's height" if frac is not None and frac > cap else f"it needs {lines} lines")
            state["dropped"] = (f"{what}: the legend row is left out ({why}). Use legend=False and one shared legend (pp.legend_axis / "
                                "fig.legend), shorter series labels, or a wider panel")     # under 200 characters, as above
            warnings.warn(state["dropped"], stacklevel=2)
            return
        if frac is not None:
            set_top(top_of(frac))

    _before_draw(ax, check)


# ── panels ──
def strip_ci(ax, groups, labels=None, colors=None, *, ci=None, seed: int = 0, jitter: float = 0.14, ref=None,
             show_n: bool = False, rotate=None) -> dict:
    """One value per unit in a few groups: every unit as a point (seeded jitter) + the mean and its 95% CI.
    groups = list of 1-D arrays (unequal lengths allowed). ref draws a dotted reference line (e.g. chance).
    Points shrink and fade as a group grows: comfortable up to ~100 units per group, readable to ~300; above ~100
    violin_points is the alternative, above ~300 the form. Returns the statistics."""
    groups = [np.asarray(g, dtype=float).ravel() for g in groups]
    groups = [g[np.isfinite(g)] for g in groups]
    k = len(groups)
    st = _styles("ours" if colors is None else colors, k, vary=False)   # x separates the groups
    stats = [mean_ci(g) if len(g) else (np.nan, np.nan) for g in groups]
    m = np.array([float(s[0]) for s in stats])
    lo, hi = _bounds(ci, m, np.array([float(s[1]) for s in stats]))
    gen = ps.rng(seed)
    for i, g in enumerate(groups):
        n = max(len(g), 1)
        ms = float(np.clip(3.4 * (40.0 / n) ** 0.25, 1.6, 3.6)) * _k()
        ax.plot(i + gen.uniform(-jitter, jitter, len(g)), g, ls="none", marker=st[i]["marker"], ms=ms, mec="none",
                color=_stroke(st[i]), alpha=float(np.clip(0.75 * (40.0 / n) ** 0.35, 0.25, 0.75)), zorder=2)
    ok = np.isfinite(m)
    _errorbar(ax, np.arange(k)[ok] + jitter + 0.14, m[ok], yerr=np.vstack([m - lo, hi - m])[:, ok], fmt="o", color=_INK, mfc="white",
              ms=4.2 * _k(), mew=1.1 * _k(), lw=1.2 * _k(), capsize=2.5 * _k(), zorder=4)
    if ref is not None:
        ax.axhline(ref, color=_INK, lw=0.7 * _k(), ls=":", zorder=1)
    ax.set_xlim(-0.5, k - 0.5 + 0.12)
    ax.set_xticks(range(k))
    labels = [f"group {i + 1}" for i in range(k)] if labels is None else list(labels)
    _set_xticklabels(ax, [f"{s}\n(n = {len(g)})" for s, g in zip(labels, groups)] if show_n else labels, rotate)
    ps.style_axes(ax)
    return {"mean": m, "lo": lo, "hi": hi, "n": [len(g) for g in groups]}


def _kde(g: np.ndarray, grid: np.ndarray, bw=None) -> np.ndarray:
    """Gaussian kernel density of the sample g on grid (numpy only). bw = bandwidth in data units; None =
    Silverman's rule 0.9 * min(sd, IQR / 1.34) * n ** -0.2. Above 4000 values the sample is binned first."""
    n = len(g)
    if bw is None:
        q1, q3 = np.percentile(g, [25, 75])
        spread = min(v for v in (np.std(g, ddof=1), (q3 - q1) / 1.34) if v > 0) if (np.std(g, ddof=1) > 0 or q3 > q1) else 0.0
        bw = 0.9 * spread * n ** -0.2
    if not bw > 0:
        return np.zeros(len(grid))
    if n > 4000:
        w, edges = np.histogram(g, bins=512)
        c = 0.5 * (edges[:-1] + edges[1:])
    else:
        w, c = np.ones(n), g
    return (np.exp(-0.5 * ((grid[:, None] - c[None]) / bw) ** 2) * w[None]).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))


def violin_points(ax, groups, labels=None, colors=None, *, stat: str = "mean", ci=None, points: int = 50, seed: int = 0,
                  width: float = 0.8, bw=None, ref=None, show_n: bool = False, rotate=None) -> dict:
    """One value per unit in a few LARGE groups (more than ~100 units each; strip_ci is comfortable up to ~100 per
    group and readable to ~300): the density outline of every group, cut at the range of its data, a seeded
    sample of `points` individual units inside it (all of them when the group has no more), and on top the
    mean with its 95% CI (stat="mean") or the median with the quartiles as a thick bar (stat="median").
    groups = list of 1-D arrays (unequal lengths allowed, NaN dropped). Every outline is scaled to the same
    largest width (`width` of the group step), so widths compare shapes, not group sizes - show_n=True prints n
    under the labels. colors as in strip_ci (default: every group "ours"; the group's marker is the second
    channel of its points, its line style that of the outline). ci = half-widths or (lo, hi) of the mean.
    bw = kernel bandwidth in data units (default: Silverman's rule per group). ref draws a dotted reference
    line. A group with fewer than 5 units or without spread gets no outline: all its units are drawn.
    Say in the caption how many units are shown ("50 of n units drawn"). Returns the statistics."""
    if stat not in ("mean", "median"):
        raise ValueError(f"violin_points: stat must be 'mean' or 'median', got {stat!r}")
    groups = [np.asarray(g, dtype=float).ravel() for g in groups]
    groups = [g[np.isfinite(g)] for g in groups]
    k = len(groups)
    st = _styles("ours" if colors is None else colors, k, vary=False)   # x separates the groups
    stats = [mean_ci(g) if len(g) else (np.nan, np.nan) for g in groups]
    m = np.array([float(s[0]) for s in stats])
    lo, hi = _bounds(ci, m, np.array([float(s[1]) for s in stats]))
    q = np.array([np.percentile(g, [25, 50, 75]) if len(g) else [np.nan] * 3 for g in groups], dtype=float).reshape(k, 3)
    gen = ps.rng(seed)
    half, drawn = 0.5 * width, []
    for i, g in enumerate(groups):
        c = _stroke(st[i])
        body = len(g) >= 5 and np.ptp(g) > 0
        if body:
            grid = np.linspace(g.min(), g.max(), 200)
            d = _kde(g, grid, bw)
            body = bool(d.max() > 0)
        if body:
            hw = half * d / d.max()
            ax.fill_betweenx(grid, i - hw, i + hw, facecolor=c, alpha=0.16, lw=0, zorder=1.5)
            ax.plot(np.r_[i - hw, (i + hw)[::-1], i - hw[0]], np.r_[grid, grid[::-1], grid[0]], color=c, ls=st[i]["linestyle"], lw=0.9 * _k(),
                    solid_joinstyle="miter", zorder=2.5)
            pick = g if len(g) <= points else g[np.sort(gen.choice(len(g), max(int(points), 0), replace=False))]
            px = i + gen.uniform(-0.8, 0.8, len(pick)) * np.interp(pick, grid, hw)
        else:                                                    # too few units for a density: the units themselves
            pick = g
            px = i + gen.uniform(-0.14, 0.14, len(pick))
        drawn.append(int(len(pick)))
        n = max(len(pick), 1)
        ax.plot(px, pick, ls="none", marker=st[i]["marker"], ms=float(np.clip(3.0 * (40.0 / n) ** 0.25, 1.6, 3.2)) * _k(), mec="none", color=c,
                alpha=float(np.clip(0.75 * (40.0 / n) ** 0.35, 0.35, 0.75)), zorder=2)
    xs = np.arange(k, dtype=float)
    if stat == "mean":
        ok = np.isfinite(m)
        _errorbar(ax, xs[ok], m[ok], yerr=np.vstack([m - lo, hi - m])[:, ok], fmt="o", color=_INK, mfc="white", ms=4.2 * _k(), mew=1.1 * _k(),
                  lw=1.2 * _k(), capsize=2.5 * _k(), zorder=4)
    else:
        ok = np.isfinite(q[:, 1])
        ax.vlines(xs[ok], q[ok, 0], q[ok, 2], color=_INK, lw=2.6 * _k(), zorder=4, capstyle="butt")
        ax.plot(xs[ok], q[ok, 1], ls="none", marker="o", color=_INK, mfc="white", ms=4.2 * _k(), mew=1.1 * _k(), zorder=4.5)
    if ref is not None:
        ax.axhline(ref, color=_INK, lw=0.7 * _k(), ls=":", zorder=1)
    ax.set_xlim(-0.5 - 0.1 * width, k - 0.5 + 0.1 * width)
    ax.set_xticks(range(k))
    labels = [f"group {i + 1}" for i in range(k)] if labels is None else list(labels)
    _set_xticklabels(ax, [f"{s}\n(n = {len(g)})" for s, g in zip(labels, groups)] if show_n else labels, rotate)
    ps.style_axes(ax)
    return {"mean": m, "lo": lo, "hi": hi, "median": q[:, 1], "q1": q[:, 0], "q3": q[:, 2], "n": [len(g) for g in groups],
            "n_points": drawn, "stat": stat}


def paired_slope(ax, a, b, labels=("A", "B"), color=None, *, ci=None, annotate: bool = True, fmt: str = "{:+.2f}") -> dict:
    """The same units under two conditions: one grey line per unit, the mean of each condition with its 95% CI and
    the mean paired change (CI of the differences) printed in the panel. ci = half-width or (lo, hi) of the change."""
    from matplotlib.collections import LineCollection
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("paired_slope needs one value per unit in both conditions")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    st = _styles(color, 1)[0]
    alpha = float(np.clip(14.0 / max(n, 1), 0.15, 0.7))
    ax.add_collection(LineCollection([[(0, u), (1, v)] for u, v in zip(a, b)], colors=_UNIT_GREY, linewidths=0.6 * _k(), alpha=alpha, zorder=1))
    ax.plot(np.r_[np.zeros(n), np.ones(n)], np.r_[a, b], ls="none", marker="o", ms=2.0 * _k(), mec="none", color=_UNIT_GREY, alpha=min(1.0, alpha + 0.15), zorder=2)
    (ma, ha), (mb, hb) = mean_ci(a), mean_ci(b)
    _errorbar(ax, [0, 1], [ma, mb], yerr=np.array([ha, hb], dtype=float), color=_stroke(st), mfc=st["color"], marker=st["marker"],
              ls=st["linestyle"], lw=1.8 * _k(), ms=4.5 * _k(), mec=_INK, mew=0.6 * _k(), capsize=2.5 * _k(), zorder=4)
    md, hd = mean_ci(b - a)
    dlo, dhi = _bounds(ci, md, hd)
    ax.set_xlim(-0.45, 1.45)
    ax.set_xticks([0, 1])
    _set_xticklabels(ax, labels)
    ax.autoscale_view(scalex=False)
    ps.style_axes(ax)
    if annotate:
        num = lambda v: _txt(fmt.format(float(v)))
        has_ci = bool(np.isfinite(dlo) and np.isfinite(dhi))       # one unit has no interval: print none
        parts = ([f"change {num(md)}"] if np.isfinite(md) else []) + [(f"[{num(dlo)}, {num(dhi)}], " if has_ci else "") + f"n = {n}"]
        two = has_ci and _text_pt(ax, " ".join(parts), _fs(-1)) > 0.95 * _axes_width_pt(ax)      # a narrow panel: the text would leave the axes
        _head_room(ax, 0.26 if two else 0.14)
        ax.text(0.5, 0.985, ("\n" if two else " " if has_ci else ", ").join(parts), transform=ax.transAxes, ha="center", va="top",
                fontsize=_fs(-1), linespacing=1.15)
    return {"mean": (float(ma), float(mb)), "change": float(md), "lo": float(dlo), "hi": float(dhi), "n": n}


def _dose_restyle(arts: dict, st: dict) -> None:
    c = _stroke(st)
    arts["line"].set(color=c, linestyle=st["linestyle"], marker=st["marker"], markerfacecolor=st["color"])
    if arts["band"] is not None:
        arts["band"].set_facecolor(c)
    if arts["units"] is not None:
        arts["units"].set_color(c)
    for cont in arts["ebar"]:
        if getattr(cont, "_pp_caps", None) is not None:
            cont._pp_caps.set_color(c)
        for cap in cont.lines[1]:
            cap.set(color=c, markerfacecolor=c, markeredgecolor=c)
        for col in cont.lines[2]:
            col.set_color(c)


def dose_curve(ax, x, Y, label=None, color=None, individual=False, *, style=None, marker=None, linestyle=None, ci=None,
               lo=None, hi=None, band: bool = True, max_individual: int = 30, seed: int = 0, zero_line: bool = False) -> dict:
    """An ordered x (dose level, training size): mean line + 95% CI band. Y = units x levels (or a 1-D mean with
    ci= or lo= / hi=). Call once per series on the same Axes, then ax.legend().
    Interval: 1.96 * SEM across units unless the caller gives one - ci= (half-widths, or (lo, hi) stacked) or
    lo= / hi= (absolute bounds per level, e.g. the run's bootstrap CI; they replace the SEM also when Y is 2-D).
    Style: color= a role / PALETTE key / hex / style dict, or style= a style dict or the aggregator's table
    {label: style dict} (looked up by label). A role or a full style dict is drawn as given. Every other series
    takes the first marker and the first line style that no earlier series on this Axes uses (o s ^ D ..., - --
    -. : ...), so successive calls never repeat one; marker= / linestyle= fix them by hand. When a fixed style
    arrives after a series that holds its marker or line style only by position, that earlier series moves to
    the next free one (so read the styles off the legend, or fix them all in a table). Series left without any
    colour are restyled together as ps.categorical(number of them) the moment a second one arrives (a lone one
    is "ours").
    individual=True adds one faint line per unit when there are at most max_individual units (more would only
    make a grey slab); individual=k (an int) draws a seeded random subset of k units instead - say "k of n
    shown" in the caption. band=False: error bars.
    The x ticks are put on the levels when these are at most 8 and evenly spaced; for log-spaced levels call
    ax.set_xscale("log") (before or after) - on a linear axis their labels would pile up at the left end."""
    from matplotlib.collections import LineCollection
    x = np.asarray(x, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float)
    m, h = (Y, np.full(Y.shape, np.nan)) if Y.ndim == 1 else mean_ci(Y)
    if len(m) != len(x):
        raise ValueError(f"Y has {len(m)} levels for {len(x)} x values (Y is units x levels)")
    own = ci is not None or lo is not None or hi is not None
    lo, hi = _bounds(ci, m, h, lo, hi, "dose_curve")
    spec = _spec(style, color, [label], 1, "dose_curve")
    spec = spec[0] if isinstance(spec, list) else spec
    auto = spec is None
    earlier = _on_axes(ax)
    given = {k: v for k, v in (("marker", marker), ("linestyle", linestyle)) if v is not None}    # the caller's own, as given
    fixed = {**(dict(ps.ROLE_STYLE["ours"]) if not earlier else {"color": ps.categorical(1)[0]["color"]}), **given} if auto else {**_one_style(spec), **given}
    _make_way(ax, fixed)
    st = _styles([fixed], 1, taken=_taken(ax))[0]                # channels the spec does not fix: the first ones free on this Axes
    c = _stroke(st)
    arts = {"units": None, "band": None, "ebar": []}
    n_units = int(Y.shape[0]) if Y.ndim == 2 else 0
    shown = np.arange(0)
    if n_units and individual is True and n_units <= max_individual:
        shown = np.arange(n_units)
    elif n_units and individual is not True and individual is not False and int(individual) > 0:
        shown = np.sort(ps.rng(seed).choice(n_units, min(int(individual), n_units), replace=False))
    if len(shown):
        arts["units"] = ax.add_collection(LineCollection([np.column_stack([x, u]) for u in Y[shown]], colors=c, linewidths=0.5 * _k(), alpha=0.35, zorder=1))
    has_ci = bool((np.isfinite(lo) | np.isfinite(hi)).any())
    if has_ci and band:
        arts["band"] = ax.fill_between(x, lo, hi, color=c, alpha=0.2, lw=0, zorder=2)
    elif has_ci:
        arts["ebar"] = _errorbar(ax, x, m, yerr=np.vstack([m - lo, hi - m]), fmt="none", ecolor=c, lw=1.0 * _k(), capsize=2 * _k(), zorder=3,
                                 seg_caps=True)
    arts["line"], = ax.plot(x, m, color=c, mfc=st["color"], ls=st["linestyle"], marker=st["marker"], lw=1.4 * _k(), ms=4 * _k(), mec=_INK,
                            mew=0.4 * _k(), label=label, zorder=3)
    entry = {"line": arts["line"], "style": st, "auto": auto, "arts": arts, "free": {"marker", "linestyle"} - set(fixed)}
    ax._pp_series = earlier + [entry]
    autos = [e for e in ax._pp_series if e["auto"]]
    if auto and len(autos) > 1:                                  # several series without a colour: categories, never all "ours"
        cats = ps.categorical(len(autos))
        if len(autos) < len(ax._pp_series):                      # beside styled series: keep clear of their markers and line styles
            cats = _styles([{"color": s["color"]} for s in cats], len(cats), taken=_taken(ax, skip=autos))
        for e, s in zip(autos, cats):
            e["style"] = s
            _dose_restyle(e["arts"], s)
        st = entry["style"]
    ax.autoscale_view()
    if zero_line and not any(ln.get_gid() == "zero-line" for ln in ax.lines):
        ax.axhline(0, color=_INK, lw=0.6 * _k(), zorder=1, gid="zero-line")
    even = len(x) < 3 or np.ptp(np.diff(np.sort(x))) <= 1e-6 * np.ptp(x)
    if len(x) <= 8 and even and ax.get_xscale() == "linear":
        ax.set_xticks(x)
    ps.style_axes(ax)
    return {"mean": m, "lo": lo, "hi": hi, "n": n_units if Y.ndim == 2 else None, "individual_drawn": bool(len(shown)),
            "n_individual": int(len(shown)), "ci_source": "caller" if own else ("1.96 x SEM" if has_ci else None), "style": dict(st)}


def forest(ax, estimates, lo, hi, labels, *, colors=None, ref: float = 0.0, show_labels: bool = True,
           annotate: bool = False, fmt: str = "{:.2f}") -> None:
    """Several effect sizes with intervals: a point and a horizontal CI per row (first row on top), reference line
    at ref. None / NaN rows stay empty, so several forests can share one list of rows: give every forest the
    full row list and show_labels=False on all but the first - with or without sharey (show_labels=False only
    hides this Axes' tick labels; it never touches the labels a shared y axis holds). A row with one bound
    missing gets half a bar. colors = one role / colour, or one per row. annotate prints "estimate [lo, hi]" on
    the right. One estimate per row; several series per row: interval_rows."""
    f = lambda v: np.array([np.nan if u is None else float(u) for u in v], dtype=float)
    est, lo, hi = f(estimates), f(lo), f(hi)
    n = len(est)
    st = _styles("ours" if colors is None else colors, n, vary=False)   # the row separates the estimates
    for i in range(n):
        if not np.isfinite(est[i]):
            continue
        _hintervals(ax, est[i], i, lo[i], hi[i], st[i], capsize=2.5 * _k())
        if annotate:
            b = [_txt(fmt.format(v)) if np.isfinite(v) else "n/a" for v in (lo[i], hi[i])]     # a missing bound is said, not printed as nan
            ax.annotate(_txt(fmt.format(est[i])) + (f" [{b[0]}, {b[1]}]" if b != ["n/a", "n/a"] else ""), xy=(1, i), xycoords=ax.get_yaxis_transform(),
                        xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=_fs(-1), annotation_clip=False)
    _ref_line(ax, ref)
    _row_axis(ax, labels, n, show_labels)


def _ref_line(ax, ref, frac: float = 0.06) -> None:
    """The vertical reference line of a row panel. When every interval lies on one side of it, the autoscaled
    limit can end a hair beyond the line, which then reads as a doubled axis: keep it frac of the width clear of
    both edges (only while the x limits are still autoscaled - limits the caller has set are left alone)."""
    if ref is None:
        return
    ax.axvline(ref, color=_INK, lw=0.6 * _k(), zorder=1)
    if ax.get_xscale() != "linear" or not ax.get_autoscalex_on() or ax.xaxis_inverted():
        return
    ax.autoscale_view(scaley=False)
    x0, x1 = ax.get_xlim()
    if x0 <= ref <= x1 and x1 > x0:
        lo = min(x0, ref - frac * (x1 - ref) / (1 - frac))
        hi = max(x1, ref + frac * (ref - lo) / (1 - frac))
        if (lo, hi) != (x0, x1):
            ax.set_xlim(lo, hi)


def _row_axis(ax, labels, n: int, show_labels: bool, top: float = -0.5) -> None:
    """The y axis of a row panel (forest, interval_rows): row 0 on top, no tick marks, dotted x grid. Hiding the
    labels is done per Axes (labelleft), not by blanking them: with sharey the tick labels belong to all the
    Axes of the group, and blank ones would wipe the labelled panel too."""
    if len(labels) != n:
        raise ValueError(f"{len(labels)} row labels for {n} rows")
    shared = len(ax.get_shared_y_axes().get_siblings(ax)) > 1
    if shared and ax.yaxis_inverted() and abs(max(ax.get_ylim()) - (n - 0.5)) < 1e-9:
        top = min(top, min(ax.get_ylim()))                       # a sibling already made head room (its legend row): keep it
    ax.set_ylim(n - 0.5, top)
    if show_labels:
        ax.set_yticks(range(n))
        ax.set_yticklabels([str(s) for s in labels])
    elif not shared or list(ax.get_yticks()) != list(range(n)):
        ax.set_yticks(range(n))                                  # shared and already set by the labelled panel: leave its labels alone
    if not show_labels:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)


def _grid(v) -> np.ndarray:
    """rows x series floats from nested lists / arrays, None -> NaN; a 1-D input is one series."""
    a = np.asarray(v, dtype=object)
    a = np.array([np.nan if u is None else float(u) for u in a.ravel()], dtype=float).reshape(a.shape)
    return a[:, None] if a.ndim == 1 else a


def interval_rows(ax, est, lo, hi, row_labels, series_labels=None, *, colors=None, style=None, ref: float = 0.0,
                  separators: bool = True, show_labels: bool = True, legend: bool = True, width: float = 0.62,
                  capsize: float = 0.0, legend_kw=None) -> dict:
    """Several estimates with intervals PER ROW: rows x series points with horizontal intervals, the series
    dodged inside each row (first series on top), a reference line at ref, thin separators between rows. The
    form for "loss vs two repairs per decoder", "three models per dataset" - forest holds one estimate per row,
    grouped bars would hide the intervals.
    est, lo, hi = rows x series (absolute bounds, not half-widths; a 1-D list is one series); None / NaN leaves
    the place empty, one missing bound gives half an interval. The second channel is the marker, one per
    series: colors= as everywhere, or style= a list of style dicts or the aggregator's table {series label:
    style dict}. legend=True puts the series legend in a row of its own above the first data row (inside the
    Axes; the row axis is extended for it); legend_kw={"loc": ...} places it yourself. The row is fitted to the
    panel as it is finally laid out, at every draw: columns are stacked into rows while the legend is wider
    than the Axes and the row grows with them; when one entry alone is wider than the Axes, or the rows would
    take over half its height, the legend is left out, the row is given back and a UserWarning (in the record's
    layout_warnings) asks for one shared legend - the return value holds the "handles" and "labels" for it.
    "legend_rows" in the return value is the row count reserved at the call; the draw may change it or give the
    row back (then 0 rows remain), so do not size the figure from it.
    Several panels over the same rows: show_labels=False on all but the first and ONE legend - legend=False
    everywhere and fig.legend / pp.legend_axis(cell, r["handles"], r["labels"]), or legend=True on the first
    panel of a sharey=True row (without sharey the legend row would shift that panel's rows). capsize > 0
    (points at 9 pt) adds end caps."""
    E, L, H = _grid(est), _grid(lo), _grid(hi)
    if E.ndim != 2 or L.shape != E.shape or H.shape != E.shape:
        raise ValueError(f"interval_rows: est, lo and hi must all be rows x series; got {E.shape}, {L.shape}, {H.shape}")
    R, S = E.shape
    series_labels = [None] * S if series_labels is None else list(series_labels)
    if len(series_labels) != S:
        raise ValueError(f"interval_rows: {len(series_labels)} series labels for {S} series (est is rows x series)")
    sts = _styles(_spec(style, colors, series_labels, S, "interval_rows"), S)
    ypos = np.arange(R)[:, None] + (np.arange(S)[None] - (S - 1) / 2) * (width / S)
    for s in range(S):                                           # a series with nothing in this panel still gets its legend entry
        _hintervals(ax, E[:, s], ypos[:, s], L[:, s], H[:, s], sts[s], capsize=capsize * _k(), label=series_labels[s])
    _ref_line(ax, ref)
    if separators:
        for r in range(1, R):
            ax.axhline(r - 0.5, color=ps.PALETTE["neutral"], lw=0.6 * _k(), zorder=0.5)
    lk, top, rows = dict(legend_kw or {}), _ROW0, 0
    show = legend and any(s is not None for s in series_labels)
    row = show and "loc" not in lk                               # the legend gets a row of its own above row 0
    fs = _fs(-1)
    frac_of = lambda k, h_pt: (k * 1.4 * fs + 6) / h_pt
    top_of = lambda frac: _ROW0 - frac / (1 - frac) * R
    if row:
        wd = sorted((_text_pt(ax, s, fs) + 3.0 * fs for s in series_labels if s is not None), reverse=True)
        ncol = len(wd)
        while ncol > 1 and sum(wd[:ncol]) > 0.98 * _axes_width_pt(ax):
            ncol -= 1
        lk = {"loc": "upper center", "ncol": ncol, **lk}
        rows = -(-len(wd) // max(int(lk["ncol"]), 1))
        top = top_of(min(frac_of(rows, _axes_height_pt(ax)), 0.5))
    _row_axis(ax, row_labels, R, show_labels, top)
    if row or min(ax.get_ylim()) < _ROW0 or len(ax.get_shared_y_axes().get_siblings(ax)) > 1:
        _head_cover(ax)                                          # this panel's legend row, or the one a sharey sibling makes: no reference line, no grid in it
    if show:
        lk = {"handletextpad": 0.3, **lk}
        _legend(ax, **lk)
        if row:                                                  # chosen against the Axes as it is now: checked again at every draw
            _legend_row(ax, lk, top_of, _ROW0, frac_of, 0.5, None, "interval_rows")
    handles, labels = ax.get_legend_handles_labels()
    return {"y": ypos, "styles": sts, "legend_rows": rows, "handles": handles, "labels": labels}


def _fit_cells(ax, texts: list, shape: tuple) -> None:
    """Show the cell numbers only while every one fits its cell. Decided inside each draw, just before the texts
    are drawn: the cell size is known only after finalize's layout (colour bar, labels), not when the panel is made.
    A draw that leaves them out says so with a UserWarning (finalize puts it into the record's layout_warnings):
    a heat map that silently lost its numbers still looks finished."""
    import warnings
    from matplotlib.artist import Artist

    class _Fit(Artist):
        def draw(self, renderer):
            for t in texts:
                t.set_visible(True)                               # an invisible text has no extent
            (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
            boxes = [t.get_window_extent(renderer) for t in texts]
            fit = all(b.width <= 0.96 * abs(x1 - x0) and b.height <= abs(y1 - y0) for b in boxes)
            for t in texts:
                t.set_visible(fit)
            if not fit:
                # under 200 characters: the gate shows that much of a recorded warning
                warnings.warn(f"annotated_heatmap: the numbers of the {shape[0]} x {shape[1]} cells do not fit and are NOT printed. Fewer columns, a "
                              "wider panel, shorter fmt, or annotate=True (print anyway) / annotate=False (colour only on purpose)", stacklevel=2)

    a = _Fit()
    a.set_zorder(min(t.get_zorder() for t in texts) - 0.5)
    a.set_in_layout(False)
    ax.add_artist(a)


_SLANT = 40.0                                                    # degrees of a slanted column label
_COL_MODES = ("horizontal", "wrapped", "slanted", "vertical", "key")


class _Words:
    """One category label measured once (in points, at the tick-label size): its lines as given, split into
    words, so that any wrapping can be sized later without a renderer (the layout engines ask for the tick
    labels while no drawing renderer is at hand)."""

    def __init__(self, ax, label, fs: float):
        self.text = str(label)
        self.lines = [ln.split(" ") for ln in self.text.split("\n")]
        self.w = {wd: _text_pt(ax, wd, fs) if wd else 0.0 for ln in self.lines for wd in ln}
        self.space = max(_text_pt(ax, "a a", fs) - _text_pt(ax, "aa", fs), 0.2 * fs)
        self.width = max(self._run(ln) for ln in self.lines)

    def _run(self, words) -> float:
        return sum(self.w[wd] for wd in words) + self.space * (len(words) - 1)

    def greedy(self, limit: float) -> list:
        """[(line, width)]: the given lines, each broken at spaces so that no line is wider than limit (a single
        word wider than limit stays whole)."""
        out = []
        for ln in self.lines:
            cur = []
            for wd in ln:
                if cur and self._run(cur + [wd]) > limit:
                    out.append(cur)
                    cur = []
                cur.append(wd)
            out.append(cur)
        return [(" ".join(c), self._run(c)) for c in out]

    def balanced(self, k: int) -> list:
        """[(line, width)] in at most k lines with the widest line as short as possible (never fewer lines than given)."""
        if k <= len(self.lines):
            return [(" ".join(ln), self._run(ln)) for ln in self.lines]
        runs = sorted({self._run(ln[i:j]) for ln in self.lines for i in range(len(ln)) for j in range(i + 1, len(ln) + 1)})
        for limit in runs:
            got = self.greedy(limit + 1e-6)
            if len(got) <= k and max(w for _, w in got) <= limit + 1e-6:
                return got
        return self.greedy(float("inf"))


def _col_depth(texts: list, level: int, words: list, fs: float) -> float:
    """How far below the axis the column labels `texts` of a level reach, in points."""
    import math
    if not texts:
        return 0.0
    n = max(t.count("\n") + 1 for t in texts)
    if level in (2, 3):
        long = max(max(w._run(ln.split(" ")) if all(x in w.w for x in ln.split(" ")) else w.width for ln in t.split("\n")) for w, t in zip(words, texts))
        return long if level == 3 else long * math.sin(math.radians(_SLANT)) + n * 1.2 * fs * math.cos(math.radians(_SLANT))
    return n * 1.2 * fs


def _col_plan(words: list, fs: float, slot: float, width: float, level: int, column: float = float("inf")):
    """Column labels at one level of the ladder for a slot (points per column), an axes width and a `column`
    height = axes height + depth of the labels now shown (all in points; the sum does not depend on the level
    shown, so the answer does not chase the layout): None when the level does not hold them legibly, else the
    list of texts.
      0 horizontal, as given: every label keeps half a letter height clear of its neighbours.
      1 horizontal, wrapped at spaces into at most 3 lines that fit the slot.
      2 slanted _SLANT degrees, right end at the tick, in as few lines (<= 3) as keep them short; neighbours
        stay a line height plus a little air apart, measured across the text.
      3 vertical, right end at the tick, in as few lines (<= 3) as the slot holds.
      4 numbered key: the codes 1..n (always possible).
    Slanted and vertical labels may take at most 45% of the column height (matrix + labels), never more than 14
    lines of text deep, but always 5: beyond that the labels are as large as the matrix they name, and the key
    is the better figure."""
    import math
    line = 1.2 * fs
    room = slot - 0.4 * fs
    deep = min(max(0.45 * column, 5 * fs), 14 * fs)
    sin, cos = math.sin(math.radians(_SLANT)), math.cos(math.radians(_SLANT))
    join = lambda rows: ["\n".join(t for t, _ in r) for r in rows]
    if level == 0:
        pairs = zip(words, words[1:]) if len(words) > 1 else [(words[0], words[0])]
        return [w.text for w in words] if all(0.5 * (a.width + b.width) + 0.5 * fs <= slot for a, b in pairs) else None
    if level == 1:
        rows = [w.greedy(room) for w in words]
        return join(rows) if all(len(r) <= 3 and max(x for _, x in r) <= room for r in rows) else None
    if level in (2, 3):
        across = slot * sin if level == 2 else slot              # room between neighbouring ticks across the text direction
        kmax = min(3, int((across - 0.2 * fs) / line))           # lines it holds with a fifth of a letter height of air
        for k in range(1, kmax + 1):
            rows = [w.balanced(k) for w in words]
            n = max(len(r) for r in rows)
            if n > kmax:
                continue
            long = max(x for r in rows for _, x in r)
            if level == 2 and long * sin + n * line * cos <= deep and long * cos <= 0.5 * slot + max(0.25 * width, 6 * fs):
                return join(rows)
            if level == 3 and long <= deep:
                return join(rows)
        return None
    codes = [str(i + 1) for i in range(len(words))]
    gap = lambda a, b: 0.5 * (len(a) + len(b)) * 0.56 * fs + 0.4 * fs      # digits are 0.556 em wide in Arial / Helvetica / DejaVu
    for step in (1, 2, 5, 10, 20, 50, 100):                      # too many columns for every code: 1, 5, 10, ... like a numeric axis
        shown = [i for i in range(len(codes)) if step == 1 or i == 0 or (i + 1) % step == 0]
        if all(gap(codes[a], codes[b]) <= (b - a) * slot for a, b in zip(shown, shown[1:])):
            break
    return [c if i in shown else "" for i, c in enumerate(codes)]


def _heatmap_labels(ax, im, row_labels, col_labels, col_key) -> None:
    """Tick labels of a heat map that are decided each time matplotlib asks for them - while a layout engine
    measures the Axes and again when it is drawn - from the size the Axes has at that moment. The choice made
    when the panel is created cannot be right: the colour bar, the neighbours and finalize's layout change the
    width afterwards. Columns walk the ladder of _col_plan; rows are wrapped at spaces when they take more than
    40% of the row (labels + Axes) and the rows are high enough. A level is left for a roomier one only with 10% to spare, and after four changes only towards
    the denser side, so that the layout passes settle. Labels the caller restyles afterwards are left alone."""
    import warnings
    from matplotlib.artist import Artist
    from matplotlib.ticker import Formatter
    size = lambda key: float(_rc(key)) if not isinstance(_rc(key), str) else float(_rc("font.size"))
    fsx, fsy = size("xtick.labelsize"), size("ytick.labelsize")
    cols, rows = [_Words(ax, s, fsx) for s in col_labels], [_Words(ax, s, fsy) for s in row_labels]
    same = [w.text for w in cols] == [w.text for w in rows]      # then the rows can carry the key themselves
    state = {"level": None, "changes": 0, "row_lines": 1, "row_changes": 0, "managed": True, "warned": False, "forced": col_key is True}
    im._pp_labels = {"state": state, "cols": [w.text for w in cols], "rows_carry_key": same}

    def geometry():
        (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
        k = 72.0 / ax.figure.dpi
        return abs(x1 - x0) * k, abs(y1 - y0) * k, _axes_width_pt(ax)

    def decide(slot, width, column):
        if state["forced"]:
            return 4
        allowed = range(5) if col_key is None else range(4)
        first = lambda scale, start=0: next((L for L in allowed if L >= start and
                                             _col_plan(cols, fsx, slot * scale, width * scale, L, column * scale) is not None), max(allowed))
        cur = state["level"]
        if cur is None:
            return first(1.0)
        if cur not in allowed or _col_plan(cols, fsx, slot * 1.03, width * 1.03, cur, column * 1.03) is None:
            return first(1.0, cur + 1) if cur < max(allowed) else cur
        roomier = first(0.9)
        return roomier if roomier < cur and state["changes"] < 4 else cur

    def style(axis, n, want):
        """Apply rotation and anchoring to the n tick labels; False when the caller has restyled them since."""
        for tick in axis.get_major_ticks(n):
            t = tick.label1
            mine = getattr(t, "_pp_style", None)
            now = (round(float(t.get_rotation()), 3), t.get_ha())
            if mine is not None and now != mine:
                return False
            if now != (want["rotation"], want["ha"]) or mine is None:
                t.set(**want)
            t._pp_style = (want["rotation"], want["ha"])
        return True

    class _Cols(Formatter):
        texts = [w.text for w in cols]
        depth = 1.2 * fsx
        column = float("inf")

        def __call__(self, x, pos=None):
            i = int(round(x))
            return self.texts[i] if abs(x - i) < 1e-6 and 0 <= i < len(self.texts) else ""

        def format_ticks(self, values):
            if state["managed"]:
                slot, _, width = geometry()
                # axes + labels now shown; the smallest seen: while a layout engine measures, the Axes still has the
                # height of the pass before, and the sum is then too large
                column = self.column = min(self.column, _axes_height_pt(ax) + self.depth)
                level = decide(slot, width, column)
                if state["level"] is not None and level != state["level"]:
                    state["changes"] += 1
                state["level"] = level
                texts = _col_plan(cols, fsx, slot, width, level, column) or _col_plan(cols, fsx, slot * 1.03, width * 1.03, level, column * 1.03)
                if texts is None:                                 # col_key=False and too long: vertical, as many lines as the column holds
                    fit = max(1, min(3, int((slot - 0.2 * fsx) / (1.2 * fsx))))
                    texts = ["\n".join(t for t, _ in w.balanced(fit)) for w in cols]
                want = {2: {"rotation": _SLANT, "ha": "right", "va": "top", "rotation_mode": "anchor", "multialignment": "right"},
                        3: {"rotation": 90.0, "ha": "right", "va": "center", "rotation_mode": "anchor", "multialignment": "right"}}.get(
                            level, {"rotation": 0.0, "ha": "center", "va": "top", "rotation_mode": "default", "multialignment": "center"})
                if style(self.axis, len(values), want):
                    self.texts, self.depth = texts, _col_depth(texts, level, cols, fsx)
                else:
                    state["managed"] = False
                    self.texts = [w.text for w in cols]
            return [self(v) for v in values]

    class _Rows(Formatter):
        texts = [w.text for w in rows]
        shown = max(w.width for w in rows)

        def __call__(self, y, pos=None):
            i = int(round(y))
            return self.texts[i] if abs(y - i) < 1e-6 and 0 <= i < len(self.texts) else ""

        def format_ticks(self, values):
            _, step, width = geometry()
            keyed = same and state["managed"] and (state["forced"] or state["level"] == 4)
            lead = [f"({i + 1}) " for i in range(len(rows))] if keyed else [""] * len(rows)
            extra = max(_text_pt(ax, s, fsy) for s in lead) if keyed else 0.0
            fits = max(1, min(3, int((step - 0.5 * fsy) / (1.2 * fsy))))     # lines a row holds with air between neighbours
            widest = lambda k: max(max(x for _, x in w.balanced(k)) for w in rows) + extra
            span = width + self.shown                             # axes + labels: does not depend on the wrapping shown
            k = next((n for n in range(1, fits + 1) if widest(n) <= 0.4 * span), fits)
            if k != state["row_lines"] and state["row_changes"] >= 4:
                k = state["row_lines"]                            # the layout passes must settle
            elif k != state["row_lines"]:
                state["row_changes"] += 1
            state["row_lines"] = k
            cap = widest(k) - extra
            self.shown = cap + extra
            out = []
            for w, pre in zip(rows, lead):
                r = w.balanced(k) if (k > 1 and w.width > cap + 1e-6) else w.balanced(1)
                out.append(pre + "\n".join(t for t, _ in r))
            self.texts = out
            for tick in self.axis.get_major_ticks(len(values)):
                if getattr(tick.label1, "_multialignment", None) != "right":
                    tick.label1.set_multialignment("right")
            return [self(v) for v in values]

    class _Warn(Artist):                                          # at draw time: the level reached once the layout has settled
        def draw(self, renderer):
            if state["level"] == 4 and state["managed"] and not state["forced"] and not same and not state["warned"]:
                state["warned"] = True
                warnings.warn(f"annotated_heatmap: the {len(cols)} column labels do not fit this panel in any direction and are shown as the "
                              "codes 1..n. Give the mapping in the caption (pp.heatmap_key(im)) and pass col_key=True to say it is "
                              "intended, or shorten the labels / widen the panel", stacklevel=2)

    ax.xaxis.set_major_formatter(_Cols())
    ax.yaxis.set_major_formatter(_Rows())
    for tick in ax.xaxis.get_major_ticks(len(cols)):             # as they are now: a restyling before the first layout is seen too
        tick.label1._pp_style = (round(float(tick.label1.get_rotation()), 3), tick.label1.get_ha())
    note = _Warn()
    note.set_in_layout(False)
    ax.add_artist(note)


def heatmap_key(im) -> dict:
    """{code: column label} when the heat map `im` (the return value of annotated_heatmap) shows the numbered
    key instead of its column labels, else {}. With col_key=None the key is chosen only when the figure is laid
    out, so ask after ps.finalize (or after the whole figure is built: this draws it once to settle the layout).
    The codes are always 1..n in column order. When the rows have the same labels as the columns they are
    printed as "(1) label" and the figure explains itself without the caption."""
    info = getattr(im, "_pp_labels", None)
    if info is None:
        return {}
    st = info["state"]
    if not st["forced"] and im.figure is not None:
        im.figure.draw_without_rendering()
    used = st["forced"] or (st["managed"] and st["level"] == 4)
    return {str(i + 1): s for i, s in enumerate(info["cols"])} if used else {}


def annotated_heatmap(ax, M, row_labels, col_labels, diverging=None, fmt="{:.2f}", *, cmap=None, vmin=None, vmax=None,
                      annotate=None, cbar: bool = True, cbar_label=None, aspect="auto", rotate=None, col_key=None):
    """Category x category values with the number printed in each cell. diverging=None decides from the data: a
    matrix with negative values gets RdBu_r with limits symmetric about zero, anything else "Blues". Only
    ps.ALLOWED_CMAPS are accepted. annotate=None prints the numbers when there are at most 100 cells and they fit
    the cells - checked every time the figure is drawn, so against the final layout. When they do not fit they
    are left out and a UserWarning says so at that draw (it lands in the record's layout_warnings, the gate
    shows it): fewer columns, a wider figure, fmt with fewer digits - or annotate=True (print them whatever
    their size) / annotate=False (colour only, on purpose); an explicit annotate never warns. More than 100
    cells: no numbers and no warning. fmt = format string or function.
    Column labels are fitted to the panel as it is finally laid out (not as it is when this function runs): as
    given when the widest fits its column, else wrapped at spaces (up to 3 lines), else slanted 40 degrees with
    the right end at the tick, else vertical, and when even that would take over 45% of the height (labels +
    matrix),
    replaced by the codes 1..n (the numbered key). Row labels that take more than 40% of the width (labels +
    matrix) are wrapped at spaces while the rows are high enough. With the key, rows that carry the same labels as the columns are printed as
    "(1) label", so the figure explains itself; otherwise a UserWarning asks for the mapping in the caption -
    pp.heatmap_key(im) returns it. col_key=True uses the key from the start (no warning), col_key=False never
    (the labels stay vertical, whatever their length). rotate= an angle fixes the column labels as before
    (0, 40, 90 ...): nothing is fitted then.
    Returns the image (for a shared colour bar: cbar=False and fig.colorbar(im, ax=axes))."""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError("annotated_heatmap needs a 2-D matrix")
    fin = M[np.isfinite(M)]
    if diverging is None:
        diverging = bool(fin.size and fin.min() < 0) if cmap is None else cmap in ps.DIVERGING_CMAPS
    cmap = cmap or ("RdBu_r" if diverging else "Blues")
    if cmap not in ps.ALLOWED_CMAPS:
        raise ValueError(f"colormap {cmap!r} is not allowed; use one of {', '.join(ps.ALLOWED_CMAPS)}")
    if diverging != (cmap in ps.DIVERGING_CMAPS):
        raise ValueError(f"{cmap} is {'a diverging' if cmap in ps.DIVERGING_CMAPS else 'not a diverging'} colormap: signed values take RdBu_r, unsigned ones a sequential map")
    if diverging:
        m = max(abs(v) for v in (vmin, vmax) if v is not None) if (vmin is not None or vmax is not None) else ps.diverging_limits(M)[1]
        vmin, vmax = -m, m
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect=aspect, interpolation="nearest")
    f = fmt if callable(fmt) else fmt.format
    cells = []
    if annotate or (annotate is None and M.size <= 100):
        for (i, j), v in np.ndenumerate(M):
            if np.isfinite(v):
                r, g, b, _ = im.cmap(im.norm(v))
                cells.append(ax.text(j, i, _txt(f(v)), ha="center", va="center", fontsize=_fs(-1), color="#FFFFFF" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.42 else _INK))
    if cells and annotate is None:
        _fit_cells(ax, cells, M.shape)
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    if len(row_labels) != M.shape[0] or len(col_labels) != M.shape[1]:
        raise ValueError(f"annotated_heatmap: {len(row_labels)} row and {len(col_labels)} column labels for a {M.shape[0]} x {M.shape[1]} matrix")
    if rotate is not None:                                       # the caller's angle: nothing is fitted
        ax.set_yticklabels([str(s) for s in row_labels])
        _set_xticklabels(ax, col_labels, rotate)
    else:
        _heatmap_labels(ax, im, row_labels, col_labels, col_key)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6 * _k())
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.outline.set_linewidth(0.6 * _k())
        cb.ax.tick_params(length=2 * _k(), width=0.6 * _k())
        if cbar_label:
            cb.set_label(cbar_label)
    return im


def _shared_locator(ax):
    """Tick locator for an Axes whose x and y must show the same ticks: as many as the shorter of the two axes has
    room for at draw time (a fixed number collides on a narrow panel)."""
    from matplotlib.ticker import MaxNLocator

    class _Shared(MaxNLocator):
        def tick_values(self, vmin, vmax):
            self.set_params(nbins=max(2, min(9, ax.xaxis.get_tick_space(), ax.yaxis.get_tick_space())))
            return super().tick_values(vmin, vmax)

    return _Shared(nbins=5, steps=[1, 2, 2.5, 5, 10])


def scatter_fit(ax, x, y, identity: bool = False, fit: bool = True, *, color=None, style=None, groups=None, group_labels=None,
                annotate: bool = True, legend: bool = True, text_loc: str = "upper left") -> dict:
    """Two continuous values per unit. identity=False: least-squares line, Pearson r and n printed. identity=True
    (predicted vs observed): equal limits, the dotted identity line instead of a fit, and R² of y against x
    (1 - SSE / SST, not the squared correlation) with n; the Axes becomes square. A statistic that does not
    exist (constant x or y, too few units) is left out of the text (plain text: "R²" is the Unicode superscript,
    no mathtext, so no glyph is smaller than the annotation size).
    groups = one category per point; group_labels = their legend names, in order of first appearance.
    Their styles: style= one style dict, a list (order of first appearance) or the aggregator's table {label:
    style} - looked up by the legend name of the group, else by its value in groups; with a table the groups are
    drawn and listed in the order of the table, whatever the order of the points. Without style=: color= as
    everywhere (one colour: a marker per group), default ps.categorical(n) in order of first appearance - so a
    group that is in the aggregator's table takes style=TABLE, or its colour depends on the order of the data.
    Group points carry a thin dark edge and are at least 2.6 pt wide (9 pt base): pale categorical colours and
    four markers stay apart with ~200 points in a 40 mm panel."""
    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if groups is None:
        ms = float(np.clip(3.2 * (60.0 / max(n, 1)) ** 0.25, 1.8, 3.4)) * _k()
        alpha = float(np.clip(0.8 * (60.0 / max(n, 1)) ** 0.3, 0.35, 0.8))
        st = _styles(_spec(style, color, [None], 1, "scatter_fit"), 1)[0]
        ax.plot(x[ok], y[ok], ls="none", marker="o" if style is None else st["marker"], ms=ms, mec="none", color=_stroke(st), alpha=alpha, zorder=2)
    else:
        groups = np.asarray(groups)
        names = list(dict.fromkeys(groups[ok].tolist()))
        if group_labels is not None and len(group_labels) < len(names):
            raise ValueError(f"scatter_fit: {len(group_labels)} group labels for {len(names)} groups ({', '.join(map(str, names))})")
        shown = [str(group_labels[i] if group_labels is not None else g) for i, g in enumerate(names)]
        if isinstance(style, dict) and not _is_style(style):     # the table: by legend name, else by group value; drawn in table order
            keys = shown if all(s in style for s in shown) else names if all(g in style for g in names) else shown
            order = sorted(range(len(names)), key=lambda i: list(style).index(keys[i]) if keys[i] in style else len(style))
            names, shown, keys = [names[i] for i in order], [shown[i] for i in order], [keys[i] for i in order]
        else:
            keys = shown
        sts = _styles(_spec(style, color, keys, len(names), "scatter_fit"), len(names))
        # larger and more opaque than a single cloud, with a dark hairline edge: the group is read off each point
        ms = float(np.clip(4.2 * (60.0 / max(n, 1)) ** 0.2, 2.6, 4.2)) * _k()
        alpha = float(np.clip(0.95 * (60.0 / max(n, 1)) ** 0.12, 0.7, 0.95))
        for i, g in enumerate(names):
            sel = ok & (groups == g)
            ax.plot(x[sel], y[sel], ls="none", marker=sts[i]["marker"], ms=ms, mfc=sts[i]["color"], mec=_INK, mew=0.25 * _k(), alpha=alpha,
                    color=_stroke(sts[i]), zorder=2, label=shown[i])
    out = {"n": n}
    ax.autoscale_view()
    if identity:
        lo, hi = min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=_INK, ls=":", lw=0.9 * _k(), zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        for axis in (ax.xaxis, ax.yaxis):                      # the same ticks on both axes, or the diagonal misleads
            axis.set_major_locator(_shared_locator(ax))
        ax.set_box_aspect(1)                                   # the identity line at 45 degrees
        sst = float(np.sum((y[ok] - y[ok].mean()) ** 2)) if n else 0.0
        out["r2"] = 1 - float(np.sum((y[ok] - x[ok]) ** 2)) / sst if sst > 0 else float("nan")
        note = [f"R² = {_txt(format(out['r2'], '.2f'))}", f"n = {n}"]   # U+00B2, not mathtext: a mathtext superscript is 0.7 x the size
    else:
        out["r"] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if n > 2 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0 else float("nan")
        if fit and n > 2 and np.ptp(x[ok]) > 0:
            out["slope"], out["intercept"] = (float(v) for v in np.polyfit(x[ok], y[ok], 1))
            xs = np.array([x[ok].min(), x[ok].max()])
            ax.plot(xs, out["slope"] * xs + out["intercept"], color=_INK, lw=1.2 * _k(), zorder=3)
        note = [f"r = {_txt(format(out['r'], '.2f'))}", f"n = {n}"]
    if not np.isfinite(out["r2" if identity else "r"]):
        note = note[1:]
    ps.style_axes(ax)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    if annotate:
        top, left = "upper" in text_loc, "left" in text_loc
        two = len(note) == 2 and _text_pt(ax, ", ".join(note), _fs(-1)) > (0.45 if identity else 0.9) * min(_axes_width_pt(ax), _axes_height_pt(ax) if identity else np.inf)
        ax.text(0.03 if left else 0.97, 0.97 if top else 0.03, ("\n" if two else ", ").join(note), transform=ax.transAxes, ha="left" if left else "right",
                va="top" if top else "bottom", fontsize=_fs(-1))
    if groups is not None and legend:
        _legend(ax, loc="lower right" if "upper" in text_loc else "upper right", markerscale=1.2, handletextpad=0.2)
    return out


def wave_ci(ax, t, Y_by_condition, *, labels=None, colors=None, style=None, ci=None, lo=None, hi=None, zero_line: bool = True,
            window=None, legend: bool = True) -> dict:
    """Waveform or spectrum (ERP, difference wave, PSD): mean line + 95% CI band for 1-4 conditions.
    Y_by_condition = {"label": units x samples, ...} or a list of such arrays (labels=). More than four lines do
    not read: split them with small_multiples. window = (t0, t1) tints an analysis window in the highlight colour
    (a grey shade would swallow a grey baseline trace and its band).
    Interval: 1.96 * SEM across units unless given - ci = {label: half-widths or (lo, hi)} (or a list in
    condition order), or lo= / hi= = {label: absolute bounds per sample} (or lists), e.g. the run's bootstrap CI.
    Style: colors= one entry per condition, or style= a list of style dicts or the aggregator's table {label:
    style dict}. The line style is the second channel (no markers); a condition whose colour brings none takes
    the first line style that no other condition - of this call or of an earlier call on the same Axes - uses."""
    t = np.asarray(t, dtype=float).ravel()
    if isinstance(Y_by_condition, dict):
        labels, arrays = list(Y_by_condition), list(Y_by_condition.values())
    else:
        arrays = [Y_by_condition] if np.ndim(Y_by_condition[0]) == 0 else list(Y_by_condition)
        labels = [None] * len(arrays) if labels is None else list(labels)
    if not 1 <= len(arrays) <= 4:
        raise ValueError(f"wave_ci draws 1-4 conditions, got {len(arrays)}: use small_multiples")
    colors = _spec(style, colors, labels, len(arrays), "wave_ci")
    earlier = _on_axes(ax)
    if colors is None and earlier:                               # a later call without colours goes on with the categories
        colors = [{"color": s["color"]} for s in ps.categorical(len(earlier) + len(arrays))[len(earlier):]]
    for c in ([colors] if isinstance(colors, (str, dict)) else colors or []):
        _make_way(ax, {k: v for k, v in _one_style(c).items() if k != "marker"})
    sts = _styles(colors, len(arrays), taken=_taken(ax))
    pick = lambda v, i, lab: None if v is None else (v.get(lab) if isinstance(v, dict) else v[i])
    out = {}
    if window is not None:
        ax.axvspan(window[0], window[1], color=ps.PALETTE["highlight"], alpha=0.22, lw=0, zorder=0)
    for i, (lab, Y) in enumerate(zip(labels, arrays)):
        Y = np.asarray(Y, dtype=float)
        m, h = (Y, np.full(Y.shape, np.nan)) if Y.ndim == 1 else mean_ci(Y)
        b0, b1 = _bounds(pick(ci, i, lab), m, h, pick(lo, i, lab), pick(hi, i, lab), "wave_ci")
        if (np.isfinite(b0) | np.isfinite(b1)).any():
            ax.fill_between(t, b0, b1, color=_stroke(sts[i]), alpha=0.2, lw=0, zorder=2)
        line, = ax.plot(t, m, color=_stroke(sts[i]), ls=sts[i]["linestyle"], lw=1.4 * _k(), label=lab, zorder=3)
        earlier.append({"line": line, "style": {k: v for k, v in sts[i].items() if k != "marker"}, "auto": False, "arts": None, "free": set()})
        out[lab if lab is not None else i] = {"mean": m, "lo": b0, "hi": b1}
    ax._pp_series = earlier
    ax.set_xlim(t.min(), t.max())
    if zero_line:
        ax.axhline(0, color=_INK, lw=0.6 * _k(), zorder=1)
    ps.style_axes(ax)
    if legend and any(s is not None for s in labels):
        _legend(ax)
    return out


def _bars_h(ax, V, lo, hi, group_labels, series_labels, sts, f, annotate, width, legend, legend_kw):
    """grouped_bars with horizontal bars: the groups down the y axis (first on top, first series on top inside a
    group), the value axis on x, the value printed upright at the end of every bar, the legend in a row of its
    own above the first group. The x limits are the caller's: only moved outwards where a value is printed."""
    import warnings
    S, G = V.shape
    fin = np.isfinite(V)
    w = width / S
    fs = _fs(-1)
    out = []
    for s in range(S):
        ys = np.arange(G) + (s - (S - 1) / 2) * w
        bars = ax.barh(ys, V[s], w, color=sts[s]["color"], edgecolor=_INK, linewidth=0.6 * _k(), hatch=sts[s]["hatch"] or None,
                       label=series_labels[s], zorder=2)
        for p in bars:
            if hasattr(p, "set_hatch_linewidth"):
                p.set_hatch_linewidth(0.5 * _k())
        if lo is not None:
            _errorbar(ax, V[s], ys, xerr=np.vstack([V[s] - lo[s], hi[s] - V[s]]), fmt="none", ecolor=_INK, elinewidth=0.9 * _k(),
                      capthick=0.9 * _k(), capsize=2 * _k(), zorder=3)
        out.append(bars)
    up, dn = fin & (V >= 0), fin & (V < 0)
    tip_hi, tip_lo = (V, V) if lo is None else (np.where(np.isfinite(hi), hi, V), np.where(np.isfinite(lo), lo, V))
    zero = ax.axvline(0, color=_INK, lw=0.6 * _k(), zorder=3) if up.any() and dn.any() else None
    ps.style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    # rows: the legend row is reserved in the row axis, as interval_rows does
    lk, top = dict(legend_kw or {}), -0.5 - 0.1 * (1 - width)
    base_top = top
    show = legend and any(s is not None for s in series_labels)
    row = show and "loc" not in lk
    frac_of = lambda k, h_pt: (k * 1.5 * fs + 4) / h_pt
    top_of = lambda frac: -0.5 - frac / (1 - frac) * G
    if row:
        wd = sorted((_text_pt(ax, s, fs) + 3.4 * fs for s in series_labels if s is not None), reverse=True)
        ncol = len(wd)
        while ncol > 1 and sum(wd[:ncol]) > 0.98 * _axes_width_pt(ax):
            ncol -= 1
        lk = {"loc": "upper center", "ncol": ncol, **lk}
        rows = -(-len(wd) // max(int(lk["ncol"]), 1))
        frac = frac_of(rows, _axes_height_pt(ax))
        if rows > 3 or frac > 0.45:
            raise ValueError(f"grouped_bars: the legend of {len(wd)} series needs {rows} rows ({frac:.0%} of the axes height); "
                             "pass legend=False and draw it in its own cell with pp.legend_axis(cell, *ax.get_legend_handles_labels()), "
                             "or place it yourself with legend_kw={'loc': ...}")
        top = top_of(frac)
    ax.set_ylim(G - 0.5 + 0.1 * (1 - width), top)
    if row or zero is not None:
        _head_cover(ax, zero)                                    # no grid and no zero line through the legend row
    ax.set_yticks(range(G))
    ax.set_yticklabels([str(s) for s in group_labels])
    ax.tick_params(axis="y", length=0)
    bar_pt = _axes_height_pt(ax) * w / (G - 0.5 + 0.1 * (1 - width) - top)
    if annotate and 0.95 * fs > bar_pt:
        warnings.warn(f"grouped_bars: {S} x {G} horizontal bars are thinner than a line of text, the values are not printed "
                      "(a taller figure, fewer series per panel, or a table)", stacklevel=3)
        annotate = False
    if annotate:
        wid = max(_text_pt(ax, f(v), fs) for v in V[fin])
        for s, g in zip(*np.nonzero(fin)):
            ax.annotate(f(V[s, g]), xy=(tip_hi[s, g] if up[s, g] else tip_lo[s, g], g + (s - (S - 1) / 2) * w), xytext=(2.5 if up[s, g] else -2.5, 0),
                        textcoords="offset points", ha="left" if up[s, g] else "right", va="center_baseline", fontsize=fs, zorder=4)
        if not ax.xaxis_inverted():                              # room in points for the values beyond the tips
            W = _axes_width_pt(ax)
            log = ax.get_xscale() == "log"
            tr, inv = (np.log10, lambda v: 10.0 ** v) if log else (float, float)
            fr, fl = (min((wid + 5) / W, 0.45) if up.any() else 0.0), (min((wid + 5) / W, 0.45) if dn.any() else 0.0)
            x0, x1 = (float(tr(v)) for v in ax.get_xlim())
            T, B = float(tr(np.max(tip_hi[up]))) if fr else x1, float(tr(np.min(tip_lo[dn]))) if fl else x0
            for _ in range(100):
                R = x1 - x0
                x0, x1 = (min(x0, B - fl * R) if fl else x0), (max(x1, T + fr * R) if fr else x1)
            ax.set_xlim(inv(x0), inv(x1))
    if show:
        _legend(ax, **lk)
        if row:                                                  # chosen against the Axes as it is now: checked again at every draw
            _legend_row(ax, lk, top_of, base_top, frac_of, 0.45, 3, "grouped_bars")
    return out


def grouped_bars(ax, values, group_labels, series_labels, err=None, annotate: bool = True, *, colors=None, fmt="{:.2f}",
                 width: float = 0.8, legend: bool = True, rotate=None, legend_kw=None, orient: str = "v"):
    """Grouped bars for few units or totals: values[series][group], black edges, a hatch per series as the second
    channel and the value printed on every bar. err = half-widths with the shape of values, or (lo, hi)
    bounds; a NaN bound draws no bar.
    orient="v" (the default, as before): vertical bars; a value wider than its bar is turned 90 degrees, and
    dropped with a warning when the bars are narrower than a line of text. orient="h": horizontal bars, the
    groups down the y axis (first on top), every value printed upright at the end of its bar, the legend in a row
    above the first group. orient="auto": horizontal exactly when the upright values would not fit above the
    vertical bars (when "v" would turn them) - the choice for a panel whose width is not known in advance,
    e.g. the same figure at single- and double-column width. Axis labels then belong to the other axis: test
    `bars[0].orientation == "horizontal"` on the returned list.
    Where the value axis starts is left to the caller (ax.set_ylim, or ax.set_xlim for horizontal bars, before or
    afterwards): a limit is only moved outwards, and only on the side where the values or the legend row are
    printed - beyond the tips of the bars. A legend that needs more than 3 rows or over half the axes raises:
    pass legend=False and draw it with legend_axis, or place it yourself with legend_kw={"loc": ...}.
    The legend row of horizontal bars is fitted again to the panel as finally laid out (as in interval_rows):
    columns are stacked while it is wider than the Axes; when it cannot fit it is left out with a UserWarning
    and ax.get_legend_handles_labels() supplies one shared legend. The zero line and the grid stop below it.
    Returns the list of BarContainers."""
    import warnings
    if orient not in ("v", "h", "auto"):
        raise ValueError(f"grouped_bars: orient must be 'v', 'h' or 'auto', got {orient!r}")
    V = np.atleast_2d(np.asarray(values, dtype=float))
    S, G = V.shape
    fin = np.isfinite(V)
    if not fin.any():
        raise ValueError("grouped_bars: no finite value to draw")
    series_labels = [None] * S if series_labels is None else list(series_labels)
    sts = _styles(colors, S)
    lo = hi = None
    if err is not None:
        lo, hi = _bounds(np.asarray(err, dtype=float).reshape((2, S, G) if np.size(err) == 2 * S * G and np.shape(err)[0] == 2 else (S, G)), V, np.nan)
    w = width / S
    f = (lambda v: _txt(fmt(v))) if callable(fmt) else (lambda v: _txt(fmt.format(v)))
    fs = _fs(-1)
    bar_pt = _axes_width_pt(ax) * w / (G - 1 + width + 0.2)
    wid = max(_text_pt(ax, f(v), fs) for v in V[fin]) if annotate else 0.0
    turn = annotate and wid > 1.05 * bar_pt
    if orient == "h" or (orient == "auto" and turn):
        if len(group_labels) != G:
            raise ValueError(f"grouped_bars: {len(group_labels)} group labels for {G} groups")
        return _bars_h(ax, V, lo, hi, group_labels, series_labels, sts, f, annotate, width, legend, legend_kw)
    if turn and 0.8 * fs > bar_pt:                                # not even one turned line per bar
        warnings.warn(f"grouped_bars: {S} x {G} bars are narrower than a line of text, the values are not printed "
                      "(fewer series per panel, a wider figure, or a table)", stacklevel=2)
        annotate = turn = False
    out = []
    for s in range(S):
        xs = np.arange(G) + (s - (S - 1) / 2) * w
        bars = ax.bar(xs, V[s], w, color=sts[s]["color"], edgecolor=_INK, linewidth=0.6 * _k(), hatch=sts[s]["hatch"] or None,
                      label=series_labels[s], zorder=2)
        for p in bars:
            if hasattr(p, "set_hatch_linewidth"):
                p.set_hatch_linewidth(0.5 * _k())
        if lo is not None:
            _errorbar(ax, xs, V[s], yerr=np.vstack([V[s] - lo[s], hi[s] - V[s]]), fmt="none", ecolor=_INK, elinewidth=0.9 * _k(),
                      capthick=0.9 * _k(), capsize=2 * _k(), zorder=3)
        out.append(bars)
    up, dn = fin & (V >= 0), fin & (V < 0)
    tip_hi, tip_lo = (V, V) if lo is None else (np.where(np.isfinite(hi), hi, V), np.where(np.isfinite(lo), lo, V))
    if annotate:
        for s, g in zip(*np.nonzero(fin)):
            ax.annotate(f(V[s, g]), xy=(g + (s - (S - 1) / 2) * w, tip_hi[s, g] if up[s, g] else tip_lo[s, g]), xytext=(0, 2 if up[s, g] else -2),
                        textcoords="offset points", ha="center", va="bottom" if up[s, g] else "top", fontsize=fs, rotation=90 if turn else 0, zorder=4)
    if up.any() and dn.any():
        ax.axhline(0, color=_INK, lw=0.6 * _k(), zorder=3)
    ax.set_xticks(range(G))
    _set_xticklabels(ax, group_labels, rotate)
    ps.style_axes(ax)
    show = legend and any(s is not None for s in series_labels)
    lk, leg_pt, leg_top, H = dict(legend_kw or {}), 0.0, bool(up.any()), _axes_height_pt(ax)
    ann_pt = ((wid if turn else 1.2 * fs) + 3) if annotate else 0.0
    if show and "loc" not in lk:                                 # the legend gets its own row beyond the bar tips
        wd = sorted((_text_pt(ax, s, fs) + 3.4 * fs for s in series_labels if s is not None), reverse=True)
        ncol = len(wd)
        while ncol > 1 and sum(wd[:ncol]) > 0.98 * _axes_width_pt(ax):
            ncol -= 1
        lk = {"loc": "upper center" if leg_top else "lower center", "ncol": ncol, **lk}
        rows = -(-len(wd) // max(int(lk["ncol"]), 1))
        leg_pt = rows * 1.5 * fs + 4
        if rows > 3 or (leg_pt + ann_pt) / H > 0.55:             # it would sit on the bars: the size estimate has no fallback inside the axes
            raise ValueError(f"grouped_bars: the legend of {len(wd)} series needs {rows} rows ({leg_pt + ann_pt:.0f} of the {H:.0f} pt axes height); "
                             "pass legend=False and draw it in its own cell with pp.legend_axis(cell, *ax.get_legend_handles_labels()), "
                             "or place it yourself with legend_kw={'loc': ...}")
    top_pt, bot_pt = (ann_pt if up.any() else 0.0) + (leg_pt if leg_top else 0.0), (ann_pt if dn.any() else 0.0) + (0.0 if leg_top else leg_pt)
    if (top_pt or bot_pt) and not ax.yaxis_inverted():           # room in points for what is printed beyond the tips
        log = ax.get_yscale() == "log"
        tr, inv = (np.log10, lambda v: 10.0 ** v) if log else (float, float)
        ft, fb = min(top_pt / H, 0.55), min(bot_pt / H, 0.3)
        y0, y1 = (float(tr(v)) for v in ax.get_ylim())           # the caller's limits, or the autoscaled ones: only ever widened
        T, B = float(tr(np.max(tip_hi[up]))) if ft else y1, float(tr(np.min(tip_lo[dn]))) if fb else y0
        for _ in range(100):
            R = y1 - y0
            y0, y1 = (min(y0, B - fb * R) if fb else y0), (max(y1, T + ft * R) if ft else y1)
        ax.set_ylim(inv(y0), inv(y1))
    if show:
        _legend(ax, **lk)
    return out


# ── layout helpers ──
def panel_label(ax, letter: str, *, dx: float = -4.0, dy: float = 5.0, **text_kw):
    """Panel letter just outside the top-left corner of the Axes: bold lower case, base size + 1, gid
    "panel-label" (finalize lists these in the record). The venue's optional criteria figures.panel_label
    overrides the style: a dict with any of case ("lower" / "upper"), weight, size_pt, parentheses (bool), or a
    phrase such as "bold uppercase" / "(a)". dx, dy = offset from the corner in points."""
    spec = ps.VENUE.get("panel_label")
    case, weight, size, paren = "lower", "bold", float(_rc("font.size")) + 1, False
    if isinstance(spec, dict):
        case = str(spec.get("case", case)).lower()
        weight = str(spec.get("weight", weight)).lower()
        size = ps._num(spec.get("size_pt", spec.get("size")), size)
        paren = bool(spec.get("parentheses", False))
    elif isinstance(spec, str) and spec.strip():
        s = spec.strip()
        case = "upper" if ("upper" in s.lower() or "capital" in s.lower() or s.strip("()").isupper()) else "lower"
        weight = "normal" if any(w in s.lower() for w in ("normal", "regular", "roman", "not bold")) else "bold"
        paren = "(" in s or "parenthes" in s.lower()
    size = max(size, float(_rc("font.size")) - 1, float(ps.VENUE.get("min_pt") or 0))
    s = str(letter).upper() if case.startswith("upper") else str(letter).lower()
    kw = {"ha": "right", "va": "bottom", "fontsize": size, "fontweight": weight, **text_kw}
    return ax.annotate(f"({s})" if paren else s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                       gid="panel-label", annotation_clip=False, **kw)


def legend_height_mm(n: int, ncol: int = 1, title: bool = False) -> float:
    """The smallest height in mm of the cell / row that holds a pp.legend_axis legend of n entries in ncol columns
    (title=True: with a title line), at the current annotation size: the legend itself, 1.29 x size per line +
    0.41 x size, plus 3 mm for the layout's padding - at 8 pt, 3.7 mm per line + 4.2 mm (one line 7.8, title + 3
    lines 18.8). Use it for the height of the legend row:
    fig.subfigures(2, 1, height_ratios=[h_mm, pp.legend_height_mm(4, ncol=2)]) with a figure h_mm + that high.
    A row only as high as the legend is not enough: a constrained layout then shrinks the legend's Axes a little
    more at every draw until it gives up."""
    import math
    lines = -(-int(n) // max(int(ncol), 1)) + (1 if title else 0)
    return math.ceil(((1.29 * lines + 0.41) * _fs(-1) * 25.4 / 72.0 + 3.0) * 10) / 10


def _cell_px(ss) -> tuple:
    """(width, height) in pixels of the grid cell of a SubplotSpec: its share, by the width / height ratios, of
    the (sub)figure or of the outer cell its grid lies in. What a layout engine can give an Axes at most without
    taking it from the other rows and columns."""
    gs = ss.get_gridspec()
    outer = getattr(gs, "_subplot_spec", None)                   # a grid nested in a cell (GridSpecFromSubplotSpec)
    W, H = _cell_px(outer) if outer is not None else (float(gs.figure.bbox.width), float(gs.figure.bbox.height))
    wr, hr = gs.get_width_ratios() or [1] * gs.ncols, gs.get_height_ratios() or [1] * gs.nrows
    return (W * sum(wr[ss.colspan.start:ss.colspan.stop]) / sum(wr), H * sum(hr[ss.rowspan.start:ss.rowspan.stop]) / sum(hr))


def legend_axis(ax, handles, labels, *, ncol: int = 1, loc: str = "center", title=None, **kw):
    """Turn an Axes into a legend-only area (a spare grid cell, or a thin row under the panels) so the legend
    never covers data and stays inside the canvas. handles, labels = some_ax.get_legend_handles_labels().
    Size: the cell must hold the legend and 2 mm of padding. Height - pp.legend_height_mm(n, ncol, title) gives
    the minimum (at 8 pt: 3.7 mm per line, the title is a line, + 4.2 mm). Width - the columns side by side
    must fit the cell. A cell
    too small in a sub-figure makes a constrained layout give up ("axes sizes collapsed to zero": every panel of
    the figure is then laid out wrongly); in a grid row the layout takes the missing room from the panels. Both
    are reported with the size needed: a UserWarning from this call (the cell is known from the grid's height
    and width ratios) and again at every draw, so finalize puts it into the record's layout_warnings."""
    import warnings
    ax.axis("off")
    leg = ax.legend(handles, labels, **{"loc": loc, "ncol": ncol, "frameon": False, "fontsize": _fs(-1), "title": title, "title_fontsize": _fs(-1),
                                        "borderaxespad": 0.0, "handlelength": 1.8, "labelspacing": 0.4, "columnspacing": 1.0, **kw})
    n = len(leg.get_texts())

    def problem(renderer):
        if ax.get_legend() is not leg:
            return None
        try:
            cw, ch = _cell_px(ax.get_subplotspec())
        except Exception:
            return None                                           # an Axes placed by hand: no cell to measure against
        mm, box = 25.4 / ax.figure.dpi, leg.get_window_extent(renderer)
        # measured (sub-figure rows, 1-5 lines, 12 draws): with 1.5 mm or less to spare the constrained layout shrinks the
        # legend's Axes at every draw until it fails, with 2.0 mm it holds. The line is drawn at 0.85 x its padding on
        # both sides (2 x 0.0417 in = 2.1 mm -> 1.8 mm); legend_height_mm asks for 3 mm
        ph, pw = (0.85 * 2 * float(_rc(f"figure.constrained_layout.{k}")) * ax.figure.dpi for k in ("h_pad", "w_pad"))
        high, wide = box.height + ph > ch, box.width + pw > cw
        if not (high or wide):
            return None
        fix = ([f"give the row {box.height * mm + 3:.0f} mm or more (pp.legend_height_mm) or more columns"] if high else []) + \
              (["fewer columns (ncol=) or shorter labels"] if wide else [])
        # under 200 characters, and without the word the gate reads as a failed layout: this is the cause, said before it fails
        return (f"legend_axis: the legend ({box.width * mm:.0f} x {box.height * mm:.0f} mm + 2 mm padding) does not fit its "
                f"{cw * mm:.0f} x {ch * mm:.0f} mm cell; the layout can fail. Fix: {'; '.join(fix)}")

    said = []                                                     # the first wording is kept: sizes measured at another dpi round differently

    def check(renderer):
        try:
            msg = problem(renderer)
        except Exception:
            msg = None
        if msg:
            said[:] = said[:1] or [msg]
            warnings.warn(said[0], stacklevel=3)

    check(ax.figure._get_renderer())
    _before_draw(ax, check)
    return leg


def small_multiples(fig, n: int, ncols: int = 3, sharex: bool = True, sharey: bool = True) -> list:
    """n Axes in a grid of ncols columns (same form x several datasets), shared axes. Returns exactly n Axes in
    reading order: the unused cells of the last row are removed and tick labels show only on the outer panels
    (a panel with nothing below it keeps its x tick labels)."""
    n, ncols = int(n), max(1, min(int(ncols), int(n)))
    nrows = -(-n // ncols)
    grid = fig.subplots(nrows, ncols, sharex=sharex, sharey=sharey, squeeze=False).ravel()
    for ax in grid[n:]:
        fig.delaxes(ax)
    axes = list(grid[:n])
    for i, ax in enumerate(axes):
        ax.tick_params(labelbottom=not (sharex and i + ncols < n), labelleft=not (sharey and i % ncols))
    return axes
