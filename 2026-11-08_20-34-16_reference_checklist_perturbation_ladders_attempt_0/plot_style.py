#!/usr/bin/env python3
# Origin: spark-to-paper-skills ts-paper-data/scripts/plot_style.py (MIT, see ../THIRD_PARTY.md); owned by ai-scientist-plot since 2026-10-04.
"""plot_style.py — publication "house style" for matplotlib data figures (ai-scientist-plot).

Distilled from the figures4papers / scientific-figure-making repository (figures that
appear in Nature MI / ICML / NeurIPS). The plot stage copies this file (and plot_panels.py) into the run
directory and auto_plot_aggregator.py imports it from there (rules: references/data-figure-style.md):

    import plot_style as ps
    VS = ps.apply_venue_style("criteria/criteria.json")   # fonts + column widths of the target journal
    def fig_F2():                                         # one function per figure slot, returns the Figure
        fig, ax = plt.subplots(figsize=(VS["W2"], 3.0)); ...; return fig
    FIGS = {"F2": ("F2_h1_dose_response", fig_F2)}
    if __name__ == "__main__":
        raise SystemExit(ps.run_figures(FIGS))            # all slots, or --only F3,F5

finalize() saves PNG + vector PDF + SVG and a <stem>.fig.json record measured from the figure it saved
(width, overflow, fonts, the smallest mathtext glyph, layout warnings, colours, colormaps);
`paper_bridge.py figure-gate` checks that record.

Colour carries ONE of three meanings, the same in every figure of the paper and in its schematics:
  a role             SEMANTIC + ROLE_STYLE (second channel: line style, marker, hatch)
      ours -> blue      the main method / the final best node
      baseline -> grey  baselines, the implement-stage result
      contrast -> red   an ablation's removed component, a failure or a null result
      positive -> green a gate passed / a hypothesis supported
  an ordered quantity   ramp(n): one hue, light -> dark (dose levels, training size)
  unordered categories  categorical(n): up to 6 colours + marker + line style (datasets, decoders); never role colours
Continuous values: ALLOWED_CMAPS only; signed values RdBu_r with diverging_limits().

Never re-copy this file into a run whose figures have no .fig.json: its old aggregator would redraw the same
images but now also write legacy-mode records, and `figure-gate` judges those by the new rules.
"""
from __future__ import annotations

# ── rcParams preset (minimalist, high-contrast, publication-oriented) ──
PUBLICATION_RCPARAMS = {
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 16,             # bump to 22-24 for large single-panel comparison bars
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 2.0,       # 3 for big bars, 2 for compact figures
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.frameon": False,
    "legend.fontsize": 14,
    "svg.fonttype": "none",      # keep editable text in SVG exports
    "pdf.fonttype": 42,          # embed TrueType in PDF (not Type-3) → selectable/editable text
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

# ── semantic palette (figures4papers family) ──
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "grey_mid": "#767676", "grey_dark": "#4D4D4D",
    "highlight": "#FFD700",
}

# colour BY MEANING — use these, not arbitrary colours
SEMANTIC = {
    "ours": PALETTE["blue_main"],         # the main method / the final best node
    "positive": PALETTE["green_3"],       # a gate passed / a hypothesis supported
    "contrast": PALETTE["red_strong"],    # an ablation's removed component, a failure or a null result
    "baseline": PALETTE["neutral"],       # baselines, the implement-stage result
    "highlight": PALETTE["highlight"],
}

# The role hues are fixed (six runs and the schematics use them) but two pairs collapse in greyscale
# (ours L* 32.9 vs grey_dark 32.7; baseline 82.8 vs positive 77.3), so every role also has a second channel.
ROLE_STYLE = {
    "ours":     {"color": SEMANTIC["ours"],     "linestyle": "-",  "marker": "o", "hatch": ""},
    "baseline": {"color": SEMANTIC["baseline"], "linestyle": "--", "marker": "s", "hatch": "//"},
    "contrast": {"color": SEMANTIC["contrast"], "linestyle": "-.", "marker": "^", "hatch": "xx"},
    "positive": {"color": SEMANTIC["positive"], "linestyle": ":",  "marker": "D", "hatch": ".."},
}

# Unordered categories: 6 of the 8 Okabe-Ito colours. Dropped by computation: yellow #F0E442 (CIE76 dE 16.5 from
# `highlight`) and blue #0072B2 (dE 17.5 from `ours`); every kept colour is dE >= 26 from the four roles and from
# highlight. Requiring dE >= 20 leaves exactly this subset, so its smallest pairwise dL* (0.8, orange vs sky blue)
# cannot be improved: categories are NOT separable in greyscale by colour, hence categorical() always pairs a
# colour with a marker, a line style and a hatch. Order: sky blue / vermillion first (dL* 15.6, opposite hues),
# then whichever keeps the smallest dL* of the prefix largest; black last (it is the ink of text and axes).
CATEGORICAL = ["#56B4E9", "#D55E00", "#CC79A7", "#009E73", "#E69F00", "#000000"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "h", "p"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
_HATCHES = ["", "//", "..", "xx", "\\\\", "++"]

ALLOWED_CMAPS = ("viridis", "magma", "cividis", "Blues", "Greys", "RdBu_r")
DIVERGING_CMAPS = ("RdBu_r",)          # signed values only, limits symmetric about zero

_RAMP_END = {"blue": "blue_main", "red": "red_strong", "grey": "grey_dark"}
_RAMP_TOP_L = 88.0                     # lightest step; lighter than this vanishes on white paper
_ISSUED = set()                        # colours handed out by ramp() / categorical(): on-palette for finalize
# warnings matplotlib raises when a layout could not be made; finalize always records them, whatever the caller's filters
_LAYOUT_WARNING = r"(?s).*(tight.?layout|constrained.?layout|layout engine|collapsed to zero)"
_MATH_PARSER = []                      # one matplotlib MathTextParser("path"), made on first use
VENUE = {"criteria": False, "width_single_mm": 85.0, "width_double_mm": 174.0, "min_pt": None, "panel_label": None}


class Skip(Exception):
    """Raise inside a figure function to skip the slot on purpose: run_figures records the message as the reason."""


def _hex(rgb) -> str:
    return "#" + "".join(f"{min(255, max(0, round(c * 255))):02X}" for c in rgb[:3])


def _rgb(hexcolour: str) -> tuple:
    h = hexcolour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _lab(rgb) -> tuple:
    """sRGB (0..1) -> CIE L*a*b* (D65). L* is what a greyscale print keeps."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3])
    xyz = ((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047, 0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
           (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883)
    fx, fy, fz = (t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116 for t in xyz)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _lab_to_rgb(L, a, b) -> tuple:
    """CIE L*a*b* -> sRGB, NOT clipped (a component outside 0..1 means the colour is out of gamut)."""
    fy = (L + 16) / 116
    x, y, z = (t ** 3 if t ** 3 > 216 / 24389 else (116 * t - 16) / (24389 / 27) for t in (fy + a / 500, fy, fy - b / 200))
    x, z = x * 0.95047, z * 1.08883
    lin = (3.2404542 * x - 1.5371385 * y - 0.4985314 * z, -0.9692660 * x + 1.8760108 * y + 0.0415560 * z,
           0.0556434 * x - 0.2040259 * y + 1.0572252 * z)
    return tuple(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in lin)


def ramp(n: int, hue: str = "blue") -> list:
    """n hex colours of ONE hue, light -> dark in even L* steps, ending at PALETTE["blue_main"] (hue "red" /
    "grey": red_strong / grey_dark). For an ordered quantity (dose levels, training size). Adjacent steps differ
    by about (88 - L*end) / (n - 1); the smallest step measured on the returned hex colours is a little lower.
    Blue and grey (L*end 33): 10.8 L* at n = 6, 9.0 at n = 7. Red ends lighter (L*end 44.7): 10.7 at n = 5 but
    8.6 at n = 6. So below 10 L* from n = 7 (blue, grey) or n = 6 (red) - then add markers."""
    if hue not in _RAMP_END:
        raise ValueError(f"ramp hue must be one of {sorted(_RAMP_END)}")
    end = PALETTE[_RAMP_END[hue]]
    L1, a1, b1 = _lab(_rgb(end))
    out = []
    for i in range(int(n)):
        L = L1 if n == 1 else _RAMP_TOP_L + (L1 - _RAMP_TOP_L) * i / (n - 1)
        s = (100 - L) / (100 - L1)                 # chroma fades towards white with lightness (same hue angle)
        rgb = _lab_to_rgb(L, a1 * s, b1 * s)
        while not all(-1e-4 <= c <= 1 + 1e-4 for c in rgb):
            s *= 0.97
            rgb = _lab_to_rgb(L, a1 * s, b1 * s)
        out.append(_hex(rgb))
    if out:
        out[-1] = end
    _ISSUED.update(out)
    return out


def categorical(n: int) -> list:
    """n styles for UNORDERED categories: [{"color", "marker", "linestyle", "hatch"}, ...]. n <= 6: CATEGORICAL,
    each with its own marker / line style / hatch (use them - the colours alone do not survive greyscale).
    n > 6: a grey ladder with distinct markers and line styles; colour no longer separates that many, so label
    directly or split into small multiples."""
    n = int(n)
    if n <= len(CATEGORICAL):
        cols = CATEGORICAL[:n]
    else:
        cols = [_hex(_lab_to_rgb(25.0 + 50.0 * i / (n - 1), 0.0, 0.0)[:1] * 3) for i in range(n)]
    _ISSUED.update(cols)
    return [{"color": c, "marker": _MARKERS[i % len(_MARKERS)],
             "linestyle": _LINESTYLES[(i + i // len(_MARKERS)) % len(_LINESTYLES)], "hatch": _HATCHES[i % len(_HATCHES)]}
            for i, c in enumerate(cols)]


def diverging_limits(values) -> tuple:
    """(-m, m) with m = the largest finite |value|: pass as vmin / vmax with a DIVERGING_CMAPS colormap."""
    import numpy as np
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    m = float(v.max()) if v.size and v.max() > 0 else 1.0
    return -m, m


def rng(seed: int = 0):
    """The only sanctioned randomness in a figure (jitter, subsampling): a seeded numpy Generator."""
    import numpy as np
    return np.random.default_rng(seed)


def apply_publication_style(scale: str = "compact") -> None:
    """Set the house rcParams. scale='large' for single-panel comparison bars."""
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Arial/Helvetica may be absent on a server -> matplotlib falls back to DejaVu Sans (in our
    # stack) and floods 'findfont' warnings. Silence them; the fallback is correct.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    VENUE.update({"criteria": False, "width_single_mm": 85.0, "width_double_mm": 174.0, "min_pt": None, "panel_label": None})
    rc = dict(PUBLICATION_RCPARAMS)
    if scale == "large":
        rc.update({"font.size": 22, "axes.linewidth": 3.0,
                   "axes.titlesize": 22, "axes.labelsize": 22,
                   "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18})
    plt.rcParams.update(rc)


def _num(x, default=None):
    """A finite float from a number or a string such as "8", "8 pt", "150mm"; `default` when there is none."""
    import math
    import re
    if isinstance(x, bool):
        return default
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else default
    m = re.search(r"\d+(?:\.\d+)?", str(x)) if x is not None else None
    return float(m.group()) if m else default


def apply_venue_style(criteria_path: str = "criteria/criteria.json", scale: str = "compact") -> dict:
    """House style sized for print in the target journal. Reads `figures` from the run's criteria.json
    (width_single_mm, width_double_mm, font.min_pt, font.family) and returns
    {"FS", "W1", "W2", "min_pt", "width_single_mm", "width_double_mm", "criteria", "width_source"}: FS = base font
    size in pt, W1 / W2 = single- / double-column width in inches for figsize, min_pt = the venue's floor (float or
    None). A width the guideline does not give (figures.width_*_mm null) is the one measured from the venue's
    compiled class, criteria.json -> template.measured.width_single_mm / width_double_mm; only when that is missing
    too, 85 / 174 mm. width_source = {"single": "criteria" | "template" | "default", "double": ...} says which.

    With criteria: FS = max(font.min_pt, 7) + 1; labels and titles FS, ticks and legend FS - 1, axes.linewidth 1.0
    (the 16 pt default of apply_publication_style is for enlarged canvases, not for a column-width figure).
    Without a usable `figures` block (file missing, unreadable or malformed): the plain house style, widths
    85 / 174 mm, "criteria": False. `scale` only matters in that case - print sizing overrides it.
    The venue is also remembered in the module-level VENUE dict: with criteria, finalize saves at exactly the
    figure size (so figsize=(VS["W2"], h) IS the printed size) and records the font floor.
    """
    import json
    import matplotlib.pyplot as plt
    apply_publication_style(scale)
    import os
    doc, label = None, "criteria"
    candidates = [(criteria_path, "criteria")]
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(criteria_path)))   # <run>/criteria/criteria.json -> <run>
    for d in ("core", "story"):                                                    # no criteria: core's structure.json (same shape)
        candidates.append((os.path.join(run_dir, d, "structure.json"), "core"))
    for path, label in candidates:
        try:
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            break
        except (OSError, ValueError):
            doc = None
    spec = doc.get("figures") if isinstance(doc, dict) else None
    spec = spec if isinstance(spec, dict) else {}
    font = spec.get("font") if isinstance(spec.get("font"), dict) else {}
    tpl = doc.get("template") if spec else None                # measured widths only stand in inside a figures block
    meas = tpl.get("measured") if isinstance(tpl, dict) else None
    meas = meas if isinstance(meas, dict) else {}
    src = {}
    for name, key, default in (("single", "width_single_mm", 85.0), ("double", "width_double_mm", 174.0)):
        src[name] = next(((v, s) for v, s in ((_num(spec.get(key)), label), (_num(meas.get(key)), "template")) if v),
                         (default, "default"))
    (w1, s1), (w2, s2) = src["single"], src["double"]
    min_pt = _num(font.get("min_pt"))
    out = {"W1": w1 / 25.4, "W2": w2 / 25.4, "width_single_mm": w1, "width_double_mm": w2,
           "min_pt": min_pt, "criteria": bool(spec), "width_source": {"single": s1, "double": s2}}
    # remembered for finalize (exact-size saving, the font floor) and plot_panels.panel_label
    VENUE.update({"criteria": bool(spec), "width_single_mm": w1, "width_double_mm": w2, "min_pt": min_pt if spec else None,
                  "panel_label": spec.get("panel_label")})
    if spec:
        fs = max(min_pt or 0.0, 7.0) + 1
        fs = int(fs) if fs == int(fs) else fs
        plt.rcParams.update({"font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
                             "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1,
                             "legend.fontsize": fs - 1, "axes.linewidth": 1.0})
        fam = font.get("family")
        names = [str(f).strip() for f in fam] if isinstance(fam, (list, tuple)) else \
            ([str(fam).strip()] if isinstance(fam, str) else [])
        names = [n for n in names if n]
        if len(names) == 1 and names[0].lower() in ("serif", "monospace"):
            plt.rcParams["font.family"] = [names[0].lower()]
        else:
            stack = list(PUBLICATION_RCPARAMS["font.family"])
            extra = [n for n in names if n.lower() not in ("sans-serif", "sans", "sans serif")
                     and n.lower() not in [s.lower() for s in stack]]
            if extra:
                plt.rcParams["font.family"] = extra + stack
        from matplotlib.font_manager import FontProperties
        face = FontProperties(family=plt.rcParams["font.family"]).get_name()   # the face the text really gets
        if face != "DejaVu Sans":                              # mathtext defaults to DejaVu: $R^2$ would mix two faces
            plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": face, "mathtext.it": f"{face}:italic",
                                 "mathtext.bf": f"{face}:bold"})
        out["FS"] = fs
    else:
        fs = plt.rcParams["font.size"]
        out["FS"] = int(fs) if fs == int(fs) else fs
    return out


def style_axes(ax) -> None:
    """Idempotent per-axis cleanup: drop top/right spines, light y-grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)


def finalize(fig, out_path: str, pad: float = None, dpi: int = 300, also_pdf: bool = True, *, also_svg: bool = True,
             target_width_mm: float = None, allow_colours: dict = None, record: bool = True) -> list:
    """Save PNG + vector PDF + SVG (live text), then write <stem>.fig.json measured from what was saved.

    exact mode (apply_venue_style found the journal's figures block): the files are saved at EXACTLY the figure
      size, so make the figure as wide as a column: figsize=(VS["W1"] or VS["W2"], h). Layout is tight_layout
      (pad 0.6) unless the figure already has a layout engine (e.g. layout="constrained"). Anything sticking out
      of the canvas is cut off in the files and reported as overflow_mm. target_width_mm overrides the column
      the gate compares against (default: the nearer of the venue's two widths). PDF and SVG carry no date
      and no random ids, so an unchanged figure gives unchanged files.
    legacy mode (no criteria): tight_layout(pad=2.0) and a tight bounding box, as before.
    allow_colours = {"#hex": "reason"} declares a colour outside the palette on purpose; it goes into the record.
    record=False writes no record and removes an older one (it would describe a file that no longer exists).
    The record also holds: min_script_pt / min_script_pt_at_print / min_script_text - the smallest glyph
      matplotlib draws inside mathtext ("$R^2$" at 9 pt: the 2 is 6.3 pt; a nested script 4.4 pt; the exponents
      of log-axis tick labels count), null when the figure has no mathtext or uses usetex (not measurable here).
      fonts_pt keeps the nominal sizes: sub- and superscripts are exempt from the font floor, the gate only warns.
      layout_warnings - the first line of every warning raised while laying out, drawing and saving (e.g.
      "axes sizes collapsed to zero", "not compatible with tight_layout"); under run_figures also the
      tight_layout warnings the figure function itself raised. They are still shown on stderr afterwards.
    """
    import warnings
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.filterwarnings("always", message=_LAYOUT_WARNING)   # even when the caller ignores warnings
            return _finalize(fig, out_path, pad, dpi, also_pdf, also_svg, target_width_mm, allow_colours, record, caught)
    finally:
        _replay_warnings(caught)                               # recorded, not swallowed: show them as before


def _replay_warnings(caught) -> None:
    """Emit again, once per message (the first place that raised it), the warnings a catch_warnings(record=True)
    block collected: they then pass through the caller's own filters (shown by default, hidden if ignored,
    raised if "error")."""
    import warnings
    seen = set()
    for w in caught or []:
        key = (w.category, str(w.message))
        if key not in seen:
            seen.add(key)
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)


def _warning_lines(caught, only: str = None) -> list:
    """First lines of the collected warnings, in order, without repeats (at most 20). Deprecation, future,
    import and resource warnings say nothing about the figure and are left out. `only` = a regex to keep."""
    import re
    skip = (DeprecationWarning, PendingDeprecationWarning, FutureWarning, ImportWarning, ResourceWarning)
    out = []
    for w in caught or []:
        text = str(w.message).strip()
        if not text or issubclass(w.category, skip) or (only and not re.search(only, text, re.I | re.S)):
            continue
        line = " ".join(text.splitlines()[0].split())[:300]
        if line and line not in out:
            out.append(line)
    return out[:20]


def _lay_out(fig, pad, exact) -> None:
    """The layout finalize gives a figure before saving it (also used on the second draw of --check-determinism)."""
    from matplotlib.layout_engine import PlaceHolderLayoutEngine
    if not exact:
        fig.tight_layout(pad=2.0 if pad is None else pad)
        return
    eng = fig.get_layout_engine()
    # a caller's own fig.tight_layout() leaves a placeholder engine behind: keep that layout when it fits
    if eng is None or (isinstance(eng, PlaceHolderLayoutEngine) and eng.adjust_compatible and _overflow_mm(fig) > 0.02):
        # one pass is not always enough: once the axes shrink matplotlib may pick wider tick labels, which then
        # stick out of the canvas (0.4 mm on 1 in 3 plain line plots). Repeat until nothing sticks out; keep the
        # best pass, because text placed in axes fractions outside the axes makes the passes alternate.
        tried = []
        for _ in range(4):
            fig.tight_layout(pad=0.6 if pad is None else pad)
            tried.append((_overflow_mm(fig), {k: getattr(fig.subplotpars, k) for k in ("left", "right", "bottom", "top", "wspace", "hspace")}))
            if tried[-1][0] <= 0.02:
                break
        best = min(tried, key=lambda t: t[0])
        if best is not tried[-1]:
            fig.subplots_adjust(**best[1])


_PROBE_DPI = 50                        # --check-determinism compares two renders at this resolution


def _probe_pixels(fig, exact):
    """The figure rendered to an in-memory PNG at _PROBE_DPI, as finalize would save it; returns its pixel array."""
    import io
    import matplotlib.pyplot as plt
    from matplotlib.image import imread
    buf = io.BytesIO()
    with plt.rc_context({"savefig.bbox": "standard"} if exact else {}):
        fig.savefig(buf, format="png", dpi=_PROBE_DPI)
    buf.seek(0)
    return imread(buf, format="png")


def _save_images(fig, out, targets, dpi, exact, in_memory: bool = False) -> None:
    """Save the figure to every target (PNG at `dpi`, then PDF / SVG). in_memory=True draws exactly the same but
    into memory: the second figure of --check-determinism must have the drawing history of the saved one."""
    import io
    import matplotlib.pyplot as plt
    dest = (lambda t: {"fname": io.BytesIO(), "format": t.suffix[1:]}) if in_memory else (lambda t: {"fname": t})
    if exact:
        meta = {".pdf": {"CreationDate": None}, ".svg": {"Date": None}}
        # the house rcParams say "tight", which resizes the canvas; the salt makes the SVG ids repeatable
        with plt.rc_context({"savefig.bbox": "standard", "svg.hashsalt": out.stem}):
            for t in targets:
                fig.savefig(**dest(t), **({"dpi": dpi} if t is out else {"metadata": meta[t.suffix]}))
    else:
        for t in targets:
            fig.savefig(**dest(t), **({"dpi": dpi} if t is out else {}))


def _drawn_twice_alike(fn, first, out, exact) -> tuple:
    """--check-determinism: call the figure function a second time, take the figure through everything finalize
    did to the saved one (layout, the three saves, the record's measuring - all in memory: a draw can move labels,
    so only figures with the same drawing history are comparable), render it at _PROBE_DPI and compare its pixels
    with `first` (the saved figure rendered the same way). Writes no file. Returns (True, "") or
    (False, what differed). Never raises."""
    import warnings
    import numpy as np
    import matplotlib.pyplot as plt
    if isinstance(first, BaseException):
        return False, f"the saved figure could not be rendered again ({type(first).__name__}: {first})"
    try:
        with plt.rc_context(), warnings.catch_warnings():      # the same settings as the first call; its warnings were shown then
            warnings.simplefilter("ignore")
            res = fn()
            fig, kw = res if isinstance(res, (tuple, list)) and len(res) == 2 and isinstance(res[1], dict) else (res, {})
            if not hasattr(fig, "savefig"):
                return False, "the second call did not return a Figure"
            _lay_out(fig, kw.get("pad"), exact)
            dpi = kw.get("dpi", 300)
            targets = [out, out.with_suffix(".pdf")] + ([out.with_suffix(".svg")] if kw.get("also_svg", True) else [])
            _save_images(fig, out, targets, dpi, exact, in_memory=True)
            try:                                               # reads the saved PDF's page size; draws, writes nothing
                _figure_record(fig, out, dpi, exact, kw.get("target_width_mm") or VENUE["width_single_mm"],
                               kw.get("allow_colours") or {}, True)
            except Exception:
                if exact:
                    raise
            second = _probe_pixels(fig, exact)
    except (Exception, SystemExit) as e:
        return False, f"the second call raised {type(e).__name__}: {e}"
    finally:
        plt.close("all")
    if second.shape != first.shape:
        return False, f"image size {first.shape[1]}x{first.shape[0]} px, then {second.shape[1]}x{second.shape[0]} px"
    if not np.array_equal(second, first):
        n = int(np.any(second != first, axis=-1).sum()) if first.ndim == 3 else int((second != first).sum())
        return False, f"{n} of {first.shape[0] * first.shape[1]} pixels differ at {_PROBE_DPI} dpi"
    return True, ""


def _finalize(fig, out_path, pad, dpi, also_pdf, also_svg, target_width_mm, allow_colours, record, caught) -> list:
    import sys
    from pathlib import Path
    exact = bool(VENUE.get("criteria"))
    out = Path(out_path)
    if not out.suffix:
        out = out.with_name(out.name + ".png")                 # savefig would add it anyway; return and record the real name
    if target_width_mm is not None and not target_width_mm > 0:
        raise ValueError(f"target_width_mm must be a positive width in mm, got {target_width_mm!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = [out] + ([out.with_suffix(".pdf")] if also_pdf else []) + ([out.with_suffix(".svg")] if also_svg else [])
    rec_path = out.with_suffix(".fig.json")
    _lay_out(fig, pad, exact)
    if exact and target_width_mm is None:
        w = fig.get_size_inches()[0] * 25.4
        target_width_mm = min((VENUE["width_single_mm"], VENUE["width_double_mm"]), key=lambda t: abs(t - w))
    _save_images(fig, out, targets, dpi, exact)
    written = [str(t) for t in targets]
    if not record:
        rec_path.unlink(missing_ok=True)
        return written
    try:
        rec = _figure_record(fig, out, dpi, exact, target_width_mm, allow_colours or {}, also_pdf)
    except Exception as e:
        rec_path.unlink(missing_ok=True)                       # never leave the record of an earlier draw beside new images
        if exact:
            raise
        # legacy callers got their files before records existed: a measuring failure must not break them
        print(f"plot_style: no record for {out.name} ({type(e).__name__}: {e})", file=sys.stderr)
        return written
    # read last: the record's own draw is part of what is collected. A figure function's tight_layout warnings first.
    built = [w for w in getattr(fig, "_ps_build_warnings", []) if isinstance(w, str)]
    rec["layout_warnings"] = list(dict.fromkeys(built + _warning_lines(caught)))[:20]
    _write_json(rec_path, rec)                                 # after the images: the gate wants it no older than the PNG
    written.append(str(rec_path))
    return written


def run_figures(FIGS: dict, argv: list = None, out_dir: str = "figures", check_determinism: bool = False) -> int:
    """The aggregator's main. FIGS = {"F2": ("F2_h1_dose_response", fig_F2), ...}: fig_F2() builds and RETURNS the
    Figure (or (fig, {finalize kwargs})), or raises Skip("reason"). `--only F3,F5` redraws just those slots.
    Each slot runs in its own try/except - one failure never stops the others - and is saved to
    <out_dir>/<stem>.png, always with its PDF and its record (`record` / `also_pdf` in the returned kwargs are
    ignored). figure_plan_status.json is merged: only file / status / reason / engine of the slots drawn now are
    written, every other key and every other slot stays; a status file that cannot be read is kept as
    figure_plan_status.json.bad. Warnings raised inside a figure function are shown after it returns (once per
    message); its tight_layout warnings also go into the record's layout_warnings.
    `--check-determinism` (or check_determinism=True): after a slot is saved its function is called a SECOND time
    under the same settings, taken through the same layout and draws in memory, and both figures are rendered in
    memory at 50 dpi; the pixels must be identical (this roughly doubles the drawing time). The
    result is added to that slot's .fig.json as "deterministic": true | false (the key is absent when the check
    did not run) and a false is reported on stderr. The second call writes no file and never changes the status
    entry. It catches what the static randomness scan cannot see (aliases, a seed set after sampling, time as seed).
    Returns 0 (failures are in the status file), 2 on a bad command line."""
    import argparse
    import json
    import sys
    import traceback
    import warnings
    from pathlib import Path
    import matplotlib.pyplot as plt
    for slot, val in FIGS.items():
        if not (isinstance(val, (tuple, list)) and len(val) == 2 and isinstance(val[0], str) and callable(val[1])):
            raise ValueError(f'FIGS["{slot}"] must be ("<file stem>", function)')
    stems = [val[0] for val in FIGS.values()]
    twice = sorted({x for x in stems if stems.count(x) > 1})
    if twice:
        raise ValueError(f"FIGS: file stem used by more than one slot (the later would overwrite the earlier): {', '.join(twice)}")
    ap = argparse.ArgumentParser(description="Draw the data figures, one function per slot.", allow_abbrev=False)
    ap.add_argument("--only", action="append", default=None, metavar="F3,F5", help="redraw only these slots (default: all)")
    ap.add_argument("--check-determinism", action="store_true",
                    help="call every drawn figure function twice and compare the two renders pixel by pixel")
    try:
        args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as e:
        return 0 if not e.code else 2
    only = None if args.only is None else [x.strip() for part in args.only for x in part.split(",") if x.strip()]
    if only is not None and (not only or any(x not in FIGS for x in only)):
        print(f"--only: unknown or empty slot list {','.join(args.only)!r}; slots: {', '.join(FIGS)}", file=sys.stderr)
        return 2
    out = Path(out_dir)
    check = bool(check_determinism or args.check_determinism)
    exact = bool(VENUE.get("criteria"))
    done, checked = {}, {}
    for slot in [x for x in FIGS if only is None or x in only]:
        stem, fn = FIGS[slot]
        entry = {"file": f"{stem}.png", "status": "drawn", "reason": "", "engine": "matplotlib"}
        try:
            with plt.rc_context():                             # rcParams changed inside one figure function end with it
                built = []
                try:
                    with warnings.catch_warnings(record=True) as built:
                        warnings.filterwarnings("always", message=_LAYOUT_WARNING)
                        res = fn()
                finally:
                    _replay_warnings(built)                    # shown as before, also when fn() raised
                fig, kw = res if isinstance(res, (tuple, list)) and len(res) == 2 and isinstance(res[1], dict) else (res, {})
                if not hasattr(fig, "savefig"):
                    raise TypeError(f"{getattr(fn, '__name__', 'figure function')} must return the matplotlib Figure")
                # a tight_layout() the function called itself is not repeated by finalize: hand its warnings over.
                # Draw-time warnings (constrained layout) come again when finalize draws, if they still hold.
                try:
                    fig._ps_build_warnings = _warning_lines(built, only=r"tight.?layout")
                except AttributeError:
                    pass
                # a slot marked "drawn" without a record would pass the gate unchecked: only direct finalize() callers may opt out
                finalize(fig, out / f"{stem}.png", **{**kw, "record": True, "also_pdf": True})
                first = None
                if check:                                      # the saved figure, rendered again under the settings it was saved with
                    try:
                        first = _probe_pixels(fig, exact)
                    except Exception as e:
                        first = e
            if check:
                plt.close("all")                               # the second call starts from the same pyplot state as the first
                checked[slot] = _drawn_twice_alike(fn, first, out / f"{stem}.png", exact)
                rp = out / f"{stem}.fig.json"
                try:
                    rec = json.loads(rp.read_text(encoding="utf-8"))
                    rec["deterministic"] = checked[slot][0]
                    _write_json(rp, rec)
                except (OSError, ValueError, TypeError):       # no record to add it to (legacy mode, measuring failed)
                    pass
                if not checked[slot][0]:
                    print(f"plot_style: {slot} ({stem}) is NOT deterministic - drawn twice under the same settings, "
                          f"the two figures differ: {checked[slot][1]}. Look for unseeded randomness (use ps.rng(seed)), "
                          f"a seed taken from the clock, or state kept between calls.",
                          file=sys.stderr)
        except Skip as e:
            entry.update(status="skipped", reason=str(e) or "skipped")
        except (Exception, SystemExit) as e:                   # sys.exit() in one figure function must not take the others down
            traceback.print_exc()
            entry.update(status="skipped", reason=f"{type(e).__name__}: {e}")
        finally:
            plt.close("all")
        done[slot] = entry
    sp = out / "figure_plan_status.json"
    status = {}
    if sp.exists():
        try:
            status = json.loads(sp.read_text(encoding="utf-8"))
            if not isinstance(status, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as e:                     # other stages keep entries here (schematic slots, `form`): do not lose them silently
            status, bad = {}, sp.with_name(sp.name + ".bad")
            try:
                sp.replace(bad)
            except OSError:
                bad = None
            print(f"plot_style: {sp} is unreadable ({e}); {'kept as ' + bad.name if bad else 'could not be kept'}, "
                  f"writing a new one with only the slots drawn now", file=sys.stderr)
    for slot, entry in done.items():
        status[slot] = {**(status[slot] if isinstance(status.get(slot), dict) else {}), **entry}
    out.mkdir(parents=True, exist_ok=True)
    _write_json(sp, status)
    print(json.dumps({slot: e["status"] for slot, e in done.items()}))
    if check:
        bad = [slot for slot, (ok, _) in checked.items() if not ok]
        print(f"determinism: {len(checked)} figure(s) drawn twice, {len(checked) - len(bad)} identical"
              + (f", NOT identical: {', '.join(bad)}" if bad else ""), file=sys.stderr)
    return 0


# ── the .fig.json record: everything below measures the figure that was just saved; nothing is hand-filled ──
def _write_json(path, obj) -> None:
    import json
    import os
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _saved_size_mm(png, dpi, has_pdf) -> tuple:
    """Page size read back from the saved PDF's MediaBox (fallback: PNG pixels / dpi) - not derived from figsize."""
    import re
    import struct
    if has_pdf:
        try:
            m = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", png.with_suffix(".pdf").read_bytes())
            if m:
                x0, y0, x1, y1 = (float(v) for v in m.groups())
                return (x1 - x0) / 72 * 25.4, (y1 - y0) / 72 * 25.4
        except OSError:
            pass
    with open(png, "rb") as fh:
        head = fh.read(4096)
    w, h = struct.unpack(">II", head[16:24])
    i = head.find(b"pHYs")                                     # pixels per metre as written, whatever `dpi` was ("figure", ...)
    if i > 0 and head[i + 12] == 1:
        px, py = struct.unpack(">II", head[i + 4:i + 12])
        return w / px * 1000, h / py * 1000
    return w / dpi * 25.4, h / dpi * 25.4


def _overflow_mm(fig) -> float:
    """How far any visible artist reaches beyond the figure canvas, in mm (0 = everything is inside)."""
    fig.draw_without_rendering()                               # positions and tick labels as drawn
    w_in, h_in = fig.get_size_inches()
    bb = fig.get_tightbbox()                                   # no renderer argument: a Figure built without pyplot has no canvas renderer
    return max(0.0, -bb.x0, -bb.y0, bb.x1 - w_in, bb.y1 - h_in) * 25.4


def _drawn(artist, index, ax_i=None):
    """(artist, axes index) for everything matplotlib would draw: follows visibility, axis('off') / frameon and
    the ticks in view. `index` = {id(axes): position in the ROOT figure's axes}; an inset keeps its parent's."""
    from matplotlib.axes import Axes
    from matplotlib.axis import Axis, Tick
    from matplotlib.spines import Spine
    from matplotlib.table import Cell
    from matplotlib.text import Annotation, Text
    if not artist.get_visible():
        return
    yield artist, ax_i
    kids = list(artist.get_children())
    if isinstance(artist, Axes):
        ax_i = index.get(id(artist), ax_i)
        if not getattr(artist, "_axis3don", artist.axison):    # Axes3D keeps axison False and draws its axes by _axis3don
            kids = [k for k in kids if not isinstance(k, (Axis, Spine)) and k is not artist.patch]
        elif callable(getattr(artist, "get_frame_on", None)) and not artist.get_frame_on():   # Axes3D sets it to None
            kids = [k for k in kids if not isinstance(k, Spine) and k is not artist.patch]
    elif isinstance(artist, Axis):                             # only the ticks inside the view limits are drawn
        try:
            shown = {id(t) for t in artist._update_ticks()}
            kids = [k for k in kids if not isinstance(k, Tick) or id(k) in shown]
        except Exception:
            pass
    # drawn by their owner but not among its children
    if isinstance(artist, Annotation) and artist.arrow_patch is not None:
        kids.append(artist.arrow_patch)
    if isinstance(artist, Text) and artist.get_bbox_patch() is not None and artist.get_text().strip():
        kids.append(artist.get_bbox_patch())
    if isinstance(artist, Cell):
        kids.append(artist.get_text())
    for k in kids:
        yield from _drawn(k, index, ax_i)


def _text_shown(a, fig, exact, in_3d=False) -> bool:
    """False for a text nobody can see: alpha 0, clipped away, or (exact mode) wholly outside the saved canvas."""
    al = a.get_alpha()
    if isinstance(al, (int, float)) and al == 0:
        return False
    if in_3d:                                                  # 3D text is placed while drawing: its extent is not reliable afterwards
        return True
    try:
        bb = a.get_window_extent()
        clip = a.get_clip_box() if a.get_clip_on() else None
        return not ((exact and not fig.bbox.overlaps(bb)) or (clip is not None and not clip.overlaps(bb)))
    except Exception:
        return True


def _math_glyph_pts(a) -> list:
    """Font sizes in pt of every glyph matplotlib draws for the mathtext lines of Text `a` (what the PDF gets:
    a first-level sub/superscript or a \\frac part is 0.7 x the text size, a nested one 0.49 x). [] when the
    text has no mathtext; None when it cannot be measured (usetex, or the expression does not parse)."""
    if a.get_usetex():
        return None
    out = []
    for line in a.get_text().split("\n"):
        try:
            clean, ismath = a._preprocess_math(line)           # the same decision Text.draw makes (parse_math, \\$)
            if ismath is not True:
                continue
            if not _MATH_PARSER:
                from matplotlib.mathtext import MathTextParser
                _MATH_PARSER.append(MathTextParser("path"))
            out.extend(float(g[1]) for g in _MATH_PARSER[0].parse(clean, 72, a.get_fontproperties()).glyphs)
        except Exception:
            return None
    return out


def _second_channel(a) -> tuple:
    """(kind, what separates this artist from another of the same kind without colour): marker, line style, hatch."""
    import numpy as np
    from matplotlib.collections import Collection, PathCollection
    from matplotlib.lines import Line2D
    none = (None, "None", "none", " ", "")
    if isinstance(a, Line2D):
        line = a.get_linestyle() not in none and a.get_linewidth() > 0
        return "line", (None if a.get_marker() in none else repr(a.get_marker()),
                        repr(getattr(a, "_unscaled_dash_pattern", a.get_linestyle())) if line else None)
    if isinstance(a, PathCollection):                          # scatter: the marker is the path
        p = a.get_paths()
        return "points", (a.get_hatch(), np.round(p[0].vertices, 3).tobytes() if len(p) else None)
    if isinstance(a, Collection):
        return type(a).__name__, (a.get_hatch(), repr(a.get_linestyle()))
    return "patch", (a.get_hatch(),)


def _artist_colours(a) -> tuple:
    """(main, edge) RGBA lists of one artist: main = what carries the data (line, marker face, fill, text)."""
    import numpy as np
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    none = (None, "None", "none", " ", "")
    main, edge = [], []
    if isinstance(a, Line2D):
        if len(a.get_xdata()):
            if a.get_linestyle() not in none and a.get_linewidth() > 0:
                main.append(to_rgba(a.get_color()))
            if a.get_marker() not in none:
                main.append(to_rgba(a.get_markerfacecolor()))
                if a.get_markeredgewidth() > 0:
                    edge.append(to_rgba(a.get_markeredgecolor()))
    elif isinstance(a, Patch):
        if a.get_fill():
            main.append(tuple(a.get_facecolor()))
        if a.get_linewidth() > 0 or a.get_hatch():
            edge.append(tuple(a.get_edgecolor()))
    elif isinstance(a, Collection):
        fc = [tuple(c) for c in np.unique(np.atleast_2d(a.get_facecolor()), axis=0)] if len(a.get_facecolor()) else []
        ec = [tuple(c) for c in np.unique(np.atleast_2d(a.get_edgecolor()), axis=0)] if len(a.get_edgecolor()) else []
        ec = ec if (np.max(np.atleast_1d(a.get_linewidth()), initial=0) > 0 or a.get_hatch()) else []
        fc = [c for c in fc if c[3] > 0]
        main, edge = (fc, ec) if fc else (ec, [])              # a LineCollection has no faces: its edges are the data
    elif isinstance(a, Text):
        if a.get_text().strip():
            main.append(to_rgba(a.get_color()))
    al = a.get_alpha()                                         # a scalar, or an array for a collection (scatter(alpha=[...]))
    if al is not None and np.all(np.asarray(al) == 0):
        return [], []
    return [c for c in main if c[3] > 0], [c for c in edge if c[3] > 0]


def _unseeded_hits(path):
    """Line numbers of unseeded randomness in the script: np.random.<fn>() without any np.random.seed(x),
    default_rng() / RandomState() / random.Random() without a seed (or with seed=None), random.<fn>() without
    random.seed(x). None when the script could not be read or parsed (nothing was scanned).
    A static scan of ONE file, so it cannot see: an alias (R = np.random; R.rand()), where the seed call sits
    (after the draw, or in a function that never runs), a seed that is not a constant (the clock, a variable
    holding None), or randomness inside an imported helper. plot_style.rng(seed) avoids all of these."""
    import ast
    try:
        with open(path, encoding="utf-8-sig") as fh:           # -sig: a BOM must not switch the scan off
            tree = ast.parse(fh.read())
    except (OSError, ValueError, SyntaxError):
        return None
    np_names, npr_names, std_names, bare = {"numpy"}, {"numpy.random"}, set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name == "numpy":
                    np_names.add(al.asname or "numpy")
                elif al.name == "numpy.random" and al.asname:
                    npr_names.add(al.asname)
                elif al.name == "random":
                    std_names.add(al.asname or "random")
        elif isinstance(node, ast.ImportFrom) and node.module == "numpy":
            npr_names.update(al.asname or al.name for al in node.names if al.name == "random")
        elif isinstance(node, ast.ImportFrom) and node.module in ("numpy.random", "random"):
            bare.update({al.asname or al.name: ("np" if node.module == "numpy.random" else "std", al.name) for al in node.names})

    def dotted(n):
        parts = []
        while isinstance(n, ast.Attribute):
            parts.append(n.attr)
            n = n.value
        return ".".join(reversed(parts + [n.id])) if isinstance(n, ast.Name) else ""

    makers = ("default_rng", "RandomState", "Random")
    inert = ("Generator", "SeedSequence", "PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64", "BitGenerator",
             "get_state", "set_state", "SystemRandom", "getstate", "setstate")
    seeded, loose, hits = set(), [], []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func)
        mod, _, fn = name.rpartition(".")
        if not mod and name in bare:
            kind, fn = bare[name]
        elif mod in npr_names or (mod.endswith(".random") and mod[:-7] in np_names):
            kind = "np"
        elif mod in std_names:
            kind = "std"
        else:
            continue
        seed = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg in ("seed", "a", "x")), None)
        no_seed = seed is None or (isinstance(seed, ast.Constant) and seed.value is None)
        if fn == "seed":
            if not no_seed:
                seeded.add(kind)
        elif fn in makers:
            if no_seed:
                hits.append(node.lineno)
        elif fn not in inert:
            loose.append((kind, node.lineno))
    return sorted(set(hits + [ln for kind, ln in loose if kind not in seeded]))


def _figure_record(fig, png, dpi, exact, target_width_mm, allow_colours, has_pdf) -> dict:
    import datetime
    import itertools
    import os
    import sys
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import Collection
    from matplotlib.colors import to_rgba
    from matplotlib.container import BarContainer
    from matplotlib.image import AxesImage
    from matplotlib.text import Text
    saved_w, saved_h = _saved_size_mm(png, dpi if isinstance(dpi, (int, float)) else fig.dpi, has_pdf)
    w_in, h_in = fig.get_size_inches()
    if exact:
        overflow = _overflow_mm(fig)
    else:
        overflow = 0.0                                         # legacy mode: the tight bounding box cuts nothing off
        fig.draw_without_rendering()                           # positions and tick labels as drawn

    # one numbering for every per-axes key: position in the root figure's axes (a SubFigure numbers only its own);
    # insets are not in fig.axes and count as part of their parent
    index = {id(ax): i for i, ax in enumerate(fig.axes)}
    in_3d = {i for i, ax in enumerate(fig.axes) if getattr(ax, "name", "") == "3d"}
    every_axes = []                                            # (axes, index), insets included
    for ax in fig.axes:
        stack = [ax]
        while stack:
            x = stack.pop()
            every_axes.append((x, index[id(ax)]))
            stack.extend(getattr(x, "child_axes", []))
    data_ids = {id(a) for ax, _ in every_axes if not hasattr(ax, "_colorbar") for a in (*ax.lines, *ax.patches, *ax.collections)}
    colours, texts, labels, cmaps, issues, by_axes = set(), [], [], [], [], {}
    scripts = []                                               # (smallest mathtext glyph in pt, text) per text with mathtext
    for a, ax_i in _drawn(fig, index):
        mapped = isinstance(a, ScalarMappable) and a.get_array() is not None and \
            (a.get_array().ndim == 2 if isinstance(a, AxesImage) else isinstance(a, Collection))
        if mapped:                                             # coloured through a colormap: the cmap is recorded, not its colours
            name = a.get_cmap().name
            cmaps.append(name)
            lo, hi = a.norm.vmin, a.norm.vmax
            centred = getattr(a.norm, "vcenter", None) == 0    # TwoSlopeNorm / CenteredNorm: white is zero whatever the limits
            if name in DIVERGING_CMAPS and not centred and lo is not None and hi is not None \
                    and abs(lo + hi) > 1e-6 * max(abs(lo), abs(hi), 1e-300):
                issues.append(f"axes {ax_i}: {name} limits not symmetric about 0 ({lo:.4g}, {hi:.4g})")
            continue
        if isinstance(a, AxesImage):                           # an RGB(A) picture: nothing to check
            continue
        main, edge = _artist_colours(a)
        colours.update(_hex(c) for c in main + edge)
        if id(a) in data_ids:
            for c in main:
                by_axes.setdefault(ax_i, {}).setdefault(_hex(c), set()).add(_second_channel(a))
        if isinstance(a, Text) and a.get_text().strip() and _text_shown(a, fig, exact, ax_i in in_3d):
            texts.append((round(float(a.get_fontsize()), 2), a.get_text().strip()))
            pts = _math_glyph_pts(a)
            if pts:
                scripts.append((round(min(pts), 2), a.get_text().strip()))
            if a.get_gid() == "panel-label":
                labels.append(a.get_text().strip())

    declared = {_hex(to_rgba(c)): str(r) for c, r in allow_colours.items()}
    on_palette = {c.upper() for c in (*PALETTE.values(), *CATEGORICAL, *_ISSUED)} | set(declared)
    is_grey = lambda c: c[1:3] == c[3:5] == c[5:7]
    def separated(s1, s2):                                     # the two colours never share a mark of the same kind and style
        kinds = {k for k, _ in s1} & {k for k, _ in s2}
        return not kinds or any(not ({v for k, v in s1 if k == kind} & {v for k, v in s2 if k == kind}) for kind in kinds)

    grey_pairs = []                                            # only pairs that colour alone has to tell apart
    for ax_i in sorted(by_axes, key=lambda i: -1 if i is None else i):
        for c1, c2 in itertools.combinations(sorted(set(by_axes[ax_i]) - {"#FFFFFF"}), 2):
            dL = abs(_lab(_rgb(c1))[0] - _lab(_rgb(c2))[0])
            if dL < 10 and not separated(by_axes[ax_i][c1], by_axes[ax_i][c2]):
                grey_pairs.append({"axes": ax_i, "a": c1, "b": c2, "dL": round(dL, 1)})
    bar_axes = []
    for ax, i in every_axes:
        bars = [c for c in ax.containers if isinstance(c, BarContainer)]
        if bars:
            lo, hi = sorted(ax.get_xlim() if getattr(bars[0], "orientation", "vertical") == "horizontal" else ax.get_ylim())
            bar_axes.append({"axes": i, "includes_zero": bool(lo <= 0 <= hi)})
    script = sys.argv[0] if sys.argv and sys.argv[0].endswith(".py") and os.path.isfile(sys.argv[0]) else None
    hits = _unseeded_hits(script) if script else None
    script, hits = (script, hits) if hits is not None else (None, [])
    fmin = min(texts, key=lambda t: t[0]) if texts else None
    smin = min(scripts, key=lambda t: t[0]) if scripts else None
    at_print = target_width_mm / saved_w if target_width_mm else 1.0
    return {
        "schema": "ai-scientist-fig/1", "file": png.name,
        "written_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "exact" if exact else "legacy",
        "target_width_mm": None if target_width_mm is None else float(target_width_mm),
        "figsize_mm": [round(w_in * 25.4, 2), round(h_in * 25.4, 2)],
        "saved_width_mm": round(saved_w, 2), "saved_height_mm": round(saved_h, 2), "overflow_mm": round(overflow, 2),
        "fonts_pt": {"min": fmin[0] if fmin else None, "max": max(t[0] for t in texts) if texts else None},
        "min_font_text": fmin[1][:40] if fmin else "",
        "min_font_pt_at_print": None if not fmin else round(fmin[0] * (target_width_mm / saved_w if target_width_mm else 1.0), 2),
        "min_pt_required": VENUE.get("min_pt") if exact else None,
        # smallest glyph inside mathtext (sub/superscripts: exempt from the floor, the gate warns); None = no mathtext
        "min_script_pt": smin[0] if smin else None,
        "min_script_pt_at_print": round(smin[0] * at_print, 2) if smin else None,
        "min_script_text": smin[1][:40] if smin else None,
        "layout_warnings": [],                                 # filled by finalize once everything has been drawn
        "colours": sorted(colours), "colours_off_palette": sorted(c for c in colours if c not in on_palette and not is_grey(c)),
        "allowed_extra": [{"colour": c, "reason": r} for c, r in sorted(declared.items())],
        "cmaps": sorted(set(cmaps)), "cmaps_off_list": sorted(set(cmaps) - set(ALLOWED_CMAPS)),
        "cmap_issues": list(dict.fromkeys(issues)), "grey_pairs": grey_pairs,
        "n_axes": len(fig.axes), "panel_labels": labels, "bar_axes": bar_axes,
        "unseeded_random": bool(hits), "unseeded_hits": hits,
        "script": os.path.basename(script) if script else None,   # what the randomness scan read (None: nothing scanned)
    }
