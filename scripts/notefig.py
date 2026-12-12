"""Concept pictures for the lecture notes: one script per chapter draws them all, in Korean and English.

content/<id>/media/figures.py

    import pathlib, sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
    import notefig as nf

    @nf.figure("message-passing", size=(8, 4))        # -> fig-message-passing.ko.png / .en.png
    def message_passing(ax, t):                       # t("한국어", "English") picks the label
        a = nf.node(ax, 20, 25, "Ana")
        b = nf.box(ax, 60, 25, 26, 12, t("평균 내기", "take the mean"))
        nf.arrow(ax, a, b, t("20을 보냄", "sends 20"))

    nf.run(__file__)                                  # python3 figures.py [name ...]

Kinds of figure
    kind="canvas" (default)  a blank sheet 100 units wide and 100*height/width tall (size=(8, 4) -> 100 x 50),
                             origin bottom-left; draw with box, node, arrow, text, grid and the small icons
    kind="plot"              ordinary matplotlib axes, already styled; call nf.style(ax, xlabel, ylabel)
    panels=("canvas", "plot") side-by-side panels; the draw function then receives a list of axes
                             (every canvas panel is 100 wide; nf.height(ax) gives its height)

The notes show a picture with
    <figure class="note-figure"><img src="media/fig-NAME.ko.png" alt="..."><figcaption>...</figcaption></figure>
(fig-NAME.en.png in notes.en.html). Pictures are drawn, never copied: no photographs, artworks, logos, faces of
real people or cartoon characters. Numbers shown must come from the notes, an example's output or the script itself.

Every run checks the pictures and prints WARN lines (overlapping labels, a label wider than its box, tiny fonts,
Korean left in the English picture, characters the font lacks). Fix them, then look at the PNGs.
"""
import io
import math
import pathlib
import re
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import storyfig as sf  # noqa: E402
from storyfig import AMBER, AMBER_SOFT, BLUE, GREEN, INDIGO, INDIGO_SOFT, INK, LINE, MUTED, PAPER, RED  # noqa: E402,F401

RED_SOFT = "#fbe3e2"
GREEN_SOFT = "#dcf2e7"
BLUE_SOFT = "#dcebf8"
GRAY_SOFT = "#eceef2"
WHITE = "#ffffff"
MIN_FONT = 8.5

_FIGURES = []


def figure(name, size=(8, 4), kind="canvas", panels=None, widths=None):
    """Register a picture. The function gets (ax, t), or (list of axes, t) when panels is given."""
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name):
        raise ValueError(f"figure name {name!r}: use lower-case words joined by hyphens")
    if any(f["name"] == name for f in _FIGURES):
        raise ValueError(f"two figures are called {name!r}")

    def register(draw):
        _FIGURES.append(dict(name=name, draw=draw, size=size, kind=kind, panels=panels, widths=widths))
        return draw
    return register


# ---------------------------------------------------------------- axes

def _canvas(ax, w_in, h_in):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h_in / w_in)
    ax.set_aspect("equal")
    ax.axis("off")
    ax._nf_canvas = True


def height(ax):
    """Top of a canvas panel (its width is always 100)."""
    return ax.get_ylim()[1]


def style(ax, xlabel=None, ylabel=None, title=None, grid=True):
    """The course's look for an ordinary plot."""
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(True, color=LINE, lw=0.6, alpha=0.6)
        ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def _new_figure(spec):
    w, h = spec["size"]
    kinds = spec["panels"]
    if kinds is None and spec["kind"] == "canvas":
        fig = plt.figure(figsize=(w, h))
        ax = fig.add_axes([0, 0, 1, 1])
        _canvas(ax, w, h)
        axes = ax
    elif kinds is None:
        fig, ax = plt.subplots(figsize=(w, h), layout="constrained")
        style(ax)
        axes = ax
    else:
        widths = spec["widths"] or [1] * len(kinds)
        fig = plt.figure(figsize=(w, h), layout="constrained")
        gs = fig.add_gridspec(1, len(kinds), width_ratios=widths)
        axes = []
        for i, kind in enumerate(kinds):
            ax = fig.add_subplot(gs[0, i])
            if kind == "canvas":
                _canvas(ax, w * widths[i] / sum(widths), h)
            else:
                style(ax)
            axes.append(ax)
    fig.patch.set_facecolor(PAPER)
    fig._nf_fits = []
    return fig, axes


# ---------------------------------------------------------------- shapes

class Shape:
    """What box() and node() return: a place arrows can start from or point at."""

    def __init__(self, x, y, w, h, round_=False):
        self.x, self.y, self.w, self.h, self.round = x, y, w, h, round_

    C = property(lambda s: (s.x, s.y))
    L = property(lambda s: (s.x - s.w / 2, s.y))
    R = property(lambda s: (s.x + s.w / 2, s.y))
    T = property(lambda s: (s.x, s.y + s.h / 2))
    B = property(lambda s: (s.x, s.y - s.h / 2))

    def edge(self, toward, gap=0.8):
        """The point on the border in the direction of `toward`, pushed out by gap."""
        dx, dy = toward[0] - self.x, toward[1] - self.y
        d = math.hypot(dx, dy) or 1.0
        if self.round:
            r = self.w / 2 + gap
            return self.x + dx / d * r, self.y + dy / d * r
        hw, hh = self.w / 2 + gap, self.h / 2 + gap
        k = min(hw / abs(dx) if dx else math.inf, hh / abs(dy) if dy else math.inf)
        return self.x + dx * k, self.y + dy * k


def _point(p, other, gap):
    if isinstance(p, Shape):
        return p.edge(other.C if isinstance(other, Shape) else other, gap)
    return p


def _fit(ax, txt, max_w, max_h):
    """Shrink a label until it fits its shape (not below MIN_FONT) and remember the pair for the check."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    while True:
        bb = txt.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if (x1 - x0 <= max_w and y1 - y0 <= max_h) or txt.get_fontsize() <= MIN_FONT:
            break
        txt.set_fontsize(max(MIN_FONT, txt.get_fontsize() - 0.5))
    fig._nf_fits.append((ax, txt, max_w, max_h))


def text(ax, x, y, s, fs=11, color=INK, ha="center", va="center", bold=False, italic=False, rot=0, bg=None):
    """A label. bg=nf.PAPER puts a small patch behind it (useful on top of lines)."""
    kw = dict(fontsize=fs, color=color, ha=ha, va=va, rotation=rot, linespacing=1.25,
              fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal", zorder=5)
    if bg:
        kw["bbox"] = dict(facecolor=bg, edgecolor="none", pad=1.5)
    return ax.text(x, y, s, **kw)


def note(ax, x, y, s, fs=9.5, color=MUTED, **kw):
    """A quiet side remark."""
    return text(ax, x, y, s, fs=fs, color=color, **kw)


def box(ax, x, y, w, h, s="", fc=INDIGO_SOFT, ec=INDIGO, tc=INK, fs=11, bold=False, lw=1.5, dashed=False,
        square=False):
    """A rounded box centred on (x, y) with a label that shrinks to fit. Returns a Shape."""
    r = 0 if square else min(1.6, w / 4, h / 4)
    ax.add_patch(FancyBboxPatch((x - w / 2 + r, y - h / 2 + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r}" if r else "square,pad=0", facecolor=fc, edgecolor=ec,
                                linewidth=lw, linestyle="--" if dashed else "-", zorder=2))
    if s:
        _fit(ax, text(ax, x, y, s, fs=fs, color=tc, bold=bold), w - 1.6, h - 0.8)
    return Shape(x, y, w, h)


def node(ax, x, y, s="", r=5, fc=INDIGO, ec="none", tc=WHITE, fs=11, bold=True, lw=1.5):
    """A circle centred on (x, y) with a label. Returns a Shape."""
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    if s:
        _fit(ax, text(ax, x, y, s, fs=fs, color=tc, bold=bold), 2 * r - 1.0, 2 * r - 1.0)
    return Shape(x, y, 2 * r, 2 * r, round_=True)


def badge(ax, x, y, s, r=2.4, fc=AMBER, tc=INK, fs=10):
    """A small numbered dot for 'step 1, step 2, ...'."""
    return node(ax, x, y, str(s), r=r, fc=fc, tc=tc, fs=fs)


def arrow(ax, p, q, s=None, color=INK, lw=1.6, head=True, both=False, rad=0.0, dashed=False,
          fs=9.5, tc=None, off=2.2, pos=0.5, gap=0.8):
    """An arrow from p to q. p and q are (x, y) points or the Shapes that box() and node() return
    (then the arrow stops just outside their border, gap units away). s is an optional label beside
    the middle of the arrow; off moves it sideways (negative: the other side), pos slides it along
    the arrow (0..1). rad bends the arrow (try 0.2 or -0.2)."""
    a, b = _point(p, q, gap), _point(q, p, gap)
    if isinstance(p, Shape) and isinstance(q, Shape):          # shapes too close for the gap: touch the borders
        if (b[0] - a[0]) * (q.x - p.x) + (b[1] - a[1]) * (q.y - p.y) <= 0:
            a, b = _point(p, q, 0), _point(q, p, 0)
    arrowstyle = "<|-|>" if both else ("-|>" if head else "-")
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=arrowstyle, mutation_scale=13, linewidth=lw, color=color,
                                 linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, zorder=3))
    if s:
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / d, dx / d
        if ny < 0 or (ny == 0 and nx > 0):            # keep the default side "above / left of" the arrow
            nx, ny = -nx, -ny
        bend = -rad * d / 2                             # where a curved arrow actually passes
        mx = a[0] + dx * pos + (-dy / d) * bend * 4 * pos * (1 - pos)
        my = a[1] + dy * pos + (dx / d) * bend * 4 * pos * (1 - pos)
        text(ax, mx + nx * off, my + ny * off, s, fs=fs, color=tc or color, bg=PAPER)
    return a, b


def line(ax, p, q, s=None, **kw):
    """A plain line (an arrow without a head); takes the same options as arrow()."""
    kw.setdefault("head", False)
    kw.setdefault("gap", 0)
    return arrow(ax, p, q, s, **kw)


def grid(ax, x, y, values, cell=7, cell_h=None, fc=WHITE, ec=LINE, tc=INK, fs=10.5, colors=None, bold=None,
         rows=None, cols=None, label_color=MUTED):
    """A table of cells whose top-left corner is (x, y); values is a list of rows.
    colors: {(i, j): colour} or a function (i, j, value) -> colour or None.
    bold:   a set of (i, j) to print in bold.
    rows, cols: optional labels to the left of the rows and above the columns.
    Returns centres[i][j], the middle of each cell (for arrows and notes)."""
    ch = cell_h or cell
    centres = []
    for i, row in enumerate(values):
        centres.append([])
        for j, v in enumerate(row):
            cx, cy = x + (j + 0.5) * cell, y - (i + 0.5) * ch
            colour = colors(i, j, v) if callable(colors) else (colors or {}).get((i, j))
            ax.add_patch(Rectangle((cx - cell / 2, cy - ch / 2), cell, ch, facecolor=colour or fc, edgecolor=ec,
                                   linewidth=1, zorder=2))
            if v is not None and str(v) != "":
                _fit(ax, text(ax, cx, cy, str(v), fs=fs, color=tc, bold=bool(bold and (i, j) in bold)),
                     cell - 0.6, ch - 0.4)
            centres[-1].append((cx, cy))
    for i, s in enumerate(rows or []):
        text(ax, x - 1.2, y - (i + 0.5) * ch, s, fs=fs - 0.5, color=label_color, ha="right")
    for j, s in enumerate(cols or []):
        text(ax, x + (j + 0.5) * cell, y + 1.0, s, fs=fs - 0.5, color=label_color, va="bottom")
    return centres


# ---------------------------------------------------------------- small icons (plain shapes, nobody in particular)

def person(ax, x, y, s=7, color=INDIGO, label=None, fs=9.5):
    """A plain figure: head and shoulders, about s units tall, standing on (x, y)."""
    ax.add_patch(Circle((x, y + s * 0.78), s * 0.2, color=color, zorder=3))
    ax.add_patch(FancyBboxPatch((x - s * 0.28, y + s * 0.02), s * 0.56, s * 0.48, boxstyle=f"round,pad={s * 0.04}",
                                facecolor=color, edgecolor="none", zorder=3))
    if label:
        text(ax, x, y - 2.2, label, fs=fs)
    return Shape(x, y + s / 2, s * 0.8, s)


def doc(ax, x, y, w=8, h=10, lines=3, color=INDIGO, label=None, fs=9.5):
    """A sheet of paper centred on (x, y)."""
    k = min(w, h) * 0.28
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2 - k),
                          (x + w / 2 - k, y + h / 2), (x - w / 2, y + h / 2)], closed=True, facecolor=WHITE,
                         edgecolor=color, linewidth=1.4, zorder=2))
    for i in range(lines):
        yy = y + h / 2 - k - (i + 0.6) * (h - k - 1) / max(lines, 1)
        ax.plot([x - w / 2 + 1.2, x + w / 2 - 1.2 - (2 if i == lines - 1 else 0)], [yy, yy], color=LINE, lw=1.6,
                zorder=3, solid_capstyle="round")
    if label:
        text(ax, x, y - h / 2 - 2.2, label, fs=fs)
    return Shape(x, y, w, h)


def cylinder(ax, x, y, w=12, h=12, color=INDIGO, fc=INDIGO_SOFT, label=None, fs=9.5):
    """A storage drum (database, memory, a pile of data) centred on (x, y)."""
    e = h * 0.22
    ax.add_patch(Rectangle((x - w / 2, y - h / 2 + e / 2), w, h - e, facecolor=fc, edgecolor="none", zorder=2))
    ax.add_patch(Ellipse((x, y - h / 2 + e / 2), w, e, facecolor=fc, edgecolor=color, linewidth=1.4, zorder=2))
    ax.plot([x - w / 2, x - w / 2], [y - h / 2 + e / 2, y + h / 2 - e / 2], color=color, lw=1.4, zorder=3)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2 + e / 2, y + h / 2 - e / 2], color=color, lw=1.4, zorder=3)
    ax.add_patch(Rectangle((x - w / 2 + 0.2, y - h / 2 + e / 2), w - 0.4, e / 2, facecolor=fc, edgecolor="none", zorder=3))
    ax.add_patch(Ellipse((x, y + h / 2 - e / 2), w, e, facecolor=WHITE, edgecolor=color, linewidth=1.4, zorder=4))
    if label:
        _fit(ax, text(ax, x, y - e / 2, label, fs=fs), w - 1.2, h - e - 1)
    return Shape(x, y, w, h)


def robot(ax, x, y, s=9, color=INDIGO, label=None, fs=9.5):
    """A friendly box robot (an agent, a model, a program) centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - s * 0.36, y - s * 0.3), s * 0.72, s * 0.6, boxstyle=f"round,pad={s * 0.06}",
                                facecolor=WHITE, edgecolor=color, linewidth=1.6, zorder=2))
    for dx in (-0.18, 0.18):
        ax.add_patch(Circle((x + dx * s, y + s * 0.06), s * 0.07, color=color, zorder=3))
    ax.plot([x - s * 0.14, x + s * 0.14], [y - s * 0.16, y - s * 0.16], color=color, lw=1.6, zorder=3,
            solid_capstyle="round")
    ax.plot([x, x], [y + s * 0.36, y + s * 0.52], color=color, lw=1.6, zorder=3)
    ax.add_patch(Circle((x, y + s * 0.56), s * 0.05, color=AMBER, zorder=3))
    if label:
        text(ax, x, y - s * 0.36 - 2.6, label, fs=fs)
    return Shape(x, y, s * 0.84, s * 0.84)


def cloud(ax, x, y, w=22, h=11, s="", fc=GRAY_SOFT, ec=LINE, fs=10):
    """A soft blob for 'the world', 'the internet', 'some model we do not look inside'."""
    for dx, dy, kw, kh in ((-0.26, -0.08, 0.5, 0.62), (0.24, -0.1, 0.56, 0.6), (-0.06, 0.16, 0.52, 0.72),
                           (0.0, -0.18, 0.8, 0.5)):
        ax.add_patch(Ellipse((x + dx * w, y + dy * h), kw * w, kh * h, facecolor=fc, edgecolor=ec, linewidth=1.2,
                             zorder=1))
    for dx, dy, kw, kh in ((-0.26, -0.08, 0.5, 0.62), (0.24, -0.1, 0.56, 0.6), (-0.06, 0.16, 0.52, 0.72),
                           (0.0, -0.18, 0.8, 0.5)):
        ax.add_patch(Ellipse((x + dx * w, y + dy * h), kw * w - 0.5, kh * h - 0.5, facecolor=fc, edgecolor="none",
                             zorder=2))
    if s:
        _fit(ax, text(ax, x, y - 0.03 * h, s, fs=fs), w * 0.78, h * 0.6)
    return Shape(x, y, w, h * 0.9)


def bubble(ax, x, y, w, h, s, fc=WHITE, ec=LINE, tc=INK, fs=10, tail="left"):
    """A speech bubble centred on (x, y); tail is 'left', 'right' or None."""
    b = box(ax, x, y, w, h, s, fc=fc, ec=ec, tc=tc, fs=fs, lw=1.2)
    if tail:
        k = -1 if tail == "left" else 1
        ax.add_patch(Polygon([(x + k * (w / 2 - 4.5), y - h / 2 + 0.15), (x + k * (w / 2 - 1.5), y - h / 2 + 0.15),
                              (x + k * (w / 2 + 0.5), y - h / 2 - 2.6)], closed=True, facecolor=fc, edgecolor=ec,
                             linewidth=1.2, zorder=1))
    return b


def magnifier(ax, x, y, s=6, color=INDIGO):
    """A magnifying glass (searching, inspecting) centred on (x, y)."""
    ax.add_patch(Circle((x - s * 0.1, y + s * 0.1), s * 0.3, facecolor=WHITE, edgecolor=color, linewidth=2, zorder=3))
    ax.plot([x + s * 0.12, x + s * 0.42], [y - s * 0.12, y - s * 0.42], color=color, lw=3, zorder=3,
            solid_capstyle="round")
    return Shape(x, y, s * 0.9, s * 0.9)


# ---------------------------------------------------------------- checking and saving

def _lint(fig, lang):
    problems = []
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    shown = []
    for txt in fig.findobj(Text):
        s = txt.get_text().strip()
        if not s or not txt.get_visible():
            continue
        if lang == "en" and re.search(r"[ᄀ-ᇿ㄰-㆏가-힣]", s):
            problems.append(f"Korean text in the English picture: {s[:30]!r}")
        if txt.get_fontsize() < MIN_FONT - 0.01:
            problems.append(f"font size {txt.get_fontsize():g} is too small for {s[:30]!r} (use {MIN_FONT} or more)")
        shown.append((s, txt.get_window_extent(renderer), txt))
    for ax, txt, max_w, max_h in fig._nf_fits:
        bb = txt.get_window_extent(renderer)
        (x0, y0), (x1, y1) = ax.transData.inverted().transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        if x1 - x0 > max_w + 0.6 or y1 - y0 > max_h + 0.6:
            problems.append(f"label does not fit its shape: {txt.get_text()[:30]!r} "
                            f"(needs {x1 - x0:.0f} x {y1 - y0:.0f}, has {max_w:.0f} x {max_h:.0f})")
    for i, (s1, b1, _) in enumerate(shown):
        for s2, b2, _ in shown[i + 1:]:
            w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if w > 2 and h > 2 and w * h > 0.12 * min(b1.width * b1.height, b2.width * b2.height):
                problems.append(f"labels overlap: {s1[:24]!r} and {s2[:24]!r}")
    for ax in fig.axes:
        if not getattr(ax, "_nf_canvas", False):
            continue
        box_ = ax.get_window_extent(renderer)
        for s, bb, txt in shown:
            if txt.axes is ax and (bb.x0 < box_.x0 - 3 or bb.x1 > box_.x1 + 3 or bb.y0 < box_.y0 - 3 or bb.y1 > box_.y1 + 3):
                problems.append(f"label sticks out of the sheet: {s[:30]!r}")
    return problems


def _save(fig, path, dpi):
    """Save as PNG; flat pictures are stored with a 256-colour palette (much smaller, looks the same)."""
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor=PAPER, format="png")
    try:
        import numpy as np
        from PIL import Image
        buf.seek(0)
        rgb = Image.open(buf).convert("RGB")
        pal = rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        err = np.abs(np.asarray(rgb, dtype=np.int16) - np.asarray(pal.convert("RGB"), dtype=np.int16))
        if err.mean() < 1.0 and np.percentile(err, 99.9) <= 24:
            pal.save(path, optimize=True)
            return
        rgb.save(path, optimize=True)
    except ImportError:
        path.write_bytes(buf.getvalue())


def run(script_file, dpi=110):
    """Draw the registered figures (all, or the names given on the command line) in both languages."""
    out_dir = pathlib.Path(script_file).resolve().parent
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    check_only = "--check" in sys.argv[1:]
    if "--list" in sys.argv[1:]:
        print("\n".join(f["name"] for f in _FIGURES))
        return
    unknown = [a for a in args if a not in {f["name"] for f in _FIGURES}]
    if unknown:
        sys.exit(f"no such figure: {', '.join(unknown)} (try --list)")
    warned = 0
    for spec in _FIGURES:
        if args and spec["name"] not in args:
            continue
        for lang in ("ko", "en"):
            sf.use_language(lang)
            fig, axes = _new_figure(spec)

            def t(ko, en, _lang=lang):
                return ko if _lang == "ko" else en

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                spec["draw"](axes, t)
                problems = _lint(fig, lang)
                path = out_dir / f"fig-{spec['name']}.{lang}.png"
                if not check_only:
                    _save(fig, path, dpi)
            for w in caught:
                msg = str(w.message)
                if "Glyph" in msg and "missing" in msg:
                    problems.append("the font lacks a character: " + msg.split(" missing")[0])
            plt.close(fig)
            for p in dict.fromkeys(problems):
                print(f"WARN fig-{spec['name']} [{lang}]: {p}")
            warned += len(set(problems))
        if not check_only:
            print(f"wrote fig-{spec['name']}.ko.png, fig-{spec['name']}.en.png")
    print(f"{warned} warning(s)" if warned else "no warnings")
