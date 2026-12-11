# Story figure: a McCulloch-Pitts neuron (1943) drawn with weights, as in this chapter.
# Two inputs (0 or 1), weights 1 and 1, fires (outputs 1) if the weighted sum reaches the threshold.
# Threshold 2 gives AND, threshold 1 gives OR. The tables are computed by the script.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402


def neuron(a, t, name, theta, cx):
    a.add_patch(Circle((cx, 4.0), 1.15, fc=sf.INDIGO, ec=sf.INK, lw=1.5))
    a.text(cx, 4.0, t(f"문턱\n{theta}", f"threshold\n{theta}"), ha="center", va="center", color="white",
           fontsize=9.5, fontweight="bold")
    for y, lab in ((6.0, "x1"), (2.0, "x2")):
        a.text(cx - 3.0, y, lab, ha="center", va="center", fontsize=11, fontweight="bold")
        a.add_patch(FancyArrowPatch((cx - 2.6, y), (cx - 1.0, 4.0 + (0.6 if y > 4 else -0.6)),
                                    arrowstyle="-|>", mutation_scale=14, lw=1.8, color=sf.INK))
        a.text(cx - 1.0, 5.55 if y > 4 else 2.45, t("가중치 1", "weight 1"),
               ha="left", va="center", fontsize=9.5, color=sf.BLUE)
    a.add_patch(FancyArrowPatch((cx + 1.15, 4.0), (cx + 2.6, 4.0), arrowstyle="-|>", mutation_scale=14, lw=1.8, color=sf.INK))
    a.text(cx + 2.85, 4.0, "y", ha="left", va="center", fontsize=11, fontweight="bold")
    a.text(cx - 0.2, 7.6, name, ha="center", fontsize=12, fontweight="bold", color=sf.INDIGO)
    # truth table computed from the neuron itself
    rows = [(x1, x2, int(x1 + x2 >= theta)) for x1 in (0, 1) for x2 in (0, 1)]
    a.text(cx - 2.2, 0.95, "x1  x2  →  y", fontsize=9.5, color=sf.MUTED, ha="left", family="DejaVu Sans Mono")
    for i, (x1, x2, y) in enumerate(rows):
        a.text(cx - 2.2, 0.35 - i * 0.62, f" {x1}   {x2}   →  {y}", fontsize=9.5, ha="left",
               family="DejaVu Sans Mono", color=sf.GREEN if y else sf.INK, fontweight="bold" if y else None)


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.5, 0.9])
    right = fig.add_axes([0.5, 0.0, 0.5, 0.9])
    for a in (left, right):
        a.set_xlim(-0.5, 9.5)
        a.set_ylim(-3.0, 8.2)
        a.axis("off")
    neuron(left, t, t("AND (둘 다 켜져야 발화)", "AND (both must be on)"), 2, 4.0)
    neuron(right, t, t("OR (하나만 켜져도 발화)", "OR (one is enough)"), 1, 4.0)
    fig.suptitle(t("맥컬록-피츠 뉴런: 입력은 0 또는 1, 합이 문턱에 닿으면 1을 낸다 (표는 계산한 값)",
                   "A McCulloch-Pitts neuron: inputs are 0 or 1, it outputs 1 when the sum reaches the threshold (tables computed)"),
                 fontsize=10.5, fontweight="bold", y=0.99)


sf.make(__file__, draw, size=(9.5, 4.6))
