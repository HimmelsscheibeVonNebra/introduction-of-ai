# Story figure: Hamilton at Broom Bridge (Dublin, 16 October 1843).
# Left: a simple drawn bridge over a canal with the formula he is said to have scratched into the stone.
# Right: three arrows i, j, k at right angles, the three directions of space that his new numbers suggested.
# A sketch; the real carving has long since worn away.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Arc, FancyArrowPatch, Polygon, Rectangle  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.58, 0.9])
    right = fig.add_axes([0.6, 0.0, 0.4, 0.9])
    for a in (left, right):
        a.axis("off")
    left.set_xlim(0, 10)
    left.set_ylim(0, 7)
    left.set_aspect("equal")
    # sky, canal, banks
    left.add_patch(Rectangle((0, 0), 10, 7, fc="white", ec=sf.LINE))
    left.add_patch(Rectangle((0, 0), 10, 1.6, color="#cfe3f5"))
    left.add_patch(Rectangle((0, 1.6), 1.2, 0.5, color="#dfe8d5"))
    left.add_patch(Rectangle((8.8, 1.6), 1.2, 0.5, color="#dfe8d5"))
    # bridge: stone body with an arched opening, parapet on top with the carved stone
    left.add_patch(Rectangle((0.8, 1.6), 8.4, 2.3, fc="#cfc7b4", ec=sf.INK, lw=1.5))
    th = np.linspace(0, np.pi, 80)
    ax_, ay_ = 5.0 + 2.8 * np.cos(th), 1.6 + 1.7 * np.sin(th)
    left.add_patch(Polygon(np.column_stack([ax_, ay_]), fc="white", ec=sf.INK, lw=1.5, zorder=3))
    left.add_patch(Rectangle((0.8, 3.9), 8.4, 1.9, fc="#b9b09a", ec=sf.INK, lw=1.5))   # parapet
    left.add_patch(Rectangle((2.3, 4.15), 5.4, 1.4, fc="#e3dccb", ec=sf.INK, lw=1.2, ls="--"))   # the stone
    left.text(5.0, 4.85, r"$i^2 = j^2 = k^2 = ijk = -1$", ha="center", va="center", fontsize=14, color=sf.INK)
    left.text(5.0, 6.5, t("1843년 10월 16일, 브룸 다리 (더블린)", "16 October 1843, Broom Bridge (Dublin)"),
              ha="center", fontsize=10.5, fontweight="bold")
    left.text(5.0, 0.35, t("왕립 운하", "Royal Canal"), ha="center", fontsize=9.5, color=sf.BLUE, style="italic")
    left.text(5.0, 2.6, t("그림: 실제 다리의 모습이 아님", "sketch, not the real bridge"),
              ha="center", va="center", fontsize=9.5, color=sf.MUTED, zorder=5)

    # three arrows
    right.set_xlim(-1, 7)
    right.set_ylim(-1.2, 7)
    right.set_aspect("equal")
    o = (1.5, 1.2)
    ends = {"i": (5.5, 1.2), "j": (1.5, 5.2), "k": (3.6, 3.2)}
    cols = {"i": sf.RED, "j": sf.GREEN, "k": sf.BLUE}
    for name, e in ends.items():
        right.add_patch(FancyArrowPatch(o, e, arrowstyle="-|>", mutation_scale=18, lw=3, color=cols[name]))
        dx = 0.35 if name != "j" else 0.0
        dy = 0.35 if name != "i" else -0.1
        right.text(e[0] + dx, e[1] + dy, name, fontsize=16, fontweight="bold", color=cols[name],
                   ha="left" if name == "i" else "center", va="center", style="italic")
    right.plot(*o, "o", color=sf.INK, ms=6)
    right.text(o[0] - 0.2, o[1] - 0.6, t("원점", "origin"), fontsize=9.5, ha="right", color=sf.MUTED)
    right.text(3.0, -0.8, t("서로 직각인 세 방향", "three directions at right angles"),
               fontsize=9.5, ha="center", color=sf.MUTED)
    right.set_title(t("공간의 세 방향", "three directions of space"), fontsize=11.5)


sf.make(__file__, draw, size=(10, 4.6))
