# Story figure: the Rosetta Stone, one decree in three scripts.
# Three stylised bands (top to bottom: hieroglyphic, Demotic, Greek) made of invented marks, not real
# signs. Lines join the place where the royal name Ptolemy stands in each band (a sketch).
# Surviving line counts (14, 32, 54) are the checked values given on Wikipedia.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Ellipse, Polygon, Rectangle  # noqa: E402


def draw(fig, ax, t):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.set_title(t("로제타석: 같은 포고문을 세 가지 글로 새겼다 (스케치, 실제 글자 모양이 아님)",
                   "The Rosetta Stone: one decree written in three scripts (sketch, not real signs)"),
                 fontsize=11.5)
    rng = np.random.default_rng(1799)
    bands = [
        (6.0, 2.0, sf.AMBER_SOFT, sf.AMBER, t("신성문자(상형문자)", "hieroglyphic"), t("남은 줄 14", "14 surviving lines")),
        (3.4, 2.0, sf.INDIGO_SOFT, sf.INDIGO, t("민중문자(데모틱)", "Demotic"), t("남은 줄 32", "32 surviving lines")),
        (0.8, 2.0, "#dff3ea", sf.GREEN, t("그리스 문자", "Greek"), t("남은 줄 54", "54 surviving lines")),
    ]
    x0, x1 = 2.6, 11.2
    name_x = {0: 5.0, 1: 7.4, 2: 6.2}     # where "Ptolemy" stands in each band (sketch)
    for i, (y, h, fc, ec, label, lines) in enumerate(bands):
        ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=fc, ec=ec, lw=1.6))
        ax.text(0.2, y + h / 2 + 0.25, label, fontsize=10.5, fontweight="bold", va="center", color=sf.INK)
        ax.text(0.2, y + h / 2 - 0.35, lines, fontsize=9.5, va="center", color=sf.MUTED)
        for row in range(3):
            yy = y + 0.3 + row * 0.62
            x = x0 + 0.25
            while x < x1 - (0.9 if i == 1 else 0.4):
                w = float(rng.uniform(0.22, 0.5))
                if row == 1 and x + w > name_x[i] - 1.15 and x < name_x[i] + 1.15:
                    x += w + 0.1
                    continue
                if i == 0:                                     # invented picture-like marks
                    kind = rng.integers(0, 3)
                    if kind == 0:
                        ax.add_patch(Rectangle((x, yy - 0.12), w, 0.3, fc=sf.INK, ec="none", alpha=0.75))
                    elif kind == 1:
                        ax.add_patch(Ellipse((x + w / 2, yy), w, 0.34, fc=sf.INK, ec="none", alpha=0.75))
                    else:
                        ax.add_patch(Polygon([[x, yy - 0.15], [x + w, yy - 0.15], [x + w / 2, yy + 0.2]],
                                             fc=sf.INK, ec="none", alpha=0.75))
                elif i == 1:                                    # invented joined, flowing strokes
                    xs = np.linspace(x, x + w * 1.6, 12)
                    ax.plot(xs, yy + 0.12 * np.sin((xs - x) * 9), color=sf.INK, lw=1.6, alpha=0.75)
                    w *= 1.6
                else:                                           # invented upright strokes
                    ax.plot([x, x], [yy - 0.14, yy + 0.18], color=sf.INK, lw=2, alpha=0.75)
                    ax.plot([x, x + w * 0.6], [yy + 0.04, yy + 0.04], color=sf.INK, lw=1.4, alpha=0.75)
                x += w + 0.12
        # the name
        nx = name_x[i]
        yy = y + 0.3 + 0.62
        if i == 0:
            ax.add_patch(Ellipse((nx, yy + 0.02), 2.2, 0.62, fc="white", ec=sf.RED, lw=2.2, zorder=4))
        else:
            ax.add_patch(Rectangle((nx - 0.95, yy - 0.22), 1.9, 0.5, fc="white", ec=sf.RED, lw=2.2, zorder=4))
        ax.text(nx, yy + 0.02, t("프톨레마이오스", "Ptolemy"), fontsize=9, ha="center", va="center",
                color=sf.RED, fontweight="bold", zorder=5)
    # joining lines
    for (a, b) in ((0, 1), (1, 2)):
        ya = bands[a][0] + 0.3 + 0.62 - 0.22
        yb = bands[b][0] + 0.3 + 0.62 + 0.28
        ax.plot([name_x[a], name_x[b]], [ya, yb], color=sf.RED, lw=1.8, ls="--", zorder=3)
    ax.text(x1, 0.2, t("같은 이름을 짝지어 읽으면서 글 해독의 실마리가 풀렸다",
                       "matching the same name across the bands gave the first clue"),
            fontsize=9.5, ha="right", color=sf.MUTED)


sf.make(__file__, draw, size=(9.6, 5.0))
