# Story figure: the musical dice game (Musikalisches Würfelspiel, published 1792, attributed to Mozart).
# Left: how likely each sum of two dice is (computed). Middle: a table of measure numbers, one column per
# measure; the dice sum picks the row. Bottom: sixteen rolls (simulated, fixed seed) give a 16-measure piece.
# The table numbers are a sketch of the scheme, not the real table.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    rng = np.random.default_rng(1792)
    sums = np.arange(2, 13)
    counts = np.array([min(s - 1, 13 - s) for s in sums])      # ways to roll each sum, out of 36
    rolls = [int(rng.integers(1, 7) + rng.integers(1, 7)) for _ in range(16)]
    # invented table: 11 rows (sums 2..12) x 8 columns; chart 1 holds 1-88, chart 2 holds 89-176
    table = np.array([[11 * c + p + 1 for p in rng.permutation(11)] for c in range(8)]).T
    picks = [int(table[r - 2, i % 8]) + (88 if i >= 8 else 0) for i, r in enumerate(rolls)]

    # ---- distribution of the sum ----
    a = fig.add_axes([0.03, 0.50, 0.30, 0.40])
    cols = [sf.AMBER if s == 7 else sf.INDIGO for s in sums]
    a.bar(sums, counts / 36, color=cols)
    a.set_xticks(sums)
    a.set_xlabel(t("두 주사위 눈의 합", "sum of the two dice"), fontsize=10)
    a.set_ylabel(t("확률", "probability"), fontsize=10)
    a.tick_params(labelsize=9)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.set_title(t("① 주사위 두 개를 굴린다", "1. Roll two dice"), fontsize=11, loc="left")

    # ---- the table ----
    b = fig.add_axes([0.42, 0.40, 0.57, 0.52])
    b.set_xlim(0, 9.1)
    b.set_ylim(11.2, -1.2)
    b.axis("off")
    b.set_title(t("② 합으로 표의 줄을 고른다 (표의 숫자는 스케치)",
                  "2. The sum picks a row of the table (numbers are a sketch)"), fontsize=11, loc="left")
    for c in range(8):
        b.text(c + 1.5, -0.55, t(f"{c + 1}마디", f"bar {c + 1}"), ha="center", va="center", fontsize=9, color=sf.MUTED)
    for r in range(11):
        b.text(0.55, r + 0.5, str(r + 2), ha="center", va="center", fontsize=9, color=sf.MUTED)
        for c in range(8):
            chosen = (rolls[c] - 2 == r)
            b.add_patch(Rectangle((c + 1, r), 0.95, 0.9, fc=sf.AMBER_SOFT if chosen else "white",
                                  ec=sf.AMBER if chosen else sf.LINE, lw=1.6 if chosen else 0.8))
            b.text(c + 1.475, r + 0.45, str(table[r, c]), ha="center", va="center", fontsize=9,
                   fontweight="bold" if chosen else "normal")

    # ---- the piece ----
    d = fig.add_axes([0.03, 0.0, 0.96, 0.30])
    d.set_xlim(0, 16.4)
    d.set_ylim(-0.2, 3.0)
    d.axis("off")
    d.text(0, 2.85, t("③ 열여섯 번 굴려, 고른 마디를 이어 붙인다 (시뮬레이션)",
                       "3. Sixteen rolls pick sixteen bars, joined into a piece (simulated)"),
           fontsize=11, fontweight="bold", va="center")
    for i in range(16):
        x = i + 0.2
        d.add_patch(Rectangle((x, 0.5), 0.95, 1.6, fc=sf.INDIGO_SOFT, ec=sf.INDIGO, lw=1.2))
        d.text(x + 0.475, 1.6, str(picks[i]), ha="center", va="center", fontsize=10, fontweight="bold")
        d.text(x + 0.475, 0.95, t(f"합 {rolls[i]}", f"sum {rolls[i]}"), ha="center", va="center",
               fontsize=9, color=sf.MUTED)
    d.text(0.2, 0.0, t("1~8마디: 표 1", "bars 1-8: table 1"), fontsize=9, color=sf.MUTED, va="center")
    d.text(8.2, 0.0, t("9~16마디: 표 2", "bars 9-16: table 2"), fontsize=9, color=sf.MUTED, va="center")


sf.make(__file__, draw, size=(9.8, 5.6))
