# Story figure: Galton's quincunx (board of pegs). The script simulates it:
# 800 balls fall through 12 rows of pegs and bounce left or right with probability 1/2 at each peg.
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROWS = 12
BALLS = 800


def simulate():
    rng = random.Random(1889)
    counts = [0] * (ROWS + 1)
    paths = []
    for b in range(BALLS):
        pos = 0
        path = [0]
        for _ in range(ROWS):
            pos += rng.random() < 0.5      # 1 = bounce right
            path.append(pos)
        counts[pos] += 1
        if b < 3:
            paths.append(path)
    return counts, paths


def draw(fig, ax, t):
    counts, paths = simulate()
    fig.clear()
    ax = fig.add_axes([0.0, 0.0, 0.55, 0.9])
    ax.set_xlim(-7.5, 7.5)
    ax.set_ylim(-ROWS - 1.2, 1.5)
    ax.axis("off")
    for r in range(ROWS):
        for k in range(r + 1):
            ax.plot(k - r / 2, -r, "o", color=sf.MUTED, ms=3.5)
    cols = [sf.RED, sf.GREEN, sf.BLUE]
    for p, c in zip(paths, cols):
        xs = [k - r / 2 for r, k in enumerate(p)]
        ys = [-r for r in range(len(p))]
        ax.plot(xs, ys, "-", color=c, lw=1.8, alpha=0.9)
    ax.plot(0, 1.0, "o", color=sf.AMBER, ms=9)
    ax.text(0.5, 1.0, t("공을 떨어뜨림", "balls dropped here"), fontsize=9.5, va="center")
    ax.text(-7.4, -ROWS / 2, t("못에 닿을 때마다\n왼쪽/오른쪽\n(확률 1/2)", "at every peg:\nleft or right\n(chance 1/2)"),
            fontsize=9.5, color=sf.MUTED, va="center")
    ax.set_title(t("시뮬레이션한 못판 (12줄) — 색 선은 공 3개의 길", "Simulated pegboard (12 rows) — coloured lines: 3 balls' paths"),
                 fontsize=11)

    hist = fig.add_axes([0.62, 0.12, 0.38, 0.72])
    xs = list(range(ROWS + 1))
    hist.bar(xs, counts, color=sf.AMBER, edgecolor=sf.INK, width=0.85)
    n, p = ROWS, 0.5
    curve = [BALLS * math.comb(n, k) * p ** n for k in xs]
    hist.plot(xs, curve, "-", color=sf.INDIGO, lw=2.2)
    hist.text(12.4, max(counts) * 0.95, t("보라 선:\n이론 값(이항분포)", "purple line:\ntheory (binomial)"),
              fontsize=9.5, color=sf.INDIGO, va="top", ha="right")
    hist.set_xlabel(t("오른쪽으로 튄 횟수 (칸 번호)", "number of right bounces (bin)"), fontsize=10)
    hist.set_ylabel(t("공의 개수", "number of balls"), fontsize=10)
    hist.set_title(t(f"공 {BALLS}개가 쌓인 모양: 종 모양", f"{BALLS} balls pile up in a bell shape"), fontsize=11)
    hist.set_xticks(xs)
    for sp in ("top", "right"):
        hist.spines[sp].set_visible(False)


sf.make(__file__, draw, size=(9.5, 4.8))
