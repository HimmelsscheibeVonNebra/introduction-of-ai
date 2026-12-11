# Story figure: the eight queens puzzle. Left: one solution on a chessboard (the same board as the chapter's
# queens example, one queen per column, row numbers (4, 6, 0, 2, 7, 5, 3, 1)). Right: the script counts all
# solutions by checking every arrangement with one queen per column (8! = 40320), and the distinct ones
# once rotations and mirror images are treated as the same.
import itertools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

N = 8
SOLUTION = (4, 6, 0, 2, 7, 5, 3, 1)      # SOLUTION[col] = row


def ok(p):
    return all(abs(p[i] - p[j]) != j - i for i in range(N) for j in range(i + 1, N))


def all_solutions():
    return [p for p in itertools.permutations(range(N)) if ok(p)]


def transforms(p):
    cells = [(c, r) for c, r in enumerate(p)]
    out = []
    for flip in (False, True):
        cs = [(N - 1 - c, r) if flip else (c, r) for c, r in cells]
        for _ in range(4):
            cs = [(r, N - 1 - c) for c, r in cs]          # rotate 90 degrees
            out.append(tuple(r for c, r in sorted(cs)))
    return out


def crown(ax, cx, cy, s, color):
    pts = [(-0.30, -0.26), (-0.34, 0.18), (-0.17, 0.0), (0.0, 0.28), (0.17, 0.0), (0.34, 0.18), (0.30, -0.26)]
    ax.add_patch(Polygon([(cx + x * s, cy - y * s) for x, y in pts], closed=True, facecolor=color,
                         edgecolor=sf.INK, lw=1.2, zorder=3))


def draw(fig, ax, t):
    assert ok(SOLUTION)
    sols = all_solutions()
    distinct = {min(transforms(p)) for p in sols}
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.45, 0.9])
    right = fig.add_axes([0.5, 0.0, 0.5, 0.9])
    left.set_xlim(-0.2, 8.2)
    left.set_ylim(8.2, -0.2)
    left.set_aspect("equal")
    left.axis("off")
    for c in range(N):
        for r in range(N):
            left.add_patch(Rectangle((c, r), 1, 1, facecolor="#efe6d2" if (c + r) % 2 == 0 else "#c9b99a", edgecolor="none"))
    left.add_patch(Rectangle((0, 0), 8, 8, fill=False, edgecolor=sf.INK, lw=1.8))
    for c, r in enumerate(SOLUTION):
        crown(left, c + 0.5, r + 0.5, 1.3, sf.AMBER)
    left.set_title(t("여덟 여왕의 해 하나", "One solution with eight queens"), fontsize=11.5)

    right.axis("off")
    right.set_xlim(0, 10)
    right.set_ylim(0, 10)
    right.text(5, 8.4, str(len(sols)), ha="center", va="center", fontsize=70, fontweight="bold", color=sf.INDIGO)
    right.text(5, 6.2, t("가지 해 (서로 공격하지 않는 배치)", "solutions (no two queens attack)"),
               ha="center", fontsize=11.5, fontweight="bold")
    lines = t(
        [f"열마다 하나씩 놓는 배치 {len(list(itertools.permutations(range(N)))):,}가지를 프로그램이 모두 검사",
         f"돌리거나 뒤집은 것을 같은 것으로 보면 {len(distinct)}가지",
         "1848년 베첼이 문제를 냈고, 1850년 나우크가 해 92가지를 내놓았습니다"],
        [f"the program checked all {len(list(itertools.permutations(range(N)))):,} arrangements with one queen per column",
         f"rotations and mirror images counted as one: {len(distinct)}",
         "Bezzel posed it in 1848; in 1850 Nauck published 92 solutions"])
    for i, s in enumerate(lines):
        right.text(0.4, 4.4 - i * 1.25, "• " + s, fontsize=9.5, va="center")
    right.set_title(t("프로그램이 세어 본 결과", "What the program counted"), fontsize=11.5)


sf.make(__file__, draw, size=(9.5, 4.4))
