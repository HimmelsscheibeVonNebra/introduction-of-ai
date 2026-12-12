# Concept pictures for the notes of "Search II: heuristics and games".
#   python3 content/heuristic-search/media/figures.py              draw every picture (Korean and English)
#   python3 content/heuristic-search/media/figures.py manhattan-grid    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (astar_grid.out, game_tree_by_hand.out,
# tictactoe_minimax.out) or are computed here.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Ellipse, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

GOAL = (9, 16)                                   # (row, column) in astar_grid.py
START = (1, 13)
NEIGHBOURS = [((0, 13), "위", "up"), ((2, 13), "아래", "down"), ((1, 12), "왼쪽", "left")]


def manhattan(cell, goal=GOAL):
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


# ---------------------------------------------------------------- section 0

@nf.figure("blind-vs-guided", size=(8, 3.4))
def blind_vs_guided(ax, t):
    # left: no hint, the search spreads in every direction
    nf.text(ax, 25, 40, t("눈대중 없이: 사방으로 퍼짐", "No hint: spreads everywhere"), bold=True, fs=10.5)
    for r, fc in ((15, nf.GRAY_SOFT), (10, nf.BLUE_SOFT), (5.5, nf.AMBER_SOFT)):
        ax.add_patch(Ellipse((22, 21), 2 * r, 2 * r, facecolor=fc, edgecolor=nf.MUTED, linestyle="--", linewidth=1,
                             zorder=0))
    s1 = nf.node(ax, 22, 21, "S", r=2.8, fc=nf.AMBER, tc=nf.INK)
    g1 = nf.node(ax, 41, 21, "G", r=2.8, fc=nf.GREEN)
    for ang in range(0, 360, 60):
        dx, dy = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        nf.arrow(ax, (22 + 3.8 * dx, 21 + 3.8 * dy), (22 + 8.8 * dx, 21 + 8.8 * dy), color=nf.MUTED, lw=1.2)
    # right: a hint, the search leans toward the goal
    nf.text(ax, 75, 40, t("눈대중을 쓰면: 목표 쪽으로", "With a hint: leans to the goal"), bold=True, fs=10.5)
    ax.add_patch(Ellipse((77, 19), 40, 15, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linestyle="--", linewidth=1.2,
                         zorder=0))
    s2 = nf.node(ax, 62, 19, "S", r=2.8, fc=nf.AMBER, tc=nf.INK)
    g2 = nf.node(ax, 92, 19, "G", r=2.8, fc=nf.GREEN)
    nf.arrow(ax, s2, g2, color=nf.INDIGO, lw=2)
    nf.arrow(ax, (66, 21), (80, 25), color=nf.MUTED, lw=1.2)
    nf.arrow(ax, (66, 17), (80, 13), color=nf.MUTED, lw=1.2)
    nf.note(ax, 25, 3.5, t("살펴보는 곳이 물결처럼 넓어집니다", "the area searched grows like a ripple"))
    nf.note(ax, 75, 3.5, t("살펴보는 곳이 좁은 띠로 줄어듭니다", "the area searched shrinks to a narrow band"))


# ---------------------------------------------------------------- section 1

@nf.figure("manhattan-grid", size=(8, 3.9))
def manhattan_grid(ax, t):
    rows, cols, cell = range(0, 11), range(11, 20), 3.6
    x0, ytop = 9, 41.5

    def colour(i, j, v):
        r, c = rows[i], cols[j]
        if (r, c) == START:
            return nf.AMBER
        if (r, c) == GOAL:
            return nf.GREEN
        if c == 14 and 1 <= r <= 10:
            return nf.MUTED
        return None
    vals = [["S" if (r, c) == START else "G" if (r, c) == GOAL else "" for c in cols] for r in rows]
    cen = nf.grid(ax, x0, ytop, vals, cell=cell, fs=10, colors=colour, bold={(1, 2), (9, 5)},
                  rows=[str(r) for r in rows], cols=[str(c) for c in cols])
    nf.text(ax, x0 - 6.5, ytop + 4.2, t("행", "row"), fs=9, color=nf.MUTED)
    nf.text(ax, x0 + 15, ytop + 5.6, t("열", "column"), fs=9, color=nf.MUTED)
    # the Manhattan path: straight down, then straight right, ignoring the wall
    a, b, c = cen[1][2], cen[9][2], cen[9][5]
    nf.line(ax, (a[0], a[1] - 2.2), (b[0], b[1]), color=nf.INDIGO, lw=2.6, dashed=True)
    nf.arrow(ax, (b[0] + 0.6, b[1]), (c[0] - 2.4, c[1]), color=nf.INDIGO, lw=2.6, dashed=True)
    nf.text(ax, b[0] - 3.2, (a[1] + b[1]) / 2, t("8칸", "8"), color=nf.INDIGO, bold=True, fs=10)
    nf.text(ax, (b[0] + c[0]) / 2 + 1, b[1] + 3.3, t("3칸", "3"), color=nf.INDIGO, bold=True, fs=10)
    nf.note(ax, 78, 38.5, t("회색 칸 = 벽", "grey cells = wall"), fs=9)
    # the calculation
    nf.box(ax, 78, 29, 36, 9.5, "h = |1 − 9| + |13 − 16|", fc=nf.WHITE, fs=11, bold=True)
    nf.box(ax, 78, 18, 36, 9.5, "h = 8 + 3 = 11", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=12, bold=True)
    nf.arrow(ax, (78, 24), (78, 22.8), color=nf.MUTED, lw=1.5)
    nf.note(ax, 78, 8, t("점선은 벽을 무시한 길입니다\n실제 길은 벽을 돌아가야 합니다",
                         "the dashed line ignores the wall;\nthe real path must go round it"), fs=9.5)


@nf.figure("tile-heuristics", size=(8, 3.8))
def tile_heuristics(ax, t):
    goal = [["1", "2", "3"], ["4", "5", "6"], ["7", "8", "_"]]
    now = [["1", "2", "3"], ["5", "7", "6"], ["4", "8", "_"]]
    nf.text(ax, 13, 42.5, t("목표", "goal"), bold=True)
    nf.grid(ax, 4, 38.5, goal, cell=6, fs=12)
    nf.text(ax, 41, 42.5, t("지금 상태", "now"), bold=True)
    wrong = {"5", "7", "4"}
    nf.grid(ax, 32, 38.5, now, cell=6, fs=12, colors=lambda i, j, v: nf.AMBER_SOFT if v in wrong else None,
            bold={(1, 0), (1, 1), (2, 0)})
    nf.note(ax, 27, 14, t("노란 칸 = 제자리가 아닌 타일", "yellow cells = tiles out of place"), fs=9.5)
    # the tile-by-tile table
    nf.text(ax, 76, 42.5, t("타일마다 제자리까지", "each tile to its place"), bold=True)
    for k, (tile, move, d) in enumerate([("5", "(1, 0) → (1, 1)", "1"), ("7", "(1, 1) → (2, 0)", "1 + 1 = 2"),
                                         ("4", "(2, 0) → (1, 0)", "1")]):
        y = 35 - k * 7.5
        nf.node(ax, 60, y, tile, r=2.6, fc=nf.AMBER, tc=nf.INK, fs=10.5)
        nf.text(ax, 64.5, y, move, ha="left", fs=10)
        nf.text(ax, 97, y, d, ha="right", fs=10.5, bold=True)
    nf.box(ax, 69, 8.5, 26, 7.5, t("h1 = 타일 수 3", "h1 = 3 tiles"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5, bold=True)
    nf.box(ax, 90, 8.5, 14, 7.5, t("h2 = 4", "h2 = 4"), fc=nf.INDIGO_SOFT, fs=10.5, bold=True)
    nf.text(ax, 90, 14.6, "1 + 2 + 1", fs=9.5, color=nf.MUTED)


@nf.figure("h-vs-true", size=(8, 2.8))
def h_vs_true(ax, t):
    def X(v):
        return 8 + v * 11
    ax.add_patch(Rectangle((X(0), 12), X(6) - X(0), 3, facecolor=nf.GREEN_SOFT, edgecolor="none", zorder=1))
    nf.line(ax, (X(0) - 2, 13.5), (X(7) + 3, 13.5), color=nf.INK, lw=1.8)
    for v in range(8):
        nf.line(ax, (X(v), 11.5), (X(v), 15.5), color=nf.INK, lw=1.4)
        nf.text(ax, X(v), 8.3, str(v), fs=10, color=nf.MUTED)
    nf.note(ax, X(7) + 5, 8.3, t("움직인 횟수", "moves"), fs=9)
    b1 = nf.box(ax, X(3) - 9, 28.5, 16, 7, "h1 = 3", fc=nf.BLUE_SOFT, ec=nf.BLUE, bold=True)
    b2 = nf.box(ax, X(4) + 7, 28.5, 16, 7, "h2 = 4", fc=nf.INDIGO_SOFT, bold=True)
    b3 = nf.box(ax, X(6) + 11, 28.5, 24, 7, t("실제로는 6번", "really 6 moves"), fc=nf.GREEN_SOFT, ec=nf.GREEN,
                bold=True)
    for b, v, col in ((b1, 3, nf.BLUE), (b2, 4, nf.INDIGO), (b3, 6, nf.GREEN)):
        nf.node(ax, X(v), 13.5, r=1.5, fc=col)
        nf.arrow(ax, b, (X(v), 15.6), color=col, lw=1.4, gap=0.4)
    nf.note(ax, 38, 2.8, t("둘 다 6보다 작지만, h2가 더 가깝습니다", "both are below 6, but h2 is closer"), fs=10)


# ---------------------------------------------------------------- section 2

@nf.figure("frontier-queue", size=(8, 3.4))
def frontier_queue(ax, t):
    cells = {n[1 if True else 0]: None for n in NEIGHBOURS}
    items = []
    for pos, ko, en in NEIGHBOURS:
        items.append((t(ko, en), pos, 1 + manhattan(pos)))
    nf.text(ax, 4, 38.5, t("프런티어에 들어온 칸 (A*의 f)", "cells waiting in the frontier (A* f)"), ha="left", bold=True,
            fs=10.5)
    top = []
    for k, (name, pos, f) in enumerate(items):
        top.append(nf.box(ax, 18 + k * 26, 30, 22, 8.5, f"{name} {pos}\nf = {f}".replace("'", ""), fc=nf.WHITE, fs=10))
    nf.text(ax, 4, 17.5, t("꺼내는 순서 (f가 작은 쪽부터)", "order they come out (smallest f first)"), ha="left", bold=True,
            fs=10.5)
    order = sorted(range(3), key=lambda k: items[k][2])
    bottom = []
    for slot, k in enumerate(order):
        name, pos, f = items[k]
        first = slot == 0
        bottom.append(nf.box(ax, 18 + slot * 26, 8, 22, 8.5, f"{name} {pos}\nf = {f}",
                             fc=nf.AMBER_SOFT if first else nf.WHITE, ec=nf.AMBER if first else nf.INDIGO,
                             fs=10, bold=first))
    for k, slot in zip(range(3), [order.index(k) for k in range(3)]):
        nf.arrow(ax, (top[k].x, 25.6), (bottom[slot].x, 12.6), color=nf.AMBER if slot == 0 else nf.LINE, lw=1.5,
                 gap=0.2)
    nf.badge(ax, 4.2, 8, 1)


@nf.figure("f-bars", size=(7, 3.4), kind="plot")
def f_bars(ax, t):
    labels = [f"{t(ko, en)}\n{pos}".replace("'", "") for pos, ko, en in NEIGHBOURS]
    g = np.array([1, 1, 1])
    h = np.array([manhattan(p) for p, _, _ in NEIGHBOURS])
    w = 0.26
    x = np.arange(3)
    series = [(t("UCS: g", "UCS: g"), g, nf.BLUE), (t("탐욕: h", "greedy: h"), h, nf.AMBER),
              (t("A*: g + h", "A*: g + h"), g + h, nf.INDIGO)]
    for k, (name, vals, col) in enumerate(series):
        bars = ax.bar(x + (k - 1) * (w + 0.02), vals, w, color=col, label=name)
        for xi, v in zip(x + (k - 1) * (w + 0.02), vals):
            ax.text(xi, v + 0.3, str(v), ha="center", fontsize=10, color=nf.INK, fontweight="bold" if v == min(vals) and k else None)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 17.5)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=10)
    nf.style(ax, None, t("기준값 f", "ranking value f"))


# ---------------------------------------------------------------- section 3

@nf.figure("cells-expanded", size=(7.5, 3.3), kind="plot")
def cells_expanded(ax, t):
    names = [t("균일 비용 (UCS)", "UCS"), t("탐욕적 탐색", "greedy"), "A*", t("가중 A* (w = 3)", "weighted A* (w = 3)")]
    cells = [178, 20, 41, 21]
    cost = [13, 15, 13, 15]
    cols = [nf.INDIGO if c == 13 else nf.RED for c in cost]
    y = np.arange(4)[::-1]
    ax.barh(y, cells, color=cols, height=0.6)
    for yi, c, k in zip(y, cells, cost):
        ax.text(c + 4, yi, t(f"{c}칸 · {k}걸음", f"{c} cells · {k} steps"), va="center", fontsize=10.5)
    ax.axvline(312, color=nf.MUTED, ls="--", lw=1.2)
    ax.text(309, 3.55, t("격자 전체 312칸", "whole grid: 312 cells"), ha="right", va="center", fontsize=9.5, color=nf.MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 340)
    ax.set_ylim(-0.6, 3.9)
    nf.style(ax, t("살펴본 칸 수", "cells expanded"))
    ax.text(215, 1.5, t("남색 = 최단(13걸음)\n빨강 = 15걸음", "indigo = shortest (13 steps)\nred = 15 steps"), ha="center", va="center",
            fontsize=10, color=nf.MUTED)


@nf.figure("f-along-wall", size=(7, 3.5), kind="plot")
def f_along_wall(ax, t):
    rows = np.arange(1, 12)                        # walking down column 13, next to the wall
    g = rows - 1
    h = np.array([manhattan((r, 13)) for r in rows])
    f = g + h
    ax.plot(rows, g, "-o", color=nf.INDIGO, lw=2, ms=4, label="g")
    ax.plot(rows, h, "--o", color=nf.BLUE, lw=2, ms=4, label="h")
    ax.plot(rows, f, "-o", color=nf.AMBER, lw=3, ms=5, label="f = g + h")
    ax.axhline(13, color=nf.RED, lw=1.2, ls=":")
    ax.text(1.1, 13.6, t("위쪽 길의 f = 13", "the way over the top: f = 13"), fontsize=9.5, color=nf.RED)
    ax.annotate(t("g가 1 늘면 h가 1 줄어\nf = 11 그대로", "g up 1, h down 1:\nf stays 11"), xy=(6, 11.3), xytext=(7.6, 15.4),
                ha="center", fontsize=10, color=nf.MUTED, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate("13", xy=(10, f[9]), xytext=(9.1, 15.8), fontsize=10.5, color=nf.INK, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate("15", xy=(11, f[10]), xytext=(10.7, 16.8), fontsize=10.5, color=nf.INK, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_xticks(rows)
    ax.set_ylim(-0.5, 18.5)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=10, bbox_to_anchor=(0.0, 1.02))
    nf.style(ax, t("벽을 따라 내려간 행 (열 13)", "row, walking down beside the wall (column 13)"), t("값", "value"))


# ---------------------------------------------------------------- section 4

@nf.figure("admissible-line", size=(8, 3.4))
def admissible_line(ax, t):
    def X(v):
        return 5 + v * 2.6
    ax.add_patch(Rectangle((X(0), 14), X(13) - X(0), 4, facecolor=nf.GREEN_SOFT, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((X(13), 14), X(35) - X(13), 4, facecolor=nf.RED_SOFT, edgecolor="none", zorder=1))
    nf.line(ax, (X(0), 16), (X(35), 16), color=nf.INK, lw=1.8)
    for v in (0, 11, 13, 33):
        nf.line(ax, (X(v), 14), (X(v), 18), color=nf.INK, lw=1.4)
        nf.text(ax, X(v), 10.8, str(v), fs=10, color=nf.MUTED)
    nf.note(ax, X(22), 10.8, t("남은 비용", "cost left"), fs=9)
    b1 = nf.box(ax, X(11) - 9, 31, 20, 7, "h = 11", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    b2 = nf.box(ax, X(13) + 12, 31, 28, 7, t("실제 최소 비용 13", "true cost 13"), fc=nf.WHITE, ec=nf.INK, bold=True)
    b3 = nf.box(ax, X(33) - 3, 31, 20, 7, "3h = 33", fc=nf.RED_SOFT, ec=nf.RED, bold=True)
    for b, v, col in ((b1, 11, nf.GREEN), (b2, 13, nf.INK), (b3, 33, nf.RED)):
        nf.node(ax, X(v), 16, r=1.5, fc=col)
        nf.arrow(ax, b, (X(v), 18.2), color=col, lw=1.4, gap=0.4)
    nf.text(ax, X(6.5), 4.5, t("11 ≤ 13: 허용적", "11 ≤ 13: admissible"), fs=10.5, color=nf.GREEN, bold=True)
    nf.text(ax, X(24), 4.5, t("33 > 13: 허용적이 아님", "33 > 13: not admissible"), fs=10.5, color=nf.RED, bold=True)


@nf.figure("consistency-step", size=(8, 3.4))
def consistency_step(ax, t):
    a = nf.box(ax, 22, 35, 34, 9, t("출발점 (1, 13)\nh = 11", "start (1, 13)\nh = 11"), fc=nf.AMBER_SOFT, ec=nf.AMBER,
               fs=10.5)
    b = nf.box(ax, 78, 35, 34, 9, t("아래 칸 (2, 13)\nh = 10", "cell below (2, 13)\nh = 10"), fc=nf.WHITE, fs=10.5)
    nf.arrow(ax, a, b, t("한 걸음, 비용 1", "one step, cost 1"), color=nf.INDIGO, lw=2, off=3)
    u = 4.5                                           # width of one unit of cost
    x0 = 32
    nf.text(ax, x0 - 2, 21, "h(n)", ha="right", fs=11, bold=True)
    ax.add_patch(Rectangle((x0, 18.5), 11 * u, 5, facecolor=nf.AMBER, edgecolor=nf.INK, linewidth=1.2, zorder=2))
    nf.text(ax, x0 + 5.5 * u, 21, "11", bold=True)
    nf.text(ax, x0 - 2, 11, t("비용 + h(n′)", "cost + h(n′)"), ha="right", fs=10.5, bold=True)
    ax.add_patch(Rectangle((x0, 8.5), 1 * u, 5, facecolor=nf.INDIGO, edgecolor=nf.INK, linewidth=1.2, zorder=2))
    nf.text(ax, x0 + 0.5 * u, 11, "1", color=nf.WHITE, bold=True)
    ax.add_patch(Rectangle((x0 + u, 8.5), 10 * u, 5, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INK, linewidth=1.2, zorder=2))
    nf.text(ax, x0 + 6 * u, 11, "10", bold=True)
    nf.text(ax, x0 + 11 * u + 3, 16, "11 ≤ 1 + 10", ha="left", fs=11, color=nf.GREEN, bold=True)
    nf.note(ax, 50, 2.5, t("한 걸음에 어림값이 걸음 비용(1)보다 더 줄지는 않습니다",
                           "one step never lowers the estimate by more than the step costs (1)"), fs=9.5)


# ---------------------------------------------------------------- section 5

def _tree(ax, t, seen=None, skipped=(), values=("3", "2", "2"), alpha=False):
    leaves = [[3, 12, 8], [2, 4, 6], [14, 5, 2]]
    names = ["a", "b", "c"]
    root = nf.box(ax, 50, 46, 22, 8, t("MAX 차례", "MAX to move"), fc=nf.INDIGO, tc=nf.WHITE, ec=nf.INDIGO, bold=True,
                  fs=10.5)
    nf.text(ax, 2, 28, "MIN", ha="left", bold=True, color=nf.MUTED, fs=10.5)
    nodes = []
    for k, cx in enumerate((17, 50, 83)):
        n = nf.node(ax, cx, 28, values[k], r=4.6, fc=nf.AMBER_SOFT, ec=nf.AMBER, tc=nf.INK, fs=11)
        nodes.append(n)
        nf.line(ax, root, n, t(f"수 {names[k]}", f"move {names[k]}"), color=nf.MUTED, lw=1.6, off=2.4, tc=nf.INK,
                fs=10.5)
        for j, v in enumerate(leaves[k]):
            lx = cx + (j - 1) * 10
            skip = (k, j) in skipped
            leaf = nf.box(ax, lx, 10, 8, 6.5, str(v), fc=nf.GRAY_SOFT if skip else nf.WHITE,
                          ec=nf.MUTED if skip else nf.INDIGO, tc=nf.MUTED if skip else nf.INK, fs=11, dashed=skip,
                          bold=not skip and v == min(leaves[k]))
            nf.line(ax, n, leaf, color=nf.LINE if skip else nf.MUTED, lw=1.3, dashed=skip)
    return root, nodes


@nf.figure("minimax-tree", size=(8, 4.2))
def minimax_tree(ax, t):
    root, nodes = _tree(ax, t)
    nf.arrow(ax, root, nodes[0], color=nf.GREEN, lw=3, gap=0.8)
    nf.text(ax, 82, 46, t("고른 수: a, 가치 3", "chosen: move a, worth 3"), color=nf.GREEN, bold=True, fs=10.5)
    nf.note(ax, 17, 2.6, t("MIN은 3을 고름", "MIN picks 3"), fs=9.5)
    nf.note(ax, 50, 2.6, t("MIN은 2를 고름", "MIN picks 2"), fs=9.5)
    nf.note(ax, 83, 2.6, t("14가 탐나도 MIN은 2를 고름", "MIN picks 2, not the 14"), fs=9.5)
    nf.text(ax, 2, 10, "", fs=9)


@nf.figure("tictactoe-solved", size=(8, 2.9))
def tictactoe_solved(ax, t):
    nf.text(ax, 14, 33, t("빈 판", "empty board"), bold=True)
    nf.grid(ax, 5, 29, [[""] * 3] * 3, cell=6)
    nf.note(ax, 14, 6.5, t("방문한 판 549,946개", "549,946 boards visited"), fs=9.5)
    nf.text(ax, 47, 33, t("미니맥스의 답", "minimax says"), bold=True)
    v = nf.box(ax, 47, 19.5, 20, 11, t("가치 0", "value 0"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=13, bold=True)
    nf.note(ax, 47, 6.5, t("둘 다 완벽하게 두면\n반드시 비김", "perfect play by both\nalways ends in a draw"), fs=9.5)
    nf.arrow(ax, (24, 20), (35.5, 20), color=nf.INDIGO, lw=2)
    nf.text(ax, 81, 33, t("완벽한 X와 완벽한 O", "perfect X vs perfect O"), bold=True)
    board = [["O", "X", "X"], ["X", "O", "O"], ["O", "X", "X"]]
    nf.grid(ax, 72, 29, board, cell=6, fs=12, bold={(i, j) for i in range(3) for j in range(3)},
            colors=lambda i, j, s: nf.INDIGO_SOFT if s == "X" else nf.AMBER_SOFT)
    nf.note(ax, 81, 6.5, t("마지막 판: 무승부 (draw)", "final board: a draw"), fs=9.5)
    nf.arrow(ax, (58.5, 20), (70, 20), color=nf.INDIGO, lw=2)


# ---------------------------------------------------------------- section 6

@nf.figure("alpha-beta-tree", size=(8, 4.2))
def alpha_beta_tree(ax, t):
    root, nodes = _tree(ax, t, skipped={(1, 1), (1, 2)}, values=("3", "≤ 2", "2"))
    nf.arrow(ax, root, nodes[0], color=nf.GREEN, lw=3, gap=0.8)
    nf.text(ax, 82, 46, t("수 a를 본 뒤 α = 3", "after move a: α = 3"), color=nf.GREEN, bold=True, fs=10.5)
    nf.note(ax, 17, 2.6, t("3개 모두 봄", "all 3 looked at"), fs=9.5)
    nf.note(ax, 50, 2.6, t("2 ≤ α이니 나머지는 건너뜀", "2 ≤ α, so skip the rest"), fs=9.5, color=nf.RED)
    nf.note(ax, 83, 2.6, t("3개 모두 봄", "all 3 looked at"), fs=9.5)
    nf.text(ax, 20, 46, t("본 점수 7 / 9", "scores looked at: 7 of 9"), fs=10.5, bold=True)


@nf.figure("visited-nodes", size=(7.5, 2.9), kind="plot")
def visited_nodes(ax, t):
    names = [t("미니맥스", "minimax"), t("알파-베타", "alpha-beta")]
    vals = [549946, 18297]
    y = [1, 0]
    ax.barh(y, vals, color=[nf.INDIGO, nf.GREEN], height=0.55)
    for yi, v in zip(y, vals):
        ax.text(v + 8000, yi, f"{v:,}", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 700000)
    ax.set_ylim(-0.55, 1.55)
    ax.annotate(t("약 30분의 1", "about 1/30"), xy=(40000, 0.28), xytext=(250000, 0.42), fontsize=10.5,
                color=nf.GREEN, fontweight="bold", va="center", arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    ax.set_xticks([0, 200000, 400000, 600000])
    ax.set_xticklabels(["0", "200,000", "400,000", "600,000"])
    nf.style(ax, t("방문한 판 수 (빈 틱택토 판, 값은 둘 다 0)", "boards visited (empty tic-tac-toe board; both get 0)"))


# ---------------------------------------------------------------- section 7

@nf.figure("depth-limit", size=(8, 3.9))
def depth_limit(ax, t):
    top = nf.node(ax, 35, 42, r=2.4)
    mids, lows = [], []
    for cx in (13, 35, 57):
        m = nf.node(ax, cx, 33, r=2.4, fc=nf.BLUE)
        mids.append(m)
        nf.line(ax, top, m, color=nf.MUTED, lw=1.3)
        for dx in (-5.5, 5.5):
            lo = nf.node(ax, cx + dx, 23, r=2.4, fc=nf.BLUE)
            nf.line(ax, m, lo, color=nf.MUTED, lw=1.3)
            ev = nf.box(ax, cx + dx, 10.5, 8.6, 5.5, t("평가", "score"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
            nf.arrow(ax, lo, ev, color=nf.GREEN, lw=1.3, gap=0.6)
    ax.plot([3, 67], [17, 17], color=nf.RED, lw=1.6, ls="--", zorder=1)
    nf.text(ax, 12, 17, t("멈춤", "stop"), fs=10, color=nf.RED, bold=True, bg=nf.PAPER)
    nf.note(ax, 35, 2.8, t("더 깊은 수는 읽지 않고 평가 함수로 채점", "deeper moves are not read; an evaluation function scores them"),
            fs=9.5)
    nf.text(ax, 85, 42, t("평가 함수가 더하는 것", "what the evaluation adds up"), bold=True, fs=10.5)
    for k, s in enumerate(t(["남은 기물의 가치", "기물이 움직일\n수 있는 칸 수", "킹의 안전"],
                            ["value of the pieces left", "squares the pieces\ncan move to", "the king's safety"])):
        y = 33 - k * 9
        nf.badge(ax, 73, y, k + 1, fc=nf.GREEN, tc=nf.WHITE)
        nf.text(ax, 77, y, s, ha="left", fs=10)


@nf.figure("three-approaches", size=(8.5, 3.6))
def three_approaches(ax, t):
    cols = [
        (17, t("틱택토", "Tic-tac-toe"), t("판 약 55만 개", "about 550,000 boards"),
         t("끝까지 탐색\n(미니맥스, 알파-베타)", "search to the end\n(minimax, alpha-beta)"), nf.GREEN_SOFT, nf.GREEN),
        (50, t("체스", "Chess"), t("국면 약 10$^{40}$개", "about 10$^{40}$ positions"),
         t("정해진 깊이까지 탐색\n+ 평가 함수", "search to a set depth\n+ evaluation function"), nf.BLUE_SOFT, nf.BLUE),
        (83, t("바둑", "Go"), t("한 수에 약 250곳", "about 250 moves per turn"),
         t("몬테카를로 트리 탐색\n+ 신경망", "Monte Carlo tree search\n+ neural networks"), nf.INDIGO_SOFT, nf.INDIGO),
    ]
    for x, name, size, how, fc, ec in cols:
        top = nf.box(ax, x, 29, 28, 7, name, fc=nf.WHITE, ec=nf.INK, bold=True, fs=12)
        mid = nf.box(ax, x, 17.5, 28, 7, size, fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=10)
        bot = nf.box(ax, x, 6.3, 28, 9.5, how, fc=fc, ec=ec, fs=10, bold=True)
        nf.arrow(ax, top, mid, color=nf.MUTED, lw=1.5)
        nf.arrow(ax, mid, bot, color=nf.MUTED, lw=1.5)
    nf.text(ax, 50, 37, t("판이 커질수록 쓰는 도구가 달라집니다", "bigger games need different tools"), fs=10.5,
            color=nf.MUTED)


# ---------------------------------------------------------------- the story box (Shakey)

@nf.figure("story-shakey-world", size=(8.5, 3.8))
def story_shakey_world(ax, t):
    # a plain floor plan: two rooms above, a corridor below, doors in the wall between them
    wall = dict(color=nf.INK, lw=3.5, solid_capstyle="butt", zorder=2)
    ax.plot([2, 46, 46, 2, 2], [3, 3, 40, 40, 3], **wall)
    ax.plot([2, 8], [15, 15], **wall)
    ax.plot([14, 33], [15, 15], **wall)
    ax.plot([39, 46], [15, 15], **wall)
    ax.plot([24, 24], [15, 40], **wall)
    nf.text(ax, 13, 36.5, t("방", "room"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 35, 36.5, t("방", "room"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 38, 6.5, t("복도", "corridor"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 17, 17.4, t("문", "door"), fs=9, color=nf.MUTED)
    nf.text(ax, 30.5, 17.4, t("문", "door"), fs=9, color=nf.MUTED)
    nf.robot(ax, 7, 27, s=7, color=nf.INDIGO)
    nf.text(ax, 12, 25, t("셰이키", "Shakey"), fs=9, color=nf.INDIGO, bold=True, ha="left")
    ax.add_patch(Rectangle((40, 22), 4, 4, facecolor=nf.AMBER, edgecolor=nf.INK, linewidth=1.2, zorder=3))
    nf.text(ax, 41, 29, t("상자", "box"), fs=9)
    ax.add_patch(Rectangle((22.8, 28), 2.4, 3, facecolor=nf.GREEN, edgecolor=nf.INK, linewidth=1.0, zorder=4))
    nf.text(ax, 30, 29.5, t("전등 스위치", "light switch"), fs=9)
    ax.add_patch(Rectangle((17.5, 6.5), 3, 3, facecolor=nf.RED, edgecolor=nf.INK, linewidth=1.0, zorder=4))
    nf.text(ax, 22, 8, t("장애물", "obstacle"), fs=9, color=nf.RED, ha="left")
    pts = [(7, 22.5), (11, 15), (11, 11.8), (36, 11.8), (36, 15), (36, 23), (38.2, 24)]
    for p, q in zip(pts[:-1], pts[1:]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=nf.INDIGO, lw=2, ls="--", zorder=3)
    nf.arrow(ax, pts[-2], pts[-1], color=nf.INDIGO, lw=2, gap=0)
    # the job and its steps
    nf.bubble(ax, 76, 36, 38, 7, t("\"상자를 저 위로 밀어 올려\"", "\"push the box up there\""), fs=10, tail=None)
    split = nf.box(ax, 76, 24.5, 38, 8, t("해야 할 일을 여러 단계로 나눔", "split the job into steps"), fc=nf.INDIGO_SOFT, fs=10)
    path = nf.box(ax, 76, 11.5, 38, 9, t("한 단계: 장애물을 피해\n가는 길 찾기", "one step: find a way\naround obstacles"), fc=nf.AMBER_SOFT,
                  ec=nf.AMBER, fs=10, bold=True)
    nf.arrow(ax, (76, 32.5), split, color=nf.MUTED, lw=1.5)
    nf.arrow(ax, split, path, color=nf.MUTED, lw=1.5)
    nf.note(ax, 76, 3.2, t("여기에 A*가 쓰입니다", "this is where A* is used"), fs=9.5, color=nf.INK)


nf.run(__file__)
