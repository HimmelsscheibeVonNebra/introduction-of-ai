# Concept pictures for the notes of "Search I: problem solving by searching".
#   python3 content/search/media/figures.py              draw every picture (Korean and English)
#   python3 content/search/media/figures.py frontier-loop    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (eight_puzzle.out, maze_search.out, search_by_hand.out)
# or are computed here.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the small map of search_by_hand.py (arrows are one-way roads)
ROADS = {"S": ["B", "A"], "A": ["C"], "B": ["G"], "C": ["D", "A"], "D": ["G"], "G": []}
MAP_POS = {"S": (10, 20), "A": (32, 33), "B": (32, 7), "C": (54, 33), "D": (76, 33), "G": (90, 20)}

# the three mazes printed by maze_search.out ('*' and 'o' are the path, '~' is mud)
MAZES = {
    "BFS": ["#############", "#...........#", "#.#####.###.#", "#Sooo******G#", "#.#####.#.#.#", "#.......#...#",
            "#############"],
    "DFS": ["#############", "#......*****#", "#.#####*###*#", "#S~~~..*...G#", "#*#####*#.#.#", "#*******#...#",
            "#############"],
    "UCS": ["#############", "#***********#", "#*#####.###*#", "#S~~~......G#", "#.#####.#.#.#", "#.......#...#",
            "#############"],
}
MUD_COLS = (2, 3, 4)          # mud cells of row 3 (the 'o' cells in the BFS picture are mud too)


def _map_nodes(ax, colors=None, r=4.2):
    colors = colors or {}
    n = {}
    for k, (x, y) in MAP_POS.items():
        fc, tc = colors.get(k, (nf.INDIGO, nf.WHITE))
        n[k] = nf.node(ax, x, y, k, r=r, fc=fc, tc=tc, fs=11)
    return n


def _map_roads(ax, n, skip=(), color=nf.MUTED):
    for a, outs in ROADS.items():
        for b in outs:
            if (a, b) in skip:
                continue
            rad = 0.0
            if (a, b) == ("A", "C"):
                rad = -0.25
            if (a, b) == ("C", "A"):
                rad = -0.25
            nf.arrow(ax, n[a], n[b], lw=1.5, color=color, rad=rad, gap=0.4)


def _maze(ax, x, y, rows, cell, fs=8.5):
    """Draw a maze from its text rows; top-left corner at (x, y)."""
    def colour(i, j, v):
        if v == "#":
            return nf.MUTED
        if v in "*o":
            return nf.AMBER
        if v in "SG":
            return nf.GREEN_SOFT
        if v == "~":
            return nf.RED_SOFT
        return nf.WHITE
    vals = [["" if ch in "#.*o" else ch for ch in r] for r in rows]
    for i, r in enumerate(rows):                      # mud under the path is still mud
        for j in MUD_COLS:
            if i == 3 and r[j] in "o~":
                vals[i][j] = "~"
    cols = [[colour(i, j, rows[i][j]) for j in range(len(rows[0]))] for i in range(len(rows))]
    for j in MUD_COLS:
        if rows[3][j] == "o":
            cols[3][j] = nf.AMBER
    return nf.grid(ax, x, y, vals, cell=cell, fs=fs, colors=lambda i, j, v: cols[i][j])


# ---------------------------------------------------------------- section 0

@nf.figure("try-corridors", size=(8, 3.6))
def try_corridors(ax, t):
    nf.text(ax, 50, 41, t("복도를 하나 골라 가 보고, 막히면 돌아옵니다", "Pick a corridor, walk it, come back if it is blocked"),
            bold=True)
    e = nf.box(ax, 9, 17, 12, 8, t("입구", "entrance"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    j1 = nf.node(ax, 30, 17, r=2.2, fc=nf.MUTED)
    d1 = nf.box(ax, 30, 33, 16, 7, t("막다른 곳", "dead end"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    j2 = nf.node(ax, 58, 17, r=2.2, fc=nf.MUTED)
    d2 = nf.box(ax, 58, 4.5, 16, 7, t("막다른 곳", "dead end"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    x = nf.box(ax, 90, 17, 12, 8, t("출구", "exit"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, e, j1, lw=1.8)
    nf.arrow(ax, j1, d1, lw=1.8, rad=0.25)
    nf.arrow(ax, d1, j1, color=nf.RED, dashed=True, rad=0.25)
    nf.arrow(ax, j1, j2, lw=1.8)
    nf.arrow(ax, j2, d2, lw=1.8, rad=0.25)
    nf.arrow(ax, d2, j2, color=nf.RED, dashed=True, rad=0.25)
    nf.arrow(ax, j2, x, lw=1.8)
    for n, (bx, by) in enumerate([(19.5, 17), (36.5, 25.5), (44, 17), (64, 11), (74, 17)], 1):
        nf.badge(ax, bx, by + (3.6 if n in (1, 3, 5) else 0), n)
    nf.text(ax, 22, 27, t("되돌아옴", "back"), color=nf.RED, fs=9.5)
    nf.text(ax, 50, 9, t("되돌아옴", "back"), color=nf.RED, fs=9.5)
    nf.note(ax, 50, 0.8, t("갈림길(회색 점)에서 가 보지 않은 길이 남아 있으면 그쪽으로 갑니다. 개념을 보여 주는 스케치입니다.",
                          "At a junction (grey dot) take a corridor you have not tried. A sketch of the idea."), fs=9, va="bottom") if False else None


@nf.figure("story-tremaux-marks", size=(8, 3.5))
def story_tremaux(ax, t):
    nf.text(ax, 50, 40.5, t("트레모의 규칙: 길목에 표시를 남깁니다", "Trémaux's rule: mark the passages you use"), bold=True)
    # three passages leaving a junction, with 0, 1 and 2 marks
    cases = [(17, 0, t("표시 없음", "no mark"), t("들어가 봅니다", "go in"), nf.GREEN, nf.GREEN_SOFT),
             (50, 1, t("표시 1개", "one mark"), t("한 번 지나감", "walked once"), nf.INK, nf.AMBER_SOFT),
             (83, 2, t("표시 2개", "two marks"), t("다시 들어가지 않음", "do not enter again"), nf.RED, nf.RED_SOFT)]
    for x, marks, head, verdict, col, soft in cases:
        j = nf.node(ax, x, 12, r=2.4, fc=nf.MUTED)
        end = nf.box(ax, x, 27, 18, 7, head, fc=soft, ec=col, fs=10)
        ax.plot([x, x], [14.6, 23.4], color=nf.INK, lw=2.4, zorder=1)
        for k in range(marks):                       # one short cross-bar per mark
            yy = 17.5 + 3.0 * k
            ax.plot([x - 1.8, x + 1.8], [yy, yy], color=nf.RED, lw=2.4, zorder=3)
        nf.text(ax, x, 4.2, verdict, bold=True, color=col, fs=10.5)
    nf.note(ax, 50, 36, t("갈림길마다 이렇게 살핍니다", "look at each junction like this"), fs=9.5)


# ---------------------------------------------------------------- section 1

@nf.figure("problem-parts", size=(8, 4.2))
def problem_parts(ax, t):
    rows = [list(r) for r in ["#######", "#S....#", "#.###.#", "#...~.G", "#######"]]
    cell = 5.0
    x0, y0 = 3, 42
    cols = {}
    vals = []
    for i, r in enumerate(rows):
        vals.append([c if c in "SG~" else "" for c in r])
        for j, c in enumerate(r):
            cols[(i, j)] = nf.MUTED if c == "#" else nf.GREEN_SOFT if c in "SG" else nf.RED_SOFT if c == "~" else nf.WHITE
    cen = nf.grid(ax, x0, y0, vals, cell=cell, colors=cols, fs=10)
    nf.node(ax, *cen[1][3], r=1.7, fc=nf.AMBER, tc=nf.INK)
    nf.arrow(ax, cen[1][3], cen[1][4], color=nf.AMBER, lw=2, gap=1.5)
    nf.arrow(ax, cen[1][3], cen[1][2], color=nf.AMBER, lw=2, gap=1.5)
    nf.note(ax, 20, 13, t("주황 점 = 지금의 상태\n주황 화살표 = 할 수 있는 행동", "orange dot = current state\norange arrows = possible actions"), fs=9)
    nf.note(ax, 20, 5, t("S = 시작, G = 목표, ~ = 진흙", "S = start, G = goal, ~ = mud"), fs=9)
    items = [(t("상태", "state"), t("지금 있는 칸", "the cell you are in")),
             (t("초기 상태", "initial state"), t("S 칸", "the S cell")),
             (t("행동 · 전이 모델", "action, transition"), t("벽이 없으면 한 칸 이동 → 이웃한 칸", "no wall: move one cell → next cell")),
             (t("목표 검사", "goal test"), t("G 칸에 도착했는가?", "have we reached G?")),
             (t("행동 비용", "action cost"), t("한 걸음 1, 진흙으로 들어가면 5", "step 1, entering mud 5"))]
    fcs = [nf.INDIGO_SOFT, nf.INDIGO_SOFT, nf.INDIGO_SOFT, nf.GREEN_SOFT, nf.AMBER_SOFT]
    for k, ((head, body), fc) in enumerate(zip(items, fcs)):
        y = 46 - k * 9.2
        nf.box(ax, 52, y, 24, 6.8, head, fc=fc, fs=10, bold=True)
        nf.text(ax, 65.5, y, body, fs=9.5, ha="left")


@nf.figure("eight-moves", size=(8, 4.0))
def eight_moves(ax, t):
    start = [[1, 2, 3], [4, "_", 6], [7, 5, 8]]
    results = [("up", [[1, "_", 3], [4, 2, 6], [7, 5, 8]]), ("down", [[1, 2, 3], [4, 5, 6], [7, "_", 8]]),
               ("left", [[1, 2, 3], ["_", 4, 6], [7, 5, 8]]), ("right", [[1, 2, 3], [4, 6, "_"], [7, 5, 8]])]
    names = {"up": t("위", "up"), "down": t("아래", "down"), "left": t("왼쪽", "left"), "right": t("오른쪽", "right")}

    def board(x, y, vals, cell=4.4):
        fc = {(i, j): nf.AMBER_SOFT for i, r in enumerate(vals) for j, v in enumerate(r) if v == "_"}
        nf.grid(ax, x, y, [[("" if v == "_" else str(v)) for v in r] for r in vals], cell=cell, colors=fc, fs=10)
    board(43.4, 48, start)
    nf.text(ax, 30, 41.5, t("지금 판", "current board"), bold=True, fs=10, ha="center")
    for k, (name, vals) in enumerate(results):
        x = 10 + k * 22
        board(x, 22, vals)
        nf.text(ax, x + 6.6, 5.6, t(f"{names[name]}으로", names[name]), bold=True, fs=10)
        nf.arrow(ax, (50, 34.5), (x + 6.6, 24.5), color=nf.INDIGO, lw=1.4, gap=0)
    nf.note(ax, 73, 41.5, t("빈칸(노랑)이 가운데 →\n네 가지 이동", "blank (yellow) in the middle →\nfour moves"), fs=9)


@nf.figure("state-space-size", size=(7.5, 3.4), kind="plot")
def state_space_size(ax, t):
    names = [t("8-퍼즐", "8-puzzle"), t("15-퍼즐", "15-puzzle"), t("체스", "chess")]
    exps = [np.log10(181440), 13, 40]
    labels = ["181,440", "10$^{13}$", "10$^{40}$"]
    cols = [nf.GREEN, nf.AMBER, nf.RED]
    bars = ax.barh(names[::-1], exps[::-1], color=cols[::-1], height=0.55)
    for b, lab in zip(bars, labels[::-1]):
        ax.text(b.get_width() + 0.6, b.get_y() + b.get_height() / 2, lab, va="center", fontsize=11, color=nf.INK)
    ax.set_xlim(0, 46)
    nf.style(ax, t("상태 수 (10의 몇 제곱인지)", "number of states (power of 10)"), None, grid=True)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xticklabels(["1", "10$^{10}$", "10$^{20}$", "10$^{30}$", "10$^{40}$"])


# ---------------------------------------------------------------- section 2

@nf.figure("frontier-loop", size=(8, 3.8))
def frontier_loop(ax, t):
    fr = nf.box(ax, 13, 32, 22, 16, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.text(ax, 13, 38.5, t("프런티어", "frontier"), bold=True, fs=10)
    for k, s_ in enumerate(["B", "A"]):
        nf.box(ax, 7.5 + k * 11, 29, 8, 7, s_, fc=nf.WHITE, ec=nf.AMBER, fs=10.5, bold=True)
    pick = nf.box(ax, 41, 32, 20, 10, t("1. 하나 꺼냄", "1. take one out"), fc=nf.INDIGO_SOFT, fs=10)
    goal = nf.box(ax, 67, 32, 20, 10, t("2. 목표인가?", "2. is it the goal?"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    done = nf.box(ax, 91, 32, 15, 10, t("경로를 돌려줌", "return the path"), fc=nf.GREEN, ec=nf.GREEN, tc=nf.WHITE, fs=9.5)
    expd = nf.box(ax, 67, 10, 24, 10, t("3. 펼침: 이웃을 찾음", "3. expand: find neighbours"), fc=nf.INDIGO_SOFT, fs=10)
    seen = nf.box(ax, 33, 10, 34, 10, t("4. 처음 보는 이웃만 프런티어에 넣음", "4. add only unseen neighbours"), fc=nf.WHITE, fs=9.5)
    nf.arrow(ax, fr, pick)
    nf.arrow(ax, pick, goal)
    nf.arrow(ax, goal, done, t("예", "yes"), tc=nf.GREEN, off=2.6)
    nf.arrow(ax, goal, expd, t("아니오", "no"), tc=nf.RED, off=3.8)
    nf.arrow(ax, expd, seen)
    nf.arrow(ax, seen, fr, rad=-0.2)
    nf.note(ax, 50, 46, t("프런티어가 빌 때까지 반복합니다. 비어 버리면 실패입니다.", "Repeat until the frontier is empty. If it empties first: failure."), fs=9.5)


@nf.figure("small-map", size=(8, 3.0))
def small_map(ax, t):
    n = _map_nodes(ax, {"S": (nf.GREEN, nf.WHITE), "G": (nf.AMBER, nf.INK)})
    _map_roads(ax, n)
    nf.note(ax, 11, 8, t("출발", "start"), fs=9.5)
    nf.note(ax, 90, 8, t("목표", "goal"), fs=9.5)
    nf.note(ax, 43, 21.5, t("C에서 A로 되돌아가는 길:\n순환이 생깁니다", "C to A leads back:\na cycle"), fs=9.5, color=nf.RED)


@nf.figure("hand-trace", size=(8.5, 3.9))
def hand_trace(ax, t):
    def side(cx, title, rows, path, col):
        nf.text(ax, cx, 44.5, title, bold=True, fs=10.5, color=col)
        for k, (v, fr) in enumerate(rows):
            y = 36.5 - k * 7.2
            nf.badge(ax, cx - 20, y, k + 1, r=2.4)
            nf.box(ax, cx - 12, y, 9, 5.6, v, fc=nf.AMBER if path[k] else nf.WHITE, ec=nf.AMBER, fs=10, bold=True)
            nf.text(ax, cx - 5.5, y, "→", fs=11, color=nf.MUTED)
            nf.text(ax, cx - 2, y, fr, fs=10, ha="left")
    bfs = [("S", "[B, A]"), ("B", "[A, G]"), ("A", "[G, C]"), ("G", t("도착", "reached"))]
    dfs = [("S", "[B, A]"), ("A", "[B, C]"), ("C", "[B, D]"), ("D", "[B, G]"), ("G", t("도착", "reached"))]
    side(27, t("가장 오래된 것부터 꺼냄 (큐)", "oldest first (queue)"), bfs, [1, 1, 0, 1], nf.INDIGO)
    side(77, t("가장 새것부터 꺼냄 (스택)", "newest first (stack)"), dfs, [1, 1, 1, 1, 1], nf.BLUE)
    nf.text(ax, 27, 3, t("S → B → G (도로 2개)", "S → B → G (2 roads)"), bold=True, color=nf.GREEN, fs=10.5)
    nf.text(ax, 77, 3, t("S → A → C → D → G (도로 4개)", "S → A → C → D → G (4 roads)"), bold=True, color=nf.GREEN, fs=10.5)
    nf.note(ax, 50, 17, t("주황 = 찾은 길\n위의 칸 = 꺼낸 곳,\n오른쪽 = 그 뒤 프런티어", "orange = on the found path\nbox = the place taken out,\nright = frontier afterwards"), fs=9) if False else None


# ---------------------------------------------------------------- section 3

@nf.figure("queue-stack-pq", size=(8.5, 3.9))
def queue_stack_pq(ax, t):
    # queue: the oldest leaves at the front (left), new ones join at the back (right)
    nf.text(ax, 17, 44, t("큐 → 너비 우선 (BFS)", "queue → breadth-first (BFS)"), bold=True, fs=10)
    for k, s_ in enumerate(["B", "A", "C"]):
        nf.box(ax, 12 + k * 8, 26, 7, 7, s_, fc=nf.INDIGO_SOFT, fs=10.5, bold=True)
    nf.arrow(ax, (8.4, 26), (3, 26), lw=1.4, gap=0)
    nf.text(ax, 5, 32, t("나감", "out"), fs=9.5, color=nf.MUTED)
    nf.arrow(ax, (37, 26), (31.8, 26), lw=1.4, gap=0)
    nf.text(ax, 36, 32, t("들어옴", "in"), fs=9.5, color=nf.MUTED)
    nf.note(ax, 17, 15, t("먼저 들어온 것이 먼저 나감", "first in, first out"), fs=9.5)
    nf.note(ax, 17, 9, t("1걸음 거리를 모두 본 뒤\n2걸음 거리", "all places 1 step away,\nthen 2 steps away"), fs=9)
    # stack: both in and out at the top
    nf.text(ax, 50, 44, t("스택 → 깊이 우선 (DFS)", "stack → depth-first (DFS)"), bold=True, fs=10)
    for k, s_ in enumerate(["B", "A", "C"]):
        nf.box(ax, 50, 12 + k * 7.6, 14, 6.6, s_, fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5, bold=True)
    nf.arrow(ax, (45, 40), (45, 32.5), lw=1.4, gap=0)
    nf.text(ax, 40, 37, t("들어옴", "in"), fs=9.5, color=nf.MUTED)
    nf.arrow(ax, (55, 32.5), (55, 40), lw=1.4, gap=0)
    nf.text(ax, 60, 37, t("나감", "out"), fs=9.5, color=nf.MUTED)
    nf.note(ax, 80 - 12, 12, "", fs=9) if False else None
    nf.note(ax, 50, 3, t("나중에 들어온 것이 먼저 나감", "last in, first out"), fs=9.5)
    # priority queue
    nf.text(ax, 84, 44, t("우선순위 큐 → 균일 비용 (UCS)", "priority queue → UCS"), bold=True, fs=10)
    for k, s_ in enumerate(["D", "A", "C"]):
        nf.box(ax, 73 + k * 11, 26, 9, 8, s_, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.text(ax, 84, 34.5, t("g가 작은 순서 →", "in order of small g →"), fs=9.5, color=nf.MUTED)
    nf.note(ax, 84, 15, t("들어온 순서가 아니라\n경로 비용 g가 작은 것이 먼저 나감", "not the order of arrival:\nthe smallest path cost g goes first"), fs=9.5)


@nf.figure("maze-three-paths", size=(8.5, 3.3))
def maze_three_paths(ax, t):
    cell = 2.2
    info = {"BFS": (10, 22, 31), "DFS": (18, 18, 25), "UCS": (14, 14, 34)}
    for k, name in enumerate(["BFS", "DFS", "UCS"]):
        x0 = 4 + k * 32
        steps, cost, exp = info[name]
        nf.text(ax, x0 + 6.5 * cell, 36, name, bold=True, fs=11)
        _maze(ax, x0, 33.5, MAZES[name], cell)
        nf.text(ax, x0 + 6.5 * cell, 14.5, t(f"{steps}걸음 · 비용 {cost}", f"{steps} steps · cost {cost}"), fs=10, bold=True)
        nf.text(ax, x0 + 6.5 * cell, 10, t(f"펼친 칸 {exp}", f"expanded {exp} cells"), fs=9.5, color=nf.MUTED)
    nf.note(ax, 50, 5.2, t("주황 = 고른 길, 빨강 ~ = 진흙(들어가면 비용 5), 초록 = S와 G", "orange = chosen path, red ~ = mud (cost 5 to enter), green = S and G"), fs=9)
    nf.note(ax, 50, 1.8, t("BFS는 진흙을 곧장 지나고, UCS는 진흙을 피해 돕니다", "BFS cuts through the mud; UCS goes around it"), fs=9)


@nf.figure("cost-22-vs-14", size=(8, 2.9))
def cost_22_vs_14(ax, t):
    def strip(y, title, parts, total, col):
        nf.text(ax, 3, y + 7.5, title, bold=True, fs=10.5, ha="left")
        x = 4
        for n, kind in parts:
            c = nf.RED_SOFT if kind == "mud" else nf.WHITE
            for _ in range(n):
                ax.add_patch(Rectangle((x, y - 3), 3.6, 6, facecolor=c, edgecolor=nf.INK, lw=1.0, zorder=2))
                nf.text(ax, x + 1.8, y, "5" if kind == "mud" else "1", fs=9.5, color=nf.RED if kind == "mud" else nf.INK)
                x += 3.6
        nf.text(ax, 4 + 3.6 * sum(n for n, _ in parts) + 3, y, total, bold=True, fs=11, ha="left", color=col)
    strip(26.5, t("BFS: 10걸음", "BFS: 10 steps"), [(3, "mud"), (7, "n")], "3 × 5 + 7 × 1 = 22", nf.RED)
    strip(10, t("UCS: 14걸음", "UCS: 14 steps"), [(14, "n")], "14 × 1 = 14", nf.GREEN)
    nf.note(ax, 50, 1.5, t("칸 안의 숫자 = 그 걸음의 비용 (진흙으로 들어가면 5)", "number in a square = cost of that step (entering mud costs 5)"), fs=9)


# ---------------------------------------------------------------- section 4

@nf.figure("branching-growth", size=(8, 3.6), kind="plot")
def branching_growth(ax, t):
    d = np.arange(0, 17)
    ax.plot(d, 10.0 ** d, color=nf.INDIGO, lw=2.2, marker="o", ms=3.5)
    ax.set_yscale("log")
    ax.set_xlim(-0.5, 17.5)
    ax.set_ylim(0.5, 10 ** 19)
    for dd, lab in [(8, t("100초", "100 s")), (12, t("약 12일", "about 12 days")), (16, t("300년이 넘음", "over 300 years"))]:
        ax.plot([dd], [10.0 ** dd], "o", color=nf.AMBER, ms=9, zorder=4)
        ax.annotate(f"d = {dd}\n{lab}", xy=(dd, 10.0 ** dd), xytext=(dd - 1.6, 10.0 ** dd * 600), ha="center",
                    fontsize=10, color=nf.INK, arrowprops=dict(arrowstyle="-", color=nf.MUTED))
    ax.set_yticks([1, 1e4, 1e8, 1e12, 1e16])
    ax.set_yticklabels(["1", "10$^4$", "10$^8$", "10$^{12}$", "10$^{16}$"])
    nf.style(ax, t("깊이 d", "depth d"), t("곳의 수 ≈ 10$^d$ (b = 10)", "places ≈ 10$^d$ (b = 10)"))
    ax.set_xticks(range(0, 17, 2))


@nf.figure("branching-layers", size=(8, 2.9))
def branching_layers(ax, t):
    nf.text(ax, 50, 33, t("b = 10이면 한 걸음 깊어질 때마다 약 10배", "With b = 10, each step deeper is about 10 times more"), bold=True)
    nf.node(ax, 8, 19, "", r=2.6, fc=nf.AMBER)
    nf.note(ax, 8, 9.5, t("출발점\n1곳", "start\n1 place"), fs=9.5)
    specs = [(20, 8, "10", "10"), (37, 18, "100", "10 × 10 = 100"), (68, 36, "1,000", "10 × 10 × 10 = 1,000")]
    for k, (x, w, big, calc) in enumerate(specs):
        nf.box(ax, x, 19, w, 12, big, fc=nf.INDIGO_SOFT, fs=10.5, bold=True)
        nf.note(ax, x, 9.5, t(f"{k + 1}걸음 거리", f"{k + 1} step{'s' if k else ''} away") + "\n" + calc, fs=9)
    nf.note(ax, 50, 2.2, t("3걸음까지 모두 합치면 1 + 10 + 100 + 1,000 = 1,111곳", "up to 3 steps: 1 + 10 + 100 + 1,000 = 1,111 places"), fs=10, color=nf.INK)


@nf.figure("eight-puzzle-reached", size=(7.5, 3.4), kind="plot")
def eight_puzzle_reached(ax, t):
    moves = ["2", "2", "14", "31"]
    reached = [14, 16, 9021, 181440]
    cols = [nf.GREEN, nf.GREEN, nf.AMBER, nf.RED]
    bars = ax.bar(range(4), reached, color=cols, width=0.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels([t("2수 (판 1)", "2 moves (board 1)"), t("2수 (판 2)", "2 moves (board 2)"), t("14수", "14 moves"), t("31수", "31 moves")])
    ax.set_yscale("log")
    ax.set_ylim(5, 8e5)
    for b, v in zip(bars, reached):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3, f"{v:,}", ha="center", fontsize=10.5)
    nf.style(ax, t("8-퍼즐 예제의 네 판 (필요한 수)", "the four boards of the 8-puzzle example"),
             t("BFS가 도달한 상태 수", "states BFS reached"))


@nf.figure("iterative-deepening", size=(8.5, 4.2))
def iterative_deepening(ax, t):
    nf.text(ax, 50, 47.5, t("깊이 제한을 0, 1, 2로 늘리며 깊이 우선 탐색을 되풀이", "Repeat depth-first search with limit 0, 1, 2"), bold=True, fs=10)
    pos = {0: [(0, 0)], 1: [(-7, -11), (7, -11)], 2: [(-11, -22), (-3, -22), (3, -22), (11, -22)]}
    edges = [((0, 0), (-7, -11)), ((0, 0), (7, -11)), ((-7, -11), (-11, -22)), ((-7, -11), (-3, -22)),
             ((7, -11), (3, -22)), ((7, -11), (11, -22))]
    for k, cx in enumerate([17, 50, 83]):
        top = 38.5
        nf.text(ax, cx, 43.5, t(f"제한 {k}", f"limit {k}"), bold=True, fs=10.5, color=nf.INDIGO)
        for (a, b) in edges:
            da = -a[1] / 11
            db = -b[1] / 11
            if db <= k:
                ax.plot([cx + a[0], cx + b[0]], [top + a[1], top + b[1]], color=nf.MUTED, lw=1.4, zorder=1)
        for lvl, pts in pos.items():
            for (dx, dy) in pts:
                if lvl <= k:
                    nf.node(ax, cx + dx, top + dy, r=2.2, fc=nf.INDIGO if lvl < k else nf.AMBER)
                elif lvl == k + 1:
                    nf.node(ax, cx + dx, top + dy, r=2.2, fc=nf.WHITE, ec=nf.LINE, lw=1.2)
        nf.note(ax, cx, 8.5, t(f"깊이 {k}까지만 내려감", f"go down to depth {k} only"), fs=9.5)
    nf.note(ax, 50, 2.5, t("얕은 층은 다시 하지만, 상태는 대부분 가장 깊은 층에 있어 낭비가 크지 않습니다. 개념을 보여 주는 스케치입니다.",
                          "Shallow layers are redone, but most states are in the deepest layer. A sketch of the idea."), fs=9)


nf.run(__file__)
