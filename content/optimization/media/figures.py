# Concept pictures for the notes of "Optimization and constraint satisfaction".
#   python3 content/optimization/media/figures.py              draw every picture (Korean and English)
#   python3 content/optimization/media/figures.py landscape    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (landscape_by_hand.out, queens_local_search.out,
# csp_sudoku.out) or are computed here.
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

HEIGHTS = [2, 4, 6, 5, 3, 3, 3, 4, 7, 9, 8, 5]                    # landscape_by_hand.py
STARTS = {s: (2 if s <= 4 else 5 if s == 5 else 9) for s in range(12)}   # where each start stops (the .out)
SOLVED = (4, 6, 0, 2, 7, 5, 3, 1)                                  # one solved 8-queens board
DIAGONAL = tuple(range(8))
PARENT_B = (1, 5, 7, 2, 0, 3, 6, 4)
CHILD = SOLVED[:4] + PARENT_B[4:]                                  # (4, 6, 0, 2, 0, 3, 6, 4)
# the Australia map of csp_sudoku.py: who touches whom
POS = {"WA": (12, 22), "NT": (30, 35), "SA": (32, 17), "Q": (50, 34), "NSW": (52, 17), "V": (41, 7), "T": (56, 6)}
EDGES = [("WA", "NT"), ("WA", "SA"), ("NT", "SA"), ("NT", "Q"), ("SA", "Q"), ("SA", "NSW"), ("SA", "V"),
         ("Q", "NSW"), ("NSW", "V")]
SOFT = {"R": nf.RED_SOFT, "G": nf.GREEN_SOFT, "B": nf.BLUE_SOFT}
EDGE = {"R": nf.RED, "G": nf.GREEN, "B": nf.BLUE}


def colour_name(c, t):
    return {"R": t("빨강", "red"), "G": t("초록", "green"), "B": t("파랑", "blue")}[c]


def attacks(state):
    n = len(state)
    return sum(1 for i in range(n) for j in range(i + 1, n)
               if state[i] == state[j] or abs(state[i] - state[j]) == j - i)


def board(ax, x, y, state, cell=4.4, fs=10):
    """An 8 x 8 board; column c has its queen in row state[c] (row 0 at the top)."""
    n = len(state)
    vals = [["Q" if state[c] == r else "" for c in range(n)] for r in range(n)]
    return nf.grid(ax, x, y, vals, cell=cell, fs=fs, bold={(state[c], c) for c in range(n)},
                   colors=lambda i, j, v: "#f1f3f8" if (i + j) % 2 else None)


# ---------------------------------------------------------------- section 0

@nf.figure("path-or-state", size=(8, 3.6))
def path_or_state(ax, t):
    nf.text(ax, 24, 42, t("앞의 장: 답이 길", "Earlier chapters: the answer is a path"), bold=True)
    b = [nf.box(ax, x, 26, 9, 7, s, fc=nf.AMBER_SOFT if i in (0, 3) else nf.WHITE, ec=nf.AMBER if i in (0, 3) else nf.INDIGO)
         for i, (x, s) in enumerate(zip([8, 20, 32, 44], t(["출발", "A", "B", "도착"], ["start", "A", "B", "goal"])))]
    for p, q in zip(b, b[1:]):
        nf.arrow(ax, p, q, color=nf.GREEN, lw=2.4, gap=0.4)
    nf.note(ax, 26, 14, t("지나온 순서가 곧 답", "the order of steps is the answer"))
    nf.line(ax, (50, 6), (50, 40), color=nf.LINE, dashed=True)
    nf.text(ax, 76, 42, t("이 장: 답이 마지막 모습", "This chapter: the answer is the final layout"), bold=True)
    cols, rows = t(["1교시", "2교시"], ["slot 1", "slot 2"]), t(["교실 1", "교실 2"], ["room 1", "room 2"])
    nf.grid(ax, 60, 36, [[t("수업 A", "class A"), t("수업 B", "class B")], [t("수업 C", "class C"), ""]],
            cell=14, cell_h=7.5, rows=rows, cols=cols, colors={(0, 0): nf.GREEN_SOFT, (0, 1): nf.GREEN_SOFT, (1, 0): nf.GREEN_SOFT},
            fs=10)
    nf.note(ax, 76, 11, t("교수님도 교실도 겹치지 않는 배치가 답", "no clash of teacher or room: that layout is the answer"))
    nf.note(ax, 76, 5.5, t("(어떻게 거기 갔는지는 상관없음)", "(how we got there does not matter)"), fs=9)


@nf.figure("story-funnel", size=(8, 3.8))
def story_funnel(ax, t):
    total = math.comb(64, 8)                              # 8 queens anywhere on 64 squares
    one_per_column = math.factorial(8)                    # one queen per column, all rows different -> 40,320
    rows = [(total, t("퀸 8개를 64칸에 아무렇게나", "8 queens anywhere on 64 squares"),
             t("약 44억 가지", "over 4 billion"), nf.INDIGO_SOFT, nf.INDIGO),
            (one_per_column, t("가로줄과 세로줄이 겹치지 않게", "no two in a row or column"),
             f"{one_per_column:,}", nf.INDIGO_SOFT, nf.INDIGO),
            (92, t("대각선까지 지킨 해", "diagonals safe too: solutions"), "92", nf.GREEN_SOFT, nf.GREEN),
            (12, t("돌리고 뒤집은 것은 같게 보면", "counting turned or flipped boards as one"), "12",
             nf.GREEN_SOFT, nf.GREEN)]
    assert 4.4e9 < total < 4.5e9
    lo, hi = math.log10(12), math.log10(total)
    y = 40
    prev = None
    for n, label, big, fc, ec in rows:
        w = 14 + 38 * (math.log10(n) - lo) / (hi - lo)
        b = nf.box(ax, 45 + w / 2, y, w, 7.2, big, fc=fc, ec=ec, bold=True, fs=11)
        nf.text(ax, 2, y, label, ha="left", fs=10)
        if prev:
            nf.arrow(ax, prev, b, color=nf.MUTED, lw=1.4, gap=0.3)
        prev = b
        y -= 10.5
    nf.note(ax, 50, 3, t("상자 너비는 가짓수의 로그(자릿수)에 비례합니다", "box width follows the number of digits (log scale)"), fs=9)


# ---------------------------------------------------------------- section 1

@nf.figure("landscape", size=(8, 3.6), kind="plot")
def landscape(ax, t):
    colours = {2: nf.RED_SOFT, 5: nf.GRAY_SOFT, 9: nf.GREEN_SOFT}
    edges = {2: nf.RED, 5: nf.MUTED, 9: nf.GREEN}
    ax.bar(range(12), HEIGHTS, color=[colours.get(i, nf.BLUE_SOFT) for i in range(12)],
           edgecolor=[edges.get(i, nf.BLUE) for i in range(12)], linewidth=1.3, width=0.8, zorder=3)
    for i, h in enumerate(HEIGHTS):
        ax.text(i, h + 0.2, str(h), ha="center", va="bottom", fontsize=10, color=nf.INK)
    ax.set_xticks(range(12))
    ax.set_ylim(0, 12.8)
    nf.style(ax, t("자리", "position"), t("높이", "height"))
    ax.annotate(t("지역 최댓값\n(높이 6)", "local maximum\n(height 6)"), xy=(2, 6.8), xytext=(1.0, 10.2), ha="center",
                fontsize=10, color=nf.RED, arrowprops=dict(arrowstyle="->", color=nf.RED))
    ax.annotate(t("평지 (3, 3, 3)", "plateau (3, 3, 3)"), xy=(5, 3.9), xytext=(5, 6.6), ha="center", fontsize=10,
                color=nf.MUTED, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("꼭대기\n(높이 9)", "highest point\n(height 9)"), xy=(9, 10.0), xytext=(10.7, 11.6), ha="center",
                fontsize=10, color=nf.GREEN, arrowprops=dict(arrowstyle="->", color=nf.GREEN))


@nf.figure("start-outcomes", size=(8.5, 3.7))
def start_outcomes(ax, t):
    fills = {2: nf.RED_SOFT, 5: nf.GRAY_SOFT, 9: nf.GREEN_SOFT}
    nf.text(ax, 50, 41, t("칸의 숫자 = 출발 자리, 색 = 멈춘 곳", "cell number = start, colour = where it stops"), bold=True)
    cell = 7.2
    x0 = 50 - 6 * cell
    c = nf.grid(ax, x0, 33, [[str(s) for s in range(12)]], cell=cell, cell_h=7, fs=11,
                colors=lambda i, j, v: fills[STARTS[j]])
    # the two paths worked by hand in the notes
    nf.arrow(ax, (c[0][3][0], 24.3), (c[0][2][0], 24.3), color=nf.RED, lw=2, gap=0)
    nf.arrow(ax, (c[0][7][0], 24.3), (c[0][9][0], 24.3), color=nf.GREEN, lw=2, gap=0)
    nf.text(ax, c[0][3][0] + 3, 20.8, t("3번에서 출발: 2번에서 멈춤", "start at 3: stops at 2"), fs=9.5, color=nf.RED)
    nf.text(ax, c[0][9][0] + 2, 20.8, t("7번에서 출발: 9번에서 멈춤", "start at 7: stops at 9"), fs=9.5, color=nf.GREEN)
    items = [(nf.RED_SOFT, nf.RED, t("0~4번에서 출발", "starts 0 to 4"), t("2번에서 멈춤, 높이 6 (지역 최댓값)", "stop at 2, height 6 (local maximum)")),
             (nf.GRAY_SOFT, nf.MUTED, t("5번에서 출발", "start 5"), t("5번에서 멈춤, 높이 3 (평지)", "stop at 5, height 3 (plateau)")),
             (nf.GREEN_SOFT, nf.GREEN, t("6~11번에서 출발", "starts 6 to 11"), t("9번에서 멈춤, 높이 9 (꼭대기)", "stop at 9, height 9 (highest point)"))]
    for k, (fc, ec, a, b) in enumerate(items):
        y = 15 - k * 5.8
        nf.box(ax, 8.5, y, 4, 4, fc=fc, ec=ec, square=True)
        nf.text(ax, 13, y, a, ha="left", fs=10, bold=True)
        nf.text(ax, 37, y, b, ha="left", fs=10)
    nf.text(ax, 84, 9, "6 / 12", fs=20, bold=True, color=nf.GREEN)
    nf.note(ax, 84, 3.7, t("꼭대기에 닿은 출발점", "starts that reach the top"))


# ---------------------------------------------------------------- section 2

@nf.figure("queens-cost", size=(8, 4.4))
def queens_cost(ax, t):
    for x0, state, title, sub, col in [
            (6, DIAGONAL, t("한 대각선 위", "All on one diagonal"), "8 × 7 ÷ 2 = 28", nf.RED),
            (56, SOLVED, t("해가 있는 판", "A solved board"), t("공격하는 쌍 0", "no attacking pairs"), nf.GREEN)]:
        board(ax, x0, 40, state)
        nf.text(ax, x0 + 17.6, 50, title, bold=True)
        nf.text(ax, x0 + 17.6, 45.2, sub, color=col, bold=True, fs=11)
        nf.text(ax, x0 + 17.6, 2.5, t("비용", "cost") + f" = {attacks(state)}", color=col, bold=True, fs=12)
    nf.arrow(ax, (46, 22), (53, 22), lw=2.2, color=nf.MUTED)
    nf.note(ax, 50, 14, t("고치기", "fix"), fs=9.5)


@nf.figure("method-rates", size=(8, 3.3), kind="plot")
def method_rates(ax, t):
    names = [t("기본 언덕 오르기", "plain hill climbing"), t("옆걸음 허용", "with sideways moves"),
             t("담금질 기법", "simulated annealing"), t("무작위 재시작", "random restart")]
    vals = [12, 96, 96, 100]
    cols = [nf.RED, nf.BLUE, nf.AMBER, nf.GREEN]
    ys = range(len(vals))[::-1]
    ax.barh(list(ys), vals, color=cols, height=0.62, zorder=3)
    for y, v, n in zip(ys, vals, names):
        ax.text(v + 1.2, y, ((t("약 ", "about ") + f"{v}%") if v == 96 else f"{v}%" if v == 12 else f"{v}% " + t("(평균 약 7.1번 시작)", "(about 7.1 starts)")),
                va="center", fontsize=10.5)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(names)
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    nf.style(ax, t("무작위 판 200개 중 해를 찾은 비율 (%)", "share of 200 random starts solved (%)"))
    ax.grid(axis="y", visible=False)


@nf.figure("annealing-curve", size=(7.5, 3.8), kind="plot")
def annealing_curve(ax, t):
    T = np.linspace(0.1, 3, 200)
    for d, col in [(1, nf.INDIGO), (3, nf.AMBER)]:
        ax.plot(T, np.exp(-d / T), lw=2.2, color=col, label=f"Δ = {d}")
    pts = [(2, 1, nf.INDIGO), (0.2, 1, nf.INDIGO), (1, 3, nf.AMBER)]
    for tt, d, col in pts:
        ax.plot([tt], [math.exp(-d / tt)], "o", color=col, ms=8, zorder=5)
    ax.annotate(f"T = 2: {math.exp(-0.5):.2f}", xy=(2, math.exp(-0.5)), xytext=(1.6, 0.72), fontsize=10, color=nf.INDIGO,
                arrowprops=dict(arrowstyle="->", color=nf.INDIGO))
    ax.annotate(f"T = 0.2: {math.exp(-5):.4f}", xy=(0.2, math.exp(-5)), xytext=(0.1, 0.5), fontsize=10, color=nf.INDIGO,
                arrowprops=dict(arrowstyle="->", color=nf.INDIGO))
    ax.annotate(f"Δ = 3, T = 1: {math.exp(-3):.3f}", xy=(1, math.exp(-3)), xytext=(1.6, 0.04), fontsize=10, color=nf.AMBER,
                arrowprops=dict(arrowstyle="->", color=nf.AMBER))
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, t("온도 T (뜨거울수록 오른쪽)", "temperature T (hotter to the right)"),
             t("나쁜 이동을 받아들일 확률", "chance of accepting a bad move"))


@nf.figure("crossover", size=(8, 3.8))
def crossover(ax, t):
    cell = 5.4
    x0 = 16
    pa = nf.grid(ax, x0, 40, [list(SOLVED)], cell=cell, cell_h=6, colors=lambda i, j, v: nf.INDIGO_SOFT)
    pb = nf.grid(ax, x0, 28, [list(PARENT_B)], cell=cell, cell_h=6, colors=lambda i, j, v: nf.AMBER_SOFT)
    ch = nf.grid(ax, x0, 11, [list(CHILD)], cell=cell, cell_h=6,
                 colors=lambda i, j, v: nf.INDIGO_SOFT if j < 4 else nf.AMBER_SOFT)
    nf.text(ax, x0 - 1.5, 37, t("부모 1", "parent 1"), ha="right", fs=10, bold=True)
    nf.text(ax, x0 - 1.5, 25, t("부모 2", "parent 2"), ha="right", fs=10, bold=True)
    nf.text(ax, x0 - 1.5, 8, t("자식", "child"), ha="right", fs=10, bold=True)
    for (y, n, col) in [(37, 0, nf.GREEN), (25, 0, nf.GREEN), (8, attacks(CHILD), nf.RED)]:
        nf.text(ax, x0 + 8 * cell + 3, y, t(f"공격하는 쌍 {n}", f"{n} attacking pairs"), ha="left", fs=10.5, bold=True, color=col)
    for (j0, j1, y_txt, col, txt) in [(0, 4, 3.3, nf.INDIGO, t("부모 1의 앞 4열", "first 4 from parent 1")),
                                      (4, 8, 3.3, "#b26a00", t("부모 2의 뒤 4열", "last 4 from parent 2"))]:
        xa, xb = x0 + j0 * cell + 0.8, x0 + j1 * cell - 0.8
        nf.line(ax, (xa, 5.2), (xb, 5.2), color=col, lw=2)
        nf.text(ax, (xa + xb) / 2, y_txt, txt, fs=9.5, color=col)
    nf.note(ax, 50, 46.5, t("해결된 두 부모를 섞었는데 자식은 풀리지 않았습니다", "two solved parents, yet the child is not solved"))


# ---------------------------------------------------------------- section 3

def map_graph(ax, t, colours=None, order=False, r=3.6, dx=0):
    n = {}
    rank = {k: i for i, k in enumerate(["WA", "NT", "SA", "Q", "NSW", "V", "T"], 1)}
    for k, (x, y) in POS.items():
        c = (colours or {}).get(k)
        n[k] = nf.node(ax, x + dx, y, f"{k}\n{rank[k]}" if order else k, r=4.4 if order else r, fs=9.5, fc=SOFT[c] if c else nf.WHITE, ec=EDGE[c] if c else nf.INDIGO,
                       tc=nf.INK)
    for a, b in EDGES:
        nf.line(ax, n[a], n[b], color=nf.MUTED, lw=1.5, gap=0.2)
    return n


@nf.figure("csp-parts", size=(8, 3.9))
def csp_parts(ax, t):
    map_graph(ax, t)
    nf.note(ax, 33, 45, t("오스트레일리아 지도: 지역 = 점, 맞닿음 = 선\nT(태즈메이니아)는 어느 지역과도 맞닿지 않습니다", "map of Australia: region = dot, touching = line\nT (Tasmania) touches no other region"), fs=9.5)
    rows = [(nf.INDIGO_SOFT, t("변수", "variables"), t("값을 정할 것: 7개 지역", "to be filled: the 7 regions")),
            (nf.AMBER_SOFT, t("도메인", "domain"), t("{빨강, 초록, 파랑}", "{red, green, blue}")),
            (nf.RED_SOFT, t("제약", "constraint"), t("이어진 두 지역은 색이 다르다", "joined regions differ in colour"))]
    for k, (fc, a, b) in enumerate(rows):
        y = 34 - k * 12
        nf.box(ax, 81, y, 36, 9.4, fc=fc, ec=nf.MUTED, lw=1.2)
        nf.text(ax, 81, y + 2.5, a, bold=True, fs=10.5)
        nf.text(ax, 81, y - 2.1, b, fs=9.5)


# ---------------------------------------------------------------- section 4

@nf.figure("colouring-steps", size=(8, 3.8))
def colouring_steps(ax, t):
    result = {"WA": "R", "NT": "G", "SA": "B", "Q": "R", "NSW": "G", "V": "R", "T": "R"}
    map_graph(ax, t, result, order=True)
    nf.note(ax, 33, 44.5 - 2, t("지역 이름 아래의 숫자 = 칠한 순서", "number under the name = order of painting"), fs=9.5)
    nf.text(ax, 81, 38, t("한 번도 되돌아가지 않았습니다", "never had to go back"), bold=True, fs=10.5)
    for k, c in enumerate("RGB"):
        y = 29 - k * 8
        nf.box(ax, 70, y, 8, 5, fc=SOFT[c], ec=EDGE[c], square=True)
        nf.text(ax, 75.5, y, colour_name(c, t), ha="left", fs=10.5)
    nf.note(ax, 81, 6, t("각 지역에는 이웃이 쓰지 않은\n첫 색을 줍니다", "each region gets the first colour\nits neighbours do not use"), fs=9)


@nf.figure("two-colours", size=(8, 3.4))
def two_colours(ax, t):
    nf.text(ax, 50, 40, t("두 가지 색만 쓰면 WA, NT, SA가 서로 다를 수 없습니다", "With only two colours WA, NT and SA cannot all differ"), bold=True)
    for x0, sa, clash, ttl in [(27, "R", "WA", t("SA를 빨강으로", "SA red")), (73, "G", "NT", t("SA를 초록으로", "SA green"))]:
        pos = {"WA": (x0 - 12, 26), "NT": (x0 + 12, 26), "SA": (x0, 11)}
        col = {"WA": "R", "NT": "G", "SA": sa}
        n = {k: nf.node(ax, x, y, k, r=4.2, fs=10, fc=SOFT[col[k]], ec=EDGE[col[k]], tc=nf.INK) for k, (x, y) in pos.items()}
        nf.line(ax, n["WA"], n["NT"], color=nf.MUTED, lw=1.6)
        for k in ("WA", "NT"):
            bad = k == clash
            nf.line(ax, n["SA"], n[k], color=nf.RED if bad else nf.MUTED, lw=2.6 if bad else 1.6, dashed=bad)
        nf.text(ax, x0, 34, ttl, fs=10.5, bold=True)
        nf.note(ax, x0 + (-16 if clash == "WA" else 16), 12.5, t("같은 색!", "same colour!"), color=nf.RED, fs=10, ha="center")
    nf.note(ax, 50, 2.5, t("두 색: 해 없음. 예제 출력은 with 2 colours: None", "two colours: no solution. The example prints with 2 colours: None"), fs=9.5)


@nf.figure("forward-checking", size=(8.5, 3.9))
def forward_checking(ax, t):
    short = {"R": t("빨강", "red"), "G": t("초록", "green"), "B": t("파랑", "blue")}
    stages = [t("처음", "start"), t("WA = 빨강", "WA = red"), t("NT = 초록", "NT = green")]
    domains = [{"WA": "RGB", "NT": "RGB", "SA": "RGB", "Q": "RGB"},
               {"WA": "R", "NT": "GB", "SA": "GB", "Q": "RGB"},
               {"WA": "R", "NT": "G", "SA": "B", "Q": "RB"}]
    cw = 24
    x0 = 13
    for s, ttl in enumerate(stages):
        nf.text(ax, x0 + (s + 0.5) * cw, 43.5, ttl, bold=True, fs=10.5)
    vals = [[" ".join(short[c] for c in domains[s][k]) for s in range(3)] for k in ("WA", "NT", "SA", "Q")]
    shade = {}
    for s in range(3):
        for i, k in enumerate(("WA", "NT", "SA", "Q")):
            d = domains[s][k]
            if (s == 1 and k == "WA") or (s == 2 and k in ("WA", "NT")):
                shade[(i, s)] = nf.GREEN_SOFT
            elif len(d) == 1:
                shade[(i, s)] = nf.AMBER_SOFT
            elif len(d) < 3:
                shade[(i, s)] = nf.GRAY_SOFT
    nf.grid(ax, x0, 39.5, vals, cell=cw, cell_h=7.4, rows=["WA", "NT", "SA", "Q"], colors=shade, fs=10.5)
    nf.arrow(ax, (x0 + 1.5 * cw, 14.2), (x0 + 1.5 * cw, 14.2), lw=0) if False else None
    items = [(nf.GREEN_SOFT, t("이미 정함", "already chosen")), (nf.GRAY_SOFT, t("선택지가 줄었음", "fewer options")),
             (nf.AMBER_SOFT, t("남은 값이 하나: MRV가 먼저 고름", "one value left: MRV picks it next"))]
    for k, (fc, s) in enumerate(items):
        xs = [8, 32, 56][k]
        nf.box(ax, xs + 2, 5.5, 3.6, 3.6, fc=fc, ec=nf.MUTED, square=True, lw=1)
        nf.text(ax, xs + 5, 5.5, s, ha="left", fs=9.5)
    nf.note(ax, 50, 2.3, t("빨 = 빨강, 초 = 초록, 파 = 파랑", "R = red, G = green, B = blue"), fs=9) if False else None


@nf.figure("sudoku-peers", size=(8, 4))
def sudoku_peers(ax, t):
    r0, c0 = 4, 4
    peers = {(r, c) for r in range(9) for c in range(9)
             if (r, c) != (r0, c0) and (r == r0 or c == c0 or (r // 3 == r0 // 3 and c // 3 == c0 // 3))}
    assert len(peers) == 20
    row_col = {p for p in peers if p[0] == r0 or p[1] == c0}

    def colour(i, j, v):
        if (i, j) == (r0, c0):
            return nf.AMBER
        if (i, j) in row_col:
            return nf.INDIGO_SOFT
        if (i, j) in peers:
            return nf.BLUE_SOFT
        return None
    cell = 4.2
    nf.grid(ax, 6, 46, [[""] * 9 for _ in range(9)], cell=cell, colors=colour)
    for k in (3, 6):                                  # thick lines between the 3 x 3 boxes
        nf.line(ax, (6 + k * cell, 46), (6 + k * cell, 46 - 9 * cell), color=nf.INK, lw=1.8)
        nf.line(ax, (6, 46 - k * cell), (6 + 9 * cell, 46 - k * cell), color=nf.INK, lw=1.8)
    items = [(nf.AMBER, t("이 칸", "this cell"), ""),
             (nf.INDIGO_SOFT, t("같은 행과 열", "same row and column"), t("8 + 8 = 16칸", "8 + 8 = 16 cells")),
             (nf.BLUE_SOFT, t("같은 상자 (행·열과 안 겹치는 칸)", "same box (not already in row or column)"), t("4칸", "4 cells"))]
    for k, (fc, a, b) in enumerate(items):
        y = 38 - k * 8
        nf.box(ax, 52, y, 4.4, 4.4, fc=fc, ec=nf.MUTED, square=True, lw=1)
        nf.text(ax, 56, y, a, ha="left", fs=10)
        if b:
            nf.text(ax, 56, y - 3.6, b, ha="left", fs=10, color=nf.MUTED)
    nf.text(ax, 75, 11, "8 + 8 + 4 = 20", bold=True, fs=14, color=nf.GREEN)
    nf.note(ax, 75, 6, t("이 칸과 숫자가 달라야 하는 칸 (피어)", "cells that must differ from it (peers)"), fs=9.5)


@nf.figure("sudoku-assignments", size=(7.5, 3.2), kind="plot")
def sudoku_assignments(ax, t):
    names = [t("기본 백트래킹", "plain backtracking"), t("전방 검사", "forward checking"), t("MRV + 전방 검사", "MRV + forward checking")]
    vals = [4208, 516, 51]
    ys = [2, 1, 0]
    ax.barh(ys, vals, color=[nf.RED, nf.AMBER, nf.GREEN], height=0.6, zorder=3)
    for y, v in zip(ys, vals):
        ax.text(v + 60, y, f"{v:,}", va="center", fontsize=11, bold=True) if False else ax.text(v + 60, y, f"{v:,}", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 5000)
    ax.text(4900, 0.45, f"4,208 ÷ 51 ≈ {int(4208 / 51)}" + t("배", "×"), ha="right", va="center", fontsize=11, color=nf.GREEN)
    nf.style(ax, t("숫자를 놓은 횟수 (할당 수)", "number of assignments"))
    ax.grid(axis="y", visible=False)


nf.run(__file__)
