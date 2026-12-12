# Concept pictures for the notes of "Python first steps".
#   python3 content/python-basics/media/figures.py              draw every picture (Korean and English)
#   python3 content/python-basics/media/figures.py for-trace    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (first_steps.out, functions_and_errors.out, word_count.out).
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

NAMES = ["Ana", "Ben", "Chae", "Dev", "Eun", "Fay"]
SCORES = [72, 95, 58, 84, 66, 90]                       # the six scores of first_steps.py (after append(90))
SENTENCE = ["the", "cat", "sat", "on", "the", "mat", "and", "the", "dog", "sat", "on", "the", "log"]
COUNTS = {"the": 4, "cat": 1, "sat": 2, "on": 2, "mat": 1, "and": 1, "dog": 1, "log": 1}


def code(ax, x, y, s, fs=10.5, color=nf.INK, ha="center", bold=False):
    """A piece of code in a fixed-width font."""
    tx = nf.text(ax, x, y, s, fs=fs, color=color, ha=ha, bold=bold)
    tx.set_family("monospace")
    return tx


def cbox(ax, x, y, w, h, s, fs=10.5, **kw):
    """A box whose label is code."""
    b = nf.box(ax, x, y, w, h, **kw)
    code(ax, x, y, s, fs=fs)
    return b


def grade(s):
    return "A" if s >= 90 else "B" if s >= 70 else "C"


# ---------------------------------------------------------------- section 0

@nf.figure("recipe-program", size=(8, 3.3))
def recipe_program(ax, t):
    nf.person(ax, 7, 17, s=11, color=nf.MUTED)
    nf.note(ax, 7, 11, t("사람", "a cook"))
    nf.box(ax, 32, 22, 30, 25, "", fc=nf.WHITE, ec=nf.MUTED)
    nf.text(ax, 32, 31.5, t("레시피", "Recipe"), bold=True)
    for k, s in enumerate(t(["1. 물 500 mL를 끓인다", "2. 면을 넣는다", "3. 4분 기다린다"],
                            ["1. boil 500 mL of water", "2. add the noodles", "3. wait 4 minutes"])):
        nf.text(ax, 32, 25.5 - k * 4.7, s, fs=9.5)
    nf.arrow(ax, (50, 22), (58, 22), t("같은 생각", "same idea"), off=3.2, color=nf.MUTED)
    nf.box(ax, 74, 22, 28, 25, "", fc=nf.WHITE, ec=nf.INDIGO)
    nf.text(ax, 74, 31.5, t("프로그램 (Python)", "Program (Python)"), bold=True)
    for k, s in enumerate(['name = "Mina"', "age = 20", "print(name, age)"]):
        code(ax, 74, 25.5 - k * 4.7, s, fs=9.5)
    nf.robot(ax, 94, 22, s=8)
    nf.note(ax, 80, 6, t("컴퓨터가 한 줄씩 따라 합니다", "the computer follows it line by line"))


@nf.figure("story-bug-timeline", size=(8, 2.6))
def story_bug_timeline(ax, t):
    nf.line(ax, (4, 18), (96, 18), color=nf.MUTED, lw=2.4)
    events = [(16, "1878", t("에디슨의 편지", "Edison's letter"),
               t("작은 결함과 말썽을\n\"버그\"라고 부름", "calls small faults and\ntroubles \"bugs\""), nf.INDIGO),
              (53, "1947-09-09", t("하버드 마크 II", "Harvard Mark II"),
               t("릴레이 사이에서 나방을 찾아\n일지에 붙임", "a moth found between relay\ncontacts, taped in the log"), nf.AMBER),
              (86, t("그 뒤", "since then"), t("프로그램의 오류", "errors in programs"),
               t("오류 = 버그\n고치기 = 디버깅", "error = bug\nfixing = debugging"), nf.GREEN)]
    for x, when, who, what, col in events:
        nf.node(ax, x, 18, r=2.2, fc=col)
        nf.text(ax, x, 26, when, bold=True)
        nf.text(ax, x, 30.5, who, fs=10, color=nf.MUTED)
        nf.text(ax, x, 7.5, what, fs=9.5)
    nf.note(ax, 34.5, 21.6, t("말이 먼저 있었습니다", "the word came first"), fs=9)


# ---------------------------------------------------------------- section 1

@nf.figure("colab-cell", size=(8, 3.6))
def colab_cell(ax, t):
    nf.box(ax, 30, 36, 52, 9, "", fc=nf.GRAY_SOFT, ec=nf.LINE)
    nf.text(ax, 30, 36, t("설명 글 셀", "text cell"), fs=10, color=nf.MUTED)
    nf.box(ax, 30, 22, 52, 11, "", fc=nf.WHITE, ec=nf.INDIGO)
    nf.node(ax, 8, 22, "▶", r=3.4, fc=nf.AMBER, tc=nf.INK, fs=11)
    code(ax, 33, 22, 'print("Hello, AI!")', fs=11)
    out = nf.box(ax, 30, 9, 52, 9, "", fc=nf.GREEN_SOFT, ec=nf.GREEN)
    code(ax, 30, 9, "Hello, AI!", fs=11)
    runtime = nf.cloud(ax, 82, 22, w=30, h=22, s=t("런타임\n(구글의 컴퓨터)", "runtime\n(Google's computer)"))
    nf.arrow(ax, (57, 24), (68, 24), t("① 코드를 보냄", "1 send the code"), off=3.4, color=nf.INDIGO, fs=9)
    nf.arrow(ax, (68, 18), (57, 11), t("② 결과", "2 result"), off=-3.2, color=nf.GREEN, fs=9)
    nf.note(ax, 82, 7, t("▶ 또는 Shift + Enter 로 실행", "run with ▶ or Shift + Enter"), fs=9.5)


@nf.figure("hidden-state", size=(8, 3.9))
def hidden_state(ax, t):
    def side(x0, title, order, mem, col):
        nf.text(ax, x0 + 22, 46, title, bold=True)
        for k, (s, n) in enumerate([("count = 0", 1), ("count = count + 1", 2)]):
            y = 36 - k * 10.5
            cbox(ax, x0 + 13, y, 26, 7.5, s, fs=9.5, fc=nf.WHITE, ec=nf.INDIGO)
            nf.badge(ax, x0 + 1.5, y, n, r=2.3)
        nf.note(ax, x0 + 22, 19, t("누른 순서", "order pressed"), fs=9)
        code(ax, x0 + 22, 14, order, fs=11, bold=True)
        nf.box(ax, x0 + 36.5, 29, 14, 14, "", fc=nf.AMBER_SOFT, ec=col)
        nf.note(ax, x0 + 36.5, 38.2, t("런타임의 기억", "runtime memory"), fs=9)
        code(ax, x0 + 36.5, 29, mem, fs=10.5)
    side(2, t("셀 2를 두 번 눌렀더니", "cell 2 pressed twice"), "1 → 2 → 2", "count\n= 2", nf.AMBER)
    nf.line(ax, (51, 6), (51, 46), color=nf.LINE, lw=1.2, dashed=True)
    side(53, t("세션 다시 시작 후 모두 실행", "restart, then run all"), "1 → 2", "count\n= 1", nf.GREEN)
    nf.note(ax, 25, 5, t("누른 만큼 쌓여서 설명과 달라집니다", "each press piles up, so it differs from the text"))
    nf.note(ax, 76, 5, t("기억을 지우고 위에서 아래로 한 번", "memory cleared, top to bottom once"))


# ---------------------------------------------------------------- section 2

@nf.figure("variable-boxes", size=(8, 3.3))
def variable_boxes(ax, t):
    items = [("name", '"Mina"', "str", t("문자열", "string")), ("age", "20", "int", t("정수", "integer")),
             ("height", "1.62", "float", t("실수", "decimal number"))]
    for k, (nm, val, ty, ty_ko) in enumerate(items):
        x = 18 + k * 32
        nf.box(ax, x, 33, 16, 5.5, "", fc=nf.AMBER, ec=nf.AMBER)
        code(ax, x, 33, nm, fs=10.5, bold=True)
        nf.box(ax, x, 22, 22, 13, "", fc=nf.WHITE, ec=nf.INDIGO)
        code(ax, x, 22, val, fs=14)
        nf.note(ax, x, 11.5, f"type → {ty}  ({ty_ko})", fs=9.5)
    nf.note(ax, 50, 40, t("이름표 = 변수, 안의 것 = 값", "label = variable, what is inside = value"), fs=9.5)
    nf.note(ax, 50, 3.5, "print(name, age, height)  →  Mina 20 1.62")


@nf.figure("assign-count", size=(8, 3.6))
def assign_count(ax, t):
    steps = [("count = 0", t("0을 저장", "store 0"), 0, None),
             ("count = count + 1", t("오른쪽 먼저: 0 + 1", "right side first: 0 + 1"), 1, 0),
             ("count = count + 1", t("오른쪽 먼저: 1 + 1", "right side first: 1 + 1"), 2, 1)]
    prev = None
    for k, (src, why, val, old) in enumerate(steps):
        x = 17 + k * 33
        cbox(ax, x, 38, 28, 7, src, fs=10, fc=nf.WHITE, ec=nf.INDIGO)
        nf.note(ax, x, 30.5, why, fs=9.5)
        c = nf.box(ax, x, 15, 16, 12, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
        nf.text(ax, x, 18.3, "count", fs=9.5, color=nf.MUTED)
        nf.text(ax, x, 12.5, str(val), fs=14, bold=True)
        nf.arrow(ax, (x, 28), (x, 22), color=nf.INDIGO)
        if prev:
            nf.arrow(ax, prev, c, color=nf.AMBER, lw=2)
        prev = c
    nf.note(ax, 50, 3.5, t("= 는 \"같다\"가 아니라 \"오른쪽을 계산해 왼쪽 이름에 저장\"", "= means \"work out the right side, store it under the left name\""))


# ---------------------------------------------------------------- section 3

@nf.figure("fstring-fill", size=(8, 3.6))
def fstring_fill(ax, t):
    holes = [("{name}", "Mina"), (" is ", " is "), ("{age}", "20"), (" years old and ", " years old and "),
             ("{height}", "1.62"), (" m tall.", " m tall.")]
    widths = [len(a) * 1.25 + 2.2 for a, _ in holes]
    x = 50 - sum(widths) / 2
    centres = []
    for (src, res), w in zip(holes, widths):
        hole = src.startswith("{")
        cx = x + w / 2
        nf.box(ax, cx, 22, w, 7, "", fc=nf.AMBER_SOFT if hole else nf.WHITE, ec=nf.AMBER if hole else nf.LINE, lw=1.3)
        code(ax, cx, 22, src, fs=9.5)
        nf.box(ax, cx, 7, w, 7, "", fc=nf.GREEN_SOFT if hole else nf.WHITE, ec=nf.GREEN if hole else nf.LINE, lw=1.3)
        code(ax, cx, 7, res, fs=9.5)
        centres.append(cx)
        x += w
    for cx, (nm, val) in zip([centres[0], centres[2], centres[4]], [("name", '"Mina"'), ("age", "20"), ("height", "1.62")]):
        v = nf.box(ax, cx, 38, 14, 8, "", fc=nf.WHITE, ec=nf.INDIGO)
        nf.text(ax, cx, 40, nm, fs=9, color=nf.MUTED)
        code(ax, cx, 36.3, val, fs=10)
        nf.arrow(ax, (cx, 33.5), (cx, 25.8), color=nf.INDIGO, gap=0.3)
    nf.note(ax, 4, 29, t("f-문자열", "f-string"), ha="left", fs=9.5)
    nf.note(ax, 4, 14, t("결과", "result"), ha="left", fs=9.5)


@nf.figure("format-spec", size=(8, 4.1))
def format_spec(ax, t):
    cell, ch = 5.2, 5.2
    blank = nf.GRAY_SOFT

    def row(y, chars, empties, code_s, hint):
        for k, c in enumerate(chars):
            x0 = 58 + k * cell
            nf.box(ax, x0 + cell / 2, y, cell, ch, "", fc=blank if k in empties else nf.WHITE, ec=nf.LINE, lw=1, square=True)
            if c.strip():
                code(ax, x0 + cell / 2, y, c, fs=10.5)
        code(ax, 4, y, code_s, fs=10, ha="left")
        if hint:
            nf.note(ax, 49, y, hint, fs=9, ha="right")
    row(46, list("2.33"), set(), "{7 / 3:.2f}", t("소수 2자리", "2 decimals"))
    for k, s in enumerate([72, 95, 100]):
        txt = f"{s:3d}"
        row(37 - k * 5.6, list(txt), {i for i, c in enumerate(txt) if c == " "}, "{s:3d}" if k == 0 else "",
            t("폭 3칸, 오른쪽 맞춤", "width 3, right-aligned") if k == 0 else "")
    for k, s in enumerate(["Ana", "Chae"]):
        txt = f"{s:5}"
        row(17.5 - k * 5.6, list(txt), {i for i, c in enumerate(txt) if c == " "}, "{name:5}" if k == 0 else "",
            t("폭 5칸, 왼쪽 맞춤", "width 5, left-aligned") if k == 0 else "")
    nf.note(ax, 80, 4, t("회색 칸 = 채워진 공백", "grey cell = padding space"), fs=9)


# ---------------------------------------------------------------- section 4

@nf.figure("list-index", size=(8, 3.3))
def list_index(ax, t):
    cell = 11
    x0 = 29
    nf.text(ax, 14, 29.5, "scores", bold=True)
    c = nf.grid(ax, x0, 34, [SCORES[:5]], cell=cell, cell_h=9, fs=12,
                colors={(0, 0): nf.AMBER_SOFT, (0, 4): nf.GREEN_SOFT}, cols=[str(i) for i in range(5)])
    for i in range(5):
        nf.text(ax, c[0][i][0], 21.5, str(i - 5), fs=10, color=nf.MUTED)
    nf.note(ax, 26, 36.2, t("앞에서", "from the front"), fs=9, ha="right")
    nf.note(ax, 26, 21.5, t("뒤에서", "from the back"), fs=9, ha="right")
    code(ax, c[0][0][0], 8.5, "scores[0] = 72", fs=10, color=nf.INK)
    code(ax, c[0][4][0], 8.5, "scores[-1] = 66", fs=10, color=nf.INK)
    nf.arrow(ax, (c[0][0][0], 13), (c[0][0][0], 18), color=nf.AMBER, lw=2, gap=0)
    nf.arrow(ax, (c[0][4][0], 13), (c[0][4][0], 18), color=nf.GREEN, lw=2, gap=0)
    nf.note(ax, 49, 8.5, "len = 5", fs=10)


@nf.figure("list-slice", size=(8, 3.9))
def list_slice(ax, t):
    cell = 11
    x0 = 12
    c = nf.grid(ax, x0, 39, [SCORES[:5]], cell=cell, cell_h=8, fs=12,
                colors=lambda i, j, v: nf.GREEN_SOFT if j < 3 else nf.GRAY_SOFT, cols=[str(i) for i in range(5)])
    ax_ = c[0][0][0] - cell / 2
    bx = c[0][2][0] + cell / 2
    nf.line(ax, (ax_, 31), (bx, 31), color=nf.GREEN, lw=2.4)
    nf.text(ax, (ax_ + bx) / 2, 26.5, "scores[0:3] = [72, 95, 58]", fs=10, color=nf.INK).set_family("monospace")
    nf.text(ax, bx, 31, "", fs=9)
    nf.note(ax, 84, 31, t("끝 번호 3은\n포함하지 않음", "end number 3\nis not included"), fs=9.5)
    nf.arrow(ax, (72, 31), (bx + 1.5, 31), color=nf.MUTED, lw=1.2, gap=0)
    c2 = nf.grid(ax, x0, 15, [SCORES], cell=cell - 1.5, cell_h=8, fs=12,
                 colors=lambda i, j, v: nf.AMBER if j == 5 else None)
    nf.note(ax, 6, 11, "", fs=9)
    code(ax, 50, 3.8, "scores.append(90)", fs=10)
    nf.arrow(ax, (82, 11), (c2[0][5][0] + 5.5, 11), color=nf.AMBER, lw=1.8, gap=0)
    nf.note(ax, 90, 16, t("맨 끝에 덧붙임", "added at the end"), fs=9.5)
    nf.note(ax, 90, 6.5, t("5개 → 6개", "5 values → 6"), fs=9.5)


# ---------------------------------------------------------------- section 5

@nf.figure("for-trace", size=(8.5, 4.0))
def for_trace(ax, t):
    totals = [0]
    for s in SCORES:
        totals.append(totals[-1] + s)
    xs = [8 + k * 13.7 for k in range(7)]
    boxes = []
    for k, x in enumerate(xs):
        last = k == 6
        boxes.append(nf.box(ax, x, 16, 10.5, 9, str(totals[k]), fs=12, bold=True,
                            fc=nf.GREEN_SOFT if last else nf.AMBER_SOFT, ec=nf.GREEN if last else nf.AMBER))
    nf.note(ax, 9, 23.5, "total", fs=9.5)
    for k, s in enumerate(SCORES):
        x = xs[k + 1]
        nf.node(ax, x, 38, str(s), r=4.2, fs=11)
        nf.arrow(ax, (x, 33.6), (x, 21.6), f"+ {s}", off=-5.5, color=nf.INDIGO, fs=9, gap=0)
        nf.arrow(ax, boxes[k], boxes[k + 1], color=nf.AMBER, lw=1.8)
        nf.note(ax, x, 7.5, t(f"{k + 1}회차", f"turn {k + 1}"), fs=9.5)
    nf.note(ax, 9, 38, t("꺼낸 값 s", "taken value s"), fs=9.5)
    nf.note(ax, 9, 7.5, t("시작", "start"), fs=9.5)
    nf.note(ax, 50, 2.3, "465 ÷ 6 = 77.5", fs=10.5, color=nf.INK)


@nf.figure("range-pairs", size=(8, 3.8))
def range_pairs(ax, t):
    cell = 13
    x0 = 19
    n = nf.grid(ax, x0, 45, [NAMES], cell=cell, cell_h=7, fs=10.5)
    sc = nf.grid(ax, x0, 20, [SCORES], cell=cell, cell_h=7, fs=11)
    nf.text(ax, 2, 41.5, "names", fs=10, ha="left", color=nf.MUTED)
    nf.text(ax, 2, 16.5, "scores", fs=10, ha="left", color=nf.MUTED)
    for i in range(6):
        x = n[0][i][0]
        nf.line(ax, (x, 38), (x, 29.5), color=nf.LINE, lw=1.2)
        nf.line(ax, (x, 26), (x, 23.5), color=nf.LINE, lw=1.2)
        nf.node(ax, x, 27.8, str(i), r=2.4, fc=nf.AMBER, tc=nf.INK, fs=10)
    code(ax, 2, 27.8, "i", fs=10.5, ha="left")
    nf.note(ax, 13, 27.8, "", fs=9)
    code(ax, 50, 7.5, "for i in range(len(names)):  # range(6) = 0 ... 5", fs=10)
    nf.note(ax, 50, 2.5, t("i번째 이름 names[i]와 i번째 점수 scores[i]가 짝이 됩니다",
                           "names[i] and scores[i] are a pair for every i"), fs=9.5)


# ---------------------------------------------------------------- section 6

@nf.figure("grade-tree", size=(8, 3.9))
def grade_tree(ax, t):
    q1 = cbox(ax, 15, 38, 22, 9, "s >= 90 ?", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    q2 = cbox(ax, 50, 38, 22, 9, "s >= 70 ?", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    a = nf.box(ax, 15, 15, 16, 9, '"A"', fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=12)
    b = nf.box(ax, 50, 15, 16, 9, '"B"', fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=12)
    c = nf.box(ax, 85, 38, 16, 9, '"C"', fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=12)
    nf.arrow(ax, q1, a, t("참", "True"), tc=nf.GREEN, off=3.2)
    nf.arrow(ax, q2, b, t("참", "True"), tc=nf.GREEN, off=3.2)
    nf.arrow(ax, q1, q2, t("거짓", "False"), tc=nf.RED, off=2.6)
    nf.arrow(ax, q2, c, t("거짓", "False"), tc=nf.RED, off=2.6)
    nf.note(ax, 15, 7, t("95, 90", "95, 90"))
    nf.note(ax, 50, 7, t("72, 84", "72, 84"))
    nf.note(ax, 85, 30, t("58, 66", "58, 66"))
    nf.note(ax, 15, 47.5, t("위에서부터 차례로", "checked from the top"), fs=9)
    nf.note(ax, 85, 15, t("처음 참인 길 하나만 갑니다", "only the first true path is taken"), fs=9.5)


@nf.figure("grade-chart", size=(7.5, 3.6), kind="plot")
def grade_chart(ax, t):
    cols = {"A": nf.GREEN, "B": nf.INDIGO, "C": nf.MUTED}
    for i, (n, s) in enumerate(zip(NAMES, SCORES)):
        ax.bar(i, s, color=cols[grade(s)], width=0.62)
        ax.text(i, 30, f"{s}\n→ {grade(s)}", ha="center", va="center", fontsize=11, color=nf.WHITE, fontweight="bold")
    for y in (90, 70):
        ax.axhline(y, color=nf.AMBER, lw=1.8, ls="--")
        ax.text(5.45, y, f"s >= {y}", color=nf.INK, fontsize=10, ha="left", va="center", fontweight="bold",
                bbox=dict(facecolor=nf.PAPER, edgecolor="none", pad=1.5))
    ax.set_xticks(range(6))
    ax.set_xticklabels(NAMES)
    ax.set_ylim(0, 112)
    ax.set_xlim(-0.6, 6.5)
    nf.style(ax, None, t("점수", "score"))


# ---------------------------------------------------------------- section 7

@nf.figure("function-machine", size=(8.5, 3.4))
def function_machine(ax, t):
    nf.text(ax, 12, 33, "numbers", fs=10, color=nf.MUTED)
    inp = nf.grid(ax, 4, 28, [[72, 95, 58]], cell=7.5, cell_h=7, fs=11)
    inp_b = nf.box(ax, 15.5, 24.5, 24, 8, "", fc="none", ec="none")
    m = nf.box(ax, 53, 20, 40, 26, "", fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    code(ax, 53, 28, "def average(numbers):", fs=10, bold=True)
    code(ax, 53, 21.5, "total = 72 + 95 + 58 = 225", fs=9.5)
    code(ax, 53, 15.5, "return 225 / 3", fs=9.5)
    r = nf.box(ax, 90, 20, 14, 9, "75.0", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=13)
    nf.arrow(ax, (27.5, 24.5), m, t("재료", "input"), off=3.0, color=nf.INDIGO)
    nf.arrow(ax, m, r, "return", off=3.0, color=nf.GREEN)
    code(ax, 53, 4, "average([72, 95, 58])", fs=10.5)
    nf.note(ax, 90, 11.5, t("돌려받은 값", "value returned"), fs=9)


@nf.figure("default-arg", size=(8.5, 4.4))
def default_arg(ax, t):
    rows = [("Ana", 'describe("Ana", 72)', t("생략 → 60", "left out → 60"), 60, "(B, pass)", nf.GREEN, 42),
            ("Ben", 'describe("Ben", 72, pass_mark=80)', "pass_mark=80", 80, "(B, fail)", nf.RED, 28)]
    for nm, call, chip, mark, res, col, y in rows:
        cbox(ax, 24, y, 44, 8, call, fs=9.5, fc=nf.WHITE, ec=nf.INDIGO)
        nf.box(ax, 62, y, 20, 8, chip if chip != "pass_mark=80" else "", fc=nf.AMBER_SOFT, ec=nf.AMBER,
               dashed=chip != "pass_mark=80", fs=9.5)
        if chip == "pass_mark=80":
            code(ax, 62, y, chip, fs=9)
        nf.arrow(ax, (46.5, y), (51.8, y), color=nf.MUTED, gap=0)
        nf.arrow(ax, (72.4, y), (80, y), color=col, gap=0)
        nf.box(ax, 90, y, 16, 8, res, fc=nf.GREEN_SOFT if col == nf.GREEN else nf.RED_SOFT, ec=col, fs=10, bold=True)
    # score line
    x = lambda v: 6 + (v - 50) * 1.6
    nf.line(ax, (x(50), 10), (x(100), 10), color=nf.MUTED, lw=1.6)
    for v, name in ((60, "pass_mark = 60  (Ana)"), (80, "pass_mark = 80  (Ben)")):
        nf.line(ax, (x(v), 7.5), (x(v), 12.5), color=nf.AMBER, lw=2.2)
        code(ax, x(v), 3.6, name, fs=9)
    nf.node(ax, x(72), 10, r=1.6, fc=nf.INDIGO)
    nf.text(ax, x(72), 15, t("72점", "score 72"), fs=9.5, bold=True)
    nf.note(ax, 4, 19, "", fs=9)


# ---------------------------------------------------------------- section 8

@nf.figure("dict-lookup", size=(8, 3.9))
def dict_lookup(ax, t):
    rows = [("name", '"Chae"', None), ("year", "3", "2 → 3"), ("scores", "[84, 91, 77]", None), ("major", '"AI"', "new")]
    nf.text(ax, 20, 47, "student", bold=True)
    vb = []
    for k, (key, val, tag) in enumerate(rows):
        y = 39 - k * 9.5
        new = tag == "new"
        nf.box(ax, 10, y, 14, 7, "", fc=nf.AMBER, ec=nf.AMBER)
        code(ax, 10, y, f'"{key}"', fs=9.5, bold=True)
        nf.text(ax, 20, y, "→", fs=12, color=nf.MUTED)
        vb.append(nf.box(ax, 34, y, 24, 7, "", fc=nf.WHITE, ec=nf.GREEN if new else nf.INDIGO, dashed=new))
        code(ax, 34, y, val, fs=10)
        if tag:
            nf.note(ax, 51, y, t("추가됨", "added") if new else t("2에서 바꿈", "changed from 2"), fs=9, ha="left",
                    color=nf.GREEN if new else nf.AMBER)
    c1 = cbox(ax, 83, 39, 28, 7, 'student["name"]', fs=9.5, fc=nf.WHITE, ec=nf.MUTED)
    nf.arrow(ax, c1, (47, 39), color=nf.MUTED, gap=0.3, lw=1.3)
    nf.text(ax, 83, 33.5, '→ "Chae"', fs=10).set_family("monospace")
    c2 = cbox(ax, 83, 20, 28, 7, 'student["scores"]', fs=9.5, fc=nf.WHITE, ec=nf.MUTED)
    nf.arrow(ax, c2, (47, 20), color=nf.MUTED, gap=0.3, lw=1.3)
    nf.text(ax, 83, 14.5, t("→ average(...) = 84.0", "→ average(...) = 84.0"), fs=10).set_family("monospace")
    nf.note(ax, 83, 47, t("이름표(키)로 찾기", "look up by key"), fs=9.5)


# ---------------------------------------------------------------- section 9

@nf.figure("import-toolbox", size=(8.5, 4.0))
def import_toolbox(ax, t):
    def chest(y, h, title):
        nf.box(ax, 16, y, 28, h, "", fc=nf.GRAY_SOFT, ec=nf.MUTED)
        code(ax, 16, y + h / 2 - 3, title, fs=9.5, bold=True)
    chest(29.5, 21, "import math")
    chest(8.5, 14, "import numpy as np")
    chips = [(33, "sqrt", "math.sqrt(16)", "4.0"), (24.5, "pi", "round(math.pi, 4)", "3.1416"),
             (6, "mean", "np.mean([84, 91, 77])", "84.0")]
    for yy, tool, call, res in chips:
        nf.box(ax, 16, yy, 18, 5.6, "", fc=nf.WHITE, ec=nf.INDIGO)
        code(ax, 16, yy, tool, fs=10)
        nf.box(ax, 88, yy, 15, 6.5, res, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11)
        nf.arrow(ax, (25.5, yy), (80, yy), color=nf.INDIGO, gap=0)
        code(ax, 53, yy + 3.2, call, fs=9.5)
    nf.note(ax, 50, 44, t("점(.) = \"이 상자 안의\"", "dot (.) = \"inside this box\""), fs=9.5)


# ---------------------------------------------------------------- section 10

@nf.figure("traceback-order", size=(8, 3.6))
def traceback_order(ax, t):
    nf.box(ax, 29, 24, 54, 34, "", fc=nf.WHITE, ec=nf.MUTED)
    nf.text(ax, 8, 37, "Traceback", fs=10, color=nf.MUTED, ha="left").set_family("monospace")
    for k, w in enumerate((30, 22, 38, 26)):
        ax.plot([8, 8 + w], [31.5 - k * 3.8] * 2, color=nf.LINE, lw=3.5, solid_capstyle="round", zorder=3)
    nf.box(ax, 29, 11.5, 52, 6.5, "", fc=nf.RED_SOFT, ec=nf.RED)
    code(ax, 29, 11.5, "NameError: name 'stduent' is not defined", fs=8.5)
    nf.badge(ax, 82, 11.5, 1, fc=nf.AMBER)
    nf.text(ax, 90, 11.5, t("맨 아래 줄\n(종류와 이유)", "last line\n(kind and reason)"), fs=9.5, ha="center")
    nf.arrow(ax, (57, 11.5), (79.2, 11.5), color=nf.AMBER, lw=1.6, gap=0)
    nf.badge(ax, 66, 27, 2, fc=nf.AMBER)
    nf.text(ax, 82, 27, t("그 위: 어느 줄에서\n멈췄는지", "above it: which line\nit stopped at"), fs=9.5)
    nf.badge(ax, 66, 40, 3, fc=nf.AMBER)
    nf.text(ax, 82, 40, t("고치고 그 셀만\n다시 실행", "fix it, re-run\nthat cell"), fs=9.5)
    nf.note(ax, 29, 3.2, t("읽는 순서: 1 → 2 → 3", "reading order: 1 → 2 → 3"), fs=9.5)


@nf.figure("index-out-of-range", size=(8, 3.4))
def index_out_of_range(ax, t):
    cell = 12
    x0 = 18
    c = nf.grid(ax, x0, 33, [[72, 95, 58]], cell=cell, cell_h=9, fs=12,
                colors={(0, 2): nf.GREEN_SOFT}, cols=["0", "1", "2"])
    nf.text(ax, 9, 28.5, "marks", bold=True)
    nf.box(ax, x0 + 3.5 * cell, 28.5, cell, 9, "?", fc=nf.RED_SOFT, ec=nf.RED, dashed=True, fs=14, tc=nf.RED)
    nf.note(ax, x0 + 3.5 * cell, 36.2, "3", fs=9.5, color=nf.RED)
    nf.arrow(ax, (x0 + 3.5 * cell, 15), (x0 + 3.5 * cell, 22.5), color=nf.RED, lw=2, gap=0)
    code(ax, x0 + 3.5 * cell, 11, "marks[3]", fs=10.5, color=nf.RED)
    nf.arrow(ax, (c[0][2][0], 15), (c[0][2][0], 22.5), color=nf.GREEN, lw=2, gap=0)
    code(ax, c[0][2][0], 11, "marks[2]", fs=10.5, color=nf.GREEN)
    nf.box(ax, 84, 28.5, 28, 14, "", fc=nf.RED_SOFT, ec=nf.RED)
    code(ax, 84, 31.5, "IndexError:", fs=10, bold=True, color=nf.RED)
    code(ax, 84, 26, "list index out of range", fs=8.5)
    nf.note(ax, 82, 17, t("3개짜리 리스트의 자리는 0, 1, 2뿐", "a list of 3 has only places 0, 1, 2"), fs=9.5)
    nf.note(ax, 50, 3.2, t("마지막 자리 번호 = 길이 − 1", "last place = length − 1"), fs=9.5)


# ---------------------------------------------------------------- section 11

@nf.figure("word-count-flow", size=(8.5, 4.7))
def word_count_flow(ax, t):
    cell = 7.2
    top = 49.5
    w = nf.grid(ax, 3.2, top, [SENTENCE], cell=cell, cell_h=6.2, fs=9,
                colors=lambda i, j, v: nf.AMBER_SOFT if j == 4 else None)
    nf.note(ax, 3.2, 53.3, "text.split()  →  13 words", fs=9.5, ha="left")
    keys = ["the", "cat", "sat", "on"]
    vals = [2, 1, 1, 1]
    sc = nf.grid(ax, 3.2, 36, [keys, vals], cell=9, cell_h=6, fs=10.5,
                 colors=lambda i, j, v: nf.AMBER_SOFT if j == 0 else None, bold={(1, 0)})
    nf.arrow(ax, (w[0][4][0], 43.2), (8.5, 36.4), color=nf.AMBER, lw=1.8, gap=0)
    nf.note(ax, 44, 34, t("5번째 단어 \"the\"까지 센 상태:\n\"the\"가 이미 있으므로 1 → 2", "after the 5th word, \"the\":\nit is already there, so 1 → 2"),
            fs=9.5, ha="left")
    ks = list(COUNTS)
    nf.note(ax, 3.2, 21, t("끝까지 센 결과", "the final count"), fs=9.5, ha="left")
    nf.grid(ax, 3.2, 18, [ks, [COUNTS[k] for k in ks]], cell=11, cell_h=6.5, fs=10.5,
            colors=lambda i, j, v: nf.GREEN_SOFT if i == 1 else None, bold={(1, 0)})
    code(ax, 50, 2.6, "{'the': 4, 'cat': 1, 'sat': 2, 'on': 2, ...}", fs=9.5)


@nf.figure("word-bars", size=(7.5, 3.4), kind="plot")
def word_bars(ax, t):
    pairs = sorted(COUNTS.items(), key=lambda p: p[1], reverse=True)
    ax.barh(range(len(pairs)), [c for _, c in pairs], color=[nf.AMBER if k == "the" else nf.INDIGO for k, _ in pairs],
            height=0.62)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([k for k, _ in pairs], family="monospace")
    ax.invert_yaxis()
    for i, (_, c) in enumerate(pairs):
        ax.text(c + 0.06, i, f"{'#' * c}  {c}", va="center", fontsize=10, family="monospace")
    ax.set_xlim(0, 5)
    ax.set_xticks(range(5))
    nf.style(ax, t("나온 횟수", "times it appears"), None)


nf.run(__file__)
