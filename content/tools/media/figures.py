# Concept pictures for the notes of "NumPy and graphs".
#   python3 content/tools/media/figures.py              draw every picture (Korean and English)
#   python3 content/tools/media/figures.py mask-flow    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (numpy_basics.out, vectorization.out, plotting.out) or are
# computed here (the means, deviations and z scores of the score table, the seed 7 numbers, the sigmoid curve).
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

SCORES = np.array([[78, 85, 92], [64, 70, 58], [90, 95, 88], [55, 80, 72], [83, 77, 91]])   # numpy_basics.py
MEAN = SCORES.mean(axis=0)            # [74.  81.4 80.2]
STD = SCORES.std(axis=0)              # [12.76  8.36 13.24]
Z = (SCORES - MEAN) / STD
SEL = nf.AMBER_SOFT


def f1(v):
    return f"{v:.1f}"


# ---------------------------------------------------------------- section 0

@nf.figure("tables-everywhere", size=(8, 3.2))
def tables_everywhere(ax, t):
    nf.text(ax, 17, 34, t("이미지", "An image"), bold=True)
    shades = [["#e4e7ee", "#cfd5e1", "#b7c0d2", "#cfd5e1", "#e4e7ee"], ["#cfd5e1", "#9aa6bf", "#7f8db0", "#b7c0d2", "#cfd5e1"],
              ["#b7c0d2", "#7f8db0", "#5f6f9a", "#9aa6bf", "#b7c0d2"], ["#cfd5e1", "#b7c0d2", "#9aa6bf", "#cfd5e1", "#e4e7ee"]]
    nf.grid(ax, 7, 29, [[""] * 5] * 4, cell=4.8, colors=lambda i, j, v: shades[i][j])
    nf.note(ax, 17, 5, t("픽셀 밝기의 격자", "a grid of pixel brightness"))
    nf.text(ax, 50, 34, t("데이터셋", "A dataset"), bold=True)
    nf.grid(ax, 36, 29, [[t("사례 1", "case 1"), "…", "…"], [t("사례 2", "case 2"), "…", "…"],
                         [t("사례 3", "case 3"), "…", "…"], ["…", "…", "…"]], cell=9.4, cell_h=4.8, fs=9,
            colors=lambda i, j, v: nf.AMBER_SOFT if j == 0 else None)
    nf.note(ax, 50, 5, t("한 줄에 한 사례", "one case per row"))
    nf.text(ax, 83, 34, t("신경망의 가중치", "A network's weights"), bold=True)
    nf.grid(ax, 71, 29, [["" for _ in range(5)] for _ in range(4)], cell=4.8,
            colors=lambda i, j, v: nf.BLUE_SOFT if (i + j) % 2 == 0 else nf.WHITE)
    nf.note(ax, 83, 5, t("큰 숫자 표", "a big table of numbers"))


# ---------------------------------------------------------------- section 1

@nf.figure("list-vs-array", size=(8, 3.4))
def list_vs_array(ax, t):
    for y, name, kind in [(33, t("리스트", "list"), "list"), (13, t("배열", "array"), "array")]:
        nf.text(ax, 8, y, name, bold=True, fs=11)
        src = [nf.box(ax, 22 + 7 * i, y, 6.4, 6.4, str(v), fc=nf.WHITE, fs=10) for i, v in enumerate([70, 80, 90])]
        nf.arrow(ax, (41, y), (53, y), "* 2", tc=nf.INDIGO, fs=10.5, off=2.6)
        if kind == "list":
            out = [70, 80, 90, 70, 80, 90]
            for i, v in enumerate(out):
                nf.box(ax, 58 + 7 * i, y, 6.4, 6.4, str(v), fc=nf.GRAY_SOFT if i < 3 else nf.AMBER_SOFT,
                       ec=nf.MUTED if i < 3 else nf.AMBER, fs=10)
            nf.note(ax, 75, y - 7, t("같은 줄을 두 번 이어 붙입니다", "the same row, stuck on twice"))
        else:
            for i, v in enumerate([140, 160, 180]):
                nf.box(ax, 58 + 7 * i, y, 6.4, 6.4, str(v), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
            nf.note(ax, 69, y - 7, t("칸마다 2배로 만듭니다", "every box is doubled"))


# ---------------------------------------------------------------- section 2

@nf.figure("table-shape", size=(8, 3.8))
def table_shape(ax, t):
    rows = [t(f"학생 {i}", f"student {i}") for i in range(5)]
    cols = [t(f"과제 {j}", f"assignment {j}") for j in range(3)]
    nf.grid(ax, 17, 39, SCORES.tolist(), cell=13.5, cell_h=5.4, rows=rows, cols=cols, fs=10.5,
            colors=lambda i, j, v: nf.AMBER_SOFT if (i, j) == (3, 1) else None)
    nf.note(ax, 37.7, 4.5, t("0부터 셉니다", "counting starts at 0"))
    nf.text(ax, 81, 40, t("한눈에 보는 모양", "reading the shape"), bold=True)
    nf.box(ax, 81, 31, 36, 6.5, t("행 5개 = 학생 5명", "5 rows = 5 students"), fc=nf.WHITE, fs=10)
    nf.box(ax, 81, 23, 36, 6.5, t("열 3개 = 과제 3개", "3 columns = 3 assignments"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, (81, 19.6), (81, 15.6), color=nf.GREEN)
    nf.box(ax, 81, 10.5, 36, 8.5, "shape: (5, 3)", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11.5)
    nf.note(ax, 81, 3.8, "dtype: int64   ndim: 2")


# ---------------------------------------------------------------- section 3

@nf.figure("slicing-four", size=(8.5, 4.2))
def slicing_four(ax, t):
    cases = [("scores[0]", {(0, 0), (0, 1), (0, 2)}, "[78 85 92]"),
             ("scores[3, 1]", {(3, 1)}, "80"),
             ("scores[:, 2]", {(i, 2) for i in range(5)}, "[92 58 88 72 91]"),
             ("scores[1:3, :2]", {(1, 0), (1, 1), (2, 0), (2, 1)}, "[[64 70]\n [90 95]]")]
    for k, (code, chosen, result) in enumerate(cases):
        x0 = 4 + 24.5 * k
        nf.text(ax, x0 + 7.5, 46, code, fs=10.5, bold=True, color=nf.INDIGO)
        nf.grid(ax, x0, 41, SCORES.tolist(), cell=5, cell_h=4.6, fs=9,
                colors=lambda i, j, v, c=chosen: SEL if (i, j) in c else None, bold=chosen)
        nf.text(ax, x0 + 7.5, 13, result, fs=10, color=nf.GREEN, bold=True)
    nf.note(ax, 50, 3.5, t("노란 칸이 꺼내진 부분입니다", "the yellow cells are what comes out"))


@nf.figure("slice-end", size=(8, 2.6))
def slice_end(ax, t):
    nf.text(ax, 25, 22, t("행 번호  1:3", "row numbers  1:3"), bold=True, color=nf.INDIGO)
    for i in range(5):
        inside = i in (1, 2)
        nf.box(ax, 8 + 9 * i, 12, 7.4, 7, str(i), fc=SEL if inside else (nf.WHITE if i != 3 else nf.RED_SOFT),
               ec=nf.AMBER if inside else (nf.LINE if i != 3 else nf.RED), fs=11, bold=inside, dashed=(i == 3))
    nf.note(ax, 35, 3, t("3은 끝 번호라서 포함하지 않습니다", "3 is the end number: left out"), color=nf.RED)
    nf.text(ax, 79, 22, t("열 번호  :2", "column numbers  :2"), bold=True, color=nf.INDIGO)
    for j in range(3):
        inside = j < 2
        nf.box(ax, 68 + 9 * j, 12, 7.4, 7, str(j), fc=SEL if inside else nf.RED_SOFT,
               ec=nf.AMBER if inside else nf.RED, fs=11, bold=inside, dashed=not inside)
    nf.note(ax, 77, 3, t("처음부터 1번까지", "from the start up to 1"))


# ---------------------------------------------------------------- section 4

@nf.figure("mask-flow", size=(8.5, 3.8))
def mask_flow(ax, t):
    nf.text(ax, 11, 40, "scores", bold=True, color=nf.INDIGO)
    nf.grid(ax, 2, 36, SCORES.tolist(), cell=6.4, cell_h=5.2, fs=10,
            colors=lambda i, j, v: SEL if v > 85 else None)
    nf.arrow(ax, (22, 23), (31, 23), "> 85", tc=nf.INDIGO, fs=11, off=2.6)
    nf.text(ax, 45, 40, "above", bold=True, color=nf.INDIGO)
    nf.grid(ax, 32, 36, [["True" if v > 85 else "False" for v in r] for r in SCORES], cell=8.5, cell_h=5.2, fs=9.5,
            colors=lambda i, j, v: nf.GREEN_SOFT if v == "True" else nf.GRAY_SOFT)
    nf.arrow(ax, (59, 23), (68, 23), color=nf.INDIGO)
    nf.text(ax, 63.5, 27.3, "scores[above]", fs=9, color=nf.INDIGO, bg=nf.PAPER)
    nf.text(ax, 83, 40, t("꺼낸 값", "values picked"), bold=True)
    nf.box(ax, 83, 23, 27, 8, "[92 90 95 88 91]", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.note(ax, 83, 13, t("True가 5개 → above.sum() = 5", "5 True cells → above.sum() = 5"))
    nf.note(ax, 45, 6.5, t("True인 칸이 \"구멍\"입니다: 구멍으로 보이는 값만 남습니다",
                           "True cells are the \"holes\": only the values seen through them stay"))


# ---------------------------------------------------------------- section 5

@nf.figure("axis-directions", size=(8.5, 3.9))
def axis_directions(ax, t):
    nf.text(ax, 25, 44, "axis=0", bold=True, color=nf.INDIGO)
    nf.note(ax, 25, 40.5, t("위에서 아래로 합친다", "squash from top to bottom"))
    c = nf.grid(ax, 15, 37, SCORES.tolist(), cell=6.6, cell_h=4.4, fs=10)
    r = nf.grid(ax, 15, 11.6, [[f1(v) for v in MEAN]], cell=6.6, cell_h=4.4, fs=9.5,
                colors=lambda i, j, v: nf.GREEN_SOFT)
    for j in range(3):
        nf.arrow(ax, (c[4][j][0], 15), (r[0][j][0], 11.8), color=nf.AMBER, lw=2, gap=0)
    nf.note(ax, 25, 3.5, t("과제별 평균 (결과 3개)", "mean per assignment (3 results)"))
    nf.text(ax, 72, 44, "axis=1", bold=True, color=nf.INDIGO)
    nf.note(ax, 72, 40.5, t("왼쪽에서 오른쪽으로 합친다", "squash from left to right"))
    c = nf.grid(ax, 55, 37, SCORES.tolist(), cell=6.6, cell_h=4.4, fs=10)
    r = nf.grid(ax, 80, 37, [[f1(v)] for v in SCORES.mean(axis=1)], cell=7, cell_h=4.4, fs=9.5,
                colors=lambda i, j, v: nf.GREEN_SOFT)
    for i in range(5):
        nf.arrow(ax, (75, c[i][0][1]), (79.8, r[i][0][1]), color=nf.AMBER, lw=2, gap=0)
    nf.note(ax, 76, 9.5, t("학생별 평균\n(결과 5개)", "mean per student\n(5 results)"))


@nf.figure("axis-vanishes", size=(8, 2.7))
def axis_vanishes(ax, t):
    s = nf.box(ax, 16, 17, 22, 9, "(5, 3)", fc=nf.WHITE, fs=12, bold=True)
    a = nf.box(ax, 56, 24.5, 18, 8, "(3,)", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=12, bold=True)
    b = nf.box(ax, 56, 8, 18, 8, "(5,)", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=12, bold=True)
    nf.arrow(ax, s, a, "axis=0", tc=nf.INDIGO, fs=10.5, off=2.6)
    nf.arrow(ax, s, b, "axis=1", tc=nf.INDIGO, fs=10.5, off=-2.6)
    nf.text(ax, 79, 24.5, t("5가 사라지고 3개 남음", "the 5 is gone, 3 remain"), fs=10, ha="left")
    nf.text(ax, 79, 8, t("3이 사라지고 5개 남음", "the 3 is gone, 5 remain"), fs=10, ha="left")
    nf.note(ax, 16, 3.2, t("사라지는 방향이 axis", "the direction that disappears is the axis"), fs=9)


@nf.figure("mean-by-hand", size=(8, 2.7))
def mean_by_hand(ax, t):
    nf.text(ax, 30, 22, t("과제 0 열", "the assignment 0 column"), bold=True)
    boxes = [nf.box(ax, 8 + 11 * i, 13, 9.4, 7.4, str(v), fc=SEL, ec=nf.AMBER, fs=11) for i, v in enumerate(SCORES[:, 0])]
    for i in range(4):
        nf.text(ax, 13.5 + 11 * i, 13, "+", fs=11)
    tot = nf.box(ax, 70, 13, 14, 8, "370", fc=nf.WHITE, fs=12, bold=True)
    nf.arrow(ax, boxes[-1], tot, "=", off=2.4)
    res = nf.box(ax, 91, 13, 14, 8, "74.0", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=12, bold=True)
    nf.arrow(ax, tot, res, "÷ 5", tc=nf.INDIGO, off=2.6)
    nf.note(ax, 80, 4, t("예제 출력 assignment 0 by hand: 74.0", "example output: assignment 0 by hand: 74.0"))


# ---------------------------------------------------------------- section 6

@nf.figure("broadcast-stretch", size=(8.5, 3.9))
def broadcast_stretch(ax, t):
    ch, top = 4.2, 33
    mrow = [[f1(v) for v in MEAN]]
    nf.text(ax, 9.8, 39, t("점수", "scores"), bold=True, color=nf.INDIGO)
    nf.grid(ax, 2, top, SCORES.tolist(), cell=5.6, cell_h=ch, fs=9)
    nf.text(ax, 9.8, 6, "(5, 3)", fs=10, color=nf.MUTED)
    nf.text(ax, 21, top - 2.5 * ch, "−", fs=16, bold=True)
    nf.text(ax, 31.5, 39, t("평균 줄", "mean row"), bold=True, color=nf.INDIGO)
    nf.grid(ax, 24, top, mrow, cell=5.8, cell_h=ch, fs=9, colors=lambda i, j, v: nf.BLUE_SOFT)
    nf.text(ax, 33.4, 6, "(3,)", fs=10, color=nf.MUTED)
    nf.arrow(ax, (43, top - ch / 2), (49, top - ch / 2), color=nf.BLUE, lw=2, gap=0)
    nf.text(ax, 46, top - 6.5, t("5줄로\n펼침", "stretch\nto 5"), fs=9, color=nf.BLUE)
    nf.text(ax, 59, 39, t("펼쳐진 줄", "stretched"), bold=True, color=nf.INDIGO)
    nf.grid(ax, 50, top, mrow * 5, cell=5.8, cell_h=ch, fs=9, colors=lambda i, j, v: nf.BLUE_SOFT)
    nf.text(ax, 59.4, 6, "(5, 3)", fs=10, color=nf.MUTED)
    nf.text(ax, 71, top - 2.5 * ch, "=", fs=16, bold=True)
    nf.text(ax, 85, 39, t("차이", "difference"), bold=True, color=nf.INDIGO)
    nf.grid(ax, 75, top, [[f1(v) for v in r] for r in SCORES - MEAN], cell=6.6, cell_h=ch, fs=8.5,
            colors=lambda i, j, v: nf.RED_SOFT if v.startswith("-") else nf.GREEN_SOFT)
    nf.text(ax, 84.9, 6, "(5, 3)", fs=10, color=nf.MUTED)


@nf.figure("std-by-hand", size=(7, 3.6), kind="plot")
def std_by_hand(ax, t):
    d = SCORES[:, 0] - 74
    bars = ax.bar(range(5), d, color=[nf.GREEN if v > 0 else nf.RED for v in d], width=0.55)
    for i, v in enumerate(d):
        ax.text(i, v + (1.6 if v > 0 else -1.6), f"{v:+d}", ha="center", va="bottom" if v > 0 else "top", fontsize=10,
                fontweight="bold")
        ax.text(i, -25.5, f"{int(v) ** 2}", ha="center", va="center", fontsize=10, color=nf.MUTED)
    ax.text(-0.62, -25.5, t("제곱", "square"), ha="right", va="center", fontsize=9.5, color=nf.MUTED)
    ax.axhline(0, color=nf.INK, lw=1.2)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{t('학생', 'student')} {i}\n({v})" for i, v in enumerate(SCORES[:, 0])])
    ax.set_ylim(-28, 24)
    ax.set_xlim(-1.35, 4.6)
    nf.style(ax, None, t("점수 − 평균(74)", "score − mean (74)"))
    ax.text(4.55, 20, t("제곱의 합 814 ÷ 5 = 162.8\n√162.8 ≈ 12.76", "sum of squares 814 ÷ 5 = 162.8\n√162.8 ≈ 12.76"),
            ha="right", va="top", fontsize=10, color=nf.INDIGO)


@nf.figure("standardise-flow", size=(8.5, 3.3))
def standardise_flow(ax, t):
    xs = [11, 35, 59, 85]
    labels = [("scores", "(5, 3)", nf.WHITE, nf.INDIGO), ("− mean", "(3,)", nf.BLUE_SOFT, nf.BLUE),
              ("÷ std", "(3,)", nf.BLUE_SOFT, nf.BLUE), ("z", "(5, 3)", nf.GREEN_SOFT, nf.GREEN)]
    bx = []
    for x, (name, shape, fc, ec) in zip(xs, labels):
        bx.append(nf.box(ax, x, 22.5, 17, 8, name, fc=fc, ec=ec, bold=True, fs=11))
        nf.text(ax, x, 15.5, shape, fs=10, color=nf.MUTED)
    nf.arrow(ax, bx[0], bx[1], gap=0.8)
    nf.arrow(ax, bx[1], bx[2], gap=0.8)
    nf.arrow(ax, bx[2], bx[3], gap=0.8)
    nf.text(ax, 50, 31, "z = (scores - mean) / std", fs=11, bold=True, color=nf.INDIGO)
    nf.box(ax, 28, 6.5, 44, 7, "(78 − 74) ÷ 12.76 ≈ 0.31", fc=nf.WHITE, fs=10.5)
    nf.arrow(ax, (50.5, 6.5), (59, 6.5), color=nf.GREEN)
    nf.box(ax, 79, 6.5, 38, 7, t("z의 첫 줄: [0.31 0.43 0.89]", "first row of z: [0.31 0.43 0.89]"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)


# ---------------------------------------------------------------- section 7

@nf.figure("distance-triangle", size=(8, 3.8))
def distance_triangle(ax, t):
    s, x0, y0 = 36, 5, 7
    ax.add_patch(Rectangle((x0, y0), s, s, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1.4, zorder=1))
    nf.text(ax, x0 + s / 2, y0 + s + 3, t("0과 1 사이의 상자", "the box from 0 to 1"), fs=10, bold=True)
    c = nf.node(ax, x0 + 0.5 * s, y0 + 0.5 * s, r=1.4, fc=nf.AMBER)
    p = nf.node(ax, x0 + 0.637 * s, y0 + 0.27 * s, r=1.4, fc=nf.INDIGO)
    nf.line(ax, c, p, color=nf.RED, lw=1.6, gap=0)
    nf.text(ax, x0 + 0.5 * s - 4, y0 + 0.5 * s + 3, t("중심", "centre"), fs=9, color=nf.MUTED)
    nf.text(ax, x0 + 0.637 * s + 2, y0 + 0.27 * s - 3.2, t("점 0", "point 0"), fs=9, color=nf.MUTED)
    nf.text(ax, 44, 26, t("확대", "zoom"), fs=9.5, color=nf.MUTED)
    nf.arrow(ax, (41, 22), (47, 22), color=nf.MUTED)
    k = 120
    cx, cy = 52, 37
    px, py = cx + 0.137 * k, cy - 0.230 * k
    nf.line(ax, (cx, cy), (px, cy), color=nf.BLUE, lw=2, gap=0)
    nf.line(ax, (px, cy), (px, py), color=nf.BLUE, lw=2, gap=0)
    nf.line(ax, (cx, cy), (px, py), color=nf.RED, lw=2.2, gap=0)
    nf.node(ax, cx, cy, r=1.2, fc=nf.AMBER)
    nf.node(ax, px, py, r=1.2, fc=nf.INDIGO)
    nf.text(ax, (cx + px) / 2, cy + 2.6, "dx = 0.137", fs=10, color=nf.BLUE)
    nf.text(ax, px + 1.5, (cy + py) / 2, "dy = −0.230", fs=10, color=nf.BLUE, ha="left")
    nf.text(ax, cx + 2, (cy + py) / 2 - 3, t("거리", "distance"), fs=10, color=nf.RED, bold=True, ha="center")
    nf.box(ax, 90, 24, 17, 22, "", fc=nf.WHITE)
    for y, s_ in [(31.5, "dx² = 0.0188"), (26.5, "dy² = 0.0529"), (21.5, t("합 0.0717", "sum 0.0717")),
                  (14.5, "√ ≈ 0.268")]:
        nf.text(ax, 90, y, s_, fs=9, bold=y == 14.5, color=nf.RED if y == 14.5 else nf.INK)
    nf.note(ax, 61, 3, t("거리 = √(dx² + dy²)", "distance = √(dx² + dy²)"), fs=10)


@nf.figure("distance-pipeline", size=(8.5, 3.3))
def distance_pipeline(ax, t):
    xs = [10, 29, 48, 67, 86]
    codes = ["points", "− centre", "** 2", ".sum(axis=1)", "np.sqrt"]
    shapes = ["(200000, 2)", "(200000, 2)", "(200000, 2)", "(200000,)", "(200000,)"]
    says = [t("점 20만 개", "200,000 points"), t("중심을 뺌", "subtract the centre"), t("제곱", "square"),
            t("행마다 더함", "add up each row"), t("제곱근", "square root")]
    bx = []
    for x, c, s, sa in zip(xs, codes, shapes, says):
        bx.append(nf.box(ax, x, 20, 16.4, 8, c, fc=nf.INDIGO_SOFT if x != 86 else nf.GREEN_SOFT,
                         ec=nf.INDIGO if x != 86 else nf.GREEN, bold=True, fs=10.5))
        nf.text(ax, x, 11.5, s, fs=9.5, color=nf.MUTED)
        nf.text(ax, x, 29.8, sa, fs=9.5)
    for a, b in zip(bx, bx[1:]):
        nf.arrow(ax, a, b, gap=0.6)
    nf.note(ax, 50, 3.4, t("마지막 shape (200000,): 점마다 거리 하나", "last shape (200000,): one distance per point"))


@nf.figure("speed-bars", size=(7, 2.6), kind="plot")
def speed_bars(ax, t):
    vals = [124.8, 7.6]
    ax.barh([1, 0], vals, color=[nf.RED, nf.GREEN], height=0.55)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([t("Python 반복문", "Python loop"), "NumPy"])
    for y, v in zip([1, 0], vals):
        ax.text(v + 2, y, f"{v} ms", va="center", fontsize=11, fontweight="bold")
    ax.text(30, 0.05, t("약 16배 (이번 실행)", "about 16x (this run)"), va="center", fontsize=10, color=nf.INDIGO)
    ax.set_xlim(0, 150)
    ax.set_ylim(-0.5, 1.5)
    nf.style(ax, t("걸린 시간 (ms, 짧을수록 빠름)", "time taken (ms, shorter is faster)"))


# ---------------------------------------------------------------- section 8

@nf.figure("figure-anatomy", size=(8, 3.9))
def figure_anatomy(ax, t):
    ax.add_patch(Rectangle((2, 2), 60, 44.5, facecolor=nf.WHITE, edgecolor=nf.INDIGO, linewidth=1.8, linestyle="--", zorder=1))
    ax.add_patch(Rectangle((14, 11), 44, 26, facecolor=nf.PAPER, edgecolor=nf.INK, linewidth=1.3, zorder=1))
    xs = np.linspace(14, 58, 40)
    ys = 24 + 9 * np.sin((xs - 14) / 44 * 2 * np.pi * 0.9 + 0.5)
    ax.plot(xs, ys, color=nf.INDIGO, lw=2.2, zorder=2)
    nf.text(ax, 36, 42, t("제목", "title"), fs=10.5, bold=True)
    nf.text(ax, 36, 6, t("가로축 이름", "x label"), fs=10)
    nf.text(ax, 7, 24, t("세로축 이름", "y label"), fs=10, rot=90)
    items = [(43, "fig", t("도화지 한 장", "the whole sheet"), nf.INDIGO, (62, 44)),
             (33.5, "ax", t("그래프 한 칸", "one graph area"), nf.MUTED, (58, 36)),
             (24.5, "ax.plot(x, y)", t("선 그리기", "draw the line"), nf.INDIGO, (float(xs[31]), float(ys[31]))),
             (14, "set_title\nset_xlabel\nset_ylabel", t("이름 붙이기", "give names"), nf.AMBER, (50, 11))]
    for y, code, what, col, target in items:
        nf.text(ax, 69, y, code, fs=10, bold=True, ha="left")
        nf.text(ax, 69, y - (7.6 if "\n" in code else 3.8), what, fs=9.5, color=nf.MUTED, ha="left")
        nf.arrow(ax, (67.5, y), target, color=col, lw=1.3, gap=0)


@nf.figure("curve-from-points", size=(8, 3.4), kind="plot", panels=("plot", "plot"))
def curve_from_points(axes, t):
    f = lambda x: 1 / (1 + np.exp(-x))        # sigmoid, as in plotting.py
    for ax, n, ttl in [(axes[0], 11, t("점 11개: 꺾인 선", "11 points: a bent line")),
                       (axes[1], 201, t("점 201개: 매끄러운 곡선", "201 points: a smooth curve"))]:
        x = np.linspace(-5, 5, n)
        ax.plot(x, f(x), color=nf.INDIGO, lw=2, marker="o", ms=4.5 if n < 50 else 0, markerfacecolor=nf.AMBER,
                markeredgecolor=nf.INDIGO)
        ax.set_title(ttl, fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        nf.style(ax, "x", "sigmoid(x)")
    axes[1].text(0.55, 0.1, t("간격 0.05", "spacing 0.05"), transform=axes[1].transAxes, fontsize=10, color=nf.MUTED)
    axes[0].text(0.55, 0.1, t("간격 1", "spacing 1"), transform=axes[0].transAxes, fontsize=10, color=nf.MUTED)


# ---------------------------------------------------------------- section 9

@nf.figure("seed-same-numbers", size=(8, 3.5))
def seed_same_numbers(ax, t):
    rng7 = np.random.default_rng(7).integers(0, 100, 5)
    rng42 = np.random.default_rng(42).integers(0, 100, 5)
    for x, seed, nums in [(4, 42, rng42), (54, 7, rng7)]:
        nf.box(ax, x + 20, 30, 38, 7, f"rng = default_rng(seed={seed})", fc=nf.WHITE, fs=9.5, bold=True)
        c = nf.grid(ax, x + 9, 22, [list(map(int, nums))] * 2, cell=6.2, cell_h=5.4, fs=10.5,
                    rows=[t("실행 1", "run 1"), t("실행 2", "run 2")],
                    colors=lambda i, j, v: nf.GREEN_SOFT)
        nf.note(ax, x + 25, 5.5, t("두 번 모두 똑같습니다", "identical both times"), color=nf.GREEN)
    nf.text(ax, 50, 40, t("시드가 같으면 \"무작위\" 수열도 같습니다", "same seed, same \"random\" numbers"), bold=True)
    nf.note(ax, 50, 12.5, "", fs=9)


@nf.figure("report-four-parts", size=(8, 2.9))
def report_four_parts(ax, t):
    heads = t(["가설", "측정", "처음 어긋난 곳", "결론"], ["Hypothesis", "Measurement", "First surprise", "Conclusion"])
    subs = t(["무엇을 예상하나?\n그 이유는?", "무엇을 실행했나?\n코드·시드·버전", "관찰이 예상과\n처음 달랐던 곳", "이제 무엇을 믿나?\n무엇이 틀렸음을 보일까?"],
             ["What do I expect,\nand why?", "What did I run?\ncode, seed, version", "where the result first\ndiffered from my guess", "What do I believe now?\nWhat could prove me wrong?"])
    bx = []
    for k in range(4):
        x = 12.5 + 25 * k
        focus = k == 2
        bx.append(nf.box(ax, x, 20, 21, 9, heads[k], fc=nf.AMBER_SOFT if focus else nf.INDIGO_SOFT,
                         ec=nf.AMBER if focus else nf.INDIGO, bold=True, fs=10.5))
        nf.badge(ax, x - 10, 25.5, k + 1, fc=nf.AMBER if focus else nf.INDIGO, tc=nf.INK if focus else nf.WHITE)
        nf.text(ax, x, 8.5, subs[k], fs=9, color=nf.MUTED)
    for a, b in zip(bx, bx[1:]):
        nf.arrow(ax, a, b, gap=0.5)
    nf.note(ax, 62.5, 30.5, t("건너뛰지 마세요: 배움이 일어나는 곳", "do not skip: this is where learning happens"),
            color=nf.RED, fs=9.5)


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8.5, 3.5))
def story_timeline(ax, t):
    nf.line(ax, (3, 19), (97, 19), color=nf.MUTED, lw=2, gap=0)
    pts = [(13, "1849", t("오염된 물 이론\n발표", "water-borne theory\npublished"), 1),
           (32, t("1854년 8월 말", "late Aug 1854"), t("소호에서\n콜레라 시작", "cholera starts\nin Soho"), -1),
           (51, t("사흘 뒤", "3 days later"), t("127명 사망", "127 dead"), 1),
           (72, t("9월 7일", "7 Sept"), t("지도를 들고\n위원회 방문", "map shown to\nthe council"), -1),
           (90, t("9월 8일", "8 Sept"), t("우물 손잡이\n제거", "pump handle\nremoved"), 1)]
    for x, when, what, side in pts:
        hot = when in (t("9월 7일", "7 Sept"), t("9월 8일", "8 Sept"))
        nf.node(ax, x, 19, r=1.6, fc=nf.AMBER if hot else nf.INDIGO)
        if side > 0:
            nf.text(ax, x, 25, when, bold=True, fs=10.5)
            nf.text(ax, x, 31, what, fs=9.5, color=nf.MUTED)
        else:
            nf.text(ax, x, 13.5, when, bold=True, fs=10.5)
            nf.text(ax, x, 7.5, what, fs=9.5, color=nf.MUTED)
    nf.text(ax, 22, 19, "//", fs=11, color=nf.MUTED, bg=nf.PAPER)
    nf.note(ax, 50, 39.5, t("간격은 실제 시간의 비율이 아닙니다", "spacing is not to scale"), fs=9)


nf.run(__file__)
