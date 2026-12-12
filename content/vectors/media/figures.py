# Concept pictures for the notes of "Vectors and matrices".
#   python3 content/vectors/media/figures.py              draw every picture (Korean and English)
#   python3 content/vectors/media/figures.py dot-product  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (vector_basics.out, word_vectors.out, matrices.out) or are
# computed here from the same data as the examples.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

ALICE = np.array([7, 3, 1])
BOB = np.array([5, 6, 3])
DATA = np.array([[7, 3, 1], [5, 6, 3], [8, 2, 0]])           # matrices.py
WORDS = {"king": [0.9, 0.8, 0.1, 0.0], "queen": [0.9, 0.1, 0.8, 0.0], "man": [0.1, 0.9, 0.1, 0.0],
         "woman": [0.1, 0.1, 0.9, 0.0], "cat": [0.0, 0.3, 0.3, 0.9]}      # word_vectors.py
STRETCH = np.array([[2.0, 0.0], [0.0, 0.5]])
ROTATE = np.array([[0.0, -1.0], [1.0, 0.0]])


def cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def arrow2d(ax, p, q, color, lw=2.2, ls="-", rad=0.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                                    shrinkA=0, shrinkB=0, mutation_scale=15,
                                                    connectionstyle=f"arc3,rad={rad}"))


def axes2d(ax, xlim, ylim, t):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    nf.style(ax, "x", "y")
    ax.set_xticks(range(int(xlim[0]), int(xlim[1]) + 1))
    ax.set_yticks(range(int(ylim[0]), int(ylim[1]) + 1))


# ---------------------------------------------------------------- section 0

@nf.figure("sheet-and-row", size=(8, 3.4))
def sheet_and_row(ax, t):
    nf.text(ax, 22, 31, t("엑셀 시트 한 줄 = 벡터", "One row of a sheet = a vector"), bold=True, fs=10.5)
    c = nf.grid(ax, 6, 26, [[7, 3, 1]], cell=9, cell_h=7, colors={(0, 0): nf.AMBER_SOFT, (0, 1): nf.AMBER_SOFT,
                                                                   (0, 2): nf.AMBER_SOFT}, fs=12)
    nf.note(ax, 19.5, 15, t("숫자 3개가 한 줄", "three numbers in a line"))
    nf.text(ax, 76, 31, t("시트 전체 = 행렬", "The whole sheet = a matrix"), bold=True, fs=10.5)
    nf.grid(ax, 60, 26, DATA.tolist(), cell=9, cell_h=6.2, fs=11,
            colors=lambda i, j, v: nf.AMBER_SOFT if i == 0 else nf.INDIGO_SOFT)
    nf.note(ax, 73.5, 4.5, t("줄(벡터)을 쌓은 표", "rows (vectors) stacked into a table"))
    nf.arrow(ax, (36, 22.5), (58, 22.5), t("줄을 쌓으면", "stack rows"), color=nf.INDIGO, lw=2, off=2.4)


@nf.figure("everything-to-numbers", size=(8.5, 3.4))
def everything_to_numbers(ax, t):
    # a photo
    nf.text(ax, 14, 32, t("사진", "A photo"), bold=True)
    shades = [["#e4e7ee", "#b7c0d2", "#7f8db0"], ["#b7c0d2", "#7f8db0", "#5a6890"], ["#7f8db0", "#5a6890", "#3b4670"]]
    nf.grid(ax, 6.5, 27, [[""] * 3] * 3, cell=5, colors=lambda i, j, v: shades[i][j])
    nf.note(ax, 14, 6, t("픽셀 밝기의\n행렬", "a matrix of\npixel brightness"))
    # a word
    nf.text(ax, 47, 32, t("단어", "A word"), bold=True)
    w = nf.box(ax, 47, 21, 14, 7, "king", fc=nf.WHITE, bold=True)
    nf.arrow(ax, w, (47, 11.5), color=nf.INDIGO, lw=2)
    nf.text(ax, 47, 8, "(0.9, 0.8, 0.1, 0.0)", fs=10)
    nf.note(ax, 47, 3, t("특징 4개의 벡터 (예제)", "a vector of 4 features (example)"))
    # a student
    nf.text(ax, 82, 32, t("학생", "A student"), bold=True)
    nf.person(ax, 82, 18.5, s=9, color=nf.INDIGO)
    nf.arrow(ax, (82, 17), (82, 11.5), color=nf.INDIGO, lw=2)
    nf.text(ax, 82, 8, "[7, 3, 1]", fs=11)
    nf.note(ax, 82, 3, t("잠, 공부, 커피의 벡터", "a vector of sleep, study, coffee"))


# ---------------------------------------------------------------- section 1

@nf.figure("student-vector", size=(8, 3.3))
def student_vector(ax, t):
    s = nf.person(ax, 10, 14, s=11, color=nf.INDIGO)
    nf.note(ax, 10, 8.5, t("앨리스", "Alice"))
    labels = t(["잠 (시간)", "공부 (시간)", "커피 (잔)"], ["sleep (hours)", "study (hours)", "coffee (cups)"])
    cx = [38, 58, 78]
    for x, lab, v in zip(cx, labels, ALICE):
        nf.note(ax, x, 29, lab, fs=10)
        nf.box(ax, x, 19, 15, 10, str(v), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=15, bold=True)
    for x, k in zip(cx, ("1", "2", "3")):
        nf.note(ax, x, 10, t(f"{k}번째 성분", f"component {k}"), fs=9.5)
    nf.arrow(ax, (19, 19), (28.5, 19), color=nf.INDIGO, lw=2)
    nf.note(ax, 58, 3.5, t("3개의 성분 = 3차원 벡터. 순서가 정해져 있습니다", "3 components = a 3-dimensional vector, in a fixed order"))


@nf.figure("arrow-2d", size=(6, 3.6), kind="plot")
def arrow_2d(ax, t):
    axes2d(ax, (-0.5, 4.5), (-0.5, 2.5), t)
    ax.plot([3, 3], [0, 1], color=nf.MUTED, lw=1.2, ls="--")
    ax.plot([0, 3], [0, 0], color=nf.MUTED, lw=1.2, ls="--")
    arrow2d(ax, (0, 0), (3, 1), nf.INDIGO)
    ax.plot([0], [0], "o", color=nf.INK, ms=5)
    ax.text(0.15, -0.38, t("원점 (0, 0)", "origin (0, 0)"), fontsize=10, color=nf.MUTED)
    ax.text(1.5, 0.12, t("오른쪽으로 3", "3 to the right"), fontsize=10, color=nf.MUTED, ha="center")
    ax.text(3.1, 0.5, t("위로 1", "1 up"), fontsize=10, color=nf.MUTED)
    ax.text(1.0, 0.75, "(3, 1)", fontsize=12, color=nf.INDIGO, fontweight="bold")


@nf.figure("two-students", size=(7.5, 3.4), kind="plot")
def two_students(ax, t):
    x = np.arange(3)
    ax.bar(x - 0.19, ALICE, 0.38, color=nf.INDIGO, label=t("앨리스 (7, 3, 1)", "Alice (7, 3, 1)"))
    ax.bar(x + 0.19, BOB, 0.38, color=nf.AMBER, label=t("밥 (5, 6, 3)", "Bob (5, 6, 3)"))
    for xi, a, b in zip(x, ALICE, BOB):
        ax.text(xi - 0.19, a + 0.15, str(a), ha="center", fontsize=10)
        ax.text(xi + 0.19, b + 0.15, str(b), ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(t(["잠", "공부", "커피"], ["sleep", "study", "coffee"]))
    ax.set_ylim(0, 8.5)
    nf.style(ax, t("칸 (특징)", "component (feature)"), t("값", "value"))
    ax.legend(frameon=False, fontsize=10, loc="upper right")


# ---------------------------------------------------------------- section 2

@nf.figure("add-arrows", size=(6.5, 3.8), kind="plot")
def add_arrows(ax, t):
    axes2d(ax, (-0.5, 5), (-0.5, 3.5), t)
    arrow2d(ax, (0, 0), (3, 1), nf.INDIGO)
    arrow2d(ax, (3, 1), (4, 3), nf.AMBER)
    arrow2d(ax, (0, 0), (4, 3), nf.GREEN, ls="--")
    ax.text(1.4, 0.05, "(3, 1)", color=nf.INDIGO, fontsize=11, fontweight="bold")
    ax.text(3.6, 1.7, "(1, 2)", color="#b26a00", fontsize=11, fontweight="bold")
    ax.text(1.35, 2.0, t("합 (4, 3)", "sum (4, 3)"), color=nf.GREEN, fontsize=11, fontweight="bold", ha="center")
    ax.annotate(t("끝에 이어 붙이기", "attach at the tip"), xy=(3, 1), xytext=(3.3, 0.1), fontsize=9.5, color=nf.MUTED)


@nf.figure("cellwise-add", size=(8, 3.6))
def cellwise_add(ax, t):
    nf.text(ax, 21, 41, t("더하기: 같은 칸끼리", "Add: cell by cell"), bold=True, fs=10.5)
    g = nf.grid(ax, 11, 36, [[7, 3, 1], [5, 6, 3], [12, 9, 4]], cell=7, fs=12,
                rows=t(["앨리스", "밥", "합"], ["Alice", "Bob", "sum"]),
                colors=lambda i, j, v: nf.GREEN_SOFT if i == 2 else None, bold={(2, 0), (2, 1), (2, 2)})
    nf.note(ax, 21, 9, "7+5=12   3+6=9   1+3=4")
    nf.text(ax, 72, 41, t("숫자 곱하기: 모든 칸에 같은 수", "Multiply: the same number in every cell"), bold=True, fs=10.5)
    nf.grid(ax, 56, 36, [[7, 3, 1], [14, 6, 2]], cell=7, fs=12, rows=t(["앨리스", "2 × 앨리스"], ["Alice", "2 × Alice"]),
            colors=lambda i, j, v: nf.AMBER_SOFT if i == 1 else None, bold={(1, 0), (1, 1), (1, 2)})
    nf.note(ax, 66.5, 17, t("방향은 그대로, 길이만 두 배", "same direction, twice as long"))


@nf.figure("scale-arrow", size=(6.5, 3.2), kind="plot")
def scale_arrow(ax, t):
    axes2d(ax, (-0.5, 7), (-0.5, 2.5), t)
    arrow2d(ax, (0, 0), (6, 2), nf.AMBER)
    arrow2d(ax, (0, 0), (3, 1), nf.INDIGO)
    ax.text(3.2, 0.2, "(3, 1)", color=nf.INDIGO, fontsize=11, fontweight="bold")
    ax.text(6.0, 1.55, "2 × (3, 1) = (6, 2)", color="#b26a00", fontsize=11, fontweight="bold", ha="right")


# ---------------------------------------------------------------- section 3

@nf.figure("dot-product", size=(8, 4))
def dot_product(ax, t):
    nf.text(ax, 50, 46, "(7, 3, 1) · (5, 6, 3)", bold=True, fs=12)
    heads = t(["잠", "공부", "커피"], ["sleep", "study", "coffee"])
    prods = ALICE * BOB
    xs = [20, 45, 70]
    for x, h, a, b, p in zip(xs, heads, ALICE, BOB, prods):
        nf.note(ax, x, 38, h, fs=10)
        ba = nf.box(ax, x - 6, 30, 9, 7, str(a), fc=nf.INDIGO_SOFT, fs=12)
        bb = nf.box(ax, x + 6, 30, 9, 7, str(b), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=12)
        nf.text(ax, x, 30, "×", fs=13)
        r = nf.box(ax, x, 15, 12, 8, str(p), fc=nf.WHITE, fs=13, bold=True)
        nf.arrow(ax, (x, 26), r, color=nf.MUTED)
    nf.text(ax, 32.5, 15, "+", fs=15)
    nf.text(ax, 57.5, 15, "+", fs=15)
    nf.text(ax, 82, 15, "=", fs=15)
    nf.box(ax, 92, 15, 11, 9, "56", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=15, bold=True)
    nf.note(ax, 50, 4, t("같은 칸끼리 곱해서 모두 더하면 숫자 하나", "multiply cell by cell, add everything: one number"))


@nf.figure("dot-parts", size=(7.5, 2.6))
def dot_parts(ax, t):
    prods = ALICE * BOB
    x0, scale, y = 8, 1.5, 20
    total = prods.sum()
    cols = [nf.INDIGO, nf.AMBER, nf.BLUE]
    x = x0
    for p, c, name in zip(prods, cols, t(["잠", "공부", "커피"], ["sleep", "study", "coffee"])):
        w = p * scale
        ax.add_patch(Rectangle((x, y - 4), w, 8, facecolor=c, edgecolor=nf.WHITE, linewidth=1.5, zorder=2))
        nf.text(ax, x + w / 2, y + 7.5, f"{name} {p}", fs=10)
        x += w
    nf.text(ax, x0 + total * scale / 2, y - 9, t(f"합계 = 내적 {total}", f"total = dot product {total}"), bold=True, fs=11.5)
    nf.note(ax, 50, 3.5, t("잠 칸의 곱 7 × 5 = 35가 합계에서 가장 큽니다", "the sleep cell, 7 × 5 = 35, is the biggest part of the total"))


# ---------------------------------------------------------------- section 4

@nf.figure("length-345", size=(8, 3.8), kind="plot")
def length_345(ax, t):
    axes2d(ax, (-0.5, 9), (-0.5, 4.8), t)
    ax.fill([0, 3, 3], [0, 0, 4], color=nf.INDIGO_SOFT, zorder=0)
    ax.plot([0, 3, 3], [0, 0, 4], color=nf.MUTED, lw=1.3, ls="--")
    arrow2d(ax, (0, 0), (3, 4), nf.INDIGO)
    ax.add_patch(Rectangle((2.75, 0), 0.25, 0.25, fill=False, edgecolor=nf.MUTED, lw=1))
    ax.text(1.5, -0.38, "3", ha="center", fontsize=11, color=nf.MUTED)
    ax.text(3.15, 2.0, "4", fontsize=11, color=nf.MUTED)
    ax.text(4.6, 2.6, t("길이 = √(3² + 4²)\n= √25 = 5", "length = √(3² + 4²)\n= √25 = 5"), fontsize=12, color=nf.INDIGO,
            fontweight="bold", ha="left", va="center")


@nf.figure("cosine-cases", size=(8.5, 3.4))
def cosine_cases(ax, t):
    titles = [("1", t("같은 방향", "same direction")), ("0", t("직각", "right angle")), ("−1", t("정반대", "opposite"))]
    for k, (cx, (val, name)) in enumerate(zip((17, 50, 83), titles)):
        nf.text(ax, cx, 31, f"cos θ = {val}", bold=True, fs=11.5, color=nf.GREEN if k == 0 else nf.INK)
        nf.note(ax, cx, 4.5, name, fs=10.5)
        ox, oy = cx - 8, 15
        if k == 0:
            nf.arrow(ax, (ox, oy), (ox + 16, oy + 16), color=nf.AMBER, lw=2.2, gap=0)
            nf.arrow(ax, (ox, oy), (ox + 8, oy + 8), color=nf.INDIGO, lw=3.2, gap=0)
        elif k == 1:
            nf.arrow(ax, (cx - 3, oy), (cx + 14, oy), color=nf.INDIGO, lw=2.2, gap=0)
            nf.arrow(ax, (cx - 3, oy), (cx - 3, oy + 14), color=nf.AMBER, lw=2.2, gap=0)
        else:
            nf.arrow(ax, (cx, oy + 4), (cx + 14, oy + 4), color=nf.INDIGO, lw=2.2, gap=0)
            nf.arrow(ax, (cx, oy + 4), (cx - 14, oy + 4), color=nf.AMBER, lw=2.2, gap=0)
    nf.note(ax, 17, 10, t("길이가 달라도 됩니다", "lengths may differ"), fs=9.5)


@nf.figure("alice-bob-carol", size=(8.5, 3.6))
def alice_bob_carol(ax, t):
    cos_ab, cos_ac = cosine(ALICE, BOB), cosine(ALICE, 2 * ALICE)
    a = nf.box(ax, 15, 18, 20, 9, "(7, 3, 1)", fc=nf.INDIGO_SOFT, fs=11.5, bold=True)
    nf.note(ax, 15, 26, t("앨리스", "Alice"))
    b = nf.box(ax, 78, 30, 20, 9, "(5, 6, 3)", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=11.5, bold=True)
    nf.note(ax, 78, 38, t("밥", "Bob"))
    c = nf.box(ax, 78, 8, 20, 9, "(14, 6, 2)", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=11.5, bold=True)
    nf.note(ax, 78, 16, t("캐롤 = 2 × 앨리스", "Carol = 2 × Alice"))
    nf.arrow(ax, a, b, f"cos = {cos_ab:.3f}\n" + t("꽤 비슷함", "quite similar"), color=nf.AMBER, lw=2, off=4.5, tc="#b26a00")
    nf.arrow(ax, a, c, f"cos = {cos_ac:.1f}\n" + t("방향이 똑같음", "exactly the same direction"), color=nf.GREEN, lw=2, off=-4.5)


# ---------------------------------------------------------------- section 5

@nf.figure("word-features", size=(8, 3.6))
def word_features(ax, t):
    feats = t(["왕족", "남성", "여성", "동물"], ["royal", "male", "female", "animal"])
    vals = [[f"{v:g}" if v else "0" for v in row] for row in WORDS.values()]

    def shade(i, j, v):
        x = float(v)
        return nf.AMBER_SOFT if x >= 0.7 else (nf.INDIGO_SOFT if x >= 0.25 else None)

    nf.text(ax, 30, 41.5, t("단어마다 특징 4개의 점수", "Each word gets 4 feature scores"), bold=True, fs=10.5)
    nf.grid(ax, 12, 34, vals, cell=9, cell_h=5.5, rows=list(WORDS), cols=feats, colors=shade, fs=10.5)
    nf.text(ax, 78, 31.25, t("king 한 줄이\n곧 단어 벡터", "the king row is\nthe word's vector"), fs=10.5)
    nf.arrow(ax, (66, 31.25), (51, 31.25), color=nf.AMBER, lw=2)
    nf.note(ax, 50, 3, t("주황 칸은 0.7 이상, 보라 칸은 0.3. 손으로 매긴 값입니다", "orange = 0.7 or more, purple = 0.3; the values were set by hand"))


@nf.figure("king-similarity", size=(7, 3), kind="plot")
def king_similarity(ax, t):
    names = ["man", "queen", "woman", "cat"]
    vals = [cosine(WORDS["king"], WORDS[n]) for n in names]
    cols = [nf.AMBER, nf.INDIGO, nf.INDIGO, nf.INDIGO]
    ax.barh(range(4)[::-1], vals, color=cols, height=0.6)
    for y, v in zip(range(4)[::-1], vals):
        ax.text(v + 0.015, y, f"{v:.3f}", va="center", fontsize=10.5)
    ax.set_yticks(range(4)[::-1])
    ax.set_yticklabels(names)
    ax.set_xlim(0, 1)
    nf.style(ax, t("king과의 코사인 유사도", "cosine similarity with king"))
    ax.text(0.8, 1.0, t("man이 queen보다 높은 것은\n'남성' 칸 때문입니다", "man beats queen because\nof the 'male' cell"), fontsize=9.5,
            color=nf.MUTED, ha="center", va="center")


@nf.figure("word-arithmetic", size=(8.5, 3.9))
def word_arithmetic(ax, t):
    target = np.array(WORDS["king"]) - np.array(WORDS["man"]) + np.array(WORDS["woman"])
    rows = [("king", WORDS["king"]), ("− man", WORDS["man"]), ("+ woman", WORDS["woman"]), ("=", target.round(2))]
    vals = [[f"{v:g}" for v in r] for _, r in rows]
    feats = t(["왕족", "남성", "여성", "동물"], ["royal", "male", "female", "animal"])
    nf.grid(ax, 16, 35, vals, cell=8, cell_h=6, rows=[n for n, _ in rows], cols=feats, fs=10.5,
            colors=lambda i, j, v: nf.GREEN_SOFT if i == 3 else (nf.RED_SOFT if (i == 1 and j == 1) else
                                                             (nf.BLUE_SOFT if (i == 2 and j == 2) else None)))
    nf.note(ax, 32, 6.5, t("'남성'은 빠지고 '여성'이 들어옵니다", "'male' is removed and 'female' is added"))
    near = sorted(WORDS, key=lambda w: -cosine(target, WORDS[w]))[:3]
    nf.text(ax, 76, 36, t("가장 가까운 단어", "closest words"), bold=True, fs=10.5)
    for k, w in enumerate(near):
        nf.box(ax, 76, 28 - k * 8.5, 22, 6.5, f"{w}  {cosine(target, WORDS[w]):.3f}",
               fc=nf.GREEN_SOFT if k == 0 else nf.WHITE, ec=nf.GREEN if k == 0 else nf.LINE, fs=10.5, bold=k == 0)
    nf.arrow(ax, (50, 17), (63.5, 17), color=nf.GREEN, lw=2)


# ---------------------------------------------------------------- section 6

@nf.figure("data-matrix", size=(8, 3.9))
def data_matrix(ax, t):
    rows = t(["0  앨리스", "1  밥", "2  학생 3"], ["0  Alice", "1  Bob", "2  student 3"])
    cols = t(["0 잠", "1 공부", "2 커피"], ["0 sleep", "1 study", "2 coffee"])
    hi = nf.AMBER_SOFT
    nf.grid(ax, 22, 34, DATA.tolist(), cell=10, cell_h=7, rows=rows, cols=cols, fs=12,
            colors=lambda i, j, v: hi if (i == 1 and j == 1) else (nf.INDIGO_SOFT if i == 1 else (nf.GREEN_SOFT if j == 1 else None)))
    nf.text(ax, 78, 41, "shape = (3, 3)", bold=True, fs=11.5)
    nf.note(ax, 78, 36.5, t("(행 3개, 열 3개)", "(3 rows, 3 columns)"))
    nf.note(ax, 78, 29.5, t("밥의 행", "Bob's row"), fs=9.5)
    nf.box(ax, 78, 24, 30, 6, "data[1] = [5 6 3]", fc=nf.INDIGO_SOFT, fs=10.5)
    nf.note(ax, 78, 17.5, t("공부 시간 열", "the study column"), fs=9.5)
    nf.box(ax, 78, 12, 30, 6, "data[:, 1] = [3 6 2]", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.note(ax, 30, 5, t("번호는 0부터 셉니다", "counting starts at 0"), fs=10)


# ---------------------------------------------------------------- section 7

@nf.figure("matrix-machine", size=(8.5, 3.8))
def matrix_machine(ax, t):
    nf.text(ax, 12, 36, t("점", "point"), bold=True)
    p = nf.box(ax, 12, 22, 14, 8, "(3, 4)", fc=nf.WHITE, fs=12, bold=True)
    m = nf.box(ax, 40, 22, 26, 16, "", fc=nf.INDIGO_SOFT)
    nf.text(ax, 40, 31.5, t("기계 M", "machine M"), bold=True, fs=10.5)
    nf.grid(ax, 33, 26, [[2, 0], [0, 1]], cell=7, cell_h=5, fs=11)
    r = nf.box(ax, 88, 22, 14, 8, "(6, 4)", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=12, bold=True)
    nf.text(ax, 88, 36, t("옮겨진 점", "moved point"), bold=True)
    nf.arrow(ax, p, m, color=nf.INK, lw=2)
    nf.arrow(ax, m, r, color=nf.INK, lw=2)
    nf.text(ax, 58, 14, t("새 x = 행 (2, 0) · (3, 4) = 2×3 + 0×4 = 6", "new x = row (2, 0) · (3, 4) = 2×3 + 0×4 = 6"), fs=10, ha="left")
    nf.text(ax, 58, 9, t("새 y = 행 (0, 1) · (3, 4) = 0×3 + 1×4 = 4", "new y = row (0, 1) · (3, 4) = 0×3 + 1×4 = 4"), fs=10, ha="left")
    nf.note(ax, 25, 5, t("행마다 내적을 합니다: 가로로 두 배 늘리기", "one dot product per row: stretch x by two"))


@nf.figure("matrix-columns", size=(8.5, 3.8), kind="plot", panels=("canvas", "plot"), widths=[1.6, 1.2])
def matrix_columns(axes, t):
    ax0, ax1 = axes
    h = nf.height(ax0)
    nf.text(ax0, 50, h / 2 + 22, t("돌리기 행렬", "rotate matrix"), bold=True)
    nf.grid(ax0, 14, h / 2 + 16, [["0", "−1"], ["1", "0"]], cell=18, cell_h=13, fs=16,
            colors={(0, 0): nf.AMBER_SOFT, (1, 0): nf.AMBER_SOFT, (0, 1): nf.BLUE_SOFT, (1, 1): nf.BLUE_SOFT})
    nf.note(ax0, 23, h / 2 - 16, t("첫째 열\n(0, 1)", "column 1\n(0, 1)"), color="#b26a00", fs=10)
    nf.note(ax0, 41, h / 2 - 16, t("둘째 열\n(−1, 0)", "column 2\n(−1, 0)"), color=nf.BLUE, fs=10)
    axes2d(ax1, (-1.8, 1.8), (-0.6, 1.8), t)
    arrow2d(ax1, (0, 0), (1, 0), nf.MUTED, ls="--")
    arrow2d(ax1, (0, 0), (0, 1), nf.AMBER)
    ax1.text(1.05, 0.08, "(1, 0)", color=nf.MUTED, fontsize=10.5)
    ax1.text(0.08, 1.1, "(1, 0) → (0, 1)", color="#b26a00", fontsize=10.5)
    arrow2d(ax1, (0, 0), (-1, 0), nf.BLUE)
    ax1.text(-1.7, -0.3, "(0, 1) → (−1, 0)", color=nf.BLUE, fontsize=10.5)
    ax1.plot([0], [0], "o", color=nf.INK, ms=4)


# ---------------------------------------------------------------- section 8

@nf.figure("order-paths", size=(7.5, 3.9), kind="plot")
def order_paths(ax, t):
    p = np.array([2.0, 2.0])
    r1, s1 = ROTATE @ p, STRETCH @ p                 # one machine only
    a_path = [p, r1, STRETCH @ r1]                   # rotate, then stretch
    b_path = [p, s1, ROTATE @ s1]                    # stretch, then rotate
    ax.set_xlim(-5, 5.8)
    ax.set_ylim(-0.5, 4.8)
    ax.set_aspect("equal")
    nf.style(ax, "x", "y")
    ax.plot(*p, "o", color=nf.INK, ms=7)
    ax.text(2.15, 2.3, t("출발 (2, 2)", "start (2, 2)"), fontsize=10, color=nf.INK)
    fmt = lambda v: "(" + ", ".join(f"{x:g}" for x in v) + ")"
    for path, colour, rad in [(a_path, nf.INDIGO, 0.0), (b_path, nf.AMBER, -0.25)]:
        arrow2d(ax, tuple(path[0]), tuple(path[1]), colour, lw=2)
        arrow2d(ax, tuple(path[1]), tuple(path[2]), colour, lw=2, rad=rad)
        ax.plot(*path[1], "o", color=colour, ms=5)
        ax.plot(*path[2], "o", color=colour, ms=9)
    ax.text(-2.0, 2.2, "(−2, 2)", fontsize=10, color=nf.INDIGO, ha="center")
    ax.text(4.1, 1.0, "(4, 1)", fontsize=10, color="#b26a00", va="center")
    ax.text(-4.1, 0.55, "(−4, 1)", fontsize=11, color=nf.INDIGO, fontweight="bold")
    ax.text(-1.0, 4.35, "(−1, 4)", fontsize=11, color="#b26a00", fontweight="bold", ha="center")
    ax.text(-4.8, 4.2, t("● 돌린 다음 늘리기", "● rotate, then stretch"), fontsize=10.5, color=nf.INDIGO)
    ax.text(-4.8, 3.6, t("● 늘린 다음 돌리기", "● stretch, then rotate"), fontsize=10.5, color="#b26a00")


@nf.figure("order-matrices", size=(8, 3.3))
def order_matrices(ax, t):
    rt = STRETCH @ ROTATE
    sr = ROTATE @ STRETCH
    nf.text(ax, 20, 30.5, "stretch @ rotate", bold=True, fs=10.5)
    nf.note(ax, 20, 26.5, t("먼저 돌리고 → 늘리기", "rotate first → stretch"))
    nf.grid(ax, 9, 22, [[f"{v:g}" for v in row] for row in rt], cell=11, cell_h=7, fs=12, colors=lambda i, j, v: nf.INDIGO_SOFT)
    nf.text(ax, 50, 14.5, "≠", fs=26, color=nf.RED, bold=True)
    nf.text(ax, 80, 30.5, "rotate @ stretch", bold=True, fs=10.5)
    nf.note(ax, 80, 26.5, t("먼저 늘리고 → 돌리기", "stretch first → rotate"))
    nf.grid(ax, 69, 22, [[f"{v:g}" for v in row] for row in sr], cell=11, cell_h=7, fs=12, colors=lambda i, j, v: nf.AMBER_SOFT)
    nf.note(ax, 50, 3, t("same machine? False: 일반적으로 AB ≠ BA", "same machine? False: in general AB ≠ BA"))


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8.5, 2.8))
def story_timeline(ax, t):
    ax.plot([6, 94], [17, 17], color=nf.MUTED, lw=2, zorder=1)
    items = [(14, t("1843", "1843"), t("브룸 다리: 사원수를\n찾아 식을 새김", "Broom Bridge: quaternions\nfound, formula carved"), nf.AMBER),
             (40, t("1880년대 중반", "mid-1880s"), t("깁스·헤비사이드가\n벡터 해석으로 다듬음", "Gibbs and Heaviside refine\nthe ideas into vector analysis"), nf.INDIGO),
             (66, t("1989", "1989"), t("해마다 그 길을\n함께 걷는 행사 시작", "an annual walk\nalong the route begins"), nf.BLUE),
             (88, t("오늘", "today"), t("이 장의 벡터,\n3차원 회전의 사원수", "this chapter's vectors;\nquaternions for 3D rotation"), nf.GREEN)]
    for x, year, text, c in items:
        nf.node(ax, x, 17, r=2.0, fc=c)
        nf.text(ax, x, 25, year, bold=True, fs=11)
        nf.note(ax, x, 8, text, fs=9.5, color=nf.INK)


nf.run(__file__)
