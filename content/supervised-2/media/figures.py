# Concept pictures for the notes of "Supervised learning II: trees, ensembles, SVM".
#   python3 content/supervised-2/media/figures.py              draw every picture (Korean and English)
#   python3 content/supervised-2/media/figures.py wine-tree    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (decision_tree.out, ensembles_svm.out, svm_margin.out).
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

GREY = "#b8bcc8"
HOURS = [1, 2, 2, 3, 4, 5, 6, 7, 8, 9]                 # the ten students of decision_tree.py
PASSED = [5, 7, 8, 9]                                  # hours of the students who passed
THRESH = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]
WEIGHTED = [0.444, 0.343, 0.267, 0.160, 0.317, 0.171, 0.300, 0.400]
DEPTHS = ["1", "2", "3", "4", "6", "8", None]
TRAIN = [0.920, 0.957, 0.975, 0.987, 1.000, 1.000, 1.000]
TEST = [0.918, 0.895, 0.924, 0.936, 0.906, 0.906, 0.906]


# ---------------------------------------------------------------- section 0

@nf.figure("table-data", size=(8, 3.2))
def table_data(ax, t):
    nf.text(ax, 36, 37, t("표 데이터", "Table data"), bold=True)
    cols = t(["특징 1", "특징 2", "특징 3", "정답"], ["feature 1", "feature 2", "feature 3", "answer"])
    rows = t(["사례 1", "사례 2", "사례 3"], ["case 1", "case 2", "case 3"])
    nf.grid(ax, 15, 29, [["·"] * 4 for _ in range(3)], cell=10, cell_h=6, rows=rows, cols=cols, fs=10,
            colors=lambda i, j, v: nf.GREEN_SOFT if j == 3 else None)
    nf.note(ax, 36, 5.5, t("한 행 = 사례 하나, 한 열 = 측정값 하나", "one row = one case, one column = one measurement"))
    a = nf.box(ax, 82, 29, 32, 9, t("표 → 트리 계열 (이 장)", "tables → trees (this chapter)"), fc=nf.AMBER_SOFT,
               ec=nf.AMBER, fs=10.5)
    b = nf.box(ax, 82, 12, 32, 9, t("사진·글 → 신경망", "photos, text → neural nets"), fc=nf.GRAY_SOFT, ec=nf.LINE,
               fs=10.5)
    nf.note(ax, 82, 21, t("잘 맞는 모델", "the model that fits"))


@nf.figure("story-iris-tree", size=(8, 3.3))
def story_iris_tree(ax, t):
    q1 = nf.box(ax, 34, 35, 36, 8, t("꽃잎 너비 < 약 1 cm?", "petal width < about 1 cm?"), fc=nf.AMBER_SOFT, ec=nf.AMBER,
                fs=10.5)
    q2 = nf.box(ax, 62, 20, 36, 8, t("꽃잎 너비 < 약 1.8 cm?", "petal width < about 1.8 cm?"), fc=nf.AMBER_SOFT,
                ec=nf.AMBER, fs=10.5)
    l1 = nf.box(ax, 13, 19, 20, 8, t("세토사", "setosa"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    l2 = nf.box(ax, 44, 5.5, 22, 8, t("버시컬러", "versicolor"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    l3 = nf.box(ax, 80, 5.5, 22, 8, t("버지니카", "virginica"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, q1, l1, t("예", "yes"), off=2.4)
    nf.arrow(ax, q1, q2, t("아니오", "no"), off=2.4)
    nf.arrow(ax, q2, l2, t("예", "yes"), off=2.4)
    nf.arrow(ax, q2, l3, t("아니오", "no"), off=2.4)
    nf.note(ax, 85, 35, t("질문 두 개로\n150송이 중\n96퍼센트", "two questions:\n96 percent of\nthe 150 flowers"), fs=10)


# ---------------------------------------------------------------- section 1

@nf.figure("wine-tree", size=(8, 3.8))
def wine_tree(ax, t):
    q1 = nf.box(ax, 34, 41, 34, 8, "color_intensity ≤ 3.46?", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    l1 = nf.box(ax, 12, 22, 18, 8, t("품종 1", "class 1"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    q2 = nf.box(ax, 58, 23, 30, 8, "flavanoids ≤ 1.58?", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    l2 = nf.box(ax, 40, 6, 18, 8, t("품종 2", "class 2"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    l0 = nf.box(ax, 76, 6, 18, 8, t("품종 0", "class 0"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, q1, l1, t("예", "yes"), off=2.4)
    nf.arrow(ax, q1, q2, t("아니오", "no"), off=2.4)
    nf.arrow(ax, q2, l2, t("예", "yes"), off=2.4)
    nf.arrow(ax, q2, l0, t("아니오", "no"), off=2.4)
    nf.text(ax, 84, 41, t("시험 정확도", "test accuracy"), fs=10, color=nf.MUTED)
    nf.text(ax, 84, 35.5, "0.889", fs=14, bold=True, color=nf.GREEN)


@nf.figure("gini-curve", size=(7, 3.4), kind="plot")
def gini_curve(ax, t):
    ax.axhline(0.480, color=nf.MUTED, lw=1.3, linestyle="--")
    ax.text(8.45, 0.492, t("열 명 전체 0.480", "all ten students: 0.480"), ha="right", va="bottom", fontsize=10,
            color=nf.MUTED)
    ax.plot(THRESH, WEIGHTED, marker="o", ms=6, lw=2, color=nf.INDIGO)
    ax.plot([4.5], [0.160], marker="o", ms=10, color=nf.AMBER, zorder=5)
    ax.annotate(t("가장 작음: 0.160\n→ 이 질문이 뽑힙니다", "smallest: 0.160\n→ this question is chosen"), xy=(4.5, 0.160),
                xytext=(6.4, 0.075), fontsize=10, color=nf.INK, ha="center",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_ylim(0, 0.56)
    ax.set_xticks(THRESH)
    nf.style(ax, t("기준 t (공부 시간)", "threshold t (hours studied)"), t("가중 지니", "weighted Gini"))


@nf.figure("gini-split", size=(8.5, 3.9))
def gini_split(ax, t):
    def px(h):
        return 8 + h * 9
    nf.text(ax, px(4.5), 43.5, "t = 4.5", fs=10.5, bold=True, color="#b26a00")
    ax.plot([px(4.5)] * 2, [22, 41], color=nf.AMBER, lw=2, linestyle="--", zorder=1)
    ax.plot([px(0.4), px(9.6)], [29, 29], color=nf.LINE, lw=1.5, zorder=1)
    seen = {}
    for h in HOURS:
        k = seen.get(h, 0)
        seen[h] = k + 1
        passed = h in PASSED
        nf.node(ax, px(h), 29 + 6.3 * k, r=2.7, fc=nf.INDIGO if passed else GREY)
        if k == 0:
            nf.text(ax, px(h), 23.8, str(h), fs=9, color=nf.MUTED)
    nf.node(ax, 74, 43.5, r=1.8, fc=nf.INDIGO)
    nf.text(ax, 77, 43.5, t("합격", "passed"), fs=9.5, ha="left")
    nf.node(ax, 87, 43.5, r=1.8, fc=GREY)
    nf.text(ax, 90, 43.5, t("불합격", "failed"), fs=9.5, ha="left")
    nf.note(ax, 6, 23.8, t("시간", "hours"), fs=9, ha="right")
    nf.box(ax, 25, 14, 38, 10, t("왼쪽 5명: 모두 불합격\n지니 = 0", "left, 5 students: all failed\nGini = 0"),
           fc=nf.WHITE, fs=10)
    nf.box(ax, 73, 14, 46, 10, t("오른쪽 5명: 합격 4, 불합격 1\n1 − (0.8² + 0.2²) = 0.32",
                                 "right, 5 students: 4 passed, 1 failed\n1 − (0.8² + 0.2²) = 0.32"), fc=nf.WHITE, fs=10)
    nf.box(ax, 49, 4.2, 56, 6, "0.5 × 0 + 0.5 × 0.32 = 0.160", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11)


@nf.figure("depth-overfit", size=(7, 3.5), kind="plot")
def depth_overfit(ax, t):
    xs = list(range(7))
    ax.plot(xs, TRAIN, marker="o", ms=6, lw=2, color=nf.INDIGO, label=t("훈련 정확도", "train accuracy"))
    ax.plot(xs, TEST, marker="s", ms=6, lw=2, color=nf.AMBER, label=t("시험 정확도", "test accuracy"))
    ax.annotate(t("시험 최고 0.936 (깊이 4)", "best test 0.936 (depth 4)"), xy=(3, 0.936), xytext=(3.2, 0.885),
                fontsize=10, ha="center", arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("외우기 시작: 0.906", "starts memorising: 0.906"), xy=(6, 0.906), xytext=(5.0, 0.93),
                fontsize=10, ha="center", color=nf.INK, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_xticks(xs)
    ax.set_xticklabels([d if d else t("제한 없음", "no limit") for d in DEPTHS])
    ax.set_ylim(0.87, 1.015)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    nf.style(ax, t("트리의 깊이", "depth of the tree"), t("정확도", "accuracy"))


# ---------------------------------------------------------------- section 2

@nf.figure("three-voters", size=(8, 3.9))
def three_voters(ax, t):
    def vote(x, y, ok):
        nf.node(ax, x, y, "O" if ok else "X", r=3, fc=nf.GREEN if ok else nf.RED, fs=10)
    nf.text(ax, 20, 43, t("셋 모두 맞음", "all three right"), bold=True)
    for x in (11, 20, 29):
        vote(x, 33, True)
    nf.note(ax, 20, 24, "0.7 × 0.7 × 0.7 = 0.343", fs=10)
    nf.text(ax, 68, 43, t("정확히 둘이 맞음 (3가지)", "exactly two right (3 ways)"), bold=True)
    for y, wrong in zip((35, 28, 21), (2, 1, 0)):
        for k, x in enumerate((46, 54, 62)):
            vote(x, y, k != wrong)
        nf.text(ax, 85, y, "0.7 × 0.7 × 0.3 = 0.147", fs=9.5, color=nf.MUTED)
    nf.text(ax, 68, 13.5, "3 × 0.147 = 0.441", fs=10.5, bold=True)
    nf.box(ax, 50, 5, 70, 7, t("0.343 + 0.441 = 0.784  (한 명은 0.700)", "0.343 + 0.441 = 0.784  (one voter: 0.700)"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11)
    nf.note(ax, 20, 14, t("O 맞힘  X 틀림", "O right  X wrong"), fs=9.5)


@nf.figure("voters-curve", size=(6.5, 3.4), kind="plot")
def voters_curve(ax, t):
    ns = ["1", "3", "11", "101"]
    vals = [0.700, 0.784, 0.922, 1.000]
    ax.bar(ns, vals, color=[nf.GREY if False else GREY, nf.INDIGO, nf.INDIGO, nf.INDIGO], width=0.6, zorder=3)
    for k, v in enumerate(vals):
        ax.text(k, v + 0.02, f"{v:.3f}", ha="center", fontsize=10.5, color=nf.INK)
    ax.set_ylim(0, 1.15)
    nf.style(ax, t("투표자 수 (각자 70%, 서로 독립)", "number of voters (each 70% right, independent)"),
             t("다수결이 맞을 확률", "chance the majority is right"))


@nf.figure("bagging-vs-boosting", size=(9, 4.2))
def bagging_vs_boosting(ax, t):
    ax.plot([50, 50], [3, 41], color=nf.LINE, lw=1.2, linestyle="--")
    nf.text(ax, 25, 40, t("배깅·랜덤 포레스트: 따로", "Bagging, random forest: apart"), bold=True, fs=10.5)
    trees = [nf.box(ax, 11, y, 19, 6.5, t(f"트리 {k + 1}\n(표본 {k + 1})", f"tree {k + 1}\n(sample {k + 1})"),
                    fs=9.5) for k, y in enumerate((31, 22, 13))]
    vote = nf.box(ax, 38, 22, 15, 8, t("다수결", "vote"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    for tr in trees:
        nf.arrow(ax, tr, vote, color=nf.MUTED)
    nf.note(ax, 25, 4.5, t("각자 다른 데이터를 봅니다", "each tree sees different data"))
    nf.text(ax, 75, 40, t("그래디언트 부스팅: 이어서", "Gradient boosting: in turn"), bold=True, fs=10.5)
    bs = [nf.box(ax, x, 22, 11, 8, t(f"트리 {k + 1}", f"tree {k + 1}"), fs=10) for k, x in enumerate((58, 75, 92))]
    nf.arrow(ax, bs[0], bs[1], t("남은\n오차", "remaining\nerror"), color=nf.RED, tc=nf.RED, off=7.5, fs=9)
    nf.arrow(ax, bs[1], bs[2], t("남은\n오차", "remaining\nerror"), color=nf.RED, tc=nf.RED, off=7.5, fs=9)
    nf.note(ax, 75, 10, t("앞 트리의 오차를\n다음 트리가 고칩니다", "each tree fixes the errors\nof the ones before"))


# ---------------------------------------------------------------- section 3

@nf.figure("score-line", size=(8, 3.7))
def score_line(ax, t):
    def px(s):
        return 50 + s * 26
    ax.add_patch(Rectangle((px(-1), 8), px(1) - px(-1), 25, facecolor=nf.BLUE_SOFT, edgecolor="none", zorder=0))
    ax.plot([px(-1.6), px(1.6)], [8, 8], color=nf.INK, lw=1.4, zorder=1)
    for s in (-1, 0, 1):
        ax.plot([px(s)] * 2, [7, 9], color=nf.INK, lw=1.4)
    for s, lab in ((-1, "−1"), (0, "0"), (1, "+1")):
        nf.text(ax, px(s), 4.3, lab, fs=10)
    nf.note(ax, px(1.6), 4.3, "w · x + b", fs=9.5, ha="right")
    ax.plot([px(0)] * 2, [8, 31], color=nf.AMBER, lw=2, linestyle="--", zorder=1)
    nf.text(ax, px(0), 26, t("경계: 점수 0", "boundary: score 0"), fs=10, color="#b26a00", bg=nf.BLUE_SOFT)
    ax.plot([px(-1)] * 2, [8, 33], color=nf.BLUE, lw=1.4, linestyle="--", zorder=1)
    ax.plot([px(1)] * 2, [8, 33], color=nf.BLUE, lw=1.4, linestyle="--", zorder=1)
    nf.arrow(ax, (px(-1) + 0.5, 36), (px(1) - 0.5, 36), both=True, color=nf.BLUE, lw=1.6, gap=0)
    nf.text(ax, px(0), 39.8, t("길의 폭", "width of the street"), fs=10, color=nf.BLUE, bold=True)
    pts = [(-1.4, 17, "(1, 1)", -1, False), (-1.0, 17, "(2, 1)", -1, True), (-1.0, 25, "(1, 2)", -1, True),
           (1.0, 17, "(4, 4)", 1, True), (1.4, 17, "(5, 4)", 1, False), (1.4, 25, "(4, 5)", 1, False)]
    for s, y, lab, cls, sv in pts:
        nf.node(ax, px(s), y, r=2.4, fc=nf.AMBER if cls < 0 else nf.INDIGO)
        if sv:
            ax.add_patch(Circle((px(s), y), 3.6, facecolor="none", edgecolor=nf.INK, linewidth=1.6, zorder=3))
        if lab in ("(2, 1)", "(1, 2)"):
            nf.text(ax, px(s) + 5.5, y, lab, fs=9.5, color=nf.MUTED, ha="left")
        elif lab == "(4, 4)":
            nf.text(ax, px(s) - 5.5, y, lab, fs=9.5, color=nf.MUTED, ha="right")
        else:
            nf.text(ax, px(s), y - 6 if y == 17 else y + 5.6, lab, fs=9.5, color=nf.MUTED)
    nf.note(ax, 2, 33.5, t("동그라미 = 서포트 벡터", "circled = support vector"), fs=9.5, ha="left")
    nf.note(ax, 2, 28.5, t("주황 −1, 남색 +1", "orange −1, indigo +1"), fs=9.5, ha="left")


@nf.figure("street-width", size=(8, 3.5))
def street_width(ax, t):
    nf.text(ax, 18, 42, t("방법 1: w의 길이", "Way 1: the length of w"), bold=True, fs=10.5)
    ax.add_patch(Polygon([(7, 13), (29, 13), (29, 35)], closed=True, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO,
                         linewidth=1.6))
    nf.text(ax, 18, 9.8, "0.4", fs=10)
    nf.text(ax, 32.5, 24, "0.4", fs=10)
    nf.text(ax, 15.5, 27, "‖w‖ ≈ 0.566", fs=10, bold=True, rot=45, bg=nf.PAPER)
    nf.text(ax, 18, 4.5, "√(0.4² + 0.4²) ≈ 0.566", fs=10, color=nf.MUTED)
    nf.text(ax, 79, 42, t("방법 2: 두 점 사이의 거리", "Way 2: distance between two points"), bold=True, fs=10.5)
    ax.add_patch(Polygon([(67, 13), (91, 13), (91, 35)], closed=True, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER,
                         linewidth=1.6))
    nf.node(ax, 67, 13, r=1.2, fc=nf.INK)
    nf.node(ax, 91, 35, r=1.2, fc=nf.INK)
    nf.text(ax, 67, 17.5, "(1.5, 1.5)", fs=9.5)
    nf.text(ax, 88.5, 38, "(4, 4)", fs=9.5)
    nf.text(ax, 79, 9.8, "2.5", fs=10)
    nf.text(ax, 94.5, 24, "2.5", fs=10)
    nf.text(ax, 76, 27, "3.536", fs=10, bold=True, rot=40, bg=nf.PAPER)
    nf.text(ax, 79, 4.5, "√(2.5² + 2.5²) ≈ 3.536", fs=10, color=nf.MUTED)
    mid = nf.box(ax, 48, 24, 20, 12, "2 ÷ 0.566\n≈ 3.536", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    nf.note(ax, 48, 33, t("길의 폭", "street width"), fs=10)
    nf.note(ax, 48, 13, t("두 방법의 값이\n같습니다", "both ways give\nthe same value"), fs=9.5)


@nf.figure("kernel-lift", size=(8.5, 3.9))
def kernel_lift(ax, t):
    xs = [-3, -2, -1, 0, 1, 2, 3]
    inner = {-1, 0, 1}
    nf.text(ax, 22, 44, t("x만 보면", "x alone"), bold=True)
    for x in xs:
        px = 22 + x * 5.6
        nf.node(ax, px, 20, r=2.3, fc=nf.INDIGO if x in inner else nf.AMBER)
        nf.text(ax, px, 14.3, str(x).replace("-", "−"), fs=9.5, color=nf.MUTED)
    ax.plot([2, 42], [20, 20], color=nf.LINE, lw=1.5, zorder=1)
    nf.note(ax, 22, 31, t("어느 한 점에서 잘라도\n최고 정확도 0.714", "any single cut on the line:\nbest accuracy 0.714"), fs=10)
    nf.arrow(ax, (44, 22), (54, 22), "x²", color=nf.INDIGO, lw=2.2, off=2.8, tc=nf.INDIGO, fs=11)
    nf.text(ax, 78, 44, t("x² 열을 더하면", "add the x² column"), bold=True)
    sx = lambda x: 78 + x * 5.6                      # noqa: E731
    sy = lambda v: 8 + v * 2.55                      # noqa: E731
    curve = np.linspace(-3, 3, 60)
    ax.plot([sx(c) for c in curve], [sy(c * c) for c in curve], color=nf.LINE, lw=1.4, linestyle="--", zorder=1)
    ax.plot([sx(-3.4), sx(3.4)], [sy(2), sy(2)], color=nf.GREEN, lw=2.2, zorder=2)
    nf.text(ax, 63, sy(2) - 3, "x² < 2", fs=10, bold=True, color=nf.GREEN)
    for x in xs:
        nf.node(ax, sx(x), sy(x * x), r=2.1, fc=nf.INDIGO if x in inner else nf.AMBER)
    nf.note(ax, 78, 2.5, t("수평선 하나로 정확도 1.000", "one horizontal line: accuracy 1.000"), fs=10)
    nf.text(ax, 52.5, sy(9), "x²", fs=10, color=nf.MUTED)
    nf.text(ax, 52.5, sy(0), "0", fs=10, color=nf.MUTED)


# ---------------------------------------------------------------- section 4

@nf.figure("cv-folds", size=(8, 3.5))
def cv_folds(ax, t):
    test = t("시험", "test")
    learn = t("학습", "train")
    vals = [[test if i == j else learn for j in range(5)] for i in range(5)]
    nf.grid(ax, 20, 33, vals, cell=11, cell_h=5.4, fs=9.5,
            rows=t([f"{k}회" for k in range(1, 6)], [f"round {k}" for k in range(1, 6)]),
            cols=t([f"조각 {k}" for k in range(1, 6)], [f"piece {k}" for k in range(1, 6)]),
            colors=lambda i, j, v: nf.AMBER_SOFT if i == j else nf.INDIGO_SOFT)
    res = nf.box(ax, 89, 20, 18, 14, t("5개 점수의\n평균", "mean of\nthe 5 scores"), fc=nf.GREEN_SOFT, ec=nf.GREEN,
                 bold=True, fs=10)
    nf.arrow(ax, (77, 20), res, color=nf.GREEN, lw=2)
    nf.note(ax, 48, 3.2, t("시험하는 조각을 돌려 가며 5번", "the test piece moves each round: 5 rounds"), fs=9.5)


@nf.figure("model-compare", size=(8, 3.6), kind="plot")
def model_compare(ax, t):
    names = t(["결정 트리", "랜덤 포레스트", "그래디언트 부스팅", "SVM, 선형", "SVM, RBF"],
              ["decision tree", "random forest", "gradient boosting", "SVM, linear", "SVM, RBF"])
    moons = [0.857, 0.878, 0.868, 0.848, 0.900]
    cancer = [0.917, 0.960, 0.963, 0.972, 0.974]
    ys = np.arange(5)[::-1]
    ax.scatter(moons, ys, s=70, color=nf.AMBER, zorder=3, label=t("moons (휘어진 경계)", "moons (curved boundary)"))
    ax.scatter(cancer, ys, s=70, color=nf.INDIGO, zorder=3, label="breast cancer")
    for v, y in zip(moons, ys):
        ax.text(v, y + 0.28, f"{v:.3f}", ha="center", fontsize=9, color=nf.INK)
    for v, y in zip(cancer, ys):
        ax.text(v, y + 0.28, f"{v:.3f}", ha="center", fontsize=9, color=nf.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlim(0.83, 0.99)
    ax.set_ylim(-0.6, 5.9)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2, bbox_to_anchor=(0.0, 1.0))
    nf.style(ax, t("5겹 교차검증 평균 정확도", "mean accuracy over 5-fold cross-validation"))


nf.run(__file__)
