# Concept pictures for the notes of "Supervised learning I: regression and classification".
#   python3 content/supervised-1/media/figures.py              draw every picture (Korean and English)
#   python3 content/supervised-1/media/figures.py two-lines    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (line_by_hand.out, linear_regression.out, logistic_knn.out)
# or are computed here (fixed seeds).
import pathlib
import sys

import numpy as np
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

HOURS = np.array([1, 2, 3, 4, 5])
SCORE = np.array([52, 55, 61, 64, 68])
CLASS0, CLASS1 = nf.INDIGO, nf.AMBER           # the two classes keep their colours in every picture


# ---------------------------------------------------------------- section 0

@nf.figure("two-questions", size=(8, 3.3))
def two_questions(ax, t):
    nf.text(ax, 25, 35, t("숫자를 예측합니다: 회귀", "Predict a number: regression"), bold=True)
    a = nf.box(ax, 10, 20, 15, 9, t("공부 1시간 더", "1 more hour\nof study"), fc=nf.WHITE, fs=10)
    b = nf.box(ax, 40, 20, 17, 9, t("점수 + 몇 점?", "how many\nmore points?"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, a, b)
    nf.text(ax, 75, 35, t("범주를 예측합니다: 분류", "Predict a category: classification"), bold=True)
    c = nf.box(ax, 60, 20, 15, 9, t("이 종양", "this tumour"), fc=nf.WHITE, fs=10)
    d1 = nf.box(ax, 88, 25, 14, 7, t("양성", "benign"), fc=nf.INDIGO_SOFT, fs=10)
    d2 = nf.box(ax, 88, 15, 14, 7, t("악성", "malignant"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, c, d1)
    nf.arrow(ax, c, d2)
    nf.line(ax, (50, 6), (50, 31), color=nf.LINE, lw=1.2, dashed=True)
    nf.note(ax, 50, 3.5, t("둘 다 과거 사례에서 규칙을 배워 새 사례에 적용합니다",
                           "both learn a rule from past cases and apply it to a new case"))


@nf.figure("story-timeline", size=(9, 3.0))
def story_timeline(ax, t):
    def px(year):
        return 9 + (year - 1795) * 5.7
    nf.line(ax, (3, 16), (97, 16), color=nf.MUTED, lw=2)
    events = [
        (1795, t("1795년 무렵\n가우스: 이때부터\n써 왔다고 밝힘", "c. 1795\nGauss says he\nhas used it since"), "up", nf.MUTED),
        (1801.0, t("1801년 1월 1일\n피아치가 케레스를\n발견, 24번 관측", "1 Jan 1801\nPiazzi finds Ceres,\n24 observations"), "up", nf.RED),
        (1801.95, t("1801년 12월\n케레스를\n다시 찾음", "Dec 1801\nCeres found\nagain"), "down", nf.GREEN),
        (1805, t("1805년\n르장드르가\n방법을 출판", "1805\nLegendre\npublishes it"), "up", nf.INDIGO),
        (1809, t("1809년\n가우스가\n책에서 소개", "1809\nGauss describes\nit in a book"), "down", nf.INDIGO),
    ]
    for year, label, side, colour in events:
        x = px(year)
        nf.node(ax, x, 16, r=1.6, fc=colour)
        y = 27 if side == "up" else 6.5
        nf.text(ax, x, y, label, fs=9.5)


# ---------------------------------------------------------------- section 1

@nf.figure("two-lines", size=(8, 3.6), kind="plot", panels=("plot", "plot"))
def two_lines(axes, t):
    for ax, (b0, b1, name, mse) in zip(axes, [(50, 3, "A", 3.8), (45, 5, "B", 2.0)]):
        pred = b0 + b1 * HOURS
        xs = np.array([0.5, 5.5])
        ax.plot(xs, b0 + b1 * xs, color=nf.GREEN, lw=2)
        for x, y, p in zip(HOURS, SCORE, pred):
            ax.plot([x, x], [y, p], color=nf.RED, lw=2)
        ax.scatter(HOURS, SCORE, color=nf.INDIGO, s=40, zorder=3)
        ax.set_xlim(0.5, 5.5)
        ax.set_ylim(46, 74)
        nf.style(ax, t("공부 시간", "hours of study"), t("점수", "score") if name == "A" else None,
                 t(f"직선 {name}: {b0} + {b1} × 시간", f"line {name}: {b0} + {b1} × hours"))
        ax.text(5.35, 48, f"MSE = {mse}", ha="right", fontsize=11, fontweight="bold",
                    color=nf.GREEN if name == "B" else nf.RED)
    axes[1].text(0.7, 70.5, t("빨간 선분 = 오차", "red segment = error"), color=nf.RED, fontsize=10)


@nf.figure("mean-differences", size=(7.5, 3.8), kind="plot")
def mean_differences(ax, t):
    xs = np.array([0.5, 6.2])
    ax.plot(xs, 47.7 + 4.1 * xs, color=nf.GREEN, lw=2, label=t("최소제곱 직선", "least-squares line"))
    ax.axvline(3, color=nf.LINE, lw=1.2, ls="--")
    ax.axhline(60, color=nf.LINE, lw=1.2, ls="--")
    ax.scatter(HOURS, SCORE, color=nf.INDIGO, s=40, zorder=3)
    ax.scatter([3], [60], color=nf.AMBER, s=110, zorder=4, edgecolor=nf.INK)
    ax.scatter([6], [72.3], color=nf.GREEN, marker="*", s=170, zorder=4)
    ax.annotate(t("예측 72.3점\n(6시간)", "predicted 72.3\n(6 hours)"), xy=(6, 72.3), xytext=(5.0, 76.5),
                fontsize=10, color=nf.GREEN, ha="center", arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    ax.annotate(t("평균 (3, 60)", "means (3, 60)"), xy=(3, 60), xytext=(3.6, 53.5), fontsize=10,
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    # dx and dy of the first student
    ax.annotate("", xy=(1, 52), xytext=(3, 52), arrowprops=dict(arrowstyle="-|>", color=nf.RED, lw=1.8))
    ax.annotate("", xy=(1, 52), xytext=(1, 60), arrowprops=dict(arrowstyle="-|>", color=nf.BLUE, lw=1.8))
    ax.text(2, 50.6, "dx = −2", color=nf.RED, ha="center", fontsize=10)
    ax.text(1.12, 56, "dy = −8", color=nf.BLUE, ha="left", fontsize=10)
    ax.set_xlim(0.5, 6.4)
    ax.set_ylim(46, 80)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, t("공부 시간 x", "hours of study x"), t("점수 y", "score y"))


# ---------------------------------------------------------------- section 2

@nf.figure("weighted-sum", size=(8, 3.6))
def weighted_sum(ax, t):
    names = [("x0 = 1", "w0"), ("x1", "w1"), ("x2", "w2"), ("x d", "w d")]
    total = nf.node(ax, 68, 18, "Σ", r=6, fc=nf.AMBER, tc=nf.INK, fs=16)
    ys = [30, 21.5, 13, 4.5]
    labels = ["x0 = 1", "x1", "x2", "…, xd"]
    wl = ["w0", "w1", "w2", "…, wd"]
    for y, xl, w in zip(ys, labels, wl):
        b = nf.box(ax, 14, y, 18, 6.2, xl, fc=nf.WHITE, fs=10.5)
        nf.arrow(ax, b, total, "× " + w, tc="#b26a00", fs=10, pos=0.42, off=1.8, color=nf.MUTED)
    out = nf.box(ax, 91, 18, 15, 9, r"$\hat{y}$", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=13, bold=True)
    nf.arrow(ax, total, out, t("더하기", "add up"), color=nf.GREEN, lw=2, off=2.4)
    nf.note(ax, 14, 37.5, t("특징", "features"), fs=10)
    nf.note(ax, 50, 37.5, t("가중치(중요도)를 곱합니다", "multiply by weights (importance)"), fs=10)
    nf.note(ax, 91, 28, t("예측", "prediction"), fs=10)


@nf.figure("gradient-steps", size=(7, 3.4), kind="plot")
def gradient_steps(ax, t):
    steps = [0, 10, 50, 100, 500]
    mse = [29074.5, 4180.8, 3890.5, 3890.5, 3890.5]
    colours = [nf.RED, nf.AMBER, nf.GREEN, nf.GREEN, nf.GREEN]
    ax.bar(range(5), mse, color=colours, width=0.62)
    for i, v in enumerate(mse):
        ax.text(i, v + 600, f"{v:,.1f}", ha="center", fontsize=10)
    ax.set_xticks(range(5), [str(s) for s in steps])
    ax.set_ylim(0, 33500)
    ax.annotate(t("바닥에 도착: 더 변하지 않음", "reached the bottom: no more change"), xy=(3, 5400), xytext=(3.0, 15500),
                ha="center", fontsize=10, color=nf.GREEN, arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    nf.style(ax, t("걸음 수", "steps taken"), t("MSE (학습률 0.1)", "MSE (learning rate 0.1)"))


@nf.figure("r-squared", size=(7.5, 3.0), kind="plot")
def r_squared(ax, t):
    labels = [t("항상 평균을 예측\n(기준선)", "always predict the\naverage (baseline)"),
              t("BMI 하나", "BMI only"), t("특징 열 개 모두", "all 10 features")]
    vals = [4965, 4181, 3180]
    r2 = ["R² = 0", "R² = 0.16", "R² = 0.36"]
    cols = [nf.MUTED, nf.AMBER, nf.GREEN]
    ax.barh(range(3), vals, color=cols, height=0.6)
    for i, (v, r) in enumerate(zip(vals, r2)):
        ax.text(v + 80, i, f"{v}   {r}", va="center", fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(3), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 7100)
    nf.style(ax, t("테스트 MSE (작을수록 좋음)", "test MSE (smaller is better)"))


@nf.figure("curve-from-line", size=(7.5, 3.3), kind="plot", panels=("plot", "plot"))
def curve_from_line(axes, t):
    rng = np.random.default_rng(3)
    x = np.linspace(-3, 3, 30)
    y = 0.6 * x ** 2 + rng.normal(0, 0.5, x.size)
    grid_x = np.linspace(-3, 3, 100)
    for ax, deg, title in zip(axes, (1, 2), (t("특징 x 하나: 직선", "feature x only: a line"),
                                             t("특징 x와 x² : 곡선", "features x and x²: a curve"))):
        ax.scatter(x, y, color=nf.INDIGO, s=22, zorder=3)
        ax.plot(grid_x, np.polyval(np.polyfit(x, y, deg), grid_x), color=nf.GREEN, lw=2.2)
        ax.set_xticks([])
        ax.set_yticks([])
        nf.style(ax, "x", None, title, grid=False)
    axes[0].set_ylabel("y")


# ---------------------------------------------------------------- section 3

@nf.figure("penalty-shapes", size=(7.5, 3.4), kind="plot", panels=("plot", "plot"))
def penalty_shapes(axes, t):
    w = np.linspace(-3, 3, 200)
    for ax, y, colour, title in [(axes[0], w ** 2, nf.BLUE, t("릿지: 가중치의 제곱", "Ridge: weight squared")),
                                 (axes[1], np.abs(w), nf.RED, t("라쏘: 가중치의 절댓값", "Lasso: absolute weight"))]:
        ax.plot(w, y, color=colour, lw=2.4)
        ax.set_ylim(-0.3, 9.5)
        ax.set_xticks([-2, 0, 2])
        nf.style(ax, t("가중치 w", "weight w"), t("벌점", "penalty") if ax is axes[0] else None, title)
    axes[0].text(0, 6.2, t("큰 가중치일수록\n벌점이 급격히 늘어납니다", "the bigger the weight,\nthe faster the penalty grows"),
                 ha="center", va="center", fontsize=10)
    axes[1].text(0, 6.2, t("벌점이 가중치 크기에\n비례해서 늘어납니다", "the penalty grows in\nstep with the weight"),
                 ha="center", va="center", fontsize=10)


FEATURES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
PLAIN = [-2.1, -9.9, 28.9, 14.3, -26.5, 12.4, -0.4, 6.6, 34.5, 1.4]
RIDGE = [-1.7, -9.5, 28.4, 13.9, -7.4, -2.5, -8.8, 4.5, 26.1, 1.9]
LASSO = [-0.0, -1.4, 28.0, 8.4, -0.0, -0.0, -7.3, 0.0, 22.4, 0.0]


@nf.figure("weights-compared", size=(8.5, 3.9), kind="plot")
def weights_compared(ax, t):
    x = np.arange(10)
    for k, (vals, colour, name) in enumerate([(PLAIN, nf.MUTED, t("보통", "plain")), (RIDGE, nf.BLUE, t("릿지", "ridge")),
                                              (LASSO, nf.RED, t("라쏘", "lasso"))]):
        ax.bar(x + (k - 1) * 0.27, vals, width=0.26, color=colour, label=name)
    ax.axhline(0, color=nf.INK, lw=0.8)
    ax.set_xticks(x, FEATURES)
    ax.set_ylim(-31, 44)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=10)
    ax.annotate(t("s1, s2: 보통은 크고 서로 반대,\n라쏘는 둘 다 0", "s1, s2: big and opposite in plain,\nboth 0 in lasso"),
                xy=(4.45, -25), xytext=(7.0, -22), fontsize=10, ha="center", arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    nf.style(ax, None, t("가중치", "weight"))


# ---------------------------------------------------------------- section 4

@nf.figure("sigmoid-curve", size=(7, 3.5), kind="plot")
def sigmoid_curve(ax, t):
    z = np.linspace(-6, 6, 200)
    ax.plot(z, 1 / (1 + np.exp(-z)), color=nf.INDIGO, lw=2.4)
    zs = np.array([-4, -2, 0, 2, 4])
    ps = [0.018, 0.119, 0.500, 0.881, 0.982]
    ax.scatter(zs, ps, color=nf.AMBER, s=55, zorder=3, edgecolor=nf.INK)
    for zz, p in zip(zs, ps):
        if zz <= 0:
            ax.text(zz + 0.3, p - 0.08, f"{p:.3f}", fontsize=10, ha="left")
        else:
            ax.text(zz - 0.3, p + 0.05, f"{p:.3f}", fontsize=10, ha="right")
    ax.axhline(0.5, color=nf.LINE, ls="--", lw=1.2)
    ax.axvline(0, color=nf.LINE, ls="--", lw=1.2)
    ax.set_ylim(-0.08, 1.1)
    nf.style(ax, t("선형 점수 z", "linear score z"), t("확률 σ(z)", "probability σ(z)"))


@nf.figure("cross-entropy-curve", size=(7, 3.5), kind="plot")
def cross_entropy_curve(ax, t):
    p = np.linspace(0.04, 1, 200)
    ax.plot(p, -np.log(p), color=nf.INDIGO, lw=2.4)
    for pp, loss, colour, lx, ly, ha in [(0.9, 0.105, nf.GREEN, 0.9, 0.5, "center"), (0.6, 0.511, nf.AMBER, 0.6, 0.95, "center"),
                                         (0.1, 2.303, nf.RED, 0.14, 2.3, "left")]:
        ax.scatter([pp], [loss], color=colour, s=70, zorder=3, edgecolor=nf.INK)
        ax.text(lx, ly, f"p = {pp}: {loss}", fontsize=10.5, ha=ha, va="center")
    ax.set_ylim(-0.2, 3.4)
    ax.annotate(t("자신 있게 틀리면\n손실이 크게 늘어납니다", "confidently wrong:\nthe loss shoots up"), xy=(0.06, 2.75), xytext=(0.42, 2.7),
                fontsize=10, color=nf.RED, va="center", arrowprops=dict(arrowstyle="->", color=nf.RED))
    nf.style(ax, t("모델이 정답 클래스(1)에 준 확률 p", "probability p given to the true class (1)"), "−log(p)")


@nf.figure("straight-boundary", size=(7.5, 3.6), kind="plot")
def straight_boundary(ax, t):
    rng = np.random.default_rng(11)
    a = rng.normal([-1.2, -0.8], 0.75, (28, 2))
    b = rng.normal([1.2, 0.8], 0.75, (28, 2))
    xs = np.array([-3.5, 3.5])
    ax.fill_between(xs, -0.9 * xs + 0.0, 3.6, color=nf.AMBER_SOFT, zorder=0)
    ax.fill_between(xs, -3.6, -0.9 * xs + 0.0, color=nf.INDIGO_SOFT, zorder=0)
    ax.plot(xs, -0.9 * xs, color=nf.INK, lw=2.4)
    ax.scatter(a[:, 0], a[:, 1], color=CLASS0, s=26, zorder=3)
    ax.scatter(b[:, 0], b[:, 1], color=CLASS1, s=26, zorder=3, edgecolor=nf.INK, linewidth=0.4)
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.2, 3.2)
    ax.text(-3.3, -2.9, t("클래스 0 쪽: 확률 < 0.5", "class 0 side: probability < 0.5"), fontsize=10, color=nf.INDIGO)
    ax.text(3.3, 2.7, t("클래스 1 쪽: 확률 > 0.5", "class 1 side: probability > 0.5"), fontsize=10, ha="right", color="#b26a00")
    ax.annotate(t("결정 경계: w · x = 0\n(확률 0.5, 곧은 직선)", "decision boundary: w · x = 0\n(probability 0.5, a straight line)"),
                xy=(0.9, -0.81), xytext=(0.2, -2.5), fontsize=10, ha="center", arrowprops=dict(arrowstyle="->", color=nf.INK))
    ax.set_xticks([])
    ax.set_yticks([])
    nf.style(ax, t("특징 1", "feature 1"), t("특징 2", "feature 2"), grid=False)


# ---------------------------------------------------------------- section 5

@nf.figure("knn-vote", size=(8, 3.9))
def knn_vote(ax, t):
    def px(pos):
        return 8 + pos * 11.5
    nf.line(ax, (3, 24), (97, 24), color=nf.LINE, lw=2)
    train = [(1, 0, 3.2), (2, 0, 2.2), (4, 1, 0.2), (5, 1, 0.8), (7, 0, 2.8)]
    near = {4, 5, 2}
    for pos, cls, d in train:
        x = px(pos)
        if pos in near:
            nf.node(ax, x, 24, r=3.9, fc="none", ec=nf.RED, lw=1.8)
        nf.node(ax, x, 24, str(cls), r=2.7, fc=CLASS1 if cls else CLASS0, tc=nf.INK if cls else nf.WHITE, fs=10)
        nf.text(ax, x, 16.5, f"{pos}", fs=10, color=nf.MUTED)
        nf.text(ax, x, 11.5, f"{d}", fs=10, bold=pos in near, color=nf.RED if pos in near else nf.MUTED)
    nf.note(ax, 1.5, 16.5, t("위치", "position"), ha="left", fs=9.5)
    nf.note(ax, 1.5, 11.5, t("거리", "distance"), ha="left", fs=9.5)
    new = nf.node(ax, px(4.2), 39, "?", r=3.2, fc=nf.WHITE, ec=nf.RED, tc=nf.RED, lw=2)
    nf.line(ax, (px(4.2), 35.4), (px(4.2), 28.4), color=nf.RED, dashed=True, lw=1.3)
    nf.text(ax, px(4.2) + 5, 39, t("새 점: 위치 4.2", "new point at 4.2"), ha="left", fs=10.5, color=nf.RED)
    vote = nf.box(ax, 50, 3.8, 70, 5.4, t("k = 3: 가장 가까운 세 점의 클래스 1, 1, 0 → 다수결로 클래스 1",
                                        "k = 3: the three nearest have classes 1, 1, 0 → majority says class 1"),
                  fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.text(ax, 18, 39, t("빨간 고리 = 가장 가까운 3개", "red ring = 3 nearest"), ha="center", fs=10, color=nf.MUTED)


@nf.figure("k-and-accuracy", size=(7.5, 3.5), kind="plot")
def k_and_accuracy(ax, t):
    names = ["logistic", "k = 1", "k = 15", "k = 100"]
    train = [0.82, 1.00, 0.92, 0.84]
    test = [0.81, 0.87, 0.88, 0.80]
    x = np.arange(4)
    ax.bar(x - 0.19, train, width=0.36, color=nf.BLUE, label=t("학습 정확도", "train accuracy"))
    ax.bar(x + 0.19, test, width=0.36, color=nf.AMBER, label=t("테스트 정확도", "test accuracy"))
    for i in range(4):
        ax.text(i - 0.19, train[i] + 0.012, f"{train[i]:.2f}", ha="center", fontsize=9.5)
        ax.text(i + 0.19, test[i] + 0.012, f"{test[i]:.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(x, [t("로지스틱 회귀", "logistic reg."), "k-NN, k = 1", "k-NN, k = 15", "k-NN, k = 100"])
    ax.set_ylim(0, 1.32)
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=10)
    for xi, s, c in [(1, t("과적합", "overfits"), nf.RED), (2, t("적당함", "just right"), nf.GREEN),
                     (3, t("과소적합", "underfits"), nf.RED)]:
        ax.text(xi, 1.13, s, ha="center", fontsize=10, color=c, fontweight="bold")
    nf.style(ax, None, t("정확도", "accuracy"))


@nf.figure("scaling-matters", size=(8.5, 3.0), panels=("canvas", "plot"), widths=[1.15, 1])
def scaling_matters(axes, t):
    c, ax = axes
    nf.text(c, 50, 39, t("첫 표본의 두 측정값", "Two measurements of the first sample"), bold=True, fs=10.5)
    nf.text(c, 3, 31, t("평균 면적", "mean area"), ha="left", fs=10)
    c.add_patch(Rectangle((3, 24.5), 88, 3.4, color=nf.INDIGO))
    nf.text(c, 91, 31, "1001", ha="right", fs=10, color=nf.MUTED)
    nf.text(c, 3, 16, t("평균 매끄러움", "mean smoothness"), ha="left", fs=10)
    c.add_patch(Rectangle((3, 9.5), 0.5, 3.4, color=nf.AMBER))
    nf.text(c, 8, 11.2, "0.118", ha="left", fs=10, color=nf.MUTED)
    nf.note(c, 50, 2.5, t("막대 길이는 값에 비례하며, 0.118은 너무 짧아 가는 선으로 그렸습니다", "bar length follows the value (0.118: a thin tick)"), fs=9.5)
    vals = [0.916, 0.951, 0.958]
    cols = [nf.RED, nf.GREEN, nf.BLUE]
    ax.bar(range(3), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(3), [t("k-NN\n그대로", "k-NN\nraw"), t("k-NN\n표준화", "k-NN\nscaled"), t("로지스틱\n표준화", "logistic\nscaled")])
    ax.set_ylim(0, 1.12)
    nf.style(ax, None, t("테스트 정확도", "test accuracy"))


# ---------------------------------------------------------------- section 6

@nf.figure("three-shapes", size=(8.5, 3.4))
def three_shapes(ax, t):
    rng = np.random.default_rng(5)
    titles = [t("선형 회귀", "Linear regression"), t("로지스틱 회귀", "Logistic regression"), "k-NN"]
    subs = [t("평평한 모양", "a flat line"), t("곧은 경계", "a straight boundary"), t("어떤 모양이든", "any shape")]
    for k, (x0, title, sub) in enumerate(zip((17, 50, 83), titles, subs)):
        nf.text(ax, x0, 38, title, bold=True)
        nf.note(ax, x0, 4, sub, fs=10)
        ax.add_patch(Polygon([(x0 - 13, 9), (x0 + 13, 9), (x0 + 13, 33), (x0 - 13, 33)], closed=True, fc=nf.WHITE,
                             ec=nf.LINE, lw=1, zorder=1))
    # linear regression: points around a rising line
    px = np.linspace(8, 26, 9)
    py = 12 + (px - 8) * 1.0 + rng.normal(0, 1.6, 9)
    ax.plot([8, 26], [11, 30], color=nf.GREEN, lw=2.2, zorder=2)
    ax.scatter(px, py, color=nf.INDIGO, s=22, zorder=3)
    # logistic regression: two blobs, a straight line
    a = rng.normal([44, 15], 2.0, (9, 2))
    b = rng.normal([56, 27], 2.0, (9, 2))
    ax.plot([39, 61], [30, 12], color=nf.INK, lw=2.2, zorder=2)
    ax.scatter(a[:, 0], a[:, 1], color=CLASS0, s=22, zorder=3)
    ax.scatter(b[:, 0], b[:, 1], color=CLASS1, s=22, zorder=3, edgecolor=nf.INK, linewidth=0.4)
    # k-NN: a wiggly boundary around the same kind of points
    yy = np.linspace(10, 32, 80)
    xx = 83 + 3.5 * np.sin(yy / 2.6) + 0.1 * (yy - 21)
    ax.plot(xx, yy, color=nf.INK, lw=2.2, zorder=2)
    c0 = np.array([[74, 14], [77, 23], [79, 29], [75, 20], [80, 12], [73, 27]])
    c1 = np.array([[91, 12], [88, 19], [90, 27], [92, 21], [87, 30], [91, 31]])
    ax.scatter(c0[:, 0], c0[:, 1], color=CLASS0, s=22, zorder=3)
    ax.scatter(c1[:, 0], c1[:, 1], color=CLASS1, s=22, zorder=3, edgecolor=nf.INK, linewidth=0.4)


nf.run(__file__)
