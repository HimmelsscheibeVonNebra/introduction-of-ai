# Concept pictures for the notes of "Model evaluation and experiment design".
#   python3 content/evaluation/media/figures.py              draw every picture (Korean and English)
#   python3 content/evaluation/media/figures.py confusion-matrix    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (metrics_imbalance.out, leakage_cv.out) or are computed here.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the 20-patient example (metrics_imbalance.out)
TP, FN, FP, TN = 3, 2, 1, 14
# the threshold sweep of the plain logistic regression (metrics_imbalance.out)
THRESHOLDS = ["0.5", "0.3", "0.2", "0.1", "0.05"]
PRECISION = [0.884, 0.785, 0.682, 0.500, 0.347]
RECALL = [0.633, 0.700, 0.733, 0.825, 0.875]
FALSE_ALARMS = [10, 23, 41, 99, 198]
MISSES = [44, 36, 32, 21, 15]
MISS_COST, ALARM_COST = 50, 1
# the three models on the 6,000 test cases (metrics_imbalance.out)
MODELS = [("always 'no'", 0.980, 0.000, 0.000), ("logistic regression", 0.991, 0.884, 0.633),
          ("class-weighted", 0.931, 0.214, 0.917)]


# ---------------------------------------------------------------- section 0

@nf.figure("accuracy-trap", size=(8, 3.6))
def accuracy_trap(ax, t):
    cell, x0, y0 = 3.0, 6, 36
    sick = {(2, 7), (6, 2)}                                   # two ill students among 100
    nf.text(ax, x0 + 5 * cell, 40.5, t("학생 100명", "100 students"), bold=True)
    nf.grid(ax, x0, y0, [[""] * 10 for _ in range(10)], cell=cell,
            colors=lambda i, j, v: nf.RED if (i, j) in sick else nf.GRAY_SOFT)
    nf.note(ax, x0 + 5 * cell, 3.3, t("회색 98명은 건강, 빨강 2명은 아픔", "98 grey are healthy, 2 red are ill"))
    nf.person(ax, 47, 24, s=9, color=nf.INDIGO, label=t("의사", "doctor"))
    nf.bubble(ax, 74, 35, 40, 8, t("누구든 \"건강합니다\"", "to everyone: \"healthy\""), tail="left")
    nf.box(ax, 62, 10, 26, 12, t("맞힌 학생\n98 / 100 = 98%", "correct\n98 / 100 = 98%"), fc=nf.GREEN_SOFT,
           ec=nf.GREEN, bold=True)
    nf.box(ax, 89, 10, 16, 12, t("찾은 환자\n0 / 2명", "ill found\n0 of 2"), fc=nf.RED_SOFT, ec=nf.RED, bold=True)


@nf.figure("two-ways-wrong", size=(8, 3.3))
def two_ways_wrong(ax, t):
    # 1. measuring the wrong thing
    nf.text(ax, 15, 37, t("엉뚱한 것을 잼", "Measuring the wrong thing"), bold=True)
    nf.box(ax, 15, 24, 22, 9, t("정확도 0.980", "accuracy 0.980"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.box(ax, 15, 11, 22, 9, t("재현율 0.000", "recall 0.000"), fc=nf.RED_SOFT, ec=nf.RED)
    nf.note(ax, 15, 3.5, t("\"항상 아니오\" 모델", "the \"always no\" model"))
    # 2. contaminated measurement
    nf.text(ax, 46, 37, t("측정이 오염됨", "A contaminated test"), bold=True)
    test = nf.box(ax, 37, 20, 14, 9, t("시험 정보", "test info"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    train = nf.box(ax, 56, 20, 14, 9, t("학습", "training"), fc=nf.INDIGO_SOFT)
    nf.arrow(ax, test, train, color=nf.RED, dashed=True, lw=2)
    nf.note(ax, 46, 3.5, t("시험 데이터의 정보가 학습에 샘", "test data leaks into training"))
    # 3. luck
    nf.text(ax, 83, 37, t("운에 흔들림", "Luck moves scores"), bold=True)
    a = nf.box(ax, 75, 20, 12, 9, t("모델 A", "model A"), fc=nf.WHITE)
    b = nf.box(ax, 92, 20, 12, 9, t("모델 B", "model B"), fc=nf.WHITE)
    nf.arrow(ax, a, b, "?", both=True, color=nf.RED, lw=2, fs=14, off=2.4)
    nf.note(ax, 83, 3.5, t("차이는 진짜일까, 운일까?", "a real gap, or luck?"))


# ---------------------------------------------------------------- section 1

@nf.figure("confusion-matrix", size=(8, 4.1))
def confusion_matrix(ax, t):
    x0, y0, cw, ch = 29, 38, 21, 12
    vals = [[f"TP {TP}", f"FN {FN}"], [f"FP {FP}", f"TN {TN}"]]
    good = {(0, 0), (1, 1)}
    c = nf.grid(ax, x0, y0, vals, cell=cw, cell_h=ch, fs=14, bold={(0, 0), (0, 1), (1, 0), (1, 1)},
                colors=lambda i, j, v: nf.GREEN_SOFT if (i, j) in good else nf.RED_SOFT,
                rows=[t("실제 양성\n(아픈 5명)", "actually ill\n(5 patients)"),
                      t("실제 음성\n(건강한 15명)", "actually healthy\n(15 patients)")],
                cols=[t("\"아픔\" 예측", "says \"ill\""), t("\"건강\" 예측", "says \"healthy\"")])
    miss = nf.box(ax, 87, 32, 22, 11, t("FN = 놓침\n아픈데 건강이라고", "FN = a miss\nill, called healthy"),
                  fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    alarm = nf.box(ax, x0 + cw / 2, 6.5, 24, 9, t("FP = 오경보\n건강한데 아픔이라고", "FP = a false alarm\nhealthy, called ill"),
                   fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, miss, (x0 + 2 * cw + 0.3, c[0][1][1]), color=nf.RED)
    nf.arrow(ax, alarm, (c[1][0][0], y0 - 2 * ch - 0.3), color=nf.RED)
    nf.note(ax, 78, 6.5, t("초록 = 맞힘, 빨강 = 틀림\n(환자 20명)", "green = right, red = wrong\n(20 patients)"), fs=9.5)


@nf.figure("metrics-by-hand", size=(8, 3.9))
def metrics_by_hand(ax, t):
    vals = [[f"TP {TP}", f"FN {FN}"], [f"FP {FP}", f"TN {TN}"]]
    specs = [
        (t("정확도", "accuracy"), {(0, 0), (1, 1)}, "(3 + 14) / 20", "0.850"),
        (t("정밀도", "precision"), {(0, 0), (1, 0)}, "3 / (3 + 1)", "0.750"),
        (t("재현율", "recall"), {(0, 0), (0, 1)}, "3 / (3 + 2)", "0.600"),
    ]
    for k, (name, hot, calc, res) in enumerate(specs):
        x0 = 6 + k * 32.5
        nf.text(ax, x0 + 10, 44, name, bold=True)
        nf.grid(ax, x0, 39, vals, cell=10, cell_h=8, fs=11, colors=lambda i, j, v, hot=hot: nf.AMBER_SOFT if (i, j) in hot else None)
        nf.text(ax, x0 + 10, 17, calc, fs=12)
        nf.box(ax, x0 + 10, 8, 16, 7, res, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)


@nf.figure("f1-harsh", size=(7, 3.4), kind="plot")
def f1_harsh(ax, t):
    p = 0.75
    r = np.linspace(0.02, 1, 100)
    f1 = 2 * p * r / (p + r)
    ax.plot(r, (p + r) / 2, color=nf.MUTED, lw=2, linestyle="--", label=t("단순 평균", "plain average"))
    ax.plot(r, f1, color=nf.INDIGO, lw=2.5, label="F1")
    ax.plot([0.6], [2 * p * 0.6 / (p + 0.6)], "o", color=nf.AMBER, ms=9, zorder=5)
    ax.annotate(t("재현율 0.6 → F1 0.667", "recall 0.6 -> F1 0.667"), xy=(0.6, 0.667), xytext=(0.5, 0.2),
                ha="center", fontsize=10, color=nf.INK, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, t("재현율 (정밀도는 0.75로 고정)", "recall (precision fixed at 0.75)"), t("점수", "score"))


@nf.figure("accuracy-paradox", size=(8, 3.7), kind="plot")
def accuracy_paradox(ax, t):
    names = t(["항상 \"아니오\"", "로지스틱 회귀 (0.5)", "클래스 가중치 (0.5)"],
              ["always \"no\"", "logistic regression (0.5)", "class-weighted (0.5)"])
    metrics = [(t("정확도", "accuracy"), nf.INDIGO, 1), (t("정밀도", "precision"), nf.BLUE, 2),
               (t("재현율", "recall"), nf.AMBER, 3)]
    for m, (label, colour, idx) in enumerate(metrics):
        xs = np.arange(3) + (m - 1) * 0.26
        ys = [row[idx] for row in MODELS]
        ax.bar(xs, ys, width=0.25, color=colour, label=label, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.02, f"{y:.3f}", ha="center", fontsize=9, color=nf.INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=10)
    nf.style(ax, None, t("값", "value"))


# ---------------------------------------------------------------- section 2

@nf.figure("threshold-tradeoff", size=(8, 3.6), kind="plot")
def threshold_tradeoff(ax, t):
    xs = range(5)
    ax.plot(xs, PRECISION, marker="o", lw=2.5, color=nf.BLUE, label=t("정밀도", "precision"))
    ax.plot(xs, RECALL, marker="o", lw=2.5, color=nf.AMBER, label=t("재현율", "recall"))
    for x, p, r in zip(xs, PRECISION, RECALL):
        up = p > r                                   # the higher curve gets its label above, the lower one below
        ax.text(x, p + (0.04 if up else -0.08), f"{p:.3f}", ha="center", fontsize=9, color=nf.BLUE)
        ax.text(x, r + (-0.08 if up else 0.04), f"{r:.3f}", ha="center", fontsize=9, color=nf.INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(THRESHOLDS)
    ax.set_ylim(0.2, 1.05)
    ax.legend(frameon=False, loc="center right", fontsize=10)
    nf.style(ax, t("임곗값 (왼쪽이 높고, 오른쪽으로 갈수록 낮음)", "threshold (high on the left, lower to the right)"),
             t("값", "value"))


@nf.figure("auc-pairs", size=(8, 3.9))
def auc_pairs(ax, t):
    sick, healthy = [0.9, 0.8, 0.4], [0.7, 0.3, 0.2, 0.1]
    nf.text(ax, 50, 45.5, t("환자 7명의 점수", "Scores of 7 patients"), bold=True)
    nf.line(ax, (8, 38), (92, 38), color=nf.MUTED, lw=1.5)
    for s in sick:
        nf.node(ax, 8 + 84 * s, 38, r=2.0, fc=nf.AMBER)
        nf.text(ax, 8 + 84 * s, 43, f"{s}", fs=10)
    for s in healthy:
        nf.node(ax, 8 + 84 * s, 38, r=2.0, fc=nf.INDIGO)
        nf.text(ax, 8 + 84 * s, 33.5, f"{s}", fs=10)
    nf.node(ax, 8, 15.5, r=1.6, fc=nf.AMBER)
    nf.text(ax, 11, 15.5, t("아픈 환자", "ill patient"), ha="left", fs=10)
    nf.node(ax, 8, 10.5, r=1.6, fc=nf.INDIGO)
    nf.text(ax, 11, 10.5, t("건강한 환자", "healthy patient"), ha="left", fs=10)
    win = lambda i, j, v: nf.RED_SOFT if v == t("짐", "lose") else nf.GREEN_SOFT  # noqa: E731
    w, l = t("이김", "win"), t("짐", "lose")
    rows = [[w, w, w, w], [w, w, w, w], [l, w, w, w]]
    nf.grid(ax, 33, 25, rows, cell=11, cell_h=6, fs=10, colors=win,
            rows=[t("아픈 0.9", "ill 0.9"), t("아픈 0.8", "ill 0.8"), t("아픈 0.4", "ill 0.4")],
            cols=[t("건강 0.7", "healthy 0.7"), "0.3", "0.2", "0.1"])
    nf.box(ax, 88, 16, 20, 11, t("이긴 짝 11\n전체 12\nAUC = 0.917", "pairs won 11\nof 12\nAUC = 0.917"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)


@nf.figure("cost-by-threshold", size=(7.5, 3.5), kind="plot")
def cost_by_threshold(ax, t):
    costs = [MISS_COST * m + ALARM_COST * f for m, f in zip(MISSES, FALSE_ALARMS)] + [935]   # 0.04 is from the notes
    labels = THRESHOLDS + ["0.04"]
    colours = [nf.INDIGO] * 5 + [nf.GREEN]
    ax.bar(range(6), costs, color=colours, zorder=3)
    for x, c in zip(range(6), costs):
        ax.text(x, c + 40, str(c), ha="center", fontsize=10, color=nf.INK)
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 2550)
    ax.text(2.5, 2300, t("놓침 1개 = 50, 오경보 1개 = 1", "one miss = 50, one false alarm = 1"), ha="center",
            fontsize=10, color=nf.MUTED)
    nf.style(ax, t("임곗값", "threshold"), t("총비용", "total cost"))


# ---------------------------------------------------------------- section 3

@nf.figure("kfold-rounds", size=(8, 3.8))
def kfold_rounds(ax, t):
    cell, ch, x0, y0 = 7, 5.4, 18, 39
    tests = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    vals = [[str(j) for j in range(10)] for _ in range(5)]
    nf.grid(ax, x0, y0, vals, cell=cell, cell_h=ch, fs=10,
            colors=lambda i, j, v: nf.AMBER if j in tests[i] else nf.INDIGO_SOFT,
            rows=[t(f"{i + 1}회", f"round {i + 1}") for i in range(5)], cols=[t("항목", "item")] + [""] * 9)
    nf.box(ax, 30, 6.5, 16, 5, t("학습", "train"), fc=nf.INDIGO_SOFT, fs=10)
    nf.box(ax, 50, 6.5, 16, 5, t("시험", "test"), fc=nf.AMBER, ec=nf.AMBER, fs=10)
    nf.note(ax, 75, 6.5, t("5번의 점수를 평균", "average the 5 scores"), fs=10)


@nf.figure("stratified-split", size=(8, 2.9))
def stratified_split(ax, t):
    def piece(x, y, kinds):
        for k, kind in enumerate(kinds):
            pos = kind == "+"
            nf.box(ax, x + k * 5.8, y, 5.0, 6, "+" if pos else "−", fc=nf.AMBER if pos else nf.WHITE,
                   ec=nf.AMBER if pos else nf.LINE, fs=11, bold=pos, square=True)
    nf.text(ax, 50, 33, t("양성이 2개뿐인 항목 10개를 2조각으로", "10 items, only 2 positive, cut into 2 pieces"), bold=True)
    rows = [(t("평범한 분할", "plain split"), 21, ["+", "+", "−", "−", "−"], ["−"] * 5, "[2, 0]", nf.RED),
            (t("층화 분할", "stratified split"), 8, ["+", "−", "−", "−", "−"], ["+", "−", "−", "−", "−"], "[1, 1]",
             nf.GREEN)]
    for name, y, a, b, res, col in rows:
        nf.text(ax, 3, y, name, bold=True, ha="left", fs=10)
        piece(28, y, a)
        piece(59, y, b)
        nf.text(ax, 93.5, y, res, fs=12, bold=True, color=col)
    nf.note(ax, 90, 30, t("조각별 양성 수", "positives per piece"), fs=9)


# ---------------------------------------------------------------- section 4

@nf.figure("leakage-order", size=(8, 4.3))
def leakage_order(ax, t):
    nf.text(ax, 50, 51.5, t("샘플 100개 · 무작위 특징 5000개 · 무작위 레이블", "100 samples · 5000 random features · random labels"),
            color=nf.MUTED, fs=10)
    rows = [
        (37, t("누수: 먼저 고르고 나눔", "Leak: select first, split after"), nf.RED, nf.RED_SOFT,
         [t("전체 데이터에서\n특징 20개 고름", "pick 20 features\nfrom ALL data"), t("5겹으로 나눔", "split into\n5 folds"),
          t("겹마다 학습과\n시험", "train and test\nper fold")], "0.85 ± 0.10"),
        (12, t("정직: 나누고 안에서 고름", "Honest: split first, select inside"), nf.GREEN, nf.GREEN_SOFT,
         [t("5겹으로 나눔", "split into\n5 folds"), t("훈련 조각만 보고\n특징 고름", "pick features\nfrom train part only"),
          t("시험 조각으로\n점수", "score on the\ntest part")], "0.48 ± 0.11"),
    ]
    for y, title, col, soft, steps, res in rows:
        nf.text(ax, 5, y + 10, title, ha="left", bold=True, color=col)
        prev = None
        for k, s in enumerate(steps):
            b = nf.box(ax, 14 + k * 27, y, 22, 11, s, fc=nf.WHITE, ec=col if k == 0 and col == nf.RED else nf.INDIGO,
                       fs=10)
            if prev:
                nf.arrow(ax, prev, b)
            prev = b
        r = nf.box(ax, 90, y, 16, 11, res, fc=soft, ec=col, bold=True, fs=10.5)
        nf.arrow(ax, prev, r)


@nf.figure("leakage-scores", size=(7, 3.4), kind="plot")
def leakage_scores(ax, t):
    ax.bar([0, 1], [0.85, 0.48], yerr=[0.10, 0.11], color=[nf.RED, nf.GREEN], width=0.5, zorder=3,
           error_kw=dict(ecolor=nf.INK, capsize=6, lw=1.6))
    ax.axhline(0.5, color=nf.MUTED, linestyle="--", lw=1.6, zorder=2)
    ax.text(1.42, 0.52, t("찍기 = 0.5", "guessing = 0.5"), ha="right", va="bottom", fontsize=10, color=nf.MUTED)
    ax.text(0, 0.2, "0.85", ha="center", fontsize=12, color=nf.WHITE, fontweight="bold")
    ax.text(1, 0.2, "0.48", ha="center", fontsize=12, color=nf.WHITE, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(t(["누수 (먼저 고름)", "정직 (겹 안에서 고름)"], ["leak (select first)", "honest (select inside)"]))
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.05)
    nf.style(ax, None, t("교차검증 정확도", "cross-validation accuracy"))


@nf.figure("time-split", size=(8, 3.3))
def time_split(ax, t):
    cell, step, x0 = 5.2, 5.7, 29
    nf.text(ax, 50, 38, t("시간 순서가 있는 데이터 12칸", "12 time steps, oldest to newest"), bold=True)
    random_test = {1, 4, 6, 10}
    rows = [(27, t("무작위로 나눔", "random split"), lambda j: j in random_test, nf.RED),
            (11, t("시간 순서로 나눔", "split by time"), lambda j: j >= 9, nf.GREEN)]
    for y, name, is_test, col in rows:
        nf.text(ax, 3, y, name, ha="left", bold=True, color=col, fs=10)
        for j in range(12):
            tst = is_test(j)
            nf.box(ax, x0 + j * step, y, cell, 6, "", fc=nf.AMBER if tst else nf.INDIGO_SOFT,
                   ec=nf.AMBER if tst else nf.INDIGO, square=True)
    nf.arrow(ax, (x0 - cell / 2, 19), (x0 + 11 * step + cell / 2, 19), t("시간", "time"), color=nf.MUTED, off=2.0)
    nf.box(ax, 30, 3.3, 5.2, 3.4, "", fc=nf.INDIGO_SOFT, square=True)
    nf.text(ax, 34, 3.3, t("학습", "train"), ha="left", fs=9.5)
    nf.box(ax, 48, 3.3, 5.2, 3.4, "", fc=nf.AMBER, ec=nf.AMBER, square=True)
    nf.text(ax, 52, 3.3, t("시험", "test"), ha="left", fs=9.5)
    nf.note(ax, 90, 3.3, t("위: 미래로 과거를 배움", "top: the future teaches the past"), fs=9, ha="right")


# ---------------------------------------------------------------- section 5

@nf.figure("repeat-ranges", size=(7.5, 3.0), kind="plot")
def repeat_ranges(ax, t):
    data = [(t("결정 트리", "decision tree"), 0.925, 0.917, 0.935, nf.BLUE),
            (t("로지스틱 회귀", "logistic regression"), 0.977, 0.972, 0.982, nf.INDIGO)]
    for k, (name, mean, lo, hi, col) in enumerate(data):
        ax.plot([lo, hi], [k, k], color=col, lw=7, solid_capstyle="round", zorder=3)
        ax.plot([mean], [k], "o", color=nf.WHITE, ms=6, zorder=4)
        ax.text(mean, k + 0.28, f"{mean:.3f}", ha="center", fontsize=10)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([d[0] for d in data], fontsize=10)
    ax.set_ylim(-0.6, 1.7)
    ax.set_xlim(0.9, 1.0)
    ax.annotate("", xy=(0.972, 0.5), xytext=(0.935, 0.5), arrowprops=dict(arrowstyle="<->", color=nf.RED, lw=1.6))
    ax.text(0.9535, 0.58, t("범위가 겹치지 않음", "ranges do not overlap"), ha="center", fontsize=9.5, color=nf.RED)
    nf.style(ax, t("교차검증 정확도 (10번 섞어 반복, 점 = 평균, 굵은 선 = 범위)", "cross-validation accuracy (10 shuffles; dot = mean, bar = range)"), None)


@nf.figure("paired-signs", size=(8, 3.2))
def paired_signs(ax, t):
    nf.text(ax, 50, 38, t("같은 섞기 10번에서, 두 모델의 짝 차이", "Same 10 shuffles: the paired difference of two models"), bold=True)
    rows = [(28, t("로지스틱 − 트리\n평균 +0.052", "logistic − tree\nmean +0.052"), 10, t("양수 10 / 10 → 진짜", "positive 10 of 10 -> real")),
            (14, t("만약 평균 +0.002", "if mean +0.002"), 6, t("양수 6 / 10 → 아마 운", "positive 6 of 10 -> probably luck"))]
    for y, name, pos, verdict in rows:
        nf.text(ax, 4, y, name, ha="left", bold=True)
        for j in range(10):
            ok = j < pos
            nf.node(ax, 30 + j * 5.6, y, "+" if ok else "−", r=2.3, fc=nf.GREEN if ok else nf.RED, fs=11)
        nf.text(ax, 27.5, y - 6, verdict, ha="left", fs=10, color=nf.GREEN if pos == 10 else nf.RED, bold=True)
    nf.note(ax, 50, 2.6, t("한 점 = 같은 섞기에서 (앞 모델 − 뒤 모델)의 부호", "one dot = the sign of (first model − second model) on one shuffle"), fs=9)


# ---------------------------------------------------------------- section 6

@nf.figure("best-of-many", size=(8, 3.8))
def best_of_many(ax, t):
    rng = np.random.default_rng(3)
    ys = 8 + 25 * rng.random(12)
    xs = 9 + 3.5 * np.arange(12)
    nf.text(ax, 30, 44, t("같은 모델을 12번 돌림", "The same model, run 12 times"), bold=True)
    nf.line(ax, (6, 8), (6, 40), color=nf.MUTED, lw=1.2)
    nf.note(ax, 6, 4.2, t("점수가 높을수록 위", "higher score = higher up"), fs=9, ha="left")
    best = int(np.argmax(ys))
    for k, (x, y) in enumerate(zip(xs, ys)):
        nf.node(ax, x, y, r=1.6, fc=nf.AMBER if k == best else nf.INDIGO)
    nf.line(ax, (8, ys.mean()), (xs[-1] + 3, ys.mean()), color=nf.MUTED, dashed=True)
    nf.text(ax, 10, ys.mean() + 2.2, t("평균", "mean"), ha="left", fs=9.5, color=nf.MUTED)
    # the two ways to report
    bad = nf.box(ax, 80, 33, 36, 11, t("가장 좋은 것만 보고\n(부풀려진 결과)", "report only the best\n(an inflated result)"),
                 fc=nf.RED_SOFT, ec=nf.RED)
    ok = nf.box(ax, 80, 12, 36, 11, t("모든 실행을 기록", "report every run"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, (xs[best] + 2.2, ys[best]), bad, color=nf.RED, gap=0.3)
    nf.arrow(ax, (xs[-1] + 4, ys.mean()), ok, color=nf.GREEN, gap=0.3)


# ---------------------------------------------------------------- the story box

@nf.figure("story-who-asked", size=(8, 3.8))
def story_who_asked(ax, t):
    nf.text(ax, 26, 44, t("누구에게 보냈나", "Who was asked"), bold=True)
    ax.add_patch(Circle((26, 22), 19, facecolor=nf.GRAY_SOFT, edgecolor=nf.LINE, linewidth=1.5, zorder=1))
    ax.add_patch(Circle((32, 25), 10.5, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linewidth=1.5, zorder=2))
    nf.text(ax, 32, 25, t("잡지의 명단\n독자, 자동차,\n전화 가입자", "the magazine's\nlists: readers,\ncars, phones"), fs=9)
    nf.text(ax, 17, 12, t("모든\n유권자", "all\nvoters"), fs=10, color=nf.MUTED)
    nf.note(ax, 26, 1.8, t("명단은 평균보다 형편이 좋은 사람들", "the lists: better off than average"), fs=9)
    # the three counts, drawn to scale (in thousands of people)
    nf.text(ax, 76, 44, t("사람 수 (같은 비율)", "Numbers of people (to scale)"), bold=True)
    scale = 38 / 10000
    for y, label, n, col in [(34, t("투표용지를 보냄 약 1,000만", "ballots sent, about 10 million"), 10000, nf.INDIGO),
                             (22, t("답장 약 238만", "replies, about 2.38 million"), 2380, nf.AMBER),
                             (10, t("갤럽 조사 약 5만", "Gallup surveyed, about 50,000"), 50, nf.GREEN)]:
        nf.text(ax, 57, y + 4.6, label, ha="left", fs=10)
        ax.add_patch(Rectangle((57, y - 2.2), max(n * scale, 0.5), 4.4, facecolor=col, edgecolor="none", zorder=2))


nf.run(__file__)
