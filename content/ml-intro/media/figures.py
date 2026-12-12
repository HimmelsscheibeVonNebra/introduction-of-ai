# Concept pictures for the notes of "Machine Learning and Data".
#   python3 content/ml-intro/media/figures.py              draw every picture (Korean and English)
#   python3 content/ml-intro/media/figures.py three-sets    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (learn_threshold.out, data_prep.out, overfitting.out)
# or are computed here (mistakes per threshold, the new-student table, the point positions of the sketches).
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# learn_threshold.py: past students (hours, passed) and new students
PAST = [(1.0, 0), (2.0, 0), (2.5, 0), (3.0, 0), (4.0, 0), (4.5, 1), (5.0, 0), (6.0, 1), (6.5, 1), (7.0, 1), (8.0, 1),
        (9.5, 1)]
NEW = [(1.5, 0), (3.5, 0), (4.8, 0), (5.0, 1), (5.5, 1), (6.0, 1), (7.5, 1), (8.5, 1)]
THRESHOLDS = [s / 2 for s in range(0, 21)]


def mistakes(data, th):
    return sum(1 for h, p in data if (1 if h >= th else 0) != p)


# overfitting.py: the table printed in overfitting.out
DEGREES = [0, 1, 2, 3, 4, 6, 9, 12, 15]
TRAIN = [0.446, 0.218, 0.217, 0.018, 0.018, 0.015, 0.013, 0.008, 0.002]
VALID = [0.698, 0.287, 0.275, 0.113, 0.112, 0.116, 0.115, 0.120, 0.375]
TEST = [0.551, 0.294, 0.294, 0.105, 0.106, 0.159, 0.573, 0.621, 60.674]


# ---------------------------------------------------------------- section 0

@nf.figure("rules-vs-examples", size=(8, 3.6))
def rules_vs_examples(ax, t):
    nf.text(ax, 2, 41.5, t("사람이 규칙을 씁니다 (앞 장들)", "A person writes the rules (earlier chapters)"), bold=True,
            ha="left")
    a = nf.box(ax, 16, 32, 24, 9, t("입력", "input"), fc=nf.WHITE)
    r = nf.box(ax, 50, 32, 30, 9, t("사람이 쓴 규칙", "rules written by hand"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    b = nf.box(ax, 84, 32, 24, 9, t("답", "answer"), fc=nf.WHITE)
    nf.arrow(ax, a, r, color=nf.MUTED)
    nf.arrow(ax, r, b, color=nf.MUTED)
    nf.text(ax, 2, 20, t("컴퓨터가 규칙을 찾습니다 (머신러닝)", "The computer finds the rules (machine learning)"),
            bold=True, ha="left")
    c = nf.box(ax, 16, 9.5, 24, 9, t("예제 + 정답", "examples + answers"), fc=nf.WHITE)
    d = nf.box(ax, 50, 9.5, 30, 9, t("학습", "learning"), fc=nf.INDIGO_SOFT)
    e = nf.box(ax, 84, 9.5, 24, 9, t("규칙", "rules"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, c, d, color=nf.MUTED)
    nf.arrow(ax, d, e, color=nf.MUTED)


# ---------------------------------------------------------------- section 1

@nf.figure("task-experience-performance", size=(8, 2.8))
def task_experience_performance(ax, t):
    e = nf.box(ax, 17, 24, 29, 12, t("경험 E\n'스팸'이라고 표시한 메일들", "experience E\nmails marked 'spam' by users"),
               fc=nf.WHITE, fs=10)
    rb = nf.robot(ax, 50, 24, s=11)
    tk = nf.box(ax, 83, 24, 29, 12, t("과제 T\n메일 분류", "task T\nsorting mail"), fc=nf.INDIGO_SOFT, fs=10)
    p = nf.box(ax, 83, 6.5, 29, 9, t("성능 P: 올바르게 분류한 비율", "measure P: share sorted correctly"),
               fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, e, rb, color=nf.MUTED)
    nf.arrow(ax, rb, tk, color=nf.MUTED)
    nf.arrow(ax, tk, p, t("잰다", "scored by"), color=nf.GREEN, off=-8, fs=10)
    nf.note(ax, 30, 6.5, t("경험이 쌓일수록 P가 나아지면\n프로그램이 학습한다고 합니다", "if P gets better with experience,\nthe program has learned"))


@nf.figure("mistakes-by-threshold", size=(8, 3.5), kind="plot")
def mistakes_by_threshold(ax, t):
    errs = [mistakes(PAST, th) for th in THRESHOLDS]
    best = min(errs)
    first_best = THRESHOLDS[errs.index(best)]
    colors = [nf.GREEN if th == first_best else (nf.RED if th == 8.0 else nf.INDIGO) for th in THRESHOLDS]
    ax.bar(THRESHOLDS, errs, width=0.38, color=colors, zorder=3)
    nf.style(ax, t("기준값 (시간)", "threshold (hours)"), t("과거 12명 중 틀린 수", "mistakes among the 12 past students"))
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(0, 8)
    ax.annotate(t("배운 규칙: 4.5 (1명 틀림)", "learned rule: 4.5 (1 mistake)"), (first_best, best),
                xytext=(3.0, 7.0), fontsize=10, color=nf.GREEN, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=nf.GREEN, lw=1.4))
    ax.annotate(t("선생님의 규칙: 8.0 (4명 틀림)", "teacher's rule: 8.0 (4 mistakes)"), (8.0, 4),
                xytext=(8.3, 7.0), fontsize=10, color=nf.RED, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=nf.RED, lw=1.4))


@nf.figure("new-students", size=(8, 3.6))
def new_students(ax, t):
    memory = {h: p for h, p in PAST}
    cell, ch, x0, y0 = 8, 6.4, 22, 40
    rows = [[f"{h}" for h, _ in NEW], [str(p) for _, p in NEW]]
    teacher = [1 if h >= 8.0 else 0 for h, _ in NEW]
    learned = [1 if h >= 4.5 else 0 for h, _ in NEW]
    mem = [memory.get(h) for h, _ in NEW]
    rows += [[str(v) for v in teacher], [str(v) for v in learned], ["?" if v is None else str(v) for v in mem]]
    truth = [p for _, p in NEW]

    def colour(i, j, v):
        if i == 0:
            return nf.GRAY_SOFT
        if i == 1:
            return nf.WHITE
        pred = [teacher, learned, mem][i - 2][j]
        if pred is None:
            return nf.GRAY_SOFT
        return nf.GREEN_SOFT if pred == truth[j] else nf.RED_SOFT
    nf.grid(ax, x0, y0, rows, cell=cell, cell_h=ch, colors=colour,
            rows=t(["공부 시간", "정답", "선생님 규칙", "배운 규칙", "암기 기계"],
                   ["hours", "truth", "teacher", "learned", "memoriser"]))
    nf.text(ax, x0 + 8 * cell + 5.5, y0 + 1.0, t("맞힘", "correct"), fs=9.5, color=nf.MUTED, va="bottom")
    for k, pred in enumerate([teacher, learned, mem]):
        good = sum(1 for p, tr in zip(pred, truth) if p == tr)
        nf.text(ax, x0 + 8 * cell + 5.5, y0 - (k + 2.5) * ch, f"{good} / 8", bold=True,
                color=nf.RED if good < 5 else nf.GREEN)
    nf.note(ax, 50, 3.2, t("회색 ? = 외운 목록에 없어서 '모르겠다'", "gray ? = not in the memorised list: 'no idea'"))


# ---------------------------------------------------------------- section 2

@nf.figure("kinds-of-learning", size=(8.5, 4.1))
def kinds_of_learning(ax, t):
    top = 47
    # supervised
    nf.text(ax, 25, top, t("지도학습: 정답이 붙어 있음", "Supervised: answers are given"), bold=True)
    a = nf.box(ax, 12, 36, 17, 7, t("6.0시간", "6.0 hours"), fc=nf.WHITE, fs=10)
    b = nf.box(ax, 38, 36, 17, 7, t("통과 (1)", "passed (1)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, a, b, color=nf.MUTED)
    c = nf.box(ax, 12, 26, 17, 7, t("2.0시간", "2.0 hours"), fc=nf.WHITE, fs=10)
    d = nf.box(ax, 38, 26, 17, 7, t("탈락 (0)", "failed (0)"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, c, d, color=nf.MUTED)
    # unsupervised
    nf.text(ax, 75, top, t("비지도학습: 입력만 있음", "Unsupervised: inputs only"), bold=True)
    rng = np.random.default_rng(3)
    for cx, cy in [(65, 33), (86, 30)]:
        pts = np.clip(rng.normal(0, 1.5, size=(6, 2)), -3, 3) + [cx, cy]
        for x, y in pts:
            nf.node(ax, x, y, r=1.0, fc=nf.MUTED)
        nf.box(ax, cx, cy, 16, 12, fc="none", ec=nf.AMBER, dashed=True)
    nf.note(ax, 75, 21.5, t("묶음이 있는지 스스로 찾기", "find the groups by itself"))
    # self-supervised
    nf.text(ax, 25, 16.5, t("자기지도학습: 일부를 가림", "Self-supervised: hide a part"), bold=True)
    words = t(["나는", "학교에", "?"], ["I", "walk to", "?"])
    prev = None
    for k, w in enumerate(words):
        hidden = w == "?"
        bx = nf.box(ax, 10 + k * 15.5, 8, 13.5, 7, w, fc=nf.AMBER_SOFT if hidden else nf.WHITE,
                    ec=nf.AMBER if hidden else nf.INDIGO, fs=10)
        if prev:
            nf.arrow(ax, prev, bx, lw=1.2, color=nf.MUTED, gap=0.3)
        prev = bx
    nf.note(ax, 38.5, 1.8, t("나머지로 가려진 곳을 맞힘", "guess the hidden spot"), fs=9)
    # reinforcement
    nf.text(ax, 75, 16.5, t("강화학습: 보상으로 배움", "Reinforcement: learn from reward"), bold=True)
    nf.robot(ax, 57, 7.5, s=9)
    nf.cloud(ax, 90, 7.5, w=18, h=10, s=t("환경", "world"), fs=10)
    nf.arrow(ax, (63, 10), (80, 10), t("행동", "action"), off=1.9, color=nf.MUTED, fs=9.5, gap=0)
    nf.arrow(ax, (80, 5), (63, 5), t("보상", "reward"), off=-1.9, color=nf.AMBER, tc=nf.INK, fs=9.5, gap=0)


@nf.figure("classification-or-regression", size=(8, 3.2))
def classification_or_regression(ax, t):
    # left: classification (the past students of the threshold example)
    nf.text(ax, 25, 36.5, t("분류: 정답이 범주", "Classification: the answer is a category"), bold=True, fs=10.5)
    ax.plot([9, 9, 46], [32, 9, 9], color=nf.MUTED, lw=1.2, zorder=1)
    for h, p in PAST:
        x = 9 + h * 3.6
        y = 27 if p else 13
        nf.node(ax, x, y, r=1.4, fc=nf.GREEN if p else nf.RED)
    nf.text(ax, 8, 27, t("통과", "pass"), ha="right", fs=9.5, color=nf.GREEN)
    nf.text(ax, 8, 13, t("탈락", "fail"), ha="right", fs=9.5, color=nf.RED)
    nf.note(ax, 28, 4, t("공부 시간 →", "hours studied →"))
    # right: regression (a made-up cloud of points around a rising line)
    nf.text(ax, 75, 36.5, t("회귀: 정답이 숫자", "Regression: the answer is a number"), bold=True, fs=10.5)
    ax.plot([58, 58, 96], [32, 9, 9], color=nf.MUTED, lw=1.2, zorder=1)
    rng = np.random.default_rng(5)
    xs = np.linspace(61, 93, 12)
    ys = 12 + (xs - 61) * 0.55 + rng.normal(0, 1.6, 12)
    for x, y in zip(xs, ys):
        nf.node(ax, x, y, r=1.4, fc=nf.BLUE)
    ax.plot([61, 93], [12, 12 + 32 * 0.55], color=nf.AMBER, lw=2, zorder=1)
    nf.text(ax, 57, 21, t("시험\n점수", "exam\nscore"), ha="right", fs=9.5, color=nf.BLUE)
    nf.note(ax, 77, 4, t("공부 시간 →   (개념을 보여 주는 스케치)", "hours studied →   (a sketch of the idea)"))


# ---------------------------------------------------------------- section 3

@nf.figure("missing-cells", size=(8, 3.6))
def missing_cells(ax, t):
    cols = ["study_hours", "attendance", "major", "prior_gpa", "passed"]
    rows = [["10.9", "0.74", "Design", "2.65", "0"], ["10.8", "0.94", "CS", "3.00", "1"],
            ["14.2", "0.92", "EE", "3.02", "1"], ["6.8", "0.95", "CS", "3.07", "1"],
            ["NaN", "0.96", "Design", "2.23", "0"], ["9.3", "0.75", "EE", "3.16", "0"],
            ["6.1", "0.70", "CS", "2.04", "0"], ["7.0", "0.42", "NaN", "3.31", "1"]]
    nf.grid(ax, 3, 39, rows, cell=12.2, cell_h=4.1, fs=9.5, cols=cols,
            colors=lambda i, j, v: nf.RED_SOFT if v == "NaN" else None)
    nf.note(ax, 33, 2.2, t("300행 중 처음 8행", "the first 8 of 300 rows"))
    nf.box(ax, 82, 20, 32, 25, "", fc=nf.WHITE, ec=nf.RED)
    nf.text(ax, 82, 29.5, t("비어 있는 칸", "empty cells"), bold=True, color=nf.RED, fs=10.5)
    nf.text(ax, 82, 22, "study_hours:  25", fs=10.5)
    nf.text(ax, 82, 16, "major:  10", fs=10.5)
    nf.note(ax, 82, 9.5, t("나머지 열은 0칸", "other columns: 0"))


@nf.figure("split-first", size=(8, 3.5))
def split_first(ax, t):
    nf.text(ax, 50, 40.5, t("학생 300명의 표", "the table of 300 students"), bold=True)
    tr = nf.box(ax, 4 + 33.5, 32.5, 67, 7.5, t("학습용 225행", "training: 225 rows"), fc=nf.INDIGO_SOFT)
    te = nf.box(ax, 84, 32.5, 22, 7.5, t("테스트 75행", "test: 75 rows"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.text(ax, 5, 24, t("손질 전에 먼저 나눕니다", "split before any preparation"), fs=10, color=nf.MUTED, ha="left")
    calc = nf.box(ax, 33, 12.5, 56, 11, t("학습용 행에서만 계산합니다\n중앙값 9.3 · 평균 9.97 · 표준편차 4.72",
                                         "computed from the training rows only\nmedian 9.3 · mean 9.97 · std 4.72"),
                  fc=nf.WHITE, fs=10)
    sealed = nf.box(ax, 84, 12.5, 24, 11, t("마지막 시험까지\n보지 않습니다", "not looked at\nuntil the final test"),
                    fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10)
    nf.arrow(ax, tr, calc, color=nf.INDIGO)
    nf.arrow(ax, te, sealed, color=nf.AMBER)
    nf.note(ax, 50, 2.5, t("테스트 행이 계산에 섞이면 '데이터 누수'입니다", "test rows mixed into the calculation = 'data leakage'"),
            color=nf.RED)


@nf.figure("standardise-line", size=(8, 3.6))
def standardise_line(ax, t):
    mean, sd, x = 9.97, 4.72, 12.0
    z = (x - mean) / sd
    u = 21.2                                  # units per standard deviation
    px = lambda h: 50 + (h - mean) / sd * u   # noqa: E731
    y1, y2 = 31, 9
    nf.text(ax, 4, y1 + 8.0, t("공부 시간 (시간)", "study hours"), ha="left", color=nf.MUTED, fs=10)
    nf.text(ax, 4, y2 + 6.5, t("표준화한 값 z", "standardised value z"), ha="left", color=nf.MUTED, fs=10)
    for y in (y1, y2):
        ax.plot([5, 96], [y, y], color=nf.MUTED, lw=1.4, zorder=1)
    for k in (-1, 0, 1):
        for y in (y1, y2):
            ax.plot([50 + k * u] * 2, [y - 1.2, y + 1.2], color=nf.MUTED, lw=1.4, zorder=1)
        nf.text(ax, 50 + k * u, y2 - 3.6, str(k), fs=10, color=nf.MUTED)
    nf.text(ax, 50, y1 - 3.6, t("평균 9.97", "mean 9.97"), fs=10)
    nf.text(ax, 50 + u, y1 - 3.6, t("+1 표준편차", "+1 std"), fs=10, color=nf.MUTED)
    nf.text(ax, 50 - u, y1 - 3.6, t("−1 표준편차", "−1 std"), fs=10, color=nf.MUTED)
    nf.text(ax, 50 + u / 2, y1 + 8.0, t("표준편차 4.72", "std 4.72"), fs=9.5, color=nf.MUTED)
    ax.plot([50, 50 + u], [y1 + 5.6, y1 + 5.6], color=nf.MUTED, lw=1.2, zorder=1)
    a = nf.node(ax, px(x), y1, "", r=1.6, fc=nf.AMBER)
    b = nf.node(ax, 50 + z * u, y2, "", r=1.6, fc=nf.GREEN)
    nf.text(ax, px(x) - 2.6, y1 + 2.8, "12.0", fs=10.5, bold=True, ha="right")
    nf.text(ax, 50 + z * u + 2.6, y2 + 3.3, f"{z:.2f}", fs=10.5, bold=True, ha="left", color=nf.GREEN)
    nf.arrow(ax, a, b, color=nf.AMBER, lw=2)
    nf.text(ax, 18, 20, "z = (12.0 − 9.97) / 4.72", fs=11, bold=True)


@nf.figure("one-hot", size=(8, 3.3))
def one_hot(ax, t):
    nf.text(ax, 17, 36.5, t("번호 붙이기 (피하기)", "numbering (avoid)"), bold=True, color=nf.RED, fs=10.5)
    nf.box(ax, 17, 28, 20, 6.5, "CS = 1", fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.box(ax, 17, 19.5, 20, 6.5, "EE = 2", fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.text(ax, 17, 13.5, "…", fs=12, color=nf.MUTED)
    nf.note(ax, 17, 6.5, t("'EE는 CS의 두 배'처럼\n없는 순서가 생깁니다", "invents an order: 'EE is\ntwice CS'"), color=nf.RED)
    nf.text(ax, 70, 36.5, t("원-핫 인코딩", "one-hot encoding"), bold=True, color=nf.GREEN, fs=10.5)
    mat = [[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]]
    nf.grid(ax, 50, 28, mat, cell=11, cell_h=5.4, rows=["CS", "EE", "Business", "Design"],
            cols=["Business", "CS", "Design", "EE"], fs=10, label_color=nf.INK,
            colors=lambda i, j, v: nf.GREEN_SOFT if v == 1 else None, bold={(0, 1), (1, 3), (2, 0), (3, 2)})
    nf.note(ax, 72, 3.5, t("해당하는 열에만 1", "a 1 only in the matching column"))


@nf.figure("pipeline", size=(8.5, 3.6))
def pipeline(ax, t):
    nf.text(ax, 41, 40.5, t("숫자 열", "number columns"), fs=10, color=nf.MUTED)
    nf.text(ax, 41, 22.5, t("글자 열", "text columns"), fs=10, color=nf.MUTED)
    tb = nf.box(ax, 9, 28, 14, 14, t("표\n(학습용\n225행)", "table\n(training\n225 rows)"), fc=nf.WHITE, fs=10)
    a1 = nf.box(ax, 29, 33, 17, 8, t("중앙값으로\n채우기", "fill with\nthe median"), fs=10)
    a2 = nf.box(ax, 51, 33, 15, 8, t("표준화", "standardise"), fs=10)
    b1 = nf.box(ax, 29, 15, 17, 8, t("가장 흔한 값으로\n채우기", "fill with the\nmost common"), fs=10)
    b2 = nf.box(ax, 51, 15, 15, 8, t("원-핫\n인코딩", "one-hot"), fs=10)
    v = nf.box(ax, 71, 24, 14, 11, t("숫자\n일곱 개", "seven\nnumbers"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    m = nf.box(ax, 90, 24, 14, 11, t("분류 모델\n(로지스틱\n회귀)", "classifier\n(logistic\nregression)"),
               fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, tb, a1, color=nf.MUTED)
    nf.arrow(ax, tb, b1, color=nf.MUTED)
    nf.arrow(ax, a1, a2, color=nf.MUTED)
    nf.arrow(ax, b1, b2, color=nf.MUTED)
    nf.arrow(ax, a2, v, color=nf.MUTED)
    nf.arrow(ax, b2, v, color=nf.MUTED)
    nf.arrow(ax, v, m, color=nf.MUTED)
    nf.note(ax, 74, 7.5, t("첫 학습용 행: ", "first training row: ") + "[0.43, 0.27, −0.16, 0, 0, 0, 1]", fs=9)
    nf.note(ax, 50, 3.5, t("fit()은 중앙값·평균·표준편차·범주를 학습용 행에서만 배웁니다",
                           "fit() learns the median, mean, std and categories from the training rows only"), fs=9.5)


@nf.figure("baseline-vs-model", size=(7.5, 2.7), kind="plot")
def baseline_vs_model(ax, t):
    names = t(["항상 '탈락'이라고 답하는 기준선", "학습한 모델"], ["baseline: always 'failed'", "trained model"])
    vals = [0.640, 0.733]
    ax.barh(names, vals, color=[nf.MUTED, nf.GREEN], height=0.5, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + 0.015, i, f"{v:.3f}", va="center", ha="left", color=nf.INK, fontweight="bold", fontsize=11,
                zorder=5)
    ax.axvline(0.640, color=nf.INK, lw=1, ls="--", zorder=4)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    nf.style(ax, t("테스트 정확도", "test accuracy"))
    ax.grid(False, axis="y")


# ---------------------------------------------------------------- section 4

@nf.figure("peeking-at-the-test", size=(8, 3.6))
def peeking_at_the_test(ax, t):
    nf.text(ax, 25, 41.5, t("정직한 방법", "The honest way"), bold=True, color=nf.GREEN)
    a = nf.box(ax, 25, 30, 38, 8, t("검증 세트로 모델을 고름", "choose the model on validation"), fs=10)
    b = nf.box(ax, 25, 18.5, 38, 8, t("테스트 세트는 한 번만", "test set: just once"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    c = nf.box(ax, 25, 7, 38, 8, t("그 숫자를 보고합니다", "report that number"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, a, b, color=nf.MUTED)
    nf.arrow(ax, b, c, color=nf.MUTED)
    nf.text(ax, 75, 41.5, t("테스트를 보고 고치면", "Changing the model after looking"), bold=True, color=nf.RED)
    d = nf.box(ax, 75, 31, 38, 8, t("테스트 결과를 봄", "look at the test result"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    e = nf.box(ax, 75, 16, 38, 8, t("모델을 고침", "adjust the model"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, (66, 26.5), (66, 20.5), color=nf.MUTED, gap=0)
    nf.arrow(ax, (84, 20.5), (84, 26.5), t("다시", "again"), color=nf.RED, dashed=True, gap=0, off=-3, tc=nf.RED)
    nf.note(ax, 75, 6.5, t("테스트 세트가 검증 세트로 변해 버리고\n보고한 숫자는 실제보다 낙관적입니다",
                           "the test set turns into a validation set;\nthe reported number is too optimistic"),
            color=nf.RED, fs=9.5)


@nf.figure("three-sets", size=(8, 3.4))
def three_sets(ax, t):
    w = 92
    parts = [("학습", "Training", 0.6, nf.INDIGO_SOFT, nf.INDIGO), ("검증", "Validation", 0.2, nf.GREEN_SOFT, nf.GREEN),
             ("테스트", "Test", 0.2, nf.AMBER_SOFT, nf.AMBER)]
    x = 4
    segs = []
    for ko, en, f, fc, ec in parts:
        segs.append(nf.box(ax, x + w * f / 2, 31.5, w * f, 9, t(f"{ko}\n{round(f * 100)}%", f"{en}\n{round(f * 100)}%"),
                           fc=fc, ec=ec, fs=10.5, square=True))
        x += w * f
    nf.text(ax, 50, 40.5, t("보통 60 / 20 / 20으로 나눕니다", "a common split: 60 / 20 / 20"), color=nf.MUTED, fs=10)
    lows = [(18, t("매개변수를 맞춤\n(문제집으로 공부)", "fit the parameters\n(study the workbook)")),
            (50, t("모델·설정을 고름\n(모의고사)", "choose model and settings\n(mock exam)")),
            (82, t("최종 성능을 한 번 잼\n(진짜 시험)", "final score, measured once\n(the real exam)"))]
    for s, (lx, label) in zip(segs, lows):
        b = nf.box(ax, lx, 11, 30, 11, label, fc=nf.WHITE, ec=nf.LINE, fs=10)
        nf.arrow(ax, s, b, color=nf.MUTED)


# ---------------------------------------------------------------- section 5

@nf.figure("error-by-degree", size=(8, 3.8), kind="plot")
def error_by_degree(ax, t):
    ax.plot(DEGREES, TRAIN, marker="o", ms=4, lw=2, color=nf.BLUE, label=t("학습 MSE", "train MSE"))
    ax.plot(DEGREES, VALID, marker="o", ms=4, lw=2, color=nf.AMBER, label=t("검증 MSE", "validation MSE"))
    ax.plot(DEGREES, TEST, marker="o", ms=4, lw=2, color=nf.INDIGO, label=t("테스트 MSE", "test MSE"))
    ax.set_yscale("log")
    nf.style(ax, t("다항식의 차수", "degree of the polynomial"), t("오차 (MSE, 로그 눈금)", "error (MSE, log scale)"))
    ax.set_xticks(DEGREES)
    ax.set_ylim(0.0012, 150)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    ax.annotate(t("15차 테스트 60.674", "degree 15: test 60.674"), (15, 60.674), xytext=(11.6, 25), fontsize=10,
                color=nf.INDIGO, ha="center", arrowprops=dict(arrowstyle="-|>", color=nf.INDIGO, lw=1.3))
    ax.annotate(t("4차: 테스트 0.106", "degree 4: test 0.106"), (4, 0.106), xytext=(7.6, 0.04), fontsize=10,
                color=nf.INDIGO, ha="center", arrowprops=dict(arrowstyle="-|>", color=nf.INDIGO, lw=1.3))
    ax.annotate(t("15차 학습 0.002", "degree 15: train 0.002"), (15, 0.002), xytext=(10.4, 0.0028), fontsize=10,
                color=nf.BLUE, ha="center")


@nf.figure("choose-the-degree", size=(8.5, 2.8))
def choose_the_degree(ax, t):
    xs = [10, 30.5, 52, 73.5, 92]
    labels = [t("학습 세트 20개로\n0~15차를 각각 맞춤", "fit degrees 0–15 on\n20 training points"),
              t("검증 세트로\n오차를 비교", "compare the errors\non validation data"),
              t("검증 오차가\n가장 작은 4차 선택", "pick degree 4\n(lowest validation\nerror)"),
              t("그 모델을 테스트\n세트로 한 번만 잼", "test that model\nonly once"),
              t("테스트 MSE\n0.106", "test MSE\n0.106")]
    fcs = [nf.INDIGO_SOFT, nf.GREEN_SOFT, nf.AMBER_SOFT, nf.WHITE, nf.GREEN_SOFT]
    ecs = [nf.INDIGO, nf.GREEN, nf.AMBER, nf.INDIGO, nf.GREEN]
    ws = [18, 17, 20, 17, 12]
    prev = None
    for k, (x, lab) in enumerate(zip(xs, labels)):
        b = nf.box(ax, x, 17, ws[k], 15, lab, fc=fcs[k], ec=ecs[k], fs=10, bold=k == 4)
        nf.badge(ax, x - ws[k] / 2 + 1.5, 26.5, k + 1, r=2.1)
        if prev:
            nf.arrow(ax, prev, b, color=nf.MUTED)
        prev = b
    nf.note(ax, 52, 3.5, t("차수는 검증 세트로 고르고, 테스트 세트는 마지막에만 씁니다",
                         "the degree is chosen on validation data; the test set is used only at the end"))


# ---------------------------------------------------------------- section 6

@nf.figure("who-touches-which-data", size=(8.5, 3.9))
def who_touches_which_data(ax, t):
    steps = t(["1 과제", "2 탐색", "3 나누기", "4 준비", "5 고르기", "6 평가", "7 배포"],
              ["1 task", "2 explore", "3 split", "4 prepare", "5 choose", "6 test", "7 deploy"])
    used = {(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (3, 5)}
    cells = [["●" if (i, j) in used else "" for j in range(7)] for i in range(4)]
    cells[3][5] = t("한 번", "once")
    cell, ch, x0 = 10.4, 7, 22
    nf.grid(ax, x0, 40, cells, cell=cell, cell_h=ch, cols=steps, fs=10.5,
            rows=t(["전체 데이터", "학습 세트", "검증 세트", "테스트 세트"],
                   ["all data", "training set", "validation set", "test set"]),
            colors=lambda i, j, v: (nf.AMBER_SOFT if (i, j) == (3, 5) else nf.INDIGO_SOFT) if v else None,
            bold={(3, 5)})
    nf.note(ax, x0 + 3.5 * cell, 7.5, t("테스트 세트는 6단계에서 처음이자 마지막으로 씁니다",
                                       "the test set is used first and last in step 6"))
    nf.note(ax, x0 + 3.5 * cell, 2.5, t("(1단계와 7단계는 데이터 칸을 쓰지 않습니다)", "(steps 1 and 7 touch none of these rows)"),
            fs=9)


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8, 2.4))
def story_timeline(ax, t):
    y = 16
    ax.plot([6, 94], [y, y], color=nf.MUTED, lw=2, zorder=1)
    items = [(15, t("1950년대", "1950s"), t("체커 프로그램\n(IBM 701)", "checkers program\n(IBM 701)"), nf.INDIGO),
             (50, "1959", t("논문 '체커 게임을 이용한\n기계 학습 연구'", "paper on machine learning\nusing the game of checkers"), nf.AMBER),
             (85, "1961", t("코네티컷주 체커\n챔피언을 이김", "beat the Connecticut\nchecker champion"), nf.GREEN)]
    for x, when, what, col in items:
        nf.node(ax, x, y, "", r=1.8, fc=col)
        nf.text(ax, x, y + 6, when, bold=True, fs=11.5)
        nf.text(ax, x, y - 8, what, fs=10)
    nf.note(ax, 50, 1.8, t("연도 사이의 간격은 실제 길이와 맞지 않습니다", "the spacing is not to scale"), fs=9)


nf.run(__file__)
