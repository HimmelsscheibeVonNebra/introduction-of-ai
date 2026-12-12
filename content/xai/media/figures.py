# Concept pictures for the notes of "Explainable AI".
#   python3 content/xai/media/figures.py                  draw every picture (Korean and English)
#   python3 content/xai/media/figures.py score-waterfall  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (glass_box.out, explain_tabular.out, saliency_maps.out)
# or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# glass_box.out: the logistic regression's reading of the first test applicant
START = -0.2331
CONTRIB = [("income", 1.927), ("debt_ratio", -0.792), ("years_employed", 0.253), ("late_payments", -1.891),
           ("age", -0.102)]
# explain_tabular.out
PERM = [("late_payments", 0.089), ("debt_ratio", 0.064), ("income", 0.055), ("years_employed", 0.020), ("age", 0.001)]
SHAP = [("late_payments", -0.286), ("income", -0.118), ("debt_ratio", -0.070), ("years_employed", -0.024),
        ("age", -0.006)]
PDP = [0.682, 0.511, 0.327, 0.176, 0.176]


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# ---------------------------------------------------------------- section 0

@nf.figure("who-asks-why", size=(8, 3.0))
def who_asks_why(ax, t):
    cols = [(17, t("결정을 받은 사람", "person who got the decision"), nf.INDIGO,
             t("무엇을 바꾸면\n결과가 달라지나요?", "What can I change\nto get another result?")),
            (50, t("모델을 만든 엔지니어", "engineer who built the model"), nf.BLUE,
             t("엉뚱한 것에\n기대고 있지 않나요?", "Does it lean on\nsomething silly?")),
            (83, t("규제 기관과 감사자", "regulator and auditor"), nf.GREEN,
             t("쓰면 안 되는 정보를\n쓰고 있나요?", "Does it use information\nit must not use?"))]
    for x, who, colour, q in cols:
        nf.person(ax, x, 5, s=11, color=colour)
        nf.text(ax, x, 2.2, who, fs=10, bold=True)
        nf.bubble(ax, x, 23, 28, 11, q, ec=colour, fs=10, tail="left")
    nf.text(ax, 50, 35.3, t("같은 결정에 대해 서로 다른 사람이 같은 질문을 합니다: 왜?",
                          "Different people ask the same question about one decision: why?"), bold=True, fs=11)


@nf.figure("black-box", size=(8, 3.1))
def black_box(ax, t):
    # row 1: a friend gives reasons
    f = nf.person(ax, 8, 26, s=9, color=nf.INDIGO)
    nf.text(ax, 8, 23, t("친구", "friend"), fs=10)
    q1 = nf.bubble(ax, 30, 31, 30, 7, t("왜 그 식당을 골랐어?", "Why that restaurant?"), fs=10, tail="left")
    a1 = nf.bubble(ax, 74, 28, 42, 8, t("리뷰가 좋았고 가까워서", "The reviews were good and it is close"),
                   ec=nf.GREEN, fc=nf.GREEN_SOFT, fs=10, tail=None)
    nf.arrow(ax, q1, a1, color=nf.MUTED)
    nf.text(ax, 74, 21.5, t("이유를 말로 들을 수 있습니다", "we hear the reasons in words"), fs=9.5, color=nf.MUTED)
    nf.line(ax, (2, 17.5), (98, 17.5), color=nf.LINE, lw=1, dashed=True)
    # row 2: a model gives numbers
    nf.robot(ax, 8, 8, s=9, color=nf.INDIGO)
    nf.text(ax, 8, 2.2, t("모델", "model"), fs=10)
    q2 = nf.bubble(ax, 30, 12, 30, 7, t("왜 이 신청을 거절했어?", "Why reject this applicant?"), fs=10, tail="left")
    a2 = nf.box(ax, 74, 9, 42, 9, t("수천~수백만 개의 숫자로 계산했을 뿐", "just a calculation with thousands to\nmillions of numbers"),
                fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10)
    nf.arrow(ax, q2, a2, color=nf.MUTED)
    nf.text(ax, 74, 2.2, t("그냥 물어서는 이유를 들을 수 없습니다", "asking is not enough to hear the reason"),
            fs=9.5, color=nf.RED)


# ---------------------------------------------------------------- section 1

@nf.figure("readable-vs-posthoc", size=(8.5, 3.2))
def readable_vs_posthoc(ax, t):
    nf.text(ax, 25, 33, t("읽을 수 있는 모델", "A readable model"), bold=True)
    nf.text(ax, 25, 29.5, t("(레시피를 읽는 것)", "(like reading the recipe)"), fs=9.5, color=nf.MUTED)
    nf.box(ax, 25, 17, 36, 17, "", fc=nf.WHITE, ec=nf.GREEN, lw=2)
    for k, s in enumerate(["+0.0395 × income", "−3.8069 × debt_ratio", "−0.9457 × late_payments"]):
        nf.text(ax, 25, 22 - k * 5, s, fs=9.5)
    nf.note(ax, 25, 3.5, t("모델 안을 그대로 읽습니다", "we read the inside as it is"))
    nf.line(ax, (50, 3), (50, 36), color=nf.LINE, lw=1, dashed=True)
    nf.text(ax, 75, 33, t("블랙박스의 사후 설명", "A post-hoc explanation"), bold=True)
    nf.text(ax, 75, 29.5, t("(맛보고 재료를 추측하는 것)", "(like tasting and guessing)"), fs=9.5, color=nf.MUTED)
    bb = nf.box(ax, 86, 19.5, 18, 13, "?", fc=nf.GRAY_SOFT, ec=nf.INK, lw=2, fs=18, bold=True)
    nf.text(ax, 86, 9.8, t("블랙박스", "black box"), fs=9.5, color=nf.MUTED)
    nf.arrow(ax, (54, 22), bb, t("입력을 바꿔 보기", "change inputs"), color=nf.AMBER, lw=2, off=2.8, fs=9.5)
    nf.arrow(ax, bb, (54, 17), t("출력 보기", "watch outputs"), color=nf.AMBER, lw=2, off=-2.8, fs=9.5)
    nf.note(ax, 75, 3.5, t("바깥에서 시험해 추측합니다", "we test from the outside and infer"))


@nf.figure("global-local", size=(8, 3.5))
def global_local(ax, t):
    nf.text(ax, 44, 41, t("전역 (모델 전체)", "global (whole model)"), bold=True, fs=10.5)
    nf.text(ax, 80, 41, t("국소 (결정 하나)", "local (one decision)"), bold=True, fs=10.5)
    rows = [(t("처음부터\n읽을 수 있는 모델", "readable\nmodel"), nf.GREEN_SOFT, nf.GREEN,
             t("가중치,\n트리 그 자체", "the weights,\nthe tree itself"),
             t("가중치 × 값 더하기,\n트리 경로 따라가기", "add weight × value,\nfollow the tree path")),
            (t("블랙박스의\n사후 설명", "post-hoc for a\nblack box"), nf.AMBER_SOFT, nf.AMBER,
             t("순열 중요도,\n부분 의존도", "permutation importance,\npartial dependence"),
             t("섀플리 값, 반사실,\nsaliency map", "Shapley values, counterfactuals,\nsaliency map"))]
    for k, (name, fc, ec, g, l) in enumerate(rows):
        y = 30 - k * 16
        nf.box(ax, 14, y, 24, 13, name, fc=fc, ec=ec, bold=True, fs=10.5)
        nf.box(ax, 44, y, 32, 13, g, fc=nf.WHITE, fs=10)
        nf.box(ax, 80, y, 34, 13, l, fc=nf.WHITE, fs=10)
    nf.note(ax, 50, 3, t("같은 질문도 '모델 전체'와 '결정 하나'에 따라 다른 도구를 씁니다",
                           "the same question uses different tools for 'the whole model' and 'one decision'"))


@nf.figure("score-waterfall", size=(8.5, 4.0), kind="plot")
def score_waterfall(ax, t):
    labels = [t("시작 점수", "start")] + [n for n, _ in CONTRIB] + [t("합계", "total")]
    run = START
    ax.bar(0, START, color=nf.GRAY_SOFT, edgecolor=nf.MUTED, width=0.6)
    ax.text(0, START - 0.12, f"{START:+.4f}", ha="center", va="top", fontsize=9.5)
    for k, (name, v) in enumerate(CONTRIB, start=1):
        ax.bar(k, v, bottom=run, color=nf.GREEN if v > 0 else nf.RED, width=0.6)
        top = max(run, run + v)
        ax.text(k, top + 0.1, f"{v:+.3f}", ha="center", va="bottom", fontsize=9.5)
        if k < len(CONTRIB):
            ax.plot([k + 0.3, k + 0.7], [run + v] * 2, color=nf.MUTED, lw=1)
        run += v
    ax.plot([0.3, 0.7], [START] * 2, color=nf.MUTED, lw=1)
    total = START + sum(v for _, v in CONTRIB)            # -0.838, as in glass_box.out
    ax.bar(len(CONTRIB) + 1, total, color=nf.INDIGO, width=0.6)
    ax.text(len(CONTRIB) + 1, total - 0.12, f"{total:.3f}", ha="center", va="top", fontsize=9.5, fontweight="bold")
    ax.axhline(0, color=nf.INK, lw=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(-1.35, 2.2)
    nf.style(ax, None, t("점수에 더하는 양", "added to the score"))
    ax.text(5.6, 1.7, t("연체 2회가 1.891을 깎고,\n소득이 1.927을 올립니다", "2 late payments cut 1.891,\nincome adds 1.927"),
            ha="center", fontsize=9.5, color=nf.MUTED)


@nf.figure("sigmoid-curve", size=(7, 3.4), kind="plot")
def sigmoid_curve(ax, t):
    z = np.linspace(-5, 5, 200)
    ax.plot(z, 1 / (1 + np.exp(-z)), color=nf.INDIGO, lw=2.2)
    s = -0.838
    p = sigmoid(s)                                          # 0.302, as in glass_box.out
    ax.plot([s, s], [0, p], color=nf.AMBER, lw=1.6, ls="--")
    ax.plot([-5, s], [p, p], color=nf.AMBER, lw=1.6, ls="--")
    ax.plot([s], [p], "o", color=nf.AMBER, ms=8, zorder=3)
    ax.plot([0], [0.5], "o", color=nf.MUTED, ms=6, zorder=3)
    ax.annotate(t(f"점수 {s} → 확률 {p:.3f}", f"score {s} → probability {p:.3f}"), xy=(s, p), xytext=(-4.8, 0.62),
                fontsize=10, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("점수 0 → 확률 0.5", "score 0 → probability 0.5"), xy=(0, 0.5), xytext=(0.9, 0.2), fontsize=10,
                color=nf.MUTED, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_ylim(-0.02, 1.05)
    nf.style(ax, t("점수", "score"), t("P(상환)", "P(repaid)"))


@nf.figure("tree-rules", size=(8.5, 4.0))
def tree_rules(ax, t):
    yes, no = t("예", "yes"), t("아니요", "no")
    ok = t("갚음", "repaid")
    root = nf.box(ax, 50, 41, 30, 7, "late_payments ≤ 0.5 ?", fc=nf.INDIGO_SOFT, fs=10.5, bold=True)
    left = nf.box(ax, 27, 25, 28, 7, "debt_ratio ≤ 0.35 ?", fs=10.5)
    right = nf.box(ax, 73, 25, 28, 7, "debt_ratio ≤ 0.30 ?", fs=10.5)
    leaves = [(12, ok, 1), (38, ok, 1), (62, ok, 1), (88, t("못 갚음", "not repaid"), 0)]
    for x, s, c in leaves:
        lf = nf.box(ax, x, 10, 20, 8, s, fc=nf.GREEN_SOFT if c else nf.RED_SOFT, ec=nf.GREEN if c else nf.RED,
                    bold=True, fs=10.5)
        parent = left if x < 50 else right
        nf.arrow(ax, parent, lf, yes if x in (12, 62) else no, color=nf.MUTED, off=2.4 if x in (12, 62) else -2.4)
    nf.arrow(ax, root, left, yes, color=nf.MUTED, off=2.6)
    nf.arrow(ax, root, right, no, color=nf.MUTED, off=-2.6)
    nf.note(ax, 50, 2, t("왼쪽 가지는 두 갈래 모두 '갚음'이라, 결국 규칙은 둘로 줄어듭니다",
                           "both leaves on the left say 'repaid', so the rule is really only two lines"))


@nf.figure("accuracy-bars", size=(7.5, 3.2), kind="plot")
def accuracy_bars(ax, t):
    names = [t("로지스틱 회귀\n(가중치 5개)", "logistic regression\n(5 weights)"),
             t("깊이 2 결정 트리\n(규칙 몇 줄)", "depth-2 decision tree\n(a few rules)"),
             t("그래디언트 부스팅\n(트리 100개)", "gradient boosting\n(100 trees)")]
    vals = [0.715, 0.658, 0.699]
    cols = [nf.GREEN, nf.GREEN, nf.MUTED]
    ax.barh(range(3), vals, color=cols, height=0.55)
    for k, v in enumerate(vals):
        ax.text(v + 0.008, k, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(range(3))
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_ylim(2.5, -0.75)
    ax.set_xlim(0.5, 0.78)
    nf.style(ax, t("테스트 정확도", "test accuracy"))
    ax.text(0.775, -0.5, t("초록 = 읽을 수 있음, 회색 = 블랙박스", "green = readable, grey = black box"),
            ha="right", fontsize=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- section 2

@nf.figure("shuffle-column", size=(8.5, 4.0))
def shuffle_column(ax, t):
    truth = t(["갚음", "못 갚음", "갚음", "못 갚음"], ["repaid", "not repaid", "repaid", "not repaid"])
    pred_ok = truth
    flip = {"갚음": t("못 갚음", "not repaid"), "못 갚음": t("갚음", "repaid")}
    late = [0, 2, 0, 1]
    shuffled = [1, 0, 2, 0]
    pred_bad = [truth[1] if False else (t("갚음", "repaid") if v == 0 else t("못 갚음", "not repaid")) for v in shuffled]
    heads = [t("연체", "late"), t("실제", "actual"), t("예측", "predicted")]
    for x0, title, lates, preds in [(5, t("원래 데이터", "original data"), late, pred_ok),
                                    (55, t("연체 열만 뒤섞음", "late column shuffled"), shuffled, pred_bad)]:
        nf.text(ax, x0 + 20, 45, title, bold=True)
        rows = [[str(l), truth[i], preds[i]] for i, l in enumerate(lates)]
        nf.grid(ax, x0, 39.5, rows, cell=13.3, cell_h=6.5, cols=heads, fs=9.5,
                colors=lambda i, j, v, x0=x0, preds=preds: (nf.AMBER_SOFT if j == 0 and x0 == 55 else None) or
                (None if j < 2 else (nf.GREEN_SOFT if preds[i] == truth[i] else nf.RED_SOFT)))
    nf.arrow(ax, (45.5, 26.5), (53, 26.5), lw=2.2, color=nf.INDIGO)
    nf.text(ax, 25, 9.5, t("정확도 4/4 = 1.0", "accuracy 4/4 = 1.0"), bold=True, color=nf.GREEN, fs=11)
    nf.text(ax, 75, 9.5, t("정확도 0/4 = 0.0", "accuracy 0/4 = 0.0"), bold=True, color=nf.RED, fs=11)
    nf.text(ax, 50, 3, t("순열 중요도 = 1.0 − 0.0 = 1.0. 나이 열은 뒤섞어도 예측이 그대로여서 0입니다",
                           "importance = 1.0 − 0.0 = 1.0. Shuffling the age column changes nothing, so it scores 0"),
            fs=10, color=nf.MUTED)


@nf.figure("permutation-bars", size=(7.5, 3.4), kind="plot")
def permutation_bars(ax, t):
    names = [n for n, _ in PERM]
    vals = [v for _, v in PERM]
    ax.barh(range(5), vals, color=[nf.INDIGO] * 4 + [nf.RED], height=0.55)
    for k, v in enumerate(vals):
        ax.text(v + 0.002, k, f"+{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(range(5))
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.11)
    nf.style(ax, t("정확도가 떨어진 양", "drop in accuracy"))
    ax.text(0.105, 3.5, t("나이는 숨은 규칙이 쓰지 않으므로\n0에 가까워야 맞습니다", "the hidden rule ignores age,\nso it should be near 0"),
            ha="right", fontsize=9.5, color=nf.RED)


# ---------------------------------------------------------------- section 3

@nf.figure("shapley-orders", size=(8.5, 4.2))
def shapley_orders(ax, t):
    nf.text(ax, 38, 45, t("두 가지 공개 순서", "the two orders of revealing"), bold=True)
    rows = [(33, [("A", 0.30, -0.20), ("B", 0.10, -0.20)], t("A 먼저, 그다음 B", "A first, then B")),
            (14, [("B", 0.40, -0.10), ("A", 0.10, -0.30)], t("B 먼저, 그다음 A", "B first, then A"))]
    xs = [11, 38, 65]
    for y, steps, title in rows:
        nf.text(ax, 5, y + 8, title, ha="left", fs=10, color=nf.MUTED)
        prev = nf.box(ax, xs[0], y, 15, 8, t("평균 0.50", "average 0.50"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=9.5)
        for x, (who, pred, delta) in zip(xs[1:], steps):
            col = nf.AMBER if who == "A" else nf.BLUE
            soft = nf.AMBER_SOFT if who == "A" else nf.BLUE_SOFT
            b = nf.box(ax, x, y, 16, 8, t(f"{who} 공개: {pred:.2f}", f"{who} shown: {pred:.2f}"), fc=soft, ec=col, fs=9.5)
            nf.arrow(ax, prev, b, f"{who}: {delta:+.2f}".replace("-", "−"), color=col, tc=nf.INK, off=3.6, fs=9.5)
            prev = b
    nf.box(ax, 89, 23.5, 20, 28, "", fc=nf.WHITE, ec=nf.INDIGO)
    nf.text(ax, 89, 34.5, t("평균", "average"), bold=True, fs=10)
    nf.text(ax, 89, 27, "A: −0.25", color="#b26a00", bold=True, fs=10.5)
    nf.text(ax, 89, 20.5, "B: −0.15", color=nf.BLUE, bold=True, fs=10.5)
    nf.text(ax, 89, 13, t("합 −0.40", "sum −0.40"), fs=9.5, color=nf.MUTED)
    nf.note(ax, 50, 3.2, t("합 −0.40 = 최종 예측 0.10 − 평균 예측 0.50: 차이가 남김없이 나뉩니다",
                           "−0.40 = final 0.10 − average 0.50: the difference is shared out completely"))


@nf.figure("shapley-bars", size=(8, 3.4), kind="plot")
def shapley_bars(ax, t):
    names = [n for n, _ in SHAP]
    vals = [v for _, v in SHAP]
    ax.barh(range(5), vals, color=nf.RED, height=0.55)
    for k, v in enumerate(vals):
        ax.text(v - 0.006, k, f"{v:.3f}".replace("-", "−"), va="center", ha="right", fontsize=10)
    ax.set_yticks(range(5))
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(-0.42, 0.03)
    nf.style(ax, t("예측을 평균에서 얼마나 움직였나 (섀플리 값)", "how far it pushed the prediction from the average"))
    ax.text(-0.41, 3.6, t("평균 예측 0.543 → 이 신청자 0.039\n합계 −0.505", "average prediction 0.543 → this applicant 0.039\nsum −0.505"),
            ha="left", va="center", fontsize=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- section 4

@nf.figure("partial-dependence", size=(7, 3.5), kind="plot")
def partial_dependence(ax, t):
    ax.plot(range(5), PDP, marker="o", color=nf.INDIGO, lw=2.2, ms=7)
    for k, v in enumerate(PDP):
        ax.text(k, v + 0.04, f"{v:.3f}", ha="center", fontsize=9.5)
    ax.plot([3, 4], PDP[3:], color=nf.RED, lw=3)
    ax.annotate(t("3회와 4회가 같습니다:\n모델이 둘을 구별하지 않습니다", "3 and 4 are equal:\nthe model does not tell them apart"),
                xy=(3.5, 0.24), xytext=(3.2, 0.5), ha="center", fontsize=9.5, color=nf.RED,
                arrowprops=dict(arrowstyle="->", color=nf.RED))
    ax.set_ylim(0.05, 0.8)
    ax.set_xticks(range(5))
    ax.set_xlim(-0.4, 4.4)
    nf.style(ax, t("모두의 연체 횟수", "everyone's late payments"), t("평균 P(상환)", "average P(repaid)"))


@nf.figure("counterfactual-path", size=(8.5, 3.6))
def counterfactual_path(ax, t):
    start = nf.box(ax, 10, 22, 16, 11, t("승인 안 됨", "not approved"), fc=nf.RED_SOFT, ec=nf.RED, bold=True, fs=10)
    steps = [(t("연체\n−1", "late\n−1"), nf.AMBER)] * 3 + [(t("부채 비율\n−0.05", "debt ratio\n−0.05"), nf.BLUE)] * 3
    prev = start
    for k, (s, col) in enumerate(steps):
        b = nf.box(ax, 27 + k * 11.2, 22, 9.6, 11, s, fc=nf.AMBER_SOFT if col == nf.AMBER else nf.BLUE_SOFT, ec=col,
                   fs=9.5)
        nf.arrow(ax, prev, b, color=nf.MUTED, gap=0.3)
        nf.badge(ax, 27 + k * 11.2, 31.5, k + 1, r=2.3, fs=9.5)
        prev = b
    fin = nf.box(ax, 70, 5.5, 44, 7, t("P(상환) 0.629 → 승인", "P(repaid) 0.629 → approved"), fc=nf.GREEN_SOFT,
                 ec=nf.GREEN, bold=True, fs=10.5)
    nf.arrow(ax, prev, fin, color=nf.GREEN, lw=2, rad=-0.15)
    nf.text(ax, 50, 41, t("결정을 뒤집는 가장 작은 변화를 한 걸음씩 찾습니다 (모두 여섯 단계)",
                          "look for the smallest change that flips the decision, one step at a time (six steps)"),
            fs=10, bold=True)


# ---------------------------------------------------------------- section 5

def _patch_image(ax, x, y, patch, colour):
    """A 6 x 6 pale image whose 2 x 2 patch (row, col) is covered."""
    vals = [[""] * 6 for _ in range(6)]
    nf.grid(ax, x, y, vals, cell=4.2, fc="#e4e7ee")
    r, c = patch
    ax.add_patch(Rectangle((x + c * 4.2, y - (r + 2) * 4.2), 8.4, 8.4, facecolor=colour, edgecolor=nf.INK,
                           linewidth=1.5, zorder=4))


@nf.figure("occlusion-patch", size=(8.5, 3.5))
def occlusion_patch(ax, t):
    nf.text(ax, 15, 37, t("왼쪽 위 2×2를 가림", "cover the top-left 2×2"), bold=True, fs=10)
    _patch_image(ax, 2.5, 32, (0, 0), nf.INK)
    nf.arrow(ax, (30, 20), (40, 20), lw=2)
    nf.box(ax, 53, 20, 20, 12, t("점수\n10 → 7", "score\n10 → 7"), fc=nf.WHITE, bold=True, fs=10.5)
    nf.text(ax, 53, 9.5, t("중요도 3", "importance 3"), bold=True, color=nf.RED, fs=11)
    nf.line(ax, (67, 33), (67, 3), color=nf.LINE, lw=1, dashed=True)
    nf.text(ax, 85, 37, t("오른쪽 아래 2×2를 가림", "cover the bottom-right 2×2"), bold=True, fs=10)
    _patch_image(ax, 72, 32, (4, 4), nf.INK)
    nf.text(ax, 85, 4.5, t("점수 10 → 9.5: 중요도 0.5", "score 10 → 9.5: importance 0.5"), bold=True, color=nf.MUTED, fs=10)


# ---------------------------------------------------------------- section 6

@nf.figure("sanity-bars", size=(8, 3.6), kind="plot")
def sanity_bars(ax, t):
    names = [t("기울기", "gradient"), t("가림", "occlusion"), t("기울기 × 입력", "gradient × input"),
             t("(참고) 기울기 × 입력\n대 원래 픽셀", "(for reference) gradient × input\nvs the raw pixels")]
    vals = [0.38, 0.79, 0.95, 0.95]
    cols = [nf.GREEN, nf.AMBER, nf.RED, nf.MUTED]
    ax.barh(range(4), vals, color=cols, height=0.55)
    for k, v in enumerate(vals):
        ax.text(v + 0.012, k, f"+{v:.2f}", va="center", fontsize=10)
    ax.set_yticks(range(4))
    ax.set_yticklabels(names, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2)
    nf.style(ax, t("학습된 신경망과 무작위 신경망 지도의 순위 상관 (높을수록 나쁨)",
                   "rank correlation of the trained vs random network's maps (higher = worse)"))


@nf.figure("rank-correlation", size=(8, 3.3))
def rank_correlation(ax, t):
    A_ = [0.9, 0.1, 0.5]
    B_ = [0.7, 0.2, 0.6]
    rk = lambda v: [sorted(v).index(x) + 1 for x in v]
    nf.text(ax, 7, 28, t("지도 A", "map A"), bold=True, fs=10)
    nf.text(ax, 7, 11, t("지도 B", "map B"), bold=True, fs=10)
    nf.text(ax, 15, 37, t("세 픽셀의 값", "values of 3 pixels"), fs=9.5, color=nf.MUTED, ha="left")
    nf.text(ax, 50, 37, t("순위 (작은 것부터)", "ranks (smallest first)"), fs=9.5, color=nf.MUTED, ha="left")
    nf.grid(ax, 15, 33, [[f"{v}" for v in A_]], cell=9, cell_h=7, fs=10.5, colors={(0, 0): nf.AMBER_SOFT})
    nf.grid(ax, 15, 15, [[f"{v}" for v in B_]], cell=9, cell_h=7, fs=10.5, colors={(0, 0): nf.AMBER_SOFT})
    nf.grid(ax, 50, 33, [[str(r) for r in rk(A_)]], cell=9, cell_h=7, fs=10.5, colors=lambda i, j, v: nf.INDIGO_SOFT)
    nf.grid(ax, 50, 15, [[str(r) for r in rk(B_)]], cell=9, cell_h=7, fs=10.5, colors=lambda i, j, v: nf.INDIGO_SOFT)
    for yy in (29.5, 11.5):
        nf.arrow(ax, (43.5, yy), (49, yy), lw=2, color=nf.MUTED)
    nf.box(ax, 89, 20, 18, 12, t("같은 순서", "same order"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    nf.text(ax, 89, 10, t("순위 상관 +1", "rank correlation +1"), bold=True, color=nf.GREEN, fs=10)
    nf.note(ax, 45, 3, t("값은 달라도 순서가 같으면 +1, 관계가 없으면 0입니다",
                         "different values, same order: +1; no relation: 0"))


@nf.figure("correlated-copy", size=(8.5, 3.9))
def correlated_copy(ax, t):
    nf.text(ax, 23, 44, t("복사본이 없을 때", "without the copy"), bold=True)
    inc = nf.box(ax, 23, 31, 20, 8, "income", fc=nf.INDIGO_SOFT, fs=10.5)
    mod = nf.box(ax, 23, 17, 20, 7, t("모델", "model"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10)
    nf.arrow(ax, inc, mod, color=nf.INDIGO, lw=2)
    nf.text(ax, 23, 6.5, t("소득 중요도 +0.055", "income importance +0.055"), bold=True, fs=10)
    nf.line(ax, (45, 3), (45, 41), color=nf.LINE, lw=1, dashed=True)
    nf.text(ax, 73, 44, t("거의 같은 복사본이 있을 때 (상관 0.98)", "with a near copy (correlation 0.98)"), bold=True)
    a = nf.box(ax, 57, 31, 18, 8, "income", fc=nf.INDIGO_SOFT, fs=10.5)
    b = nf.box(ax, 88, 31, 18, 8, "salary_band", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    nf.line(ax, a, b, color=nf.MUTED, dashed=True)
    nf.text(ax, 72.5, 37, t("≈ 같은 정보", "≈ same info"), fs=9.5, color=nf.MUTED)
    m = nf.box(ax, 73.5, 17, 20, 7, t("모델", "model"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10)
    nf.arrow(ax, a, m, color=nf.INDIGO, lw=2)
    nf.arrow(ax, b, m, color=nf.AMBER, lw=2)
    nf.text(ax, 73.5, 8.5, t("소득 +0.015, 급여 등급 +0.022", "income +0.015, salary_band +0.022"), bold=True, fs=10)
    nf.text(ax, 73.5, 3.2, t("하나를 뒤섞어도 다른 하나가 받쳐 줍니다", "shuffle one and the other still holds up"),
            fs=9.5, color=nf.RED)


# ---------------------------------------------------------------- section 7

@nf.figure("open-the-box", size=(8.5, 3.8))
def open_the_box(ax, t):
    nf.text(ax, 25, 43, t("지금까지: 바깥에서", "so far: from outside"), bold=True)
    nf.text(ax, 75, 43, t("기계적 해석 가능성: 안을 봄", "mechanistic: look inside"), bold=True)
    bb = nf.box(ax, 25, 22, 22, 18, "?", fc=nf.GRAY_SOFT, ec=nf.INK, lw=2, fs=18, bold=True)
    nf.arrow(ax, (3, 22), bb, t("입력", "input"), off=2.8)
    nf.arrow(ax, bb, (47, 22), t("출력", "output"), off=2.8)
    nf.magnifier(ax, 25, 36, s=7)
    nf.line(ax, (50, 3), (50, 41), color=nf.LINE, lw=1, dashed=True)
    nf.box(ax, 75, 22, 40, 24, "", fc=nf.WHITE, ec=nf.INK, lw=2)
    pts = [(63, 28), (63, 16), (75, 30), (75, 22), (75, 14), (87, 24), (87, 16)]
    ns = [nf.node(ax, x, y, r=2.0, fc=nf.AMBER if (x, y) in {(75, 22), (87, 24)} else nf.INDIGO) for x, y in pts]
    for a, b in [(0, 2), (0, 3), (1, 3), (1, 4), (2, 5), (3, 5), (3, 6), (4, 6)]:
        nf.line(ax, ns[a], ns[b], color=nf.MUTED, lw=1.2)
    nf.note(ax, 75, 4.5, t("뉴런, 어텐션 헤드, 회로가\n어떤 행동을 만드는지 찾습니다", "find which neurons, attention heads and\ncircuits produce which behaviour"))
    nf.note(ax, 25, 4.5, t("입력과 출력만 봅니다", "we only see input and output"))


@nf.figure("activation-patching", size=(8.5, 4.2))
def activation_patching(ax, t):
    def run(y, x_in, mid_col, out_s, out_col, title):
        nf.text(ax, 3, y + 8.5, title, ha="left", fs=10, bold=True)
        i = nf.box(ax, 10, y, 12, 8, x_in, fc=nf.WHITE, fs=10)
        m1 = nf.box(ax, 33, y, 14, 8, t("내부 값", "inner values"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=9.5)
        m2 = nf.box(ax, 58, y, 14, 8, t("내부 값", "inner values"), fc=mid_col[0], ec=mid_col[1], fs=9.5)
        o = nf.box(ax, 84, y, 24, 8, out_s, fc=out_col[0], ec=out_col[1], bold=True, fs=10)
        nf.arrow(ax, i, m1, color=nf.MUTED)
        nf.arrow(ax, m1, m2, color=nf.MUTED)
        nf.arrow(ax, m2, o, color=nf.MUTED)
        return m2
    a = run(36, t("입력 A", "input A"), (nf.GRAY_SOFT, nf.LINE), t("출력 A", "output A"), (nf.INDIGO_SOFT, nf.INDIGO),
            t("입력 A를 그대로 실행", "run input A as usual"))
    b = run(13, t("입력 B", "input B"), (nf.AMBER_SOFT, nf.AMBER), t("출력이 바뀌었나?", "did the output change?"),
            (nf.AMBER_SOFT, nf.AMBER), t("입력 B를 실행하되, 가운데 값을 A의 것으로 바꿔 넣음", "run input B, but paste in A's inner values"))
    nf.arrow(ax, a, b, t("A의 값을 옮겨 붙임", "paste A's values"), color=nf.AMBER, lw=2, rad=-0.35, off=3.4, pos=0.45)
    nf.note(ax, 50, 3, t("출력이 바뀌면 그 부분이 결과를 좌우하는 구성 요소입니다",
                          "if the output changes, that part decides the result"))


# ---------------------------------------------------------------- story box

@nf.figure("story-tension-stop", size=(8, 3.8))
def story_tension_stop(ax, t):
    nf.bubble(ax, 15, 38, 24, 7, t('"3 더하기 2는?"', '"What is 3 plus 2?"'), fs=10, tail="left")
    xs = [26, 40, 54, 68, 82]
    for k, x in enumerate(xs):
        nf.badge(ax, x, 27.5, k + 1, r=2.6, fc=nf.AMBER if k < 4 else nf.GREEN, tc=nf.INK, fs=10)
    nf.text(ax, 12, 27.5, t("두드림", "taps"), fs=10, bold=True)
    # the questioner's tension (an idea, not a measurement)
    ys = [8, 10, 13, 17, 21]
    ax.plot(xs, ys, color=nf.RED, lw=2.4, marker="o", ms=5, zorder=3)
    ax.plot([xs[-1], xs[-1] + 9], [ys[-1], 7], color=nf.GREEN, lw=2.4, marker="o", ms=5, zorder=3)
    ax.plot([2, 96], [4.5, 4.5], color=nf.LINE, lw=1)
    nf.text(ax, 12, 14, t("질문자의\n긴장", "questioner's\ntension"), fs=10, bold=True, color=nf.RED)
    nf.text(ax, 96, 14, t("긴장이\n풀림", "tension\nreleases"), fs=10, bold=True, color=nf.GREEN)
    ax.plot([xs[-1], xs[-1]], [24.5, 22.5], color=nf.GREEN, lw=1.5, zorder=3)
    nf.text(ax, 82, 34.5, t("다섯 번째에서 멈춤", "stops at the fifth"), fs=10, bold=True, color=nf.GREEN)
    nf.note(ax, 50, 1.5, t("한스는 셈이 아니라 이 변화를 보고 멈춥니다", "Hans stops on this change, not on the sum"))


nf.run(__file__)
