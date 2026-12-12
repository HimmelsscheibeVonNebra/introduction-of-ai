# Concept pictures for the notes of "Probability and statistics basics".
#   python3 content/statistics/media/figures.py              draw every picture (Korean and English)
#   python3 content/statistics/media/figures.py die-counts   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (dice_and_coins.out, normal_and_mle.out, bayes_rule.out)
# or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

COUNTS = [9899, 9981, 9959, 9876, 10153, 10132]                 # dice_and_coins.out: 60,000 rolls
FACES = [1, 2, 3, 4, 5, 6]
GAPS = [("10", 0.600), ("100", 0.190), ("1,000", 0.075), ("10,000", 0.003), ("60,000", 0.013)]
BASE_RATES = [("1/1,000", 0.019), ("1/100", 0.161), ("1/10", 0.679), ("1/2", 0.950)]   # bayes_rule.out
SMALL_P = [(0.3, "0.000075"), (0.5, "0.000977"), (0.7, "0.002224"), (0.9, "0.000478")]  # normal_and_mle.out


# ---------------------------------------------------------------- section 0

@nf.figure("probability-ruler", size=(8, 3.0))
def probability_ruler(ax, t):
    x0, x1, y = 9, 91, 15

    def at(p):
        return x0 + (x1 - x0) * p
    ax.plot([x0, x1], [y, y], color=nf.INK, lw=2.5, solid_capstyle="round", zorder=1)
    for p, label in [(0, t("0\n절대 안 일어남", "0\nnever happens")), (1, t("1\n반드시 일어남", "1\nalways happens"))]:
        nf.node(ax, at(p), y, r=1.6, fc=nf.INK)
        nf.text(ax, at(p) + (3 if p == 0 else -3), y - 7, label, fs=10, color=nf.MUTED,
                ha="left" if p == 0 else "right")
    marks = [(0.5, t("동전 앞면\n0.5 = 50%", "coin shows heads\n0.5 = 50%"), nf.BLUE, 28),
             (0.7, t("내일 비\n70%", "rain tomorrow\n70%"), nf.AMBER, 28),
             (0.9, t("AI의 \"90% 확신해요\"", "AI: \"90% sure\""), nf.GREEN, 17)]
    for p, label, colour, ly in marks:
        n = nf.node(ax, at(p), y, r=2.3, fc=colour)
        if ly > 20:
            nf.text(ax, at(p), ly + 2, label, fs=10)
            nf.line(ax, (at(p), y + 2.8), (at(p), ly - 3), color=colour, lw=1.4, gap=0)
    nf.text(ax, at(0.9), 29, t("AI의\n\"90% 확신해요\"", "AI says\n\"90% sure\""), fs=10)
    nf.line(ax, (at(0.9), y + 2.8), (at(0.9), 25), color=nf.GREEN, lw=1.4, gap=0)
    nf.note(ax, 50, 34.5, t("확률은 0과 1 사이의 수입니다", "a probability is a number between 0 and 1"))


# ---------------------------------------------------------------- section 1

@nf.figure("random-variable", size=(8, 3.6))
def random_variable(ax, t):
    b = nf.box(ax, 13, 36, 20, 8, t("주사위 굴리기", "roll a die"), fc=nf.WHITE)
    face = t("눈", "face")
    c = nf.grid(ax, 42, 41, [FACES, ["1/6"] * 6], cell=8, cell_h=6, rows=[face, t("확률", "probability")],
                fs=10.5, colors=lambda i, j, v: nf.INDIGO_SOFT if i == 0 else None)
    nf.arrow(ax, b, (35.5, 38), lw=1.8)
    nf.note(ax, 66, 24.8, t("확률변수 = 주사위의 눈, 확률의 합 = 1", "random variable = the face; probabilities add up to 1"))
    b2 = nf.box(ax, 13, 13, 20, 8, t("동전 던지기", "flip a coin"), fc=nf.WHITE)
    nf.grid(ax, 42, 20, [t(["앞면", "뒷면"], ["heads", "tails"]), [1, 0], ["1/2", "1/2"]], cell=14, cell_h=5.2,
            rows=[t("나온 면", "side"), t("값 X", "value X"), t("확률", "probability")], fs=10.5,
            colors=lambda i, j, v: nf.AMBER_SOFT if i == 1 else None)
    nf.arrow(ax, b2, (35.5, 15), lw=1.8)
    nf.note(ax, 83, 7, t("앞면 = 1, 뒷면 = 0", "heads = 1, tails = 0"))


@nf.figure("die-counts", size=(8, 3.4), kind="plot")
def die_counts(ax, t):
    bars = ax.bar(FACES, [c / 60000 for c in COUNTS], color=nf.BLUE, width=0.62, zorder=3)
    for f, c in zip(FACES, COUNTS):
        ax.text(f, 0.075, f"{c:,}", ha="center", fontsize=10.5, color="white", fontweight="bold", zorder=5)
    ax.axhline(1 / 6, color=nf.INDIGO, lw=2, linestyle="--", zorder=4)
    ax.text(0.5, 0.2, t("이론 1/6 = 0.1667 (점선)", "theory 1/6 = 0.1667 (dashed)"), ha="left", color=nf.INDIGO, fontsize=10)
    ax.set_ylim(0, 0.215)
    ax.set_xlim(0.4, 6.6)
    ax.set_xticks(FACES)
    nf.style(ax, t("주사위의 눈 (60,000번 굴림)", "face of the die (60,000 rolls)"), t("전체에서의 비율", "share of all rolls"))


# ---------------------------------------------------------------- section 2

@nf.figure("expectation-balance", size=(8, 3.6))
def expectation_balance(ax, t):
    def at(v):
        return 12 + (v - 1) * 15.2
    ax.plot([5, 95], [14, 14], color=nf.INK, lw=3, solid_capstyle="round", zorder=2)
    ax.add_patch(Polygon([(at(3.5) - 4, 5), (at(3.5) + 4, 5), (at(3.5), 13.4)], closed=True, facecolor=nf.GREEN,
                         edgecolor="none", zorder=1))
    for v in FACES:
        nf.node(ax, at(v), 19.2, str(v), r=3.5, fc=nf.INDIGO, fs=11)
    nf.text(ax, at(3.5), 1.8, t("받침점 = 기댓값 3.5", "pivot = expectation 3.5"), color=nf.GREEN, bold=True, fs=10.5)
    nf.text(ax, 50, 38, "1·(1/6) + 2·(1/6) + 3·(1/6) + 4·(1/6) + 5·(1/6) + 6·(1/6) = 21/6 = 3.5", fs=11)
    nf.note(ax, 50, 30, t("눈마다 무게(확률)가 1/6로 같으므로, 균형이 잡히는 곳이 가운데 3.5입니다",
                          "every face weighs the same (probability 1/6), so it balances in the middle, at 3.5"))


@nf.figure("variance-squares", size=(8, 3.5), kind="plot")
def variance_squares(ax, t):
    sq = [(x - 3.5) ** 2 for x in FACES]
    ax.bar(FACES, sq, color=nf.AMBER, width=0.62, zorder=3)
    for x, s in zip(FACES, sq):
        ax.text(x, s + 0.2, f"{s:.2f}", ha="center", fontsize=10)
        ax.text(x, -1.45, f"({x} − 3.5)²", ha="center", fontsize=9, color=nf.MUTED)
    ax.axhline(35 / 12, color=nf.GREEN, lw=2, linestyle="--", zorder=4)
    ax.text(3.5, 4.0, t("평균 = 분산 2.9167 (합계 17.5 ÷ 6)", "mean = variance 2.9167 (total 17.5 ÷ 6)"),
            ha="center", color=nf.GREEN, fontsize=10.5, bbox=dict(facecolor=nf.PAPER, edgecolor="none", pad=1.5), zorder=5)
    ax.set_ylim(0, 7.6)
    ax.set_xlim(0.4, 6.6)
    ax.set_xticks([])
    nf.style(ax, None, t("기댓값에서 떨어진 거리의 제곱", "squared distance from the expectation"))
    ax.set_xlabel(t("주사위의 눈 x", "face x"), labelpad=15)


# ---------------------------------------------------------------- section 3

@nf.figure("gap-shrinks", size=(8, 3.4), kind="plot")
def gap_shrinks(ax, t):
    xs = range(len(GAPS))
    ax.bar(xs, [g for _, g in GAPS], color=nf.BLUE, width=0.6, zorder=3)
    for x, (_, g) in zip(xs, GAPS):
        ax.text(x, g + 0.018, f"{g:.3f}", ha="center", fontsize=10)
    ax.set_xticks(list(xs), [n for n, _ in GAPS])
    ax.set_ylim(0, 0.72)
    ax.annotate(t("조금 늘어도 정상:\n전체로는 줄어듭니다", "a small rise is normal:\nthe trend is still down"),
                xy=(4, 0.045), xytext=(3.3, 0.42), ha="center", fontsize=10, color=nf.MUTED,
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    nf.style(ax, t("굴린 횟수", "number of rolls"), t("지금까지의 평균과 3.5의 차이", "gap between the running average and 3.5"))


@nf.figure("coin-no-memory", size=(8, 3.2))
def coin_no_memory(ax, t):
    for k in range(5):
        nf.node(ax, 9 + 8.5 * k, 22, t("앞", "H"), r=3.4, fc=nf.AMBER, tc=nf.INK, fs=10.5)
    nf.note(ax, 26, 12.5, t("앞면이 이어서 나왔다", "heads came up several times in a row"))
    q = nf.node(ax, 56, 22, "?", r=3.6, fc="#b8bcc8", tc=nf.INK)
    nf.arrow(ax, (45, 22), q, lw=1.6, color=nf.MUTED, gap=0.4)
    h = nf.box(ax, 85, 30, 22, 8, t("앞면 1/2", "heads 1/2"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    tl = nf.box(ax, 85, 14, 22, 8, t("뒷면 1/2", "tails 1/2"), fc=nf.WHITE, ec=nf.INDIGO)
    nf.arrow(ax, q, h, lw=1.6)
    nf.arrow(ax, q, tl, lw=1.6)
    nf.text(ax, 26, 33, t("× \"뒷면이 나올 차례\"", "× \"tails is due\""), color=nf.RED, bold=True, fs=11)
    nf.note(ax, 26, 3.5, t("동전은 과거를 기억하지 못합니다", "the coin does not remember the past"))


# ---------------------------------------------------------------- section 4

@nf.figure("two-dice-grid", size=(8, 4.4))
def two_dice_grid(ax, t):
    x0, y0, cell = 24, 46, 6.2
    sums = [[i + j for j in FACES] for i in FACES]
    c = nf.grid(ax, x0, y0, sums, cell=cell, rows=[str(i) for i in FACES], cols=[str(j) for j in FACES], fs=10.5,
                colors=lambda i, j, v: nf.AMBER_SOFT if v == 7 else (nf.GREEN_SOFT if v == 2 else None),
                bold={(i, j) for i in range(6) for j in range(6) if sums[i][j] in (2, 7)})
    nf.text(ax, x0 + 3 * cell, 51.5, t("첫 번째 주사위", "first die"), fs=10, color=nf.MUTED)
    nf.text(ax, 9, y0 - 3 * cell, t("두 번째\n주사위", "second\ndie"), fs=10, color=nf.MUTED)
    nf.badge(ax, 69, 38, "7", fc=nf.AMBER)
    nf.text(ax, 73, 38, t("합이 7: 6가지\n= 6/36 = 1/6", "total 7: 6 pairs\n= 6/36 = 1/6"), ha="left", fs=10.5)
    nf.badge(ax, 69, 24, "2", fc=nf.GREEN, tc=nf.WHITE)
    nf.text(ax, 73, 24, t("합이 2: (1, 1) 한 가지\n= 1/36", "total 2: only (1, 1)\n= 1/36"), ha="left", fs=10.5)
    nf.note(ax, 80, 9, t("모두 6 × 6 = 36가지,\n똑같이 일어나기 쉽습니다", "6 × 6 = 36 pairs in all,\nevery pair equally likely"))


@nf.figure("sums-add-up", size=(8, 3.4))
def sums_add_up(ax, t):
    one = nf.box(ax, 12, 24, 18, 16, t("주사위 1개\n평균 3.5\n분산 35/12", "one die\nmean 3.5\nvariance 35/12"), fc=nf.WHITE)
    many = nf.box(ax, 53, 24, 34, 20, t("주사위 30개의 합\n평균 30 × 3.5 = 105\n분산 30 × 35/12 = 87.5\n표준편차 √87.5 ≈ 9.35",
                                        "sum of 30 dice\nmean 30 × 3.5 = 105\nvariance 30 × 35/12 = 87.5\nstandard deviation √87.5 ≈ 9.35"),
                  fc=nf.INDIGO_SOFT)
    nf.arrow(ax, one, many, t("30개를 더하면", "add up 30"), off=4)
    sim = nf.box(ax, 88, 24, 18, 16, t("시뮬레이션\n평균 104.97\n표준편차 9.35", "simulation\nmean 104.97\nsd 9.35"),
                 fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, many, sim, t("맞음", "agrees"), off=4, color=nf.GREEN, tc=nf.GREEN, fs=9.5)
    nf.note(ax, 50, 5, t("서로 영향을 주지 않는 값을 더하면 평균도 분산도 그냥 더해집니다",
                         "adding values that do not affect each other: means add, and variances add"))


# ---------------------------------------------------------------- section 5

@nf.figure("normal-two-numbers", size=(8, 3.6), kind="plot")
def normal_two_numbers(ax, t):
    mu, sd = 170, 8
    x = np.linspace(142, 198, 300)
    y = np.exp(-((x - mu) ** 2) / (2 * sd ** 2)) / (sd * math.sqrt(2 * math.pi))
    ax.plot(x, y, color=nf.INDIGO, lw=2.5, zorder=3)
    ax.fill_between(x, y, color=nf.INDIGO_SOFT, zorder=2)
    top = 1 / (sd * math.sqrt(2 * math.pi))
    far = math.exp(-2) * top
    ax.plot([mu, mu], [0, top], color=nf.AMBER, lw=2, linestyle="--", zorder=4)
    ax.plot([mu], [top], "o", color=nf.AMBER, ms=7, zorder=5)
    ax.text(mu + 1.5, top + 0.0035, t("평균 170 cm: 높이 0.04987", "mean 170 cm: height 0.04987"), ha="left", fontsize=10)
    ax.annotate("", xy=(mu + sd, 0.016), xytext=(mu, 0.016), arrowprops=dict(arrowstyle="<->", color=nf.RED, lw=1.8))
    ax.text(mu + sd / 2, 0.0195, t("표준편차 8", "sd 8"), ha="center", color=nf.RED, fontsize=10)
    ax.plot([186], [far], "o", color=nf.GREEN, ms=7, zorder=5)
    ax.annotate(t("186 cm (표준편차 2배)\n높이 0.00675", "186 cm (2 sd away)\nheight 0.00675"), xy=(186, far),
                xytext=(188, 0.026), ha="left", fontsize=10, color=nf.GREEN,
                arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    ax.set_xlim(142, 198)
    ax.set_ylim(0, 0.058)
    nf.style(ax, t("키 (cm)", "height (cm)"), t("밀도 (곡선의 높이)", "density (height of the curve)"))


@nf.figure("sd-ladder", size=(8, 3.5))
def sd_ladder(ax, t):
    def at(cm):
        return 50 + (cm - 170) * 80 / 48
    rows = [(33, 162, 178, "0.682", "68%", nf.INDIGO_SOFT, 1), (23, 154, 186, "0.955", "95%", nf.BLUE_SOFT, 2),
            (13, 146, 194, "0.998", "99.7%", nf.GRAY_SOFT, 3)]
    for y, lo, hi, share, rule, colour, k in rows:
        w = at(hi) - at(lo)
        nf.box(ax, 50, y, w, 7.4, t(f"평균 ± {k} 표준편차  {lo}~{hi} cm", f"mean ± {k} sd   {lo}-{hi} cm"), fc=colour,
               ec=nf.INDIGO, fs=10)
    ax.plot([50, 50], [8, 39], color=nf.AMBER, lw=1.8, linestyle="--", zorder=1)
    nf.text(ax, 50, 41.5, t("평균 170 cm", "mean 170 cm"), color=nf.AMBER, bold=True, fs=10)
    for y, lo, hi, share, rule, colour, k in rows:
        nf.text(ax, 98, y + 1.7, share, ha="right", fs=10.5, bold=True)
        nf.text(ax, 98, y - 2, t(f"약 {rule}", f"about {rule}"), ha="right", fs=9.5, color=nf.MUTED)
    nf.text(ax, 2, 41.5, t("세어 본 비율", "counted share"), ha="left", fs=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- section 6

@nf.figure("likelihood-cards", size=(8, 4.0))
def likelihood_cards(ax, t):
    for k in range(10):
        heads = k < 7
        nf.node(ax, 14 + 8 * k, 44, t("앞", "H") if heads else t("뒤", "T"), r=3.2, fc=nf.AMBER if heads else "#b8bcc8",
                tc=nf.INK, fs=10)
    nf.note(ax, 50, 37, t("10번 던져 앞면 7번, 뒷면 3번 (순서는 정해 두었다고 봅니다)",
                          "10 flips: 7 heads and 3 tails (the order is taken as fixed)"))
    nf.text(ax, 50, 29.5, "L(p) = p^7 · (1 − p)^3", fs=13, bold=True)
    for k, (p, val) in enumerate(SMALL_P):
        best = p == 0.7
        nf.box(ax, 14 + 24 * k, 13, 21, 13, f"p = {p}\nL = {val}", fc=nf.GREEN_SOFT if best else nf.WHITE,
               ec=nf.GREEN if best else nf.INDIGO, bold=best, fs=10.5, lw=2.2 if best else 1.5)
    nf.text(ax, 62, 3.8, t("가장 큼: 이 동전의 답은 p = 0.7 (= 7/10)", "largest: the answer for this coin is p = 0.7 (= 7/10)"),
            color=nf.GREEN, bold=True, fs=10)


@nf.figure("log-likelihood-sum", size=(8, 3.8))
def log_likelihood_sum(ax, t):
    nf.note(ax, 50, 44.5, t("200명의 키마다 밀도를 구해 곱하면, 아주 작은 수가 됩니다", "multiply the 200 densities and the result is tiny"),
            color=nf.RED)
    d = t("밀도", "density")

    def row(y, term, op, fc, ec):
        nf.box(ax, 14, y, 22, 8, term(1), fc=fc, ec=ec, fs=10)
        nf.text(ax, 28, y, op, fs=13, bold=True)
        nf.box(ax, 42, y, 22, 8, term(2), fc=fc, ec=ec, fs=10)
        nf.text(ax, 56, y, op, fs=13, bold=True)
        nf.text(ax, 63, y, "…", fs=13, bold=True)
        nf.text(ax, 70, y, op, fs=13, bold=True)
        nf.box(ax, 85, y, 24, 8, term(200), fc=fc, ec=ec, fs=10)
    row(36, lambda k: f"{d} {k}", "×", nf.RED_SOFT, nf.RED)
    row(12, lambda k: f"log({d} {k})", "+", nf.GREEN_SOFT, nf.GREEN)
    nf.arrow(ax, (50, 30), (50, 18), t("로그를 씌운다", "take the log"), off=9, color=nf.INDIGO, tc=nf.INDIGO, lw=2)
    nf.note(ax, 50, 3.4, t("합은 다루기 쉽고, 가장 큰 곳은 그대로입니다", "a sum is easy to handle, and the largest spot stays where it was"),
            color=nf.GREEN)


# ---------------------------------------------------------------- section 7

@nf.figure("natural-frequencies", size=(8, 4.4))
def natural_frequencies(ax, t):
    top = nf.box(ax, 50, 50, 24, 7, t("10,000명", "10,000 people"), fc=nf.WHITE, bold=True)
    sick = nf.box(ax, 25, 36, 34, 8, t("아픈 사람 100 (1%)", "sick: 100 (1%)"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    well = nf.box(ax, 75, 36, 34, 8, t("건강한 사람 9,900 (99%)", "healthy: 9,900 (99%)"), fc=nf.INDIGO_SOFT)
    nf.arrow(ax, top, sick)
    nf.arrow(ax, top, well)
    ps = nf.box(ax, 25, 21, 34, 8, t("양성 95 (95%)", "positive: 95 (95%)"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    pw = nf.box(ax, 75, 21, 34, 8, t("양성 495 (5%)", "positive: 495 (5%)"), fc=nf.RED_SOFT, ec=nf.RED)
    nf.arrow(ax, sick, ps)
    nf.arrow(ax, well, pw)
    res = nf.box(ax, 50, 6, 84, 8.5, t("양성 590명 중 진짜 아픈 사람 95명: 95 ÷ 590 ≈ 0.161",
                                        "of 590 positives, 95 are really sick: 95 ÷ 590 ≈ 0.161"), fc=nf.WHITE, bold=True, fs=11)
    nf.arrow(ax, ps, (30, 10.5), color=nf.GREEN)
    nf.arrow(ax, pw, (70, 10.5), color=nf.RED)


@nf.figure("base-rate-bars", size=(8, 3.4), kind="plot")
def base_rate_bars(ax, t):
    xs = range(len(BASE_RATES))
    ax.bar(xs, [v for _, v in BASE_RATES], color=[nf.RED, nf.AMBER, nf.BLUE, nf.GREEN], width=0.6, zorder=3)
    for x, (_, v) in zip(xs, BASE_RATES):
        ax.text(x, v + 0.03, f"{v:.3f}", ha="center", fontsize=10.5)
    ax.set_xticks(list(xs), [n for n, _ in BASE_RATES])
    ax.set_ylim(0, 1.12)
    nf.style(ax, t("병을 가진 사람의 비율 (기저율)", "share of people with the disease (base rate)"),
             t("양성일 때 정말 아플 확률", "chance of being sick given a positive"))


# ---------------------------------------------------------------- the story box (Galton's board)

@nf.figure("story-paths-count", size=(8, 3.8))
def story_paths_count(ax, t):
    nf.text(ax, 27, 43.5, t("못마다 그곳에 닿는 길의 수", "ways to reach each peg"), bold=True, fs=10.5)
    rows = 5
    pos = {}
    for k in range(rows):
        for j in range(k + 1):
            pos[(k, j)] = (27 + (j - k / 2) * 8.5, 36 - k * 7.2)
    for (k, j), (x, y) in pos.items():
        for nj in (j, j + 1):
            if (k + 1, nj) in pos:
                ax.plot([x, pos[(k + 1, nj)][0]], [y, pos[(k + 1, nj)][1]], color=nf.MUTED, lw=1.4, zorder=1)
    for (k, j), (x, y) in pos.items():
        ways = math.comb(k, j)
        nf.node(ax, x, y, str(ways), r=2.9, fc=nf.AMBER if ways == 6 else nf.INDIGO,
                tc=nf.INK if ways == 6 else nf.WHITE, fs=10.5)
    nf.text(ax, 72, 43.5, t("아래 칸에 닿는 길의 수 (모두 16가지)", "ways to reach each bin (16 in all)"), bold=True, fs=10.5)
    for j in range(rows):
        ways = math.comb(4, j)
        x = 52 + j * 10
        ax.add_patch(Rectangle((x - 3.8, 8), 7.6, ways * 4.4, facecolor=nf.AMBER if ways == 6 else nf.INDIGO,
                               edgecolor="none", zorder=2))
        nf.text(ax, x, 8 + ways * 4.4 + 2.2, str(ways), fs=10.5, bold=True)
    ax.plot([47, 97], [8, 8], color=nf.INK, lw=1.5)
    nf.note(ax, 72, 3.5, t("한가운데는 6가지, 양쪽 끝은 1가지씩", "6 ways to the middle, only 1 to each end"))


nf.run(__file__)
