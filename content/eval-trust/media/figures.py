# Concept pictures for the notes of "Trustworthy Evaluation".
#   python3 content/eval-trust/media/figures.py              draw every picture (Korean and English)
#   python3 content/eval-trust/media/figures.py ngram-overlap  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (contamination_ci.out, llm_judge.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# numbers of contamination_ci.out
ALL = {"A": 0.715, "B": 0.662}
CLEAN = {"A": 0.628, "B": 0.681}
CI = {"A": (0.628, 0.574, 0.681), "B": (0.681, 0.628, 0.735)}
DIFF = (0.054, -0.020, 0.128)
CORRECT = [1, 1, 0, 1, 0]
RESAMPLES = [([0, 3, 3, 2, 2], 0.6), ([4, 0, 3, 1, 0], 0.8), ([2, 4, 3, 3, 3], 0.6),
             ([3, 2, 0, 4, 2], 0.4), ([2, 1, 0, 4, 3], 0.6)]
GOOD, BAD = nf.GREEN_SOFT, nf.RED_SOFT          # a right / a wrong answer


# ---------------------------------------------------------------- section 0

@nf.figure("three-checks", size=(8, 3.4))
def three_checks(ax, t):
    s = nf.box(ax, 14, 21, 22, 15, t("모델 X\n72%", "Model X\n72%"), fc=nf.WHITE, ec=nf.INK, bold=True, fs=12)
    rows = [(35, t("오염", "Contamination"), t("시험 문제가 새지 않았나?", "Did the exam leak?"), t("2절", "§2")),
            (21, t("잡음", "Noise"), t("문제가 충분히 많은가?", "Are there enough questions?"), t("3·4절", "§3-4")),
            (7, t("심판 편향", "Judge bias"), t("누가 채점했나?", "Who did the grading?"), t("5·6절", "§5-6"))]
    for y, name, q, sec in rows:
        b = nf.box(ax, 66, y, 50, 10.5, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
        nf.text(ax, 45.5, y + 2.2, name, bold=True, fs=10.5, ha="left")
        nf.text(ax, 45.5, y - 2.4, q, fs=10, ha="left")
        nf.text(ax, 87, y, sec, fs=9.5, color=nf.MUTED)
        nf.arrow(ax, s, (40.5, y), color=nf.MUTED, lw=1.5)
    nf.note(ax, 14, 6, t("이 숫자를 믿어도 될까?", "can we trust this number?"))


# ---------------------------------------------------------------- section 1

@nf.figure("score-is-a-sample", size=(8, 3.0))
def score_is_a_sample(ax, t):
    rng = np.random.default_rng(3)
    nf.cloud(ax, 24, 21, w=40, h=26)
    pts = []
    while len(pts) < 36:
        x, y = rng.uniform(8, 40), rng.uniform(11, 30)
        if all(math.hypot(x - a, y - b) > 3.4 for a, b in pts):
            pts.append((x, y))
    picked = set(rng.choice(36, 7, replace=False).tolist())
    for k, (x, y) in enumerate(pts):
        ax.add_patch(Rectangle((x - 1, y - 1), 2, 2, facecolor=nf.AMBER if k in picked else nf.LINE,
                               edgecolor=nf.AMBER if k in picked else nf.MUTED, linewidth=0.8, zorder=4))
    nf.note(ax, 24, 3.5, t("실력을 재 볼 수 있는 모든 문제 (세상)", "every question that could test the skill"))
    sample = nf.box(ax, 64, 21, 20, 14, t("벤치마크\n(뽑힌 문항)", "benchmark\n(drawn items)"), fc=nf.AMBER_SOFT,
                    ec=nf.AMBER)
    nf.arrow(ax, (46, 21), sample, t("뽑는다", "draw"), color=nf.AMBER, off=2.8)
    score = nf.box(ax, 90, 21, 15, 14, t("점수\n= 평균", "score\n= mean"), fc=nf.WHITE, ec=nf.INK, bold=True)
    nf.arrow(ax, sample, score, color=nf.INK)
    nf.note(ax, 77, 6.5, t("다른 문항을 뽑았다면 점수도 조금 달랐을 것입니다", "other items drawn, a slightly different score"))


# ---------------------------------------------------------------- section 2

@nf.figure("ngram-overlap", size=(8, 3.9))
def ngram_overlap(ax, t):
    s1 = "the cat sat on the mat".split()
    s2 = "a cat sat on the sofa".split()
    for y, name, words in [(40, "s1", s1), (28, "s2", s2)]:
        nf.text(ax, 3.5, y, name, bold=True, color=nf.INDIGO)
        for k, w in enumerate(words):
            nf.box(ax, 13 + k * 8.8, y, 8, 6.5, w, fc=nf.WHITE, fs=10)
    nf.note(ax, 35, 20.5, t("n = 3: 연달아 나오는 단어 3개씩 묶습니다", "n = 3: take every run of 3 words in a row"))
    chips = [("the cat sat", False), ("cat sat on", True), ("sat on the", True), ("on the mat", False)]
    nf.note(ax, 76, 47, t("s1의 3-gram", "3-grams of s1"), fs=10)
    nf.note(ax, 93, 47, t("s2에도?", "in s2?"), fs=10)
    for k, (g, yes) in enumerate(chips):
        y = 41 - k * 8.2
        nf.box(ax, 76, y, 21, 6.5, g, fc=nf.GREEN_SOFT if yes else nf.RED_SOFT, ec=nf.GREEN if yes else nf.RED, fs=10)
        nf.text(ax, 93, y, t("예", "yes") if yes else t("아니요", "no"), color=nf.GREEN if yes else nf.RED, bold=True,
                fs=10)
    nf.box(ax, 32, 8, 56, 9, t("중복도 = 겹치는 2 ÷ 전체 4 = 0.50", "overlap = shared 2 ÷ total 4 = 0.50"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=11)


@nf.figure("flagged-split", size=(8, 2.9))
def flagged_split(ax, t):
    x0, wtot = 6, 88.0
    parts = [(100, nf.RED_SOFT, nf.RED), (2, nf.AMBER, nf.AMBER), (298, nf.GREEN_SOFT, nf.GREEN)]
    x = x0
    xs = []
    for n, fc, ec in parts:
        w = wtot * n / 400
        ax.add_patch(Rectangle((x, 16), w, 9, facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2))
        xs.append((x, w))
        x += w
    nf.text(ax, x0 + xs[0][1] / 2, 20.5, t("유출 100", "leaked 100"), bold=True, fs=10.5)
    nf.text(ax, xs[2][0] + xs[2][1] / 2, 20.5, t("깨끗한 문항 298", "clean items 298"), bold=True, fs=10.5)
    nf.text(ax, 50, 33.5, t("벤치마크 400문항 (새 문항 300 + 베낀 문항 100)",
                            "benchmark: 400 items (300 new + 100 copied)"), bold=True)
    fx1 = xs[1][0] + xs[1][1]
    for (a0, a1, col) in [(x0, fx1, nf.RED), (fx1 + 1, x0 + wtot, nf.GREEN)]:
        nf.line(ax, (a0, 11), (a1, 11), color=col, lw=1.8)
        nf.line(ax, (a0, 11), (a0, 14), color=col, lw=1.8)
        nf.line(ax, (a1, 11), (a1, 14), color=col, lw=1.8)
    nf.text(ax, x0, 5.5, t("표시된 문항 102 = 유출 100 + 거짓 경보 2", "flagged 102 = 100 leaked + 2 false alarms"),
            color=nf.RED, bold=True, fs=10, ha="left")
    nf.text(ax, x0 + wtot, 5.5, t("나머지 298개가 깨끗한 문항", "the other 298 are clean"), color=nf.GREEN, bold=True,
            fs=10, ha="right")
    nf.arrow(ax, (xs[1][0] + 0.2, 30), (xs[1][0] + 0.2, 25.4), color=nf.AMBER, lw=1.4, gap=0)
    nf.note(ax, xs[1][0] + 2, 29.2, t("거짓 경보 2 (유출 아님)", "2 false alarms (not leaked)"), fs=9.5, ha="left")


@nf.figure("contamination-effect", size=(7.5, 3.6), kind="plot")
def contamination_effect(ax, t):
    w = 0.34
    xs = np.arange(2)
    for k, (m, col) in enumerate([("A", nf.INDIGO), ("B", nf.AMBER)]):
        vals = [ALL[m], CLEAN[m]]
        bars = ax.bar(xs + (k - 0.5) * w, vals, w * 0.92, color=col, label=t(f"모델 {m}", f"model {m}"))
        for x, v in zip(xs + (k - 0.5) * w, vals):
            ax.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks(xs, [t("전체 400문항", "all 400 items"), t("깨끗한 298문항만", "clean 298 items only")])
    ax.set_ylim(0, 0.88)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("정확도", "accuracy"))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])


# ---------------------------------------------------------------- section 3

@nf.figure("bootstrap-resamples", size=(8, 4.4))
def bootstrap_resamples(ax, t):
    cell = 6.2
    x0 = 24
    nf.text(ax, 33, 53.5, t("문항 번호 (0부터 4)", "item number (0 to 4)"), fs=10, color=nf.MUTED)
    rows = [("original", [0, 1, 2, 3, 4], CORRECT, 0.6)] + [(f"r{k}", idx, [CORRECT[i] for i in idx], s)
                                                          for k, (idx, s) in enumerate(RESAMPLES, 1)]
    nf.text(ax, 64, 49.3, t("점수", "score"), fs=10, color=nf.MUTED)
    for i, (key, idx, ok, score) in enumerate(rows):
        y = 49 - i * 7.6
        label = t("원래 시험", "original") if key == "original" else t(f"다시 뽑기 {i}", f"resample {i}")
        nf.text(ax, x0 - 2, y - cell / 2, label, fs=10, ha="right", bold=key == "original")
        nf.grid(ax, x0, y, [idx], cell=cell, cell_h=6.4, colors=lambda a, j, v, ok=ok: GOOD if ok[j] else BAD,
                bold=set())
        nf.text(ax, 64, y - 3.2, f"{score:.1f}", bold=True, fs=11, color=nf.INK)
    nf.box(ax, 88, 41, 17, 5, "", fc=GOOD, ec=nf.LINE)
    nf.text(ax, 88, 41, t("맞힘 (1)", "right (1)"), fs=9.5)
    nf.box(ax, 88, 34, 17, 5, "", fc=BAD, ec=nf.LINE)
    nf.text(ax, 88, 34, t("틀림 (0)", "wrong (0)"), fs=9.5)
    nf.note(ax, 88, 20, t("같은 문항이\n여러 번 뽑히기도,\n안 뽑히기도 합니다", "an item may be\ndrawn twice or\nnot at all"), fs=9.5)


@nf.figure("ci-width-vs-items", size=(7.5, 3.6), kind="plot")
def ci_width_vs_items(ax, t):
    n = np.logspace(math.log10(60), math.log10(15000), 100)
    ax.plot(n, 2 * np.sqrt(0.25 / n) * 100, color=nf.INDIGO, lw=2.2)
    pts = [(100, "±10"), (400, "±5"), (1600, "±2.5"), (10000, "±1")]
    for k, (nn, lab) in enumerate(pts):
        v = 2 * math.sqrt(0.25 / nn) * 100
        ax.plot([nn], [v], "o", color=nf.AMBER, ms=8, zorder=5)
        ax.annotate(f"n = {nn:,}\n{lab}" + t("점", " pt" if nn == 10000 else " pts"), (nn, v), textcoords="offset points", xytext=(10, 8), fontsize=9.5)
    ax.set_xscale("log")
    ax.set_xlim(60, 30000)
    ax.set_ylim(0, 14)
    ax.set_xticks([100, 400, 1600, 10000], ["100", "400", "1,600", "10,000"])
    nf.style(ax, t("문항 수 n (정답률 50% 근처)", "number of items n (accuracy near 50%)"),
             t("95% 구간의 반폭 (점)", "half-width of the 95% interval (points)"))
    ax.text(0.97, 0.9, t("문항 4배 → 흔들림 절반", "4× the items → half the wobble"), transform=ax.transAxes, ha="right",
            fontsize=10.5, color=nf.RED)


@nf.figure("ci-overlap", size=(7.5, 2.9), kind="plot")
def ci_overlap(ax, t):
    ax.axvspan(CI["B"][1], CI["A"][2], color=nf.AMBER_SOFT, zorder=0)
    for y, m, col in [(1, "A", nf.INDIGO), (0, "B", nf.AMBER)]:
        s, lo, hi = CI[m]
        ax.plot([lo, hi], [y, y], color=col, lw=5, solid_capstyle="round")
        ax.plot([s], [y], "o", color=nf.INK, ms=7, zorder=5)
        ax.text(s, y + 0.27, f"{s:.3f}  [{lo:.3f}, {hi:.3f}]", ha="center", fontsize=10)
    ax.set_yticks([1, 0], [t("모델 A", "model A"), t("모델 B", "model B")])
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0.53, 0.78)
    ax.text((CI["B"][1] + CI["A"][2]) / 2, -0.38, t("겹치는 구간", "overlap"), ha="center", fontsize=9.5, color=nf.MUTED)
    nf.style(ax, t("깨끗한 문항의 점수와 95% 신뢰구간", "score and 95% interval on the clean items"), None)


# ---------------------------------------------------------------- section 4

@nf.figure("paired-resample", size=(8, 3.3))
def paired_resample(ax, t):
    q = nf.box(ax, 14, 22, 20, 12, t("다시 뽑은\n같은 문항", "the same\nresampled items"), fc=nf.WHITE, ec=nf.INK)
    a = nf.box(ax, 47, 32, 22, 8, t("모델 A 채점", "score model A"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    b = nf.box(ax, 47, 12, 22, 8, t("모델 B 채점", "score model B"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    d = nf.box(ax, 78, 22, 24, 12, t("차이\nB − A", "difference\nB − A"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, q, a)
    nf.arrow(ax, q, b)
    nf.arrow(ax, a, d)
    nf.arrow(ax, b, d)
    nf.note(ax, 50, 3.5, t("5,000번 되풀이해 차이 5,000개를 모읍니다", "repeat 5,000 times and collect 5,000 differences"))


@nf.figure("difference-interval", size=(7.5, 2.9), kind="plot")
def difference_interval(ax, t):
    d, lo, hi = DIFF
    ax.axvspan(lo, 0, color=nf.RED_SOFT, zorder=0)
    ax.plot([lo, hi], [0, 0], color=nf.GREEN, lw=5, solid_capstyle="round")
    ax.plot([d], [0], "o", color=nf.INK, ms=7, zorder=5)
    ax.axvline(0, color=nf.INK, lw=1.6, ls="--")
    ax.text(d, 0.3, f"+{d:.3f}  [{lo:+.3f}, {hi:+.3f}]", ha="center", fontsize=10)
    ax.text(0.004, -0.36, t("0 = 차이 없음", "0 = no difference"), ha="left", fontsize=9.5, color=nf.INK)
    ax.set_xlim(-0.06, 0.16)
    ax.set_ylim(-0.55, 0.65)
    ax.set_yticks([])
    nf.style(ax, t("B − A (깨끗한 문항)", "B − A (clean items)"), None)
    ax.text(0.155, -0.36, t("B가 앞섬 →", "B ahead →"), ha="right", fontsize=9.5, color=nf.MUTED)
    ax.text(-0.055, -0.36, t("← A가 앞섬", "← A ahead"), ha="left", fontsize=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- section 5

@nf.figure("judge-bonuses", size=(8, 4.5))
def judge_bonuses(ax, t):
    cols = [(24, t("답 0 (먼저)", "answer 0 (first)"), [("+0.13", "q"), ("+0.6", "o"), ("0.004 × 383 = 1.532", "l"), ("0", "f")], "2.262"),
            (76, t("답 1 (나중)", "answer 1 (second)"), [("−0.13", "q"), ("0", "o"), ("0.004 × 251 = 1.004", "l"), ("+0.5", "f")], "1.374")]
    names = {"q": t("품질", "quality"), "o": t("먼저 보임", "shown first"), "l": t("길이 보너스", "length bonus"),
             "f": t("같은 계열", "same family")}
    for x, title, rows, total in cols:
        nf.text(ax, x, 53, title, bold=True)
        for k, (v, key) in enumerate(rows):
            y = 45 - k * 8
            real = key == "q"
            nf.box(ax, x, y, 40, 6.6, "", fc=nf.GREEN_SOFT if real else nf.RED_SOFT, ec=nf.GREEN if real else nf.RED)
            nf.text(ax, x - 18.5, y, names[key], fs=9.5, ha="left")
            nf.text(ax, x + 18.5, y, v, fs=10, ha="right", bold=True)
        nf.box(ax, x, 6.5, 40, 7.5, t("합계 ", "total ") + total, fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.text(ax, 50, 29, "vs", color=nf.MUTED, bold=True)
    nf.note(ax, 50, 14, t("초록 = 진짜 실력, 빨강 = 심판의 버릇", "green = real quality, red = the judge's habits"), fs=9.5)


@nf.figure("kappa-by-hand", size=(8, 4.2))
def kappa_by_hand(ax, t):
    truth = [1] * 5 + [0] * 5
    judge = [1] * 7 + [0] * 3
    cell = 6.4
    x0 = 24
    nf.text(ax, 2, 49, "", fs=9)
    for y, name, vals in [(48, t("정답", "truth"), truth), (40, t("심판", "judge"), judge)]:
        nf.text(ax, x0 - 2, y - cell / 2, name, fs=10.5, ha="right", bold=True)
        nf.grid(ax, x0, y, [[("답 1" if v else "답 0") if t("a", "b") == "a" else ("ans 1" if v else "ans 0") for v in vals]],
                cell=cell, cell_h=6.4, fs=8.5,
                colors=lambda i, j, v, vals=vals, name=name: (nf.GRAY_SOFT if name == t("정답", "truth") else
                                                              (GOOD if judge[j] == truth[j] else BAD)))
    nf.text(ax, x0 + 5 * cell, 52.5, "", fs=9)
    nf.note(ax, x0 + 5 * cell, 30.5, t("초록 = 일치 8, 빨강 = 불일치 2 → 일치율 0.8", "green = 8 agree, red = 2 differ → agreement 0.8"), fs=10)
    nf.box(ax, 27, 18, 44, 14, "", fc=nf.WHITE, ec=nf.LINE)
    nf.text(ax, 27, 21.5, t("운으로 기대되는 일치", "agreement expected by luck"), fs=10, color=nf.MUTED)
    nf.text(ax, 27, 15.2, "0.7 × 0.5 + 0.3 × 0.5 = 0.50", fs=11, bold=True)
    nf.box(ax, 75, 18, 44, 14, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.text(ax, 75, 21.5, "κ = (0.8 − 0.5) ÷ (1 − 0.5)", fs=11)
    nf.text(ax, 75, 15.2, "= 0.60", fs=12, bold=True)
    nf.arrow(ax, (49.5, 18), (52.5, 18), color=nf.MUTED, lw=1.4, gap=0)
    nf.note(ax, 50, 5, t("심판은 10번 중 7번 '답 1', 정답은 10번 중 5번 '답 1'", "the judge says 'answer 1' 7 of 10 times; the truth is 'answer 1' 5 of 10"), fs=9.5)


# ---------------------------------------------------------------- section 6

@nf.figure("swap-order", size=(8, 4))
def swap_order(ax, t):
    nf.text(ax, 50, 47, t("한 번 더, 순서를 바꿔서", "ask again with the order swapped"), bold=True)
    for y, first, second, pick in [(33, t("답 0", "answer 0"), t("답 1", "answer 1"), t("답 0", "answer 0")),
                                   (14, t("답 1", "answer 1"), t("답 0", "answer 0"), t("답 1", "answer 1"))]:
        nf.box(ax, 12, y, 17, 9, first, fc=nf.AMBER_SOFT, ec=nf.AMBER)
        nf.box(ax, 32, y, 17, 9, second, fc=nf.WHITE, ec=nf.LINE)
        nf.text(ax, 12, y + 7, t("첫 자리", "first slot"), fs=9, color=nf.MUTED)
        nf.text(ax, 32, y + 7, t("둘째 자리", "second slot"), fs=9, color=nf.MUTED)
        j = nf.box(ax, 52, y, 15, 9, t("심판", "judge"), fc=nf.WHITE, ec=nf.INK)
        nf.arrow(ax, (41, y), j, color=nf.MUTED, lw=1.3, gap=0.3)
        nf.arrow(ax, j, (70, y), color=nf.INK, lw=1.4, gap=0.3)
        nf.text(ax, 80, y, t("고른 답: ", "picks: ") + pick, bold=True, fs=10.5, color=nf.RED)
    nf.note(ax, 80, 23.5, t("같은 두 답인데 판정이 뒤집힘", "same two answers, verdict flips"), fs=9.5, color=nf.RED)
    nf.note(ax, 50, 3.5, t("이런 쌍이 30%였습니다. 두 점수를 평균하면 첫 자리 보너스가 서로 지워집니다",
                           "30% of pairs did this; averaging the two scores cancels the first-slot bonus"), fs=9.5)


@nf.figure("swap-fixes", size=(7.5, 3.4), kind="plot")
def swap_fixes(ax, t):
    labels = [t("한 순서만", "one order"), t("두 순서 평균", "both orders\naveraged"),
              t("두 순서가 같은 쌍만", "only pairs with\nthe same verdict")]
    vals = [0.794, 0.850, 0.915]
    used = ["100%", "100%", "70%"]
    cols = [nf.LINE, nf.INDIGO, nf.GREEN]
    ax.bar(range(3), vals, 0.55, color=cols)
    for k, (v, u) in enumerate(zip(vals, used)):
        ax.text(k, v + 0.02, f"{v:.3f}", ha="center", fontsize=10.5, fontweight="bold")
        ax.text(k, 0.05, t("쓰는 쌍 ", "pairs used ") + u, ha="center", fontsize=9.5, color=nf.INK if k == 0 else nf.WHITE)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 1.05)
    nf.style(ax, None, t("정답과의 일치율", "agreement with the truth"))


@nf.figure("habits-that-stay", size=(8, 3.6), kind="plot")
def habits_that_stay(ax, t):
    rows = [(t("틀린 판정 150개 중\n더 긴 답을 고른 비율", "of 150 wrong verdicts:\nchose the longer answer"), 89, nf.RED),
            (t("편향이 없다면", "with no length bias"), 50, nf.LINE),
            (t("자기 계열 답이 하나뿐인 441쌍:\n심판이 그 답을 고른 비율", "441 pairs, one own-family answer:\njudge picked it"), 65, nf.RED),
            (t("그 답이 실제로 더 나은 비율", "it was truly better"), 52, nf.LINE)]
    ys = [5.0, 4.0, 2.4, 1.4]
    for y, (lab, v, col) in zip(ys, rows):
        ax.barh(y, v, 0.8, color=col)
        ax.text(v + 1.5, y, f"{v}%" + (t(" (약)", " (about)") if v == 50 else ""), va="center", fontsize=10.5,
                fontweight="bold")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 105)
    ax.set_ylim(0.7, 5.7)
    nf.style(ax, "%", None)


# ---------------------------------------------------------------- the story box: Student at Guinness

@nf.figure("story-timeline", size=(8.5, 3.6))
def story_timeline(ax, t):
    ax.plot([6, 94], [31, 31], color=nf.LINE, lw=3, zorder=1)
    items = [(17, "1899", t("더블린의 기네스 양조장에\n화학자로 입사", "joins the Guinness\nbrewery in Dublin\nas a chemist")),
             (50, "1908", t("논문 \"평균의 확률오차\"\n(Biometrika)", "paper \"The Probable Error of a Mean\"\n(Biometrika)")),
             (83, t("지금", "today"), t("\"스튜던트 t 분포\"로\n불림", "called Student's\nt-distribution"))]
    for x, year, label in items:
        nf.node(ax, x, 31, "", r=2, fc=nf.AMBER)
        nf.text(ax, x, 37.5, year, bold=True, fs=12)
        nf.box(ax, x, 15.5, 30, 16, label, fc=nf.WHITE, fs=10)
    nf.note(ax, 50, 3.2, t("1908: 회사 규정 때문에 필명 \"스튜던트\"로 발표", "1908: published under the pen name \"Student\", a company rule"),
            fs=10)


nf.run(__file__)
