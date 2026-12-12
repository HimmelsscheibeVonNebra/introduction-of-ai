# Concept pictures for the notes of "Building LLMs I: Data and Pretraining".
#   python3 content/pretraining/media/figures.py              draw every picture (Korean and English)
#   python3 content/pretraining/media/figures.py funnel       draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (data_pipeline.out, scaling_law.out) or are computed here.
import hashlib
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Ellipse, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the crawl funnel of data_pipeline.out
STEPS = [520, 434, 374, 330, 300]
# the toy law of section 4
TOY_N = [100, 1000, 10000, 100000]
TOY_L = [0.3 + 100 / n for n in TOY_N]
# scaling_law.out: parameters and held-out loss of the ten models
PARAMS = [311, 407, 505, 707, 917, 1361, 1837, 4061, 10045, 28157]
LOSSES = [1.787, 1.675, 1.315, 0.986, 0.787, 0.538, 0.468, 0.380, 0.371, 0.355]
PREDICTED = [0.307, -0.148, -0.548, -0.886]          # fit on the six smallest, for the four largest-but-one models
PRED_N = [1837, 4061, 10045, 28157]
SENTENCES = (["the cat sat", "cat sat on", "sat on the", "on the mat"], ["the cat sat", "cat sat on", "sat on the", "on the rug"])


# ---------------------------------------------------------------- section 0

@nf.figure("reading-student", size=(8, 3.1))
def reading_student(ax, t):
    for k, dx in enumerate((-4, 0, 4)):
        nf.doc(ax, 12 + dx, 21 + k * 0.8, w=9, h=12, lines=3)
    nf.note(ax, 12, 8, t("책 수십억 쪽", "billions of pages"), fs=10)
    nf.arrow(ax, (22, 20), (31, 20), lw=2, color=nf.INDIGO)
    nf.person(ax, 39, 10, s=14, color=nf.INDIGO)
    nf.bubble(ax, 45, 31.5, 36, 7.5, t("다음에 올 단어는?", "which word comes next?"), fs=10.5, tail="left")
    nf.note(ax, 39, 5, t("읽으면서 계속 맞혀 봅니다", "guesses again and again while reading"), fs=9.5)
    nf.arrow(ax, (52, 20), (61, 20), lw=2, color=nf.GREEN)
    nf.text(ax, 81, 33, t("저절로 익힌 것", "picked up by itself"), bold=True, fs=10.5)
    for k, s in enumerate(t(["문법", "사실", "이야기의 흐름", "프로그램의 구조"],
                            ["grammar", "facts", "flow of stories", "structure of programs"])):
        nf.box(ax, 81, 26.5 - k * 7.6, 30, 6, s, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)


@nf.figure("three-ingredients", size=(8, 3.0))
def three_ingredients(ax, t):
    rows = [(t("데이터", "Data"), t("무엇을 읽혔는가", "what it read")),
            (t("목표", "Objective"), t("무엇을 맞히게 했는가", "what it had to guess")),
            (t("규모", "Scale"), t("얼마나 크게 했는가", "how big it was"))]
    ys = [29.5, 18.5, 7.5]
    b = []
    for (head, sub), y in zip(rows, ys):
        b.append(nf.box(ax, 22, y, 36, 9.4, "", fc=nf.AMBER_SOFT, ec=nf.AMBER))
        nf.text(ax, 22, y + 1.9, head, bold=True, fs=11)
        nf.text(ax, 22, y - 1.9, sub, fs=10, color=nf.MUTED)
    m = nf.box(ax, 62, 18.5, 18, 12, t("LLM", "LLM"), fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE, bold=True, fs=13)
    for s in b:
        nf.arrow(ax, s, m, lw=1.8, color=nf.INDIGO)
    out = nf.box(ax, 89, 18.5, 19, 21, t("성격과 한계,\n만드는 비용", "its character,\nits limits and\nits cost"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, m, out, lw=2, color=nf.GREEN)


# ---------------------------------------------------------------- section 1

@nf.figure("data-sources", size=(8, 3.9))
def data_sources(ax, t):
    sources = t(["웹 페이지 (가장 큰 몫)", "책", "백과사전", "과학 논문", "프로그램 소스 코드", "토론 게시판", "합성 데이터"],
                ["web pages (the biggest share)", "books", "encyclopedias", "science papers", "program source code",
                 "discussion boards", "synthetic data"])
    teach = {4: t("구조와 정확한 추론", "structure, exact reasoning"), 2: t("사실", "facts"), 5: t("대화하는 법", "how to hold a conversation")}
    top = 41.2
    ys = []
    for k, s in enumerate(sources):
        y = top - k * 6.0
        ys.append(y)
        nf.box(ax, 19, y, 32, 4.8, s, fc=nf.AMBER_SOFT if k == 0 else nf.WHITE, ec=nf.AMBER if k == 0 else nf.INDIGO, fs=10)
        if k in teach:
            nf.text(ax, 38, y, "→  " + teach[k], fs=9.5, ha="left", color=nf.INDIGO)
    ax.plot([68, 68], [ys[-1], ys[0]], color=nf.MUTED, lw=2, zorder=1)
    for y in (ys[0], ys[-1]):
        ax.plot([66.5, 68], [y, y], color=nf.MUTED, lw=2, zorder=1)
    mix = nf.box(ax, 87, 24, 22, 16, t("혼합\n(출처마다 얼마나, 몇 번)", "mixture\n(how much of each,\nhow many times)"), fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE, fs=9.5, bold=True)
    nf.arrow(ax, (69.5, 24), mix, lw=2, color=nf.INDIGO)
    nf.note(ax, 19, 46.2, t("출처", "sources"), fs=10)


# ---------------------------------------------------------------- section 2

@nf.figure("funnel", size=(8, 3.7))
def funnel(ax, t):
    names = t(["날것의 크롤", "정확한 중복 제거", "거의 같은 글 제거", "품질 필터", "언어 필터"],
              ["raw crawl", "exact dedup", "near-duplicate removal", "quality filters", "language filter"])
    x0, scale = 30, 52 / 520
    top = 40
    for k, (name, n) in enumerate(zip(names, STEPS)):
        y = top - k * 8
        last = k == len(STEPS) - 1
        ax.add_patch(Rectangle((x0, y - 2.8), n * scale, 5.6, facecolor=nf.GREEN if last else nf.INDIGO_SOFT,
                               edgecolor=nf.GREEN if last else nf.INDIGO, linewidth=1.4, zorder=2))
        nf.text(ax, x0 - 1.5, y, name, fs=10, ha="right")
        nf.text(ax, x0 + n * scale / 2, y, str(n), fs=10.5, bold=True, color=nf.WHITE if last else nf.INK)
        if k:
            nf.text(ax, x0 + n * scale + 2, y, f"−{STEPS[k - 1] - n}", fs=10.5, bold=True, color=nf.RED, ha="left")
    nf.note(ax, 86, 7, t("진짜 기사 300개는\n모두 살아남습니다", "all 300 real articles\nsurvive"), fs=9.5, color=nf.GREEN)


@nf.figure("shingle-overlap", size=(8, 3.9))
def shingle_overlap(ax, t):
    for cx, ec, fc in ((36, nf.INDIGO, nf.INDIGO_SOFT), (64, nf.AMBER, nf.AMBER_SOFT)):
        ax.add_patch(Ellipse((cx, 25), 52, 32, facecolor=fc, edgecolor=ec, linewidth=1.6, alpha=0.75, zorder=1))
    nf.text(ax, 24, 45, "the cat sat on the mat", bold=True, fs=10.5, color=nf.INDIGO)
    nf.text(ax, 76, 45, "the cat sat on the rug", bold=True, fs=10.5, color=nf.AMBER)
    for k, s in enumerate(SENTENCES[0][:3]):
        nf.text(ax, 50, 34 - k * 6.5, s, fs=10, bold=True)
    nf.text(ax, 23, 25, "on the mat", fs=10)
    nf.text(ax, 77, 25, "on the rug", fs=10)
    nf.note(ax, 23, 16, t("문장 1에만", "only in sentence 1"), fs=9.5)
    nf.note(ax, 77, 16, t("문장 2에만", "only in sentence 2"), fs=9.5)
    nf.note(ax, 50, 15.5, t("둘 다에 (3개)", "in both (3)"), fs=9.5)
    nf.text(ax, 50, 3.8, t("J = 공통 3 ÷ 전체 서로 다른 5 = 0.6", "J = 3 shared ÷ 5 different in all = 0.6"), fs=11.5, bold=True, color=nf.GREEN)


def _h(k, s):
    """A pretend hash function number k: a number from 10 to 99 for each shingle (deterministic)."""
    return int(hashlib.md5(f"{k}:{s}".encode()).hexdigest(), 16) % 90 + 10


@nf.figure("minhash-trial", size=(8.5, 4.0))
def minhash_trial(ax, t):
    s1, s2 = SENTENCES
    shingles = s1[:3] + [s1[3], s2[3]]               # the five different shingles
    in1 = [True, True, True, True, False]
    in2 = [True, True, True, False, True]
    H = [[_h(k, s) for k in (1, 2, 3)] for s in shingles]
    m1 = [min(H[i][k] for i in range(5) if in1[i]) for k in range(3)]
    m2 = [min(H[i][k] for i in range(5) if in2[i]) for k in range(3)]
    x0, y0, cell, ch = 33, 38, 8.5, 5.4
    vals = [["●" if in1[i] else "", "●" if in2[i] else ""] + [str(v) for v in H[i]] for i in range(5)]

    def colour(i, j, v):
        if j < 2 or not (in1[i] or in2[i]):
            return None
        k = j - 2
        a = in1[i] and H[i][k] == m1[k]
        b = in2[i] and H[i][k] == m2[k]
        return nf.GREEN_SOFT if (a and b) else nf.AMBER_SOFT if a else nf.BLUE_SOFT if b else None
    nf.grid(ax, x0, y0, vals, cell=cell, cell_h=ch, rows=shingles, cols=t(["문장 1", "문장 2", "해시 1", "해시 2", "해시 3"],
                                                                      ["sent. 1", "sent. 2", "hash 1", "hash 2", "hash 3"]),
            fs=10, colors=colour)
    same = [m1[k] == m2[k] for k in range(3)]
    for k in range(3):
        cx = x0 + (2 + k + 0.5) * cell
        nf.text(ax, cx, 8.3, t("같음", "same") if same[k] else t("다름", "differ"), fs=10.5, bold=True,
                color=nf.GREEN if same[k] else nf.RED)
    nf.text(ax, x0 - 1.5, 8.3, t("두 문장의 가장 작은\n숫자가 같은가?", "are the two smallest\nnumbers equal?"), fs=9.5, ha="right", color=nf.MUTED)
    nf.text(ax, 89, 31, t("초록: 두 문장의\n가장 작은 숫자가\n같은 싱글", "green: both smallest\nnumbers are\nthe same shingle"), fs=9.5, color=nf.GREEN)
    nf.text(ax, 89, 17.5, t("노랑/파랑: 한쪽 문장만의\n가장 작은 숫자", "amber / blue: smallest\nof one sentence only"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 89, 6, t(f"일치 {sum(same)}/3", f"matches {sum(same)}/3"), fs=11, bold=True)


# ---------------------------------------------------------------- section 3

@nf.figure("next-token-questions", size=(8.5, 3.6))
def next_token_questions(ax, t):
    words = t(["오늘", "아침에", "일어나서", "세수를", "하고"], ["This morning", "I woke up,", "washed", "my face", "and"])
    w = 12.6
    nf.note(ax, 50, 40.3, t("한 줄의 글에서 문제가 여러 개 나옵니다", "one line of text gives several questions"), fs=10)
    for q in range(4):
        y = 31 - q * 9.0
        for k in range(q + 1):
            nf.box(ax, 3 + w / 2 + k * (w + 1.2), y, w, 6.2, words[k], fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=9.5)
        xe = 3 + (q + 1) * (w + 1.2) + w / 2
        nf.box(ax, xe, y, w, 6.2, "?", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=11, bold=True)
        nf.text(ax, 92, y, t("정답: ", "answer: ") + words[q + 1], fs=10, ha="right", color=nf.GREEN, bold=True)


@nf.figure("perplexity-curve", size=(7.5, 3.8), kind="plot")
def perplexity_curve(ax, t):
    x = np.linspace(0, 3.6, 200)
    ax.plot(x, np.exp(x), color=nf.INDIGO, lw=2.2)
    pts = [(0, 1.0, t("손실 0\n망설임 없음", "loss 0\nno hesitation"), (0.0, 18.5)),
           (0.355, math.exp(0.355), t("가장 큰 모델\n0.355 → 1.43", "biggest model\n0.355 → 1.43"), (1.25, 0.6)),
           (2.0, math.exp(2.0), t("2.0 → 7.39", "2.0 → 7.39"), (1.3, 12)),
           (math.log(25), 25.0, t("아무것도 모름\nln 25 = 3.219 → 25", "knows nothing\nln 25 = 3.219 → 25"), (1.85, 23))]
    for xv, yv, label, (tx, ty) in pts:
        ax.plot([xv], [yv], "o", color=nf.AMBER, ms=8, zorder=4)
        ax.annotate(label, xy=(xv, yv), xytext=(tx, ty), fontsize=10, color=nf.INK,
                    arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_xlim(-0.1, 3.7)
    ax.set_ylim(0, 29)
    nf.style(ax, t("손실 (토큰당 nat)", "loss (nats per token)"), t("퍼플렉서티 = e^손실", "perplexity = e^loss"))


# ---------------------------------------------------------------- section 4

@nf.figure("toy-law", size=(7.5, 3.7), kind="plot")
def toy_law(ax, t):
    ax.set_xscale("log")
    ax.plot(TOY_N, TOY_L, "-o", color=nf.INDIGO, lw=2.2, ms=8)
    ax.axhline(0.3, color=nf.RED, ls="--", lw=1.4)
    ax.text(110, 0.19, t("바닥 E = 0.3", "floor E = 0.3"), color=nf.RED, fontsize=10)
    for n, l in zip(TOY_N, TOY_L):
        ax.annotate(f"{l:.3f}", xy=(n, l), xytext=(n * 1.15, l + 0.07), fontsize=10)
    ax.annotate(t("10배 키웠더니\n크게 줄어듭니다", "10x bigger:\na big drop"), xy=(316, 0.85), xytext=(1500, 1.1), fontsize=10,
                color=nf.MUTED, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate(t("거의 변하지 않습니다", "hardly changes"), xy=(30000, 0.306), xytext=(40000, 0.8), fontsize=10, color=nf.MUTED, ha="center",
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_ylim(0.1, 1.5)
    ax.set_xlim(60, 250000)
    nf.style(ax, t("매개변수 수 N (로그 눈금)", "parameters N (log scale)"), t("손실 L", "loss L"))


@nf.figure("law-parts", size=(8, 3.3))
def law_parts(ax, t):
    nf.text(ax, 17, 30, "L(N)", fs=22, bold=True)
    nf.text(ax, 27, 30, "=", fs=22)
    nf.text(ax, 36, 30, "E", fs=22, bold=True, color=nf.RED)
    nf.text(ax, 45, 30, "+", fs=22)
    nf.text(ax, 54, 30, "A", fs=22, bold=True, color=nf.AMBER)
    nf.text(ax, 61, 30, "·", fs=22)
    nf.text(ax, 71, 30, "N", fs=22, bold=True, color=nf.INDIGO)
    nf.text(ax, 76, 35, "−α", fs=16, bold=True, color=nf.GREEN)
    notes = [(17, nf.INK, t("손실\n(얼마나 틀리나)", "the loss\n(how wrong)"), (17, 27)),
             (36, nf.RED, t("바닥\n넘을 수 없는 한계", "the floor\nno model can pass"), (36, 27)),
             (57, nf.AMBER, t("출발이 얼마나\n높은가", "how high\nthe start is"), (54, 27)),
             (83, nf.GREEN, t("α: 얼마나 빨리\n내려오는가", "α: how fast\nit comes down"), (76, 31))]
    for x, col, s, (px, py) in notes:
        nf.text(ax, x if x != 83 else 85, 8, s, fs=10, color=col)
        nf.arrow(ax, (x if x != 83 else 85, 14), (px, py - 3.6 if px != 76 else 28), lw=1.4, color=col)
    nf.note(ax, 71, 14.5, t("N: 모델 크기", "N: model size"), fs=10, color=nf.INDIGO)
    nf.arrow(ax, (71, 17.5), (71, 26.2), lw=1.4, color=nf.INDIGO)


@nf.figure("extrapolation-trap", size=(8, 3.9), kind="plot")
def extrapolation_trap(ax, t):
    ax.set_xscale("log")
    ax.axvspan(250, 1600, color=nf.BLUE_SOFT, zorder=0)
    ax.text(260, -0.55, t("법칙을 맞춘 범위\n(작은 모델 6개)", "range used for the fit\n(6 smallest models)"), fontsize=10, color=nf.BLUE, va="top")
    ax.axhline(0, color=nf.INK, lw=1.2)
    ax.text(14000, 0.08, t("손실은 0보다 작을 수 없습니다", "a loss can never go below 0"), fontsize=9.5, color=nf.MUTED, ha="center")
    ax.plot(PARAMS, LOSSES, "o", color=nf.AMBER, ms=8, label=t("실제 손실", "actual loss"), zorder=4)
    ax.plot(PRED_N, PREDICTED, "s--", color=nf.RED, ms=7, lw=1.6, label=t("법칙의 예측", "the law's prediction"), zorder=3)
    for n, p in zip(PRED_N, PREDICTED):
        ax.annotate(f"{p:.3f}", xy=(n, p), xytext=(n * 1.12, p + (0.24 if n == 4061 else 0.09)), fontsize=9.5, color=nf.RED)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_ylim(-1.15, 2.0)
    ax.set_xlim(220, 45000)
    nf.style(ax, t("매개변수 수 (로그 눈금)", "parameters (log scale)"), t("글자당 손실 (nat)", "loss (nats per character)"))


@nf.figure("compute-balance", size=(8, 3.8))
def compute_balance(ax, t):
    nf.text(ax, 50, 44, t("정해진 예산을 어떻게 나눌까", "How to split a fixed budget"), bold=True, fs=11)
    rows = [(t("연산 최적", "compute-optimal"), 10, 20, nf.GREEN, t("매개변수 하나당\n토큰 약 20개", "about 20 tokens\nper parameter")),
            (t("예전의 많은 모델", "many earlier models"), 26, 10, nf.RED, t("데이터에 비해\n지나치게 큼", "too big for\ntheir data")),
            (t("요즘", "recently"), 7, 38, nf.INDIGO, t("작은 모델에\n훨씬 많은 토큰", "a small model,\nfar more tokens"))]
    for k, (name, mp, dt, col, note) in enumerate(rows):
        y = 33.5 - k * 11
        nf.text(ax, 2, y + 2.6, name, fs=10.5, bold=True, ha="left", color=col)
        nf.text(ax, 2, y - 2.6, note, fs=9.5, ha="left", color=col)
        ax.add_patch(Rectangle((38, y + 0.4), mp, 3.6, facecolor=col, edgecolor="none", zorder=2))
        ax.add_patch(Rectangle((38, y - 4.0), dt, 3.6, facecolor=nf.AMBER, edgecolor="none", zorder=2))
        nf.text(ax, 38 + mp + 1.5, y + 2.2, t("모델 크기", "model size"), fs=9.5, ha="left", color=nf.MUTED)
        nf.text(ax, 38 + dt + 1.5, y - 2.2, t("학습 토큰 수", "training tokens"), fs=9.5, ha="left", color=nf.MUTED)
    nf.note(ax, 50, 2.2, t("막대 길이는 비교를 위한 어림 스케치입니다", "bar lengths are a rough sketch"), fs=9)


# ---------------------------------------------------------------- section 5

@nf.figure("compute-formula", size=(8.5, 3.9))
def compute_formula(ax, t):
    n = nf.box(ax, 16, 38, 28, 7.5, t("$N = 10^{9}$ (매개변수)", "$N = 10^{9}$ (parameters)"), fc=nf.WHITE, fs=10)
    d = nf.box(ax, 49, 38, 26, 7.5, t("$D = 2 \\times 10^{10}$ (토큰)", "$D = 2 \\times 10^{10}$ (tokens)"), fc=nf.WHITE, fs=10)
    six = nf.box(ax, 83, 38, 28, 7.5, t("6 (앞으로 2 + 뒤로 4)", "6 (2 forward + 4 back)"), fc=nf.WHITE, fs=10)
    c = nf.box(ax, 50, 24, 56, 8, r"$C = 6 \times 10^{9} \times 2 \times 10^{10} = 1.2 \times 10^{20}$", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=12, bold=True)
    for s in (n, d, six):
        nf.arrow(ax, s, c, lw=1.6, color=nf.INDIGO)
    # a number line of powers of ten
    ax.plot([8, 92], [8, 8], color=nf.INK, lw=1.6, zorder=2)
    for e in range(20, 26):
        x = 8 + (e - 20) * 16.8
        ax.plot([x, x], [7, 9], color=nf.INK, lw=1.4)
        nf.text(ax, x, 4.2, f"10$^{{{e}}}$", fs=10)
    x_ex = 8 + (math.log10(1.2e20) - 20) * 16.8
    ax.add_patch(Rectangle((8 + 3 * 16.8, 6.4), 2 * 16.8, 3.2, facecolor=nf.RED_SOFT, edgecolor=nf.RED, linewidth=1.2, zorder=1))
    nf.text(ax, 8 + 4 * 16.8, 12.2, t("수조 토큰으로 학습하는 큰 모델: $10^{23}$~$10^{25}$", "big models on trillions of tokens: $10^{23}$–$10^{25}$"), fs=9.5, color=nf.RED)
    ax.plot([x_ex], [8], "o", color=nf.AMBER, ms=9, zorder=4)
    nf.text(ax, x_ex + 1, 12.2, t("이 예", "this one"), fs=9.5, color="#b26a00", ha="left")


@nf.figure("parallelism", size=(8.5, 4.6))
def parallelism(ax, t):
    H = nf.height(ax)

    def title(x, y, s):
        nf.text(ax, x, y, s, bold=True, fs=10.5)

    def gpu(x, y, s="", w=10, h=5.5, fc=nf.WHITE):
        return nf.box(ax, x, y, w, h, s, fc=fc, ec=nf.INDIGO, fs=9.5)

    # 1 data parallel
    title(25, H - 3, t("데이터 병렬", "Data parallel"))
    for k, x in enumerate((9, 25, 41)):
        g = gpu(x, H - 12, f"GPU {k + 1}")
        b = nf.box(ax, x, H - 20.5, 10, 4.5, t(f"배치 {k + 1}", f"batch {k + 1}"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9)
        nf.arrow(ax, b, g, lw=1.2, color=nf.AMBER, gap=0.3)
    nf.note(ax, 25, H - 26.5, t("기울기를 평균 냄", "average the gradients"), fs=9.5)
    # 2 tensor parallel
    title(75, H - 3, t("텐서 병렬", "Tensor parallel"))
    nf.grid(ax, 60, H - 7.5, [["", "", ""], ["", "", ""], ["", "", ""]], cell=5, cell_h=4, colors=lambda i, j, v: [nf.AMBER_SOFT, nf.BLUE_SOFT, nf.GREEN_SOFT][j])
    for j, (x, col) in enumerate(zip((62.5, 67.5, 72.5), (nf.AMBER, nf.BLUE, nf.GREEN))):
        pass
    for j, x in enumerate((82, 90, 98)[:0]):
        pass
    for j, (x, col) in enumerate(zip((61, 74, 87), (nf.AMBER, nf.BLUE, nf.GREEN))):
        pass
    for k, x in enumerate((83, 91, 99)):
        pass
    for k, y in enumerate((H - 9, H - 15, H - 21)):
        gpu(88, y, f"GPU {k + 1}", w=12, h=4.6, fc=[nf.AMBER_SOFT, nf.BLUE_SOFT, nf.GREEN_SOFT][k])
    nf.arrow(ax, (76, H - 13.5), (81.5, H - 13.5), lw=1.6, color=nf.INDIGO)
    nf.note(ax, 75, H - 26.5, t("큰 행렬을 쪼갬", "split one big matrix"), fs=9.5)
    # 3 pipeline
    title(25, H - 32, t("파이프라인 병렬", "Pipeline parallel"))
    prev = None
    for k, x in enumerate((9, 25, 41)):
        g = gpu(x, H - 40, f"GPU {k + 1}", w=12)
        nf.text(ax, x, H - 46.2, t(f"층 {2 * k + 1}~{2 * k + 2}", f"layers {2 * k + 1}–{2 * k + 2}"), fs=9.5, color=nf.MUTED)
        if prev:
            nf.arrow(ax, prev, g, lw=1.6, color=nf.INDIGO)
        prev = g
    # 4 optimizer state
    title(75, H - 32, t("옵티마이저 상태 분산", "Optimizer state spread out"))
    for k, x in enumerate((62, 75, 88)):
        gpu(x, H - 40, f"GPU {k + 1}", w=11)
        ax.add_patch(Rectangle((x - 4.5, H - 46.2), 9, 2.4, facecolor=[nf.AMBER_SOFT, nf.BLUE_SOFT, nf.GREEN_SOFT][k], edgecolor=nf.MUTED, linewidth=1, zorder=2))
    nf.note(ax, 75, H - 49.5, t("Adam의 메모리를 나눠 가짐", "each holds a part of Adam's memory"), fs=9.5)


# ---------------------------------------------------------------- the story box: how much information a letter carries

@nf.figure("story-bits", size=(8.5, 3.1))
def story_bits(ax, t):
    nf.text(ax, 50, 31, t("글자 하나는 27가지 중 하나입니다 (알파벳 26개와 띄어쓰기)", "each character is one of 27 (26 letters and the space)"), fs=10.5, bold=True)
    letters = list("abcdefghijklmnopqrstuvwxyz") + ["␣"]
    cw = 3.2
    x0 = 50 - 27 * cw / 2
    for k, ch in enumerate(letters):
        nf.box(ax, x0 + (k + 0.5) * cw, 25, cw - 0.3, 3.6, ch, fc=nf.AMBER_SOFT if k < 26 else nf.GRAY_SOFT, ec=nf.AMBER if k < 26 else nf.MUTED, fs=9, lw=0.8)
    rnd = math.log2(27)
    unit = 8
    for y, bits, col, label in [(14, rnd, nf.RED, t("아무거나 고르는 경우", "picking at random")),
                                (5.5, 1.0, nf.GREEN, t("섀넌이 어림한 영어 글", "English text, Shannon's estimate"))]:
        ax.add_patch(Rectangle((38, y - 2.2), bits * unit, 4.4, facecolor=col, edgecolor="none", zorder=2))
        nf.text(ax, 36, y, label, fs=10, ha="right")
        nf.text(ax, 38 + bits * unit + 1.5, y, t("5비트에 가까움", "close to 5 bits") + f" ({rnd:.2f})" if bits > 1 else t("1비트 안팎", "about 1 bit"),
                fs=10, ha="left", bold=True, color=col)


nf.run(__file__)
