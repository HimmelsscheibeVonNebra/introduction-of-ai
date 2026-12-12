# Concept pictures for the notes of "RNN and LSTM".
#   python3 content/sequences/media/figures.py              draw every picture (Korean and English)
#   python3 content/sequences/media/figures.py rnn-step     draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (rnn_by_hand.out, char_rnn.out, lstm_memory.out)
# or are computed here (deterministic, numpy only).
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the tiny RNN of rnn_by_hand.py
WXH = np.array([0.5, -0.3])
WHH = np.array([[0.4, 0.1], [-0.2, 0.6]])
GAPS = [0.92423, 0.52206, 0.37069, 0.23558, 0.13942, 0.07822, 0.04198, 0.02164]   # rnn_by_hand.out
VOCAB = " .abcdefghilmnorstw"                                                      # char_rnn.out, 19 characters
LENGTHS = [5, 10, 20, 50, 100]                                                     # lstm_memory.out
RNN_GRAD = [3.0e-02, 1.8e-03, 1.3e-05, 8.1e-12, 3.0e-21]
LSTM_GRAD = [3.9e-02, 1.4e-02, 2.2e-03, 2.3e-05, 4.0e-08]
STEPS = [1, 10, 25, 50]
LSTM_CELL = [0.990, 0.904, 0.778, 0.605]
RNN_MEM = [4.2e-01, 8.1e-04, 2.5e-08, 7.3e-16]


# ---------------------------------------------------------------- section 0

@nf.figure("fill-the-blank", size=(8, 2.7))
def fill_the_blank(ax, t):
    words = t(["나는", "어제", "친구와", "영화를", "봤는데,", "그것은", "정말"],
              ["I", "saw", "a movie", "with a friend", "yesterday,", "and it was", "really"])
    ws = [9, 9, 12, 13, 14, 13, 10]
    x, boxes = 4.5, []
    for i, (w, bw) in enumerate(zip(words, ws)):
        boxes.append(nf.box(ax, x + bw / 2, 22, bw, 8, w, fc=nf.INDIGO_SOFT if i < 4 else nf.WHITE, fs=10))
        x += bw + 1.6
    blank = nf.box(ax, 58, 6.5, 14, 8, "___", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.arrow(ax, boxes[5], blank, color=nf.AMBER, rad=-0.15)
    nf.arrow(ax, boxes[0], blank, color=nf.AMBER, rad=0.28, dashed=True)
    nf.note(ax, 50, 30, t("앞부분을 기억해야 빈칸을 채울 수 있습니다", "to fill the blank you must remember the start"))
    nf.note(ax, 87, 7, t("빈칸에 들어갈 말은?", "what goes here?"))


@nf.figure("fixed-vs-variable", size=(8, 2.9))
def fixed_vs_variable(ax, t):
    nf.text(ax, 24, 31, t("일반 신경망: 크기가 정해진 입력", "Ordinary network: fixed-size input"), bold=True, fs=10)
    for k in range(4):
        nf.box(ax, 10 + k * 9, 19, 8, 8, "", fc=nf.GRAY_SOFT, ec=nf.MUTED)
    net = nf.box(ax, 24, 6, 34, 6, t("한 번에 받음", "takes it all at once"), fs=10, fc=nf.WHITE)
    nf.text(ax, 76, 31, t("순서열: 길이가 제각각", "Sequences: any length"), bold=True, fs=10)
    for row, (n, y) in enumerate([(3, 21), (6, 13), (9, 5)]):
        for k in range(n):
            nf.box(ax, 62 + k * 4.2, y, 3.6, 5, "", fc=nf.INDIGO_SOFT)
        nf.note(ax, 58, y, t(f"{n}칸", f"{n} steps"), ha="right")


# ---------------------------------------------------------------- section 1

@nf.figure("rnn-step", size=(8, 2.8))
def rnn_step(ax, t):
    cell = nf.box(ax, 50, 17, 24, 12, t("RNN 한 단계", "one RNN step"), fc=nf.INDIGO_SOFT, bold=True)
    xin = nf.box(ax, 50, 3.8, 14, 5.5, "x_t", fc=nf.WHITE, bold=True)
    hprev = nf.box(ax, 12, 17, 16, 7, "h_{t-1}", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    hnew = nf.box(ax, 88, 17, 16, 7, "h_t", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.arrow(ax, xin, cell, color=nf.INDIGO)
    nf.arrow(ax, hprev, cell, t("지난 기억", "old memory"), color=nf.AMBER, tc="#b26a00", off=-2.8)
    nf.arrow(ax, cell, hnew, t("새 기억", "new memory"), color=nf.AMBER, tc="#b26a00", off=2.8)
    nf.note(ax, 69, 3.8, t("지금의 입력", "the current input"), ha="left")
    nf.note(ax, 50, 30, "h_t = tanh(W_xh·x_t + W_hh·h_{t-1} + b)", fs=10.5, color=nf.INK)


@nf.figure("rnn-by-hand", size=(8.5, 3.4))
def rnn_by_hand(ax, t):
    tot = WXH * 1.0
    out = np.tanh(tot)
    cols = [t("입력에서", "from input"), t("이전 기억에서", "from old memory"), t("합", "sum"), "tanh"]
    xs = [29, 55, 77, 92]
    ws = [21, 23, 10, 10]
    for x, c in zip(xs, cols):
        nf.text(ax, x, 33, c, fs=10, bold=True)
    m = lambda v: v.replace("-", "−")
    for r, (y, name, col) in enumerate([(23, t("기억 첫째", "memory 1"), nf.INDIGO),
                                         (10, t("기억 둘째", "memory 2"), nf.BLUE)]):
        nf.text(ax, 2, y, name, fs=10, bold=True, ha="left")
        vals = [m(f"{WXH[r]:g} × 1.0 = {tot[r]:g}"),
                "0.4×0 + 0.1×0 = 0" if r == 0 else "−0.2×0 + 0.6×0 = 0",
                m(f"{tot[r]:g}"), m(f"{out[r]:.4f}")]
        bs = [nf.box(ax, x, y, w, 8, v, fc=nf.GREEN_SOFT if k == 3 else nf.WHITE,
                     ec=nf.GREEN if k == 3 else col, fs=10) for k, (x, w, v) in enumerate(zip(xs, ws, vals))]
        nf.arrow(ax, (bs[1].x + ws[1] / 2 + 0.5, y), (bs[2].x - ws[2] / 2 - 0.5, y), color=nf.MUTED, lw=1.2, gap=0)
        nf.arrow(ax, (bs[2].x + ws[2] / 2 + 0.5, y), (bs[3].x - ws[3] / 2 - 0.5, y), color=nf.MUTED, lw=1.2, gap=0)
        nf.text(ax, 42.1, y, "+", fs=12, color=nf.MUTED)
    nf.note(ax, 50, 2.5, t("입력 1.0, 기억은 (0, 0)에서 시작: 새 기억은 0.4621, −0.2913", "input 1.0, memory starts at (0, 0): new memory is 0.4621, −0.2913"))


@nf.figure("memory-fades", size=(7.5, 3.6), kind="plot")
def memory_fades(ax, t):
    ax.plot(range(len(GAPS)), GAPS, marker="o", ms=5, lw=2, color=nf.RED)
    for k in (0, 3, 7):
        ax.annotate(f"{GAPS[k]:.3f}", (k, GAPS[k]), textcoords="offset points", xytext=(8, 6), fontsize=10,
                    color=nf.INK)
    ax.set_ylim(0, 1.05)
    nf.style(ax, t("단계", "step"), t("두 기억의 차이", "gap between the two memories"))
    ax.text(5.0, 0.62, t("+1로 시작한 것과 −1로 시작한 것이\n점점 같아집니다", "the memory that started at +1 and the one\nthat started at −1 grow alike"),
            ha="center", fontsize=10, color=nf.MUTED)


# ---------------------------------------------------------------- section 2

@nf.figure("unrolling", size=(8.5, 3.4))
def unrolling(ax, t):
    nf.text(ax, 11, 35, t("접힌 모양", "folded"), bold=True, fs=10)
    nf.box(ax, 11, 17, 14, 9, "RNN", fc=nf.INDIGO_SOFT, bold=True)
    nf.arrow(ax, (15, 21.5), (7, 21.5), color=nf.AMBER, rad=1.2, lw=1.8, gap=0)
    nf.note(ax, 11, 6, t("같은 상자를 되풀이해 씁니다", "one box,\nused again and again"))
    nf.text(ax, 63, 35, t("펼친 모양: 단계마다 한 칸", "unrolled: one copy per step"), bold=True, fs=10)
    prev = None
    for k in range(4):
        x = 36 + k * 17
        b = nf.box(ax, x, 17, 12, 9, "RNN", fc=nf.INDIGO_SOFT, bold=True)
        xi = nf.box(ax, x, 3.5, 8, 5, f"x{k + 1}", fc=nf.WHITE, fs=10)
        nf.arrow(ax, xi, b, color=nf.INDIGO)
        if prev:
            nf.arrow(ax, prev, b, f"h{k}", color=nf.AMBER, tc="#b26a00", off=2.4, fs=10)
        prev = b
    nf.note(ax, 63, 28, t("모든 칸이 같은 가중치를 씁니다", "every copy shares the same weights"))


@nf.figure("chain-factors", size=(8.5, 3.0))
def chain_factors(ax, t):
    nf.text(ax, 50, 30.5, "∂h_10 / ∂h_0 = [w·(1−h_1²)] × [w·(1−h_2²)] × … × [w·(1−h_10²)]", fs=10.5)
    prev = None
    for k in range(5):
        lab = "h0" if k == 0 else (f"h{k}" if k < 4 else "h10")
        n = nf.node(ax, 12 + k * 19, 16, lab, r=4.5, fs=10, fc=nf.AMBER if k in (0, 4) else nf.INDIGO)
        if prev:
            nf.arrow(ax, prev, n, t("× 인수", "× factor") if k != 4 else "× …", color=nf.INDIGO, off=3.6, fs=9.5)
        prev = n
    nf.note(ax, 50, 4, t("단계마다 인수 하나씩 곱해집니다. 10단계면 곱셈이 열 번", "one factor per step: ten steps, ten multiplications"))


@nf.figure("truncated-bptt", size=(8.5, 3.9))
def truncated_bptt(ax, t):
    cs = [17, 50, 83]
    for i, c in enumerate(cs):
        nf.box(ax, c, 29, 27, 14, "", fc=nf.GRAY_SOFT, ec=nf.MUTED, dashed=True)
        nf.text(ax, c, 40, t(f"구간 {i + 1}", f"chunk {i + 1}"), bold=True, fs=10)
        cells = [nf.box(ax, c + d, 29, 6.5, 7, "", fc=nf.INDIGO_SOFT) for d in (-8.5, 0, 8.5)]
        for a, b in zip(cells[:-1], cells[1:]):
            nf.arrow(ax, a, b, color=nf.INDIGO, lw=1.3, gap=0.2)
        nf.arrow(ax, (c + 11, 18), (c - 11, 18), color=nf.RED, lw=1.6, gap=0)
    for x in (33.5, 66.5):
        nf.arrow(ax, (x - 2.8, 29), (x + 2.8, 29), color=nf.AMBER, lw=2, gap=0)
        nf.text(ax, x, 18, "×", color=nf.RED, fs=14, bold=True)
    nf.note(ax, 50, 10.5, t("빨강: 기울기는 구간 안에서만 거슬러 갑니다.  주황: 기억 값은 다음 구간으로 넘깁니다.", "red: gradients flow back only inside a chunk.  amber: the memory is handed on."))
    nf.note(ax, 50, 4.5, t("너무 큰 기울기는 잘라 냅니다 (클리핑)", "oversized gradients are cut off (clipping)"))


# ---------------------------------------------------------------- section 3

@nf.figure("one-hot", size=(8.5, 2.4))
def one_hot(ax, t):
    nf.text(ax, 50, 24.5, t("글자 19개에 번호를 붙이고, 't'는 17번 자리만 1", "19 characters get numbers; 't' is 1 only at slot 17"), fs=10.5)
    labels = ["␣" if c == " " else c for c in VOCAB]
    vals = [1 if i == 17 else 0 for i in range(19)]
    cell = 4.8
    c = nf.grid(ax, 4.5, 18, [vals], cell=cell, cell_h=6, fs=10.5, bold={(0, 17)},
                colors=lambda i, j, v: nf.AMBER if v == 1 else None)
    for j, ch in enumerate(labels):
        nf.text(ax, c[0][j][0], 7.5, ch, fs=9.5, color=nf.MUTED)
    for j in (0, 17, 18):
        nf.note(ax, c[0][j][0], 3.5, str(j), fs=9)


@nf.figure("char-loop", size=(8.5, 2.7))
def char_loop(ax, t):
    y = 14
    a = nf.box(ax, 10, y, 16, 9, t("1. 글자\n(원-핫)", "1. character\n(one-hot)"), fs=10, fc=nf.WHITE)
    b = nf.box(ax, 33, y, 16, 9, t("2. RNN\n기억 64개", "2. RNN\n64 memory"), fs=10, bold=True)
    c = nf.box(ax, 56, y, 18, 9, t("3. 소프트맥스\n확률 19개", "3. softmax\n19 probabilities"), fs=10, fc=nf.BLUE_SOFT, ec=nf.BLUE)
    d = nf.box(ax, 80, y, 16, 9, t("4. 글자 하나\n뽑기", "4. pick one\ncharacter"), fs=10, fc=nf.GREEN_SOFT, ec=nf.GREEN)
    for p, q in ((a, b), (b, c), (c, d)):
        nf.arrow(ax, p, q, color=nf.INDIGO)
    nf.arrow(ax, (80, 18.8), (10, 18.8), t("뽑은 글자를 다음 입력으로", "feed it back as the next input"), color=nf.GREEN, rad=0.3, off=-1.5, fs=10, gap=0)
    nf.note(ax, 50, 2.2, t("한 번에 한 글자씩, 이 고리를 되풀이하며 글을 씁니다", "one character per turn: repeat the loop to write text"))


@nf.figure("training-loss", size=(7.5, 3.6), kind="plot")
def training_loss(ax, t):
    steps = [1, 300, 1000, 3000]
    loss = [2.944, 0.328, 0.042, 0.005]
    ax.plot(range(4), loss, marker="o", ms=6, lw=2, color=nf.INDIGO)
    ax.axhline(math.log(19), color=nf.RED, ls="--", lw=1.4)
    ax.text(3.0, math.log(19) - 0.17, t("찍는 수준 ln 19 = 2.94", "guessing level ln 19 = 2.94"), color=nf.RED, ha="right", fontsize=10)
    for k, (s, l) in enumerate(zip(steps, loss)):
        ax.annotate(f"{l:g}", (k, l), textcoords="offset points", xytext=(10, 6), fontsize=10)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{s:,}" for s in steps])
    ax.set_ylim(0, 3.3)
    nf.style(ax, t("학습 단계", "training step"), t("글자당 손실", "loss per character"))


@nf.figure("temperature", size=(8.5, 3.4), kind="plot", panels=None)
def temperature(ax, t):
    scores = np.array([3.0, 2.0, 1.0, 0.0])
    names = ["a", "b", "c", "d"]
    w = 0.26
    for k, (T, col) in enumerate([(0.2, nf.INDIGO), (1.0, nf.AMBER), (2.0, nf.RED)]):
        p = np.exp(scores / T)
        p /= p.sum()
        ax.bar(np.arange(4) + (k - 1) * w, p, w, color=col, label=t(f"온도 {T}", f"temperature {T}"))
    ax.set_xticks(range(4))
    ax.set_xticklabels(names)
    ax.legend(frameon=False, fontsize=10)
    nf.style(ax, t("다음 글자 후보 (점수 3, 2, 1, 0 인 경우)", "candidate next characters (scores 3, 2, 1, 0)"),
             t("확률", "probability"))


# ---------------------------------------------------------------- section 4

@nf.figure("whisper-chain", size=(8.5, 2.8))
def whisper_chain(ax, t):
    sizes = [1.0, 0.9, 0.9 ** 2, 0.9 ** 3, 0.9 ** 4]
    prev = None
    for k, s in enumerate(sizes):
        r = 2.0 + 3.0 * s
        n = nf.node(ax, 10 + k * 20, 17, "", r=r, fc=nf.INDIGO)
        nf.text(ax, 10 + k * 20, 6, f"{s:.2f}", fs=10, color=nf.MUTED)
        if prev:
            nf.arrow(ax, prev, n, "× 0.9", color=nf.INDIGO, off=7.5, fs=10)
        prev = n
    nf.note(ax, 50, 28.5, t("단계마다 0.9를 곱하면 첫 입력의 영향이 조금씩 줄어듭니다", "multiply by 0.9 at every step and the first input's influence shrinks"))


@nf.figure("vanishing-factors", size=(7.5, 3.6), kind="plot")
def vanishing_factors(ax, t):
    k = np.arange(0, 51)
    for f, col in ((0.9, nf.INDIGO), (0.5, nf.AMBER), (0.1, nf.RED)):
        ax.plot(k, f ** k, lw=2, color=col, label=t(f"인수 {f}", f"factor {f}"))
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    nf.style(ax, t("단계 수", "number of steps"), t("남는 영향 (로그 눈금)", "what is left (log scale)"))


@nf.figure("rnn-vs-lstm-gradient", size=(7.5, 3.6), kind="plot")
def rnn_vs_lstm_gradient(ax, t):
    ax.plot(LENGTHS, RNN_GRAD, marker="o", lw=2, color=nf.RED, label="RNN")
    ax.plot(LENGTHS, LSTM_GRAD, marker="s", lw=2, color=nf.GREEN, label="LSTM")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.annotate("3.0e-21", (100, 3.0e-21), textcoords="offset points", xytext=(-48, 12), fontsize=10)
    ax.annotate("4.0e-08", (100, 4.0e-08), textcoords="offset points", xytext=(-48, 12), fontsize=10)
    nf.style(ax, t("순서열 길이", "sequence length"), t("기울기의 크기 (로그 눈금)", "gradient size (log scale)"))


# ---------------------------------------------------------------- section 5

@nf.figure("lstm-cell", size=(8.5, 4.0))
def lstm_cell(ax, t):
    nf.box(ax, 49, 21, 70, 34, "", fc=nf.GRAY_SOFT, ec=nf.MUTED, dashed=True)
    old = nf.box(ax, 6, 33, 9, 6, "c_{t-1}", fs=9.5, fc=nf.AMBER_SOFT, ec=nf.AMBER)
    new = nf.box(ax, 94, 33, 9, 6, "c_t", fs=9.5, fc=nf.AMBER_SOFT, ec=nf.AMBER)
    f = nf.node(ax, 28, 33, "×", r=3.2, fc=nf.INDIGO, fs=13)
    add = nf.node(ax, 58, 33, "+", r=3.2, fc=nf.GREEN, fs=13)
    nf.arrow(ax, old, f, color=nf.AMBER, lw=2.2)
    nf.arrow(ax, f, add, color=nf.AMBER, lw=2.2)
    nf.arrow(ax, add, new, color=nf.AMBER, lw=2.2)
    fg = nf.box(ax, 28, 19, 18, 8, t("망각 게이트 f", "forget gate f"), fs=9.5, fc=nf.RED_SOFT, ec=nf.RED)
    ig = nf.box(ax, 44, 10, 18, 8, t("입력 게이트 i", "input gate i"), fs=9.5, fc=nf.GREEN_SOFT, ec=nf.GREEN)
    g = nf.box(ax, 75, 23, 14, 8, t("새 정보 g", "new info g"), fs=9.5, fc=nf.WHITE)
    mul = nf.node(ax, 58, 23, "×", r=3.0, fc=nf.INDIGO, fs=12)
    nf.arrow(ax, fg, f, color=nf.RED)
    nf.arrow(ax, ig, mul, color=nf.GREEN, gap=0.5)
    nf.arrow(ax, g, mul, color=nf.MUTED, gap=0.5)
    nf.arrow(ax, mul, add, color=nf.GREEN)
    og = nf.box(ax, 73, 10, 18, 8, t("출력 게이트 o", "output gate o"), fs=9.5, fc=nf.BLUE_SOFT, ec=nf.BLUE)
    hout = nf.box(ax, 94, 10, 9, 6, "h_t", fs=9.5, fc=nf.WHITE)
    nf.arrow(ax, og, hout, color=nf.BLUE)
    xin = nf.box(ax, 6, 14, 10, 9, "x_t\nh_{t-1}", fs=9.5, fc=nf.WHITE)
    nf.arrow(ax, xin, fg, color=nf.MUTED)
    nf.note(ax, 49, 41.5, t("셀 상태: 덧셈으로 이어지는 기억의 길", "cell state: a memory path joined by addition"), color="#b26a00")


@nf.figure("gate-switch", size=(8, 2.6))
def gate_switch(ax, t):
    vals = [("0", nf.RED, t("막음", "blocks")), ("0.5", nf.AMBER, t("절반만", "half")), ("1", nf.GREEN, t("모두 통과", "passes all"))]
    for k, (g, col, lab) in enumerate(vals):
        x = 17 + k * 33
        nf.text(ax, x, 28, f"{t('게이트', 'gate')} = {g}", bold=True, fs=10)
        a = nf.box(ax, x - 9, 14, 8, 7, "1.0", fs=10, fc=nf.WHITE)
        r = nf.box(ax, x + 9, 14, 8, 7, "1.0 × " + g if False else f"{float(g):g}", fs=10, fc=nf.WHITE, ec=col, bold=True)
        nf.arrow(ax, a, r, "×" + g, color=col, off=2.8, fs=10)
        nf.note(ax, x, 4.5, lab, color=col)


@nf.figure("lstm-by-hand", size=(8.5, 3.6))
def lstm_by_hand(ax, t):
    f = np.array([0.368, 0.119]); i = np.array([0.331, 0.523])
    c = np.array([1.0, 2.0])
    new = np.array([0.0919, 0.4938])
    keep = f * c                                     # what the forget gate lets through
    write = new - keep                               # what the input gate writes (new cell state minus kept part)
    m = lambda v: v.replace("-", "−")
    heads = [(28, t("f × 옛 셀 상태", "f × old cell")), (60, t("i × 새 정보", "i × new info")), (87, t("새 셀 상태 c", "new cell c"))]
    for x, h in heads:
        nf.text(ax, x, 34, h, fs=10, bold=True)
    for r, y in enumerate([23, 10]):
        nf.text(ax, 2, y, t(f"{r + 1}번째 칸", f"slot {r + 1}"), fs=10, bold=True, ha="left")
        a = nf.box(ax, 28, y, 26, 8, f"{f[r]:.3f} × {c[r]:.1f} = {keep[r]:.3f}", fs=10, fc=nf.RED_SOFT, ec=nf.RED)
        b = nf.box(ax, 60, y, 18, 8, m(f"{write[r]:.3f}"), fs=10, fc=nf.GREEN_SOFT, ec=nf.GREEN)
        d = nf.box(ax, 87, y, 18, 8, f"{new[r]:.4f}", fs=10, fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
        nf.text(ax, 45, y, "+", fs=13, color=nf.MUTED)
        nf.text(ax, 73.5, y, "=", fs=13, color=nf.MUTED)
    nf.note(ax, 50, 2.5, t("망각 게이트 [0.368, 0.119], 입력 게이트 [0.331, 0.523]", "forget gate [0.368, 0.119], input gate [0.331, 0.523]"))


@nf.figure("cell-vs-rnn-memory", size=(7.5, 3.6), kind="plot")
def cell_vs_rnn_memory(ax, t):
    ax.plot(range(4), LSTM_CELL, marker="s", lw=2, color=nf.GREEN, label=t("LSTM 셀 상태", "LSTM cell state"))
    ax.plot(range(4), RNN_MEM, marker="o", lw=2, color=nf.RED, label=t("기본 RNN의 기억", "plain RNN memory"))
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels([str(s) for s in STEPS])
    for k in (0, 3):
        ax.annotate(f"{LSTM_CELL[k]:.3f}", (k, LSTM_CELL[k]), textcoords="offset points", xytext=(6, 6), fontsize=10)
        ax.annotate(f"{RNN_MEM[k]:.1e}", (k, RNN_MEM[k]), textcoords="offset points", xytext=(8, -16) if k == 0 else (-30, 10), fontsize=10)
    ax.set_xlim(-0.3, 3.5)
    ax.legend(frameon=False, fontsize=10, loc="center right")
    nf.style(ax, t("단계 수", "number of steps"), t("남은 기억 (로그 눈금)", "memory left (log scale)"))


# ---------------------------------------------------------------- section 6

@nf.figure("seq2seq", size=(8.5, 3.9))
def seq2seq(ax, t):
    src = t(["나는", "학생", "이다"], ["I", "am", "a student"])
    tgt = t(["I", "am", "a student"], ["word 1", "word 2", "word 3"])
    nf.text(ax, 21, 37, t("인코더: 듣기", "encoder: listens"), bold=True, fs=10)
    nf.text(ax, 79, 37, t("디코더: 한 단어씩 말하기", "decoder: speaks one word at a time"), bold=True, fs=10)
    prev = None
    encs = []
    for k, w in enumerate(src):
        e = nf.box(ax, 8 + k * 13, 22, 10, 8, "RNN", fs=9.5, fc=nf.INDIGO_SOFT)
        nf.arrow(ax, nf.box(ax, 8 + k * 13, 8, 10, 6, w, fs=9.5, fc=nf.WHITE), e, color=nf.INDIGO)
        if prev:
            nf.arrow(ax, prev, e, color=nf.AMBER)
        prev = e
    vec = nf.box(ax, 49, 22, 12, 12, t("요약\n벡터 하나", "one\nsummary\nvector"), fs=9.5, fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.arrow(ax, prev, vec, color=nf.AMBER)
    prev = vec
    for k, w in enumerate(tgt):
        d = nf.box(ax, 66 + k * 13, 22, 10, 8, "RNN", fs=9.5, fc=nf.GREEN_SOFT, ec=nf.GREEN)
        nf.arrow(ax, prev, d, color=nf.GREEN)
        nf.arrow(ax, d, nf.box(ax, 66 + k * 13, 8, 10, 6, w, fs=9.5, fc=nf.WHITE, ec=nf.GREEN), color=nf.GREEN)
        prev = d
    nf.note(ax, 50, 1.6, t("문장 전체가 크기가 정해진 벡터 하나를 지납니다", "the whole sentence squeezes through one fixed-size vector"))


@nf.figure("attention-vs-bottleneck", size=(8.5, 3.4))
def attention_vs_bottleneck(ax, t):
    for x0, title, att in ((2, t("어텐션 이전", "without attention"), False), (54, t("어텐션", "with attention"), True)):
        nf.text(ax, x0 + 22, 36, title, bold=True, fs=10.5)
        enc = [nf.box(ax, x0 + 9 + k * 10, 10, 8, 7, "", fc=nf.INDIGO_SOFT) for k in range(4)]
        dec = nf.box(ax, x0 + 26, 27, 12, 7, t("디코더", "decoder"), fs=9.5, fc=nf.GREEN_SOFT, ec=nf.GREEN)
        if att:
            for k, b in enumerate(enc):
                nf.arrow(ax, b, dec, color=nf.AMBER, lw=0.9 + (2.2 if k == 2 else 0), gap=0.5)
            nf.note(ax, x0 + 18, 27, t("필요한 곳에 집중", "focus where\nneeded"), ha="right")
        else:
            nf.arrow(ax, enc[-1], dec, color=nf.RED, lw=2, rad=-0.1)
            nf.note(ax, x0 + 18, 27, t("마지막 상태 하나만", "only the\nlast state"), ha="right")
    nf.note(ax, 50, 2, t("인코더의 칸 네 개 = 입력 단어 네 개의 상태", "four encoder cells = the states of four input words"))


# ---------------------------------------------------------------- story

@nf.figure("story-expected-vs-observed", size=(8, 3.5), kind="plot")
def story_expected(ax, t):
    VOW, CON, VV = 8638, 11362, 1104
    share = VOW / (VOW + CON)
    obs = VV / VOW
    vals = [share, obs]
    bars = ax.bar([0, 1], vals, 0.5, color=[nf.AMBER, nf.INDIGO])
    for x, v in enumerate(vals):
        ax.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([t("글자가 서로 무관하다면\n(모음의 비율)", "if letters were unrelated\n(share of vowels)"),
                        t("실제: 모음 바로 뒤에\n모음이 올 확률", "observed: a vowel right\nafter a vowel")])
    ax.set_ylim(0, 0.55)
    nf.style(ax, None, t("확률", "probability"))


nf.run(__file__)
