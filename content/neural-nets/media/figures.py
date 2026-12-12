# Concept pictures for the notes of "Perceptrons and activation functions".
#   python3 content/neural-nets/media/figures.py              draw every picture (Korean and English)
#   python3 content/neural-nets/media/figures.py picnic-neuron  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (perceptron_gates.out, activations.out, forward_pass.out)
# or are computed here. Colours: INDIGO = inputs and neurons, AMBER = the thing in focus (ReLU, a bend),
# GREEN = a right answer / "go" / result, RED = off, wrong or a warning.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the picnic neuron of perceptron_gates.py
FACTORS = [(3.0, 2.0, 1.0)]                 # weights: sunny, time, friends
BIAS = -4.0
SATURDAY = (1, 1, 0)
SUNDAY = (0, 1, 1)
W = (3.0, 2.0, 1.0)


def gelu(z):
    return z * 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


# ---------------------------------------------------------------- section 0

@nf.figure("decide-by-points", size=(8.5, 3.6))
def decide_by_points(ax, t):
    rows = [(t("날씨가 좋다", "the weather is nice"), 20, nf.INDIGO),
            (t("시간이 있다", "I have time"), 13, nf.INDIGO),
            (t("친구들이 온다", "friends come"), 7, nf.INDIGO),
            (t("비가 온다", "it rains"), 24, nf.RED)]
    ys = [34.5, 25.5, 16.5, 7.5]
    for (label, length, colour), y in zip(rows, ys):
        nf.box(ax, 15, y, 26, 7, label, fc=nf.WHITE, ec=colour, fs=10.5)
        ax.add_patch(Rectangle((30, y - 1.9), length, 3.8, facecolor=colour, edgecolor="none", zorder=2))
    nf.note(ax, 43, 41, t("이유마다 중요도(막대 길이)가 다릅니다. 빨강은 반대 이유", "every reason has its own importance (bar length); red argues against"))
    s = nf.box(ax, 76, 24, 24, 11, t("중요도를 곱해\n점수를 합친다", "weigh the reasons\nand add them up"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    for y in ys:
        nf.arrow(ax, (58, y), s, color=nf.MUTED, lw=1.2, gap=1)
    out = nf.box(ax, 76, 6.5, 24, 7, t("기준을 넘으면 “예”", "over the line: “yes”"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.arrow(ax, s, out, color=nf.AMBER, lw=2)


@nf.figure("stack-of-voters", size=(8.5, 3.3))
def stack_of_voters(ax, t):
    nf.text(ax, 12, 33, t("부품 하나", "one part"), bold=True)
    nf.node(ax, 12, 18, t("투표자", "voter"), r=6.5, fs=10.5)
    nf.note(ax, 12, 6.5, t("아주 단순합니다", "very simple"))
    nf.text(ax, 25, 18, "→", fs=18, color=nf.MUTED)
    nf.text(ax, 63, 33, t("층층이 쌓으면", "stacked in layers"), bold=True)
    layers = [(38, [13.5, 22.5]), (52, [9.5, 18, 26.5]), (66, [9.5, 18, 26.5]), (80, [13.5, 22.5])]
    cols = []
    for x, ys in layers:
        cols.append([nf.node(ax, x, y, r=2.2) for y in ys])
    for a, b in zip(cols, cols[1:]):
        for p in a:
            for q in b:
                nf.line(ax, p, q, color=nf.LINE, lw=1)
    nf.note(ax, 63, 2.5, t("놀라울 만큼 복잡한 일을 합니다", "can do surprisingly complex work"))
    nf.note(ax, 92, 18, t("ChatGPT\n·\n얼굴 찾기", "ChatGPT\n·\nface finding"), fs=9.5, ha="center")


# ---------------------------------------------------------------- story box

@nf.figure("story-timeline", size=(8.5, 2.9))
def story_timeline(ax, t):
    y0 = 16.5
    nf.line(ax, (4, y0), (96, y0), color=nf.MUTED, lw=2)
    events = [(0, True, t("1923년 태어남\n(디트로이트)", "1923: born\n(Detroit)")),
              (12, True, t("열두 살: 러셀의 책에\n편지를 썼다고 함\n(전해지는 이야기)", "age 12: said to have\nwritten to Russell\n(as the story goes)")),
              (15, False, t("열다섯 살:\n집을 나와\n시카고로", "age 15: left home\nfor Chicago")),
              (18, True, t("열여덟 살쯤:\n맥컬록(42세)을\n만남", "about 18: met\nMcCulloch (42)")),
              (20, False, t("1943년: 논문 발표\n(AND, OR, NOT)", "1943: the\npaper"))]
    for age, up, label in events:
        x = 10 + age * 4.2
        colour = nf.GREEN if age == 20 else nf.AMBER
        nf.node(ax, x, y0, r=2.0, fc=colour)
        if up:
            nf.line(ax, (x, y0 + 2.0), (x, y0 + 6), color=nf.LINE, lw=1.2)
            nf.text(ax, x, y0 + 6.6, label, fs=9.5, va="bottom")
        else:
            nf.line(ax, (x, y0 - 2.0), (x, y0 - 6), color=nf.LINE, lw=1.2)
            nf.text(ax, x, y0 - 6.6, label, fs=9.5, va="top")


# ---------------------------------------------------------------- section 1

@nf.figure("picnic-neuron", size=(8.5, 3.9))
def picnic_neuron(ax, t):
    names = t(["맑음", "시간 여유", "친구가 옴"], ["sunny", "free time", "friends come"])
    ys = [31, 19, 7]
    nf.text(ax, 13, 42.5, t("토요일의 입력 (1=예, 0=아니오)", "Saturday (1 = yes, 0 = no)"), fs=10)
    ins = [nf.box(ax, 13, y, 22, 8, f"{n}  {v}", fc=nf.WHITE, ec=nf.INDIGO, fs=10.5, bold=False)
           for n, v, y in zip(names, SATURDAY, ys)]
    node = nf.node(ax, 58, 19, t("합계\n+1.0", "total\n+1.0"), r=10, fc=nf.INDIGO, fs=10.5)
    for b, w in zip(ins, W):
        nf.arrow(ax, b, node, f"× {w:.1f}", color=nf.INDIGO, tc=nf.INDIGO, lw=1.6, off=2.4, pos=0.38, fs=10)
    bias = nf.box(ax, 58, 40, 20, 6.5, t("편향 −4.0", "bias −4.0"), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.arrow(ax, bias, node, color=nf.RED, lw=1.6)
    out = nf.box(ax, 90, 19, 16, 10, t("0보다 크다\n→ 간다", "above 0\n→ go"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.arrow(ax, node, out, color=nf.GREEN, lw=2)
    nf.note(ax, 38, 2.2, t("3.0×1 + 2.0×1 + 1.0×0 − 4.0 = +1.0", "3.0×1 + 2.0×1 + 1.0×0 − 4.0 = +1.0"), fs=10, ha="left")


@nf.figure("picnic-waterfall", size=(8.5, 3.6), kind="plot", panels=("plot", "plot"))
def picnic_waterfall(axes, t):
    labels = t(["맑음", "시간", "친구", "편향", "합계"], ["sunny", "time", "friends", "bias", "total"])
    for ax, vals, title in ((axes[0], SATURDAY, t("토요일: 합계 +1.0 → 간다", "Saturday: total +1.0 → go")),
                            (axes[1], SUNDAY, t("일요일: 합계 −1.0 → 집에 있는다", "Sunday: total −1.0 → stay home"))):
        deltas = [v * w for v, w in zip(vals, W)] + [BIAS]
        run = 0.0
        for i, d in enumerate(deltas):
            colour = nf.RED if i == 3 else nf.INDIGO
            ax.bar(i, d, bottom=run, color=colour, width=0.6, zorder=3)
            top = max(run, run + d)
            ax.text(i, top + 0.25, f"{d:+.1f}" if d else "0.0", ha="center", fontsize=10, color=nf.INK)
            run += d
        ax.bar(4, run, color=nf.GREEN if run > 0 else nf.RED, width=0.6, zorder=3)
        ax.text(4, max(run, 0) + 0.25, f"{run:+.1f}", ha="center", fontsize=10, fontweight="bold")
        ax.axhline(0, color=nf.INK, lw=1.2, zorder=4)
        ax.set_xticks(range(5), labels)
        ax.set_ylim(-4.6, 6.2)
        ax.set_title(title, fontsize=10.5)
        nf.style(ax, None, t("표 (값 × 가중치)", "votes (value × weight)") if ax is axes[0] else None, title)


# ---------------------------------------------------------------- section 2

@nf.figure("perceptron-pipeline", size=(8.5, 3.4))
def perceptron_pipeline(ax, t):
    for x, s in [(8, t("입력", "inputs")), (38, t("가중합", "weighted sum")), (70, t("계단 함수", "step function")),
                 (92, t("출력", "output"))]:
        nf.note(ax, x, 35.5, s, fs=10)
    x1 = nf.node(ax, 8, 24, "1", r=4.2, fc=nf.INDIGO)
    x2 = nf.node(ax, 8, 9, "1", r=4.2, fc=nf.INDIGO)
    nf.note(ax, 8, 31, "x1", fs=10)
    nf.note(ax, 8, 16, "x2", fs=10)
    s = nf.box(ax, 38, 17, 32, 14, "0.5×1 + 0.5×1 − 0.7\n= 0.3", fc=nf.WHITE, ec=nf.INDIGO, fs=11, bold=True)
    nf.arrow(ax, x1, s, "w1 = 0.5", color=nf.INDIGO, tc=nf.INDIGO, off=2.6, pos=0.5, fs=10)
    nf.arrow(ax, x2, s, "w2 = 0.5", color=nf.INDIGO, tc=nf.INDIGO, off=-2.6, pos=0.5, fs=10)
    step = nf.box(ax, 70, 17, 20, 14, t("0보다 크면 1\n아니면 0", "above 0: 1\notherwise: 0"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    nf.arrow(ax, s, step, color=nf.INK)
    bias = nf.box(ax, 38, 30, 14, 5.5, "b = −0.7", fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, bias, s, color=nf.RED, gap=0.4)
    out = nf.node(ax, 92, 17, "1", r=4.2, fc=nf.GREEN)
    nf.arrow(ax, step, out, color=nf.GREEN, lw=2)
    nf.note(ax, 50, 3.2, t("AND 게이트에 입력 (1, 1)을 넣은 계산", "the AND gate, given the input (1, 1)"), fs=10)


@nf.figure("bias-moves-threshold", size=(8.2, 3.4), kind="plot")
def bias_moves_threshold(ax, t):
    rows = {t("AND (b = −0.7)", "AND (b = −0.7)"): (1, [(-0.7, "(0, 0)"), (-0.2, "(0, 1) (1, 0)"), (0.3, "(1, 1)")]),
            t("OR (b = −0.2)", "OR (b = −0.2)"): (0, [(-0.2, "(0, 0)"), (0.3, "(0, 1) (1, 0)"), (0.8, "(1, 1)")])}
    ax.axvspan(0, 1.0, color=nf.GREEN_SOFT, zorder=0)
    ax.axvspan(-1.0, 0, color=nf.GRAY_SOFT, zorder=0)
    ax.axvline(0, color=nf.INK, lw=1.6, zorder=2)
    for label, (y, pts) in rows.items():
        ax.plot([-0.9, 0.95], [y, y], color=nf.LINE, lw=1.5, zorder=1)
        for v, name in pts:
            ax.scatter([v], [y], s=90, color=nf.GREEN if v > 0 else nf.MUTED, zorder=3)
            ax.text(v, y + 0.16, name, ha="center", fontsize=9.5)
            ax.text(v, y - 0.22, f"{v:+.1f}", ha="center", fontsize=9.5, color=nf.MUTED)
    ax.set_yticks([1, 0], list(rows.keys()))
    ax.set_ylim(-0.5, 1.55)
    ax.set_xlim(-0.95, 1.0)
    ax.text(-0.5, 1.4, t("답 0", "answer 0"), ha="center", fontsize=10, color=nf.MUTED)
    ax.text(0.5, 1.4, t("답 1", "answer 1"), ha="center", fontsize=10, color=nf.GREEN)
    nf.style(ax, t("가중합 (입력 아래에 합계를 적었습니다)", "weighted sum (totals written under the inputs)"), None, None, grid=False)


# ---------------------------------------------------------------- section 3

@nf.figure("xor-search-counts", size=(7.2, 3.3), kind="plot")
def xor_search_counts(ax, t):
    names = ["AND", "OR", "NAND", "XOR"]
    counts = [224, 385, 159, 0]
    ax.bar(names, counts, color=[nf.INDIGO, nf.INDIGO, nf.INDIGO, nf.RED], width=0.55, zorder=3)
    for i, c in enumerate(counts):
        ax.text(i, c + 12, str(c), ha="center", fontsize=11, fontweight="bold", color=nf.RED if c == 0 else nf.INK)
    ax.set_ylim(0, 450)
    nf.style(ax, None, t("퍼셉트론 수", "number of perceptrons"),
             t("네 입력을 모두 맞힌 퍼셉트론 (9,261개 중)", "perceptrons right on all four inputs (out of 9,261)"))
    ax.title.set_fontsize(10.5)


@nf.figure("xor-two-layers", size=(8.5, 4.0))
def xor_two_layers(ax, t):
    ax.plot([50, 50], [2, 44], color=nf.LINE, lw=1.2, linestyle="--", zorder=1)
    for x0, (a, b), nand, orr, andv in ((0, (1, 0), 1, 1, 1), (50, (1, 1), 0, 1, 0)):
        good = andv == 1
        nf.text(ax, x0 + 25, 44.5, t(f"입력 ({a}, {b})", f"input ({a}, {b})"), bold=True, fs=10.5)
        nf.note(ax, x0 + 23, 39.5, t("1층", "layer 1"), fs=9.5)
        nf.note(ax, x0 + 40, 39.5, t("2층", "layer 2"), fs=9.5)
        n1 = nf.node(ax, x0 + 6, 29, f"x1={a}", r=4.6, fs=9)
        n2 = nf.node(ax, x0 + 6, 15, f"x2={b}", r=4.6, fs=9)
        g1 = nf.box(ax, x0 + 23, 31, 14, 8, f"NAND\n= {nand}", fs=9.5, fc=nf.WHITE)
        g2 = nf.box(ax, x0 + 23, 13, 14, 8, f"OR\n= {orr}", fs=9.5, fc=nf.WHITE)
        for p in (n1, n2):
            nf.arrow(ax, p, g1, color=nf.MUTED, lw=1.2, gap=0.6)
            nf.arrow(ax, p, g2, color=nf.MUTED, lw=1.2, gap=0.6)
        g3 = nf.box(ax, x0 + 40, 22, 12, 8, f"AND\n= {andv}", fs=9.5, fc=nf.AMBER_SOFT, ec=nf.AMBER)
        nf.arrow(ax, g1, g3, color=nf.INDIGO, lw=1.6, gap=0.6)
        nf.arrow(ax, g2, g3, color=nf.INDIGO, lw=1.6, gap=0.6)
        out = nf.box(ax, x0 + 40, 5, 16, 6.5, f"XOR = {andv}", fs=10.5, bold=True,
                     fc=nf.GREEN_SOFT if good else nf.GRAY_SOFT, ec=nf.GREEN if good else nf.MUTED)
        nf.arrow(ax, g3, out, color=nf.GREEN if good else nf.MUTED, lw=1.8, gap=0.6)


# ---------------------------------------------------------------- section 4

@nf.figure("no-bend-collapse", size=(8.5, 3.9))
def no_bend_collapse(ax, t):
    nf.text(ax, 2, 41.5, t("꺾임 없이: 층 두 개", "without a bend: two layers"), bold=True, ha="left", fs=10.5)
    a = nf.box(ax, 10, 32, 17, 8, "v = (1, −1)", fc=nf.WHITE, fs=10)
    b = nf.box(ax, 38, 32, 17, 8, "(−1, −1)", fc=nf.WHITE, fs=10)
    c = nf.box(ax, 66, 32, 17, 8, "(−2, −4)", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    nf.arrow(ax, a, b, "W1", off=2.4, tc=nf.INDIGO)
    nf.arrow(ax, b, c, "W2", off=2.4, tc=nf.INDIGO)
    nf.note(ax, 90, 32, t("(W2W1)v도\n(−2, −4)\n= 한 층과 같다", "(W2W1)v is also\n(−2, −4):\none layer"), fs=9.5)
    nf.text(ax, 2, 20.5, t("ReLU를 끼우면", "with ReLU in between"), bold=True, ha="left", fs=10.5)
    a2 = nf.box(ax, 10, 11.5, 17, 8, "v = (1, −1)", fc=nf.WHITE, fs=10)
    b2 = nf.box(ax, 33, 11.5, 17, 8, "(−1, −1)", fc=nf.WHITE, fs=10)
    r2 = nf.box(ax, 56, 11.5, 17, 8, "(0, 0)", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    c2 = nf.box(ax, 79, 11.5, 17, 8, "(0, 0)", fc=nf.RED_SOFT, ec=nf.RED, fs=10, bold=True)
    nf.arrow(ax, a2, b2, "W1", off=2.4, tc=nf.INDIGO)
    nf.arrow(ax, b2, r2, "ReLU", off=2.4, tc="#b26a00", color=nf.AMBER)
    nf.arrow(ax, r2, c2, "W2", off=2.4, tc=nf.INDIGO)
    nf.note(ax, 50, 2.6, t("결과가 (−2, −4)가 아니라 (0, 0)으로 달라집니다", "the result is (0, 0), not (−2, −4)"), fs=10)


@nf.figure("activation-curves", size=(9, 2.9), kind="plot", panels=("plot",) * 5)
def activation_curves(axes, t):
    z = np.linspace(-3, 3, 400)
    funcs = [(t("계단", "step"), np.where(z > 0, 1.0, 0.0), lambda v: np.where(v > 0, 1.0, 0.0), nf.MUTED),
             ("sigmoid", 1 / (1 + np.exp(-z)), lambda v: 1 / (1 + np.exp(-v)), nf.BLUE),
             ("tanh", np.tanh(z), np.tanh, nf.BLUE),
             ("ReLU", np.maximum(0, z), lambda v: np.maximum(0, v), nf.AMBER),
             ("GELU", gelu(z), gelu, nf.AMBER)]
    dots = np.array([-2, -1, 0, 1, 2], dtype=float)
    for ax, (name, y, f, colour) in zip(axes, funcs):
        ax.plot(z, y, color=colour, lw=2.4, zorder=3)
        ax.scatter(dots, f(dots), color=nf.INK, s=14, zorder=4)
        ax.axhline(0, color=nf.INK, lw=0.8)
        ax.axvline(0, color=nf.INK, lw=0.8)
        ax.set_xlim(-3, 3)
        nf.style(ax, "z", None, name)
        ax.title.set_fontsize(11)
        ax.tick_params(labelsize=9)
        ax.set_xticks([-2, 0, 2])
    for ax, ty, ey in ((axes[1], 0.72, 0.08), (axes[2], 0.55, -0.97)):
        ax.annotate(t("평평 (포화)", "flat (saturated)"), xy=(-2.7, ey), xytext=(-2.9, ty), fontsize=9, color=nf.RED,
                    va="bottom", arrowprops=dict(arrowstyle="->", color=nf.RED, lw=1.2))
    axes[0].set_ylim(-0.4, 1.5)
    axes[1].set_ylim(-0.4, 1.5)
    axes[2].set_ylim(-1.3, 1.9)
    axes[3].set_ylim(-0.5, 3.2)
    axes[4].set_ylim(-0.5, 3.2)
    for ax, ticks in zip(axes, ([0, 1], [0, 1], [-1, 0, 1], [0, 1, 2, 3], [0, 1, 2, 3])):
        ax.set_yticks(ticks)


@nf.figure("relu-network-sum", size=(8.5, 3.9))
def relu_network_sum(ax, t):
    nf.text(ax, 50, 43, t("x = 1.0일 때 은닉 단위 세 개와 출력", "x = 1.0: three hidden units and the output"), bold=True, fs=10.5)
    x = nf.node(ax, 8, 22, "x\n1.0", r=5.5, fs=10)
    hs = []
    for y, shift, val, w in ((35, "x + 2", 3, "+1"), (22, "x", 1, "−2"), (9, "x − 1.5", 0, "+2")):
        hs.append((nf.box(ax, 36, y, 24, 9, f"ReLU({shift})\n= {val}", fs=10.5, fc=nf.AMBER_SOFT if val else nf.GRAY_SOFT,
                          ec=nf.AMBER if val else nf.MUTED), w))
    out = nf.box(ax, 87, 22, 22, 11, t("3×1 + 1×(−2)\n+ 0×2 = 1.00", "3×1 + 1×(−2)\n+ 0×2 = 1.00"), fs=10.5, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    for h, w in hs:
        nf.arrow(ax, x, h, color=nf.MUTED, lw=1.3)
        nf.arrow(ax, h, out, f"× ({w})" if w[0] == "−" else f"× {w[1:]}", color=nf.INDIGO, tc=nf.INDIGO, off=2.2, fs=10, pos=0.4)
    nf.note(ax, 8, 13, t("입력", "input"), fs=9.5)


# ---------------------------------------------------------------- section 5

@nf.figure("forward-pass-network", size=(8.5, 4.2))
def forward_pass_network(ax, t):
    for x, s in [(9, t("입력", "input")), (42, t("은닉 (ReLU 뒤)", "hidden (after ReLU)")), (82, t("점수", "scores"))]:
        nf.note(ax, x, 47.5, s, fs=10)
    ins = [nf.node(ax, 9, y, v, r=5, fc=nf.INDIGO, fs=10.5) for y, v in ((33, "1.0"), (16, "2.0"))]
    hid_vals = [("1.00", 35.5, True), ("0.00", 23.5, False), ("1.70", 11.5, True)]
    hid = []
    outs = [nf.node(ax, 82, y, v, r=5.2, fc=nf.GREEN, fs=10.5) for y, v in ((32, "0.32"), (16, "−0.39"))]
    for v, y, on in hid_vals:
        hid.append(nf.node(ax, 42, y, v, r=4.8, fc=nf.AMBER if on else nf.GRAY_SOFT, tc=nf.INK, ec="none" if on else nf.RED, fs=10.5))
    for p in ins:
        for q in hid:
            nf.line(ax, p, q, color=nf.LINE, lw=1.2)
    for p in hid:
        for q in outs:
            nf.line(ax, p, q, color=nf.LINE, lw=1.2)
    nf.note(ax, 61, 43.6, t("2층: 행렬 곱 + 편향", "layer 2: matrix product + bias"), fs=9.5, ha="center")
    nf.note(ax, 25, 43.6, t("1층: 행렬 곱 + 편향 → ReLU", "layer 1: matrix product + bias → ReLU"), fs=9.5, ha="center")
    nf.note(ax, 50, 2.8, t("회색: 합계 −0.20이 ReLU를 지나 0이 된 은닉 단위 2", "grey: hidden unit 2, whose total −0.20 became 0 after ReLU"), fs=10)


@nf.figure("one-hidden-unit", size=(8.5, 3.9))
def one_hidden_unit(ax, t):
    ax.plot([50, 50], [2, 40], color=nf.LINE, lw=1.2, linestyle="--", zorder=1)
    for x0, title, calc, total, relu in ((0, t("은닉 단위 1", "hidden unit 1"), "1.0×0.5 + 2.0×0.2 + 0.1", "1.00", "1.00"),
                                        (50, t("은닉 단위 2", "hidden unit 2"), "1.0×(−1.0) + 2.0×0.4 + 0.0", "−0.20", "0.00")):
        on = relu != "0.00"
        nf.text(ax, x0 + 25, 40, title, bold=True, fs=10.5)
        c = nf.box(ax, x0 + 25, 31, 44, 8, calc, fc=nf.WHITE, fs=10.5)
        r = nf.box(ax, x0 + 25, 17, 18, 8, "ReLU", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5, bold=True)
        o = nf.node(ax, x0 + 25, 5, relu, r=4.2, fc=nf.AMBER if on else nf.GRAY_SOFT, tc=nf.INK, ec="none" if on else nf.RED, fs=10)
        nf.arrow(ax, c, r, t(f"합계 {total}", f"total {total}"), color=nf.INDIGO, tc=nf.INDIGO if on else nf.RED, off=7, fs=10, lw=1.8)
        nf.arrow(ax, r, o, color=nf.AMBER if on else nf.MUTED, lw=1.8)
    nf.note(ax, 80, 5, t("음수는 0으로 꺼짐", "negative: switched to 0"), fs=9.5, ha="left")


@nf.figure("digit-network-size", size=(8.5, 3.9))
def digit_network_size(ax, t):
    # a rough 0 drawn on an 8x8 sheet: only the idea of "64 pixels", not a real picture from the data set
    ring = {(1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (2, 2), (2, 5), (2, 6), (3, 1), (3, 6), (4, 1), (4, 6), (5, 1),
            (5, 6), (6, 2), (6, 3), (6, 4), (6, 5), (5, 2), (5, 5)}
    nf.grid(ax, 4, 38, [[""] * 8] * 8, cell=3.2, colors=lambda i, j, v: nf.INDIGO if (i, j) in ring else nf.WHITE)
    nf.note(ax, 17.5, 10, t("픽셀 64개", "64 pixels"), fs=10)
    h = nf.box(ax, 52, 26, 20, 16, t("은닉 단위\n50개", "50 hidden\nunits"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    o = nf.box(ax, 86, 26, 20, 16, t("점수 10개\n(0~9)", "10 scores\n(0 to 9)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.arrow(ax, (30, 26), h, f"{64 * 50:,} + 50", off=3.4, color=nf.INDIGO, tc=nf.INDIGO, fs=10, lw=1.8)
    nf.arrow(ax, h, o, f"{50 * 10:,} + 10", off=3.4, color=nf.INDIGO, tc=nf.INDIGO, fs=10, lw=1.8)
    total = 64 * 50 + 50 + 50 * 10 + 10
    nf.box(ax, 58, 5, 76, 6.5, t(f"배울 숫자 {64 * 50 + 50:,} + {50 * 10 + 10:,} = {total:,}개 · 학습 전 정확도 0.090",
                                f"numbers to learn: {64 * 50 + 50:,} + {50 * 10 + 10:,} = {total:,} · accuracy before learning 0.090"),
           fc=nf.WHITE, ec=nf.INDIGO, fs=10)


# ---------------------------------------------------------------- section 6

@nf.figure("softmax-steps", size=(8.5, 3.9))
def softmax_steps(ax, t):
    scale, base = 14.0, 17.0
    stages = [(2, t("① 점수", "1. scores"), [0.32, -0.39], "{:+.2f}"),
              (37, t("② exp (합 2.054)", "2. exp (sum 2.054)"), [math.exp(0.32), math.exp(-0.39)], "{:.3f}"),
              (72, t("③ 합으로 나누기", "3. divide by the sum"), [math.exp(0.32) / (math.exp(0.32) + math.exp(-0.39)),
                                                              math.exp(-0.39) / (math.exp(0.32) + math.exp(-0.39))], "{:.2f}")]
    for x0, title, vals, fmt in stages:
        nf.text(ax, x0 + 13, 42, title, bold=True, fs=10.5)
        ax.plot([x0 + 1, x0 + 25], [base, base], color=nf.INK, lw=1.2, zorder=2)
        for k, v in enumerate(vals):
            cx = x0 + 7 + k * 12
            colour = nf.RED if v < 0 else (nf.GREEN if x0 == 72 else nf.INDIGO)
            ax.add_patch(Rectangle((cx - 3, base), 6, v * scale, facecolor=colour, edgecolor="none", zorder=3))
            ty = base + v * scale + (1.8 if v >= 0 else -2.0)
            nf.text(ax, cx, ty, fmt.format(v), fs=10)
            nf.note(ax, cx, 5.5, t(f"{k + 1}번", f"#{k + 1}"), fs=9.5)
    nf.arrow(ax, (29, 28), (35, 28), color=nf.MUTED, lw=2)
    nf.arrow(ax, (64, 28), (70, 28), color=nf.MUTED, lw=2)
    nf.note(ax, 85, 1.5, t("두 확률의 합 = 1.0", "the two add up to 1.0"), fs=9.5)


@nf.figure("softmax-overflow", size=(8.5, 3.6))
def softmax_overflow(ax, t):
    nf.text(ax, 2, 33.5, t("단순하게 계산하면", "the naive way"), bold=True, ha="left", fs=10.5)
    a = nf.box(ax, 13, 25, 20, 8.5, "(1000, 999)", fc=nf.WHITE, fs=10.5)
    b = nf.box(ax, 50, 25, 24, 8.5, t("e^1000은 너무 크다", "e^1000 is too big"), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    c = nf.box(ax, 86, 25, 20, 8.5, "[nan nan]", fc=nf.RED_SOFT, ec=nf.RED, fs=10.5, bold=True)
    nf.arrow(ax, a, b, "exp", off=2.2, tc=nf.INDIGO)
    nf.arrow(ax, b, c, t("오버플로", "overflow"), off=2.2, tc=nf.RED, color=nf.RED)
    nf.text(ax, 2, 15.5, t("가장 큰 점수를 먼저 빼면", "subtract the largest score first"), bold=True, ha="left", fs=10.5)
    a2 = nf.box(ax, 13, 7, 20, 8.5, "(1000, 999)", fc=nf.WHITE, fs=10.5)
    b2 = nf.box(ax, 50, 7, 24, 8.5, "(0, −1)", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    c2 = nf.box(ax, 86, 7, 20, 8.5, "[0.731 0.269]", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.arrow(ax, a2, b2, t("1000을 뺌", "minus 1000"), off=2.2, tc="#b26a00", color=nf.AMBER)
    nf.arrow(ax, b2, c2, "softmax", off=2.2, tc=nf.INDIGO, color=nf.GREEN)


nf.run(__file__)
