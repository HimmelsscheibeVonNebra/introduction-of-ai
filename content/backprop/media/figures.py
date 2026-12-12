# Concept pictures for the notes of "Loss and backpropagation".
#   python3 content/backprop/media/figures.py               draw every picture (Korean and English)
#   python3 content/backprop/media/figures.py graph-forward draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (xor_backprop.out, two_layer_net.out, mini_autograd.out)
# or are computed here. Colours: INDIGO/blue = forward, AMBER = gradient going backward, RED = loss / wrong,
# GREEN = result / right.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Polygon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the small calculation of sections 1-3: w = 3, x = 2, b = 1, y = 5
W, X, B, Y = 3.0, 2.0, 1.0, 5.0
PRED = W * X + B                  # 7
ERR = PRED - Y                    # 2
LOSS = ERR ** 2                   # 4
D_ERR = 2 * ERR                   # 4
D_W = D_ERR * X                   # 8

# the digit whose true class is 6 (two_layer_net.out)
PROBS = [0.09, 0.13, 0.13, 0.09, 0.08, 0.07, 0.08, 0.12, 0.06, 0.13]
GRAD = [0.09, 0.13, 0.13, 0.09, 0.08, 0.07, -0.92, 0.12, 0.06, 0.13]

# f(x) = x^3 + 2x at x = 2 (mini_autograd.out)
XA = 2.0
CUBE, TWICE = XA ** 3, 2 * XA
G_CUBE, G_TWICE = 3 * XA ** 2, 2.0


# ---------------------------------------------------------------- section 0

@nf.figure("archery-loop", size=(8, 2.9))
def archery_loop(ax, t):
    spec = [(t("쏘기", "Shoot"), t("순전파", "forward pass"), nf.INDIGO_SOFT, nf.INDIGO),
            (t("벗어난 정도\n재기", "Measure\nthe miss"), t("손실", "loss"), nf.RED_SOFT, nf.RED),
            (t("손잡이 방향\n알아내기", "Find the direction\nof each knob"), t("역전파", "backpropagation"), nf.AMBER_SOFT, nf.AMBER),
            (t("손잡이 돌리기", "Turn the knobs"), t("경사하강법", "gradient descent"), nf.GREEN_SOFT, nf.GREEN)]
    xs = [13, 38, 63, 88]
    boxes = []
    for i, ((s, term, fc, ec), x) in enumerate(zip(spec, xs)):
        boxes.append(nf.box(ax, x, 19, 21, 12, s, fc=fc, ec=ec, bold=True, fs=10.5))
        nf.badge(ax, x - 8.8, 25.5, i + 1)
        nf.note(ax, x, 30, term, fs=10)
    for a, b in zip(boxes, boxes[1:]):
        nf.arrow(ax, a, b, lw=1.8)
    nf.line(ax, (xs[3], 12.2), (xs[3], 4.5), color=nf.MUTED, lw=1.4, dashed=True)
    nf.line(ax, (xs[3], 4.5), (xs[0], 4.5), color=nf.MUTED, lw=1.4, dashed=True)
    nf.arrow(ax, (xs[0], 4.5), (xs[0], 12.2), color=nf.MUTED, lw=1.4, dashed=True, gap=0)
    nf.text(ax, 50, 4.5, t("이 한 바퀴를 매우 많이 되풀이합니다", "the loop repeats a very large number of times"),
            fs=10, color=nf.MUTED, bg=nf.PAPER)


# ---------------------------------------------------------------- section 1

@nf.figure("squared-error", size=(7, 3.4), kind="plot")
def squared_error(ax, t):
    g = np.linspace(1.5, 8.5, 200)
    ax.plot(g, (g - 5) ** 2, color=nf.INDIGO, lw=2)
    for guess, dy, ha in [(3.0, 1.2, "center"), (4.5, 1.6, "center"), (5.0, 1.4, "center")]:
        loss = (guess - 5) ** 2
        colour = nf.GREEN if loss == 0 else nf.RED
        ax.plot([guess], [loss], "o", color=colour, ms=8, zorder=4)
        ax.annotate(t(f"추측 {guess:g}\n손실 {loss:g}", f"guess {guess:g}\nloss {loss:g}"), xy=(guess, loss),
                    xytext=(guess + (-1.2 if guess < 5 else 1.8) if guess != 4.5 else 3.7, loss + dy + (1.6 if guess == 3 else 3.2)),
                    ha="center", fontsize=10, color=nf.INK,
                    arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.axvline(5, color=nf.AMBER, lw=1.4, linestyle="--")
    ax.text(5.15, 8.3, t("정답 5", "right answer 5"), color=nf.AMBER, fontsize=10, va="center")
    ax.set_xlim(1.5, 8.5)
    ax.set_ylim(-0.5, 12.5)
    nf.style(ax, t("추측 (정답은 5)", "guess (the right answer is 5)"), t("손실 (추측 − 정답)²", "loss (guess − answer)²"))


@nf.figure("cross-entropy", size=(7, 3.6), kind="plot")
def cross_entropy(ax, t):
    p = np.linspace(0.005, 1, 300)
    ax.plot(p, -np.log(p), color=nf.INDIGO, lw=2)
    marks = [(0.9, "자신 있게 맞힘", "confident and right", nf.GREEN, (0.78, 1.7)),
             (0.5, "반반", "50 / 50", nf.AMBER, (0.62, 2.4)),
             (0.1, "거의 틀림", "almost wrong", nf.RED, (0.33, 3.5)),
             (0.01, "자신 있게 틀림", "confident and wrong", nf.RED, (0.2, 4.7))]
    for q, ko, en, colour, pos in marks:
        v = -np.log(q)
        ax.plot([q], [v], "o", color=colour, ms=8, zorder=4)
        ax.annotate(f"p = {q:g}: {v:.3f}\n{t(ko, en)}", xy=(q, v), xytext=pos, fontsize=10, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.2, 5.4)
    nf.style(ax, t("정답 클래스에 준 확률 p", "probability p given to the right class"),
             t("교차 엔트로피 −log p", "cross-entropy −log p"))


# ---------------------------------------------------------------- section 2

@nf.figure("numerical-gradient", size=(7.5, 3.8), kind="plot")
def numerical_gradient(ax, t):
    w = np.linspace(2.2, 3.7, 200)
    loss = lambda v: (v * X + B - Y) ** 2           # noqa: E731
    ax.plot(w, loss(w), color=nf.INDIGO, lw=2, label=t("손실 L(w)", "loss L(w)"))
    tangent = loss(3.0) + D_W * (w - 3.0)
    ax.plot(w, tangent, color=nf.AMBER, lw=1.8, linestyle="--", label=t("기울기 8인 직선", "line with slope 8"))
    ax.plot([3.0], [loss(3.0)], "o", color=nf.INDIGO, ms=8, zorder=4)
    ax.plot([3.1], [loss(3.1)], "o", color=nf.RED, ms=8, zorder=4)
    ax.annotate(t("w = 3\n손실 4", "w = 3\nloss 4"), xy=(3.0, loss(3.0)), xytext=(2.55, 6.0), ha="center", fontsize=10,
                arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.annotate(t("w = 3.1\n손실 4.84 (0.84 늘어남)", "w = 3.1\nloss 4.84 (up by 0.84)"), xy=(3.1, loss(3.1)),
                xytext=(3.35, 2.4), ha="center", fontsize=10, arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.text(2.28, 9.0, t("w를 1 올리면 손실은 약 8 올라갑니다\n(0.1 올리면 약 0.8)",
                         "raise w by 1 and the loss rises by about 8\n(by 0.1: about 0.8)"),
            fontsize=10, color=nf.MUTED, va="center")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_xlim(2.2, 3.7)
    ax.set_ylim(0, 14)
    nf.style(ax, t("가중치 w (x = 2, b = 1, 정답 y = 5)", "weight w (x = 2, b = 1, right answer y = 5)"),
             t("손실", "loss"))


@nf.figure("passes-needed", size=(7, 3.4), kind="plot")
def passes_needed(ax, t):
    names = [t("XOR 신경망\n(가중치 17개)", "XOR network\n(17 weights)"),
             t("숫자 신경망\n(가중치 3,760개)", "digit network\n(3,760 weights)")]
    numeric = [2 * 17, 2 * 3760]
    xs = np.arange(2)
    ax.bar(xs - 0.2, numeric, 0.38, color=nf.RED, label=t("수치 기울기: 가중치마다 순전파 2번", "numerical: 2 forward passes per weight"))
    ax.bar(xs + 0.2, [1, 1], 0.38, color=nf.GREEN, label=t("역전파: 거꾸로 한 번 걷기 (순전파 한 번쯤의 비용)", "backprop: one backward walk (about one forward pass)"))
    for x, v in zip(xs, numeric):
        ax.text(x - 0.2, v * 1.25, f"{v:,}", ha="center", fontsize=10.5, color=nf.RED, fontweight="bold")
        ax.text(x + 0.2, 1.25, "1", ha="center", fontsize=10.5, color=nf.GREEN, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.6, 6e5)
    ax.set_xticks(xs, names)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    nf.style(ax, None, t("한 걸음의 비용 (순전파 횟수, 로그)", "cost of one step (forward passes, log)"))


# ---------------------------------------------------------------- section 3

def _row(ax, t, y=24):
    """The computational graph of L = (w*x + b - y)^2 laid out in a row; returns the shapes."""
    s = {}
    s["w"] = nf.node(ax, 7, 35, f"w\n{W:g}", r=4.6, fs=10)
    s["x"] = nf.node(ax, 7, 13, f"x\n{X:g}", r=4.6, fs=10)
    s["mul"] = nf.box(ax, 24, y, 10, 9, t("곱하기", "×"), fs=10, bold=True)
    s["b"] = nf.node(ax, 41, 41, f"b\n{B:g}", r=4.6, fs=10)
    s["add"] = nf.box(ax, 41, y, 10, 9, t("더하기", "+"), fs=10, bold=True)
    s["y"] = nf.node(ax, 58, 41, f"y\n{Y:g}", r=4.6, fs=10)
    s["sub"] = nf.box(ax, 58, y, 10, 9, t("빼기", "−"), fs=10, bold=True)
    s["sq"] = nf.box(ax, 75, y, 10, 9, t("제곱", "square"), fs=10, bold=True)
    s["loss"] = nf.node(ax, 92, y, t("손실", "loss"), r=5, fs=10, fc=nf.RED)
    return s


@nf.figure("graph-forward", size=(8, 3.9))
def graph_forward(ax, t):
    s = _row(ax, t)
    c = nf.INDIGO
    nf.arrow(ax, s["w"], s["mul"], color=c)
    nf.arrow(ax, s["x"], s["mul"], color=c)
    nf.arrow(ax, s["b"], s["add"], color=c)
    nf.arrow(ax, s["y"], s["sub"], color=c)
    nf.arrow(ax, s["mul"], s["add"], f"{W * X:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["add"], s["sub"], f"{PRED:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["sub"], s["sq"], f"{ERR:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["sq"], s["loss"], f"{LOSS:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.note(ax, 49.5, 17.5, t("(예측)", "(prediction)"), fs=9.5)
    nf.note(ax, 66.5, 17.5, t("(오차)", "(error)"), fs=9.5)
    nf.note(ax, 50, 3.2, t("순전파: 왼쪽에서 오른쪽으로 값을 계산합니다", "forward pass: values are computed from left to right"),
            fs=10, color=nf.INDIGO)


@nf.figure("graph-backward", size=(8, 3.9))
def graph_backward(ax, t):
    s = _row(ax, t)
    c = nf.AMBER
    nf.arrow(ax, s["loss"], s["sq"], "1", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["sq"], s["sub"], f"{D_ERR:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["sub"], s["add"], f"{D_ERR:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["add"], s["mul"], f"{D_ERR:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["add"], s["b"], f"{D_ERR:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, s["mul"], s["w"], f"{D_W:g}", color=c, tc=nf.INK, fs=10.5, off=2.4)
    rules = [(24, t("반대쪽 입력을\n곱함: 4 × 2", "times the other\ninput: 4 × 2")),
             (41, t("그대로\n넘김", "pass it on\nunchanged")),
             (58, t("그대로\n넘김", "pass it on\nunchanged")),
             (75, t("2 × 오차\n= 2 × 2", "2 × error\n= 2 × 2"))]
    for x, s_ in rules:
        nf.note(ax, x, 11.5, s_, fs=9.5)
    nf.text(ax, 19, 44.5, "dL/dw = 8", fs=10.5, bold=True)
    nf.text(ax, 26.5, 36.5, "dL/db = 4", fs=10.5, bold=True)
    nf.note(ax, 50, 3.2, t("역전파: 손실에서 거꾸로, 노드마다 국소 기울기를 곱합니다",
                           "backpropagation: from the loss backwards, times each node's local slope"), fs=10, color=nf.AMBER)


@nf.figure("local-rules", size=(8.5, 3.6))
def local_rules(ax, t):
    amber = nf.AMBER
    titles = [t("덧셈", "Addition"), t("곱셈", "Multiplication"), "ReLU", t("두 번 쓰인 값", "A value used twice")]
    xs = [12.5, 37.5, 62.5, 87.5]
    for x, title in zip(xs, titles):
        nf.text(ax, x, 41, title, bold=True, fs=10.5)
    # addition
    op = nf.box(ax, xs[0], 22, 12, 8, "z = x + y", fs=9.5)
    nf.arrow(ax, (xs[0], 34), op, "d", color=amber, tc=nf.INK, fs=10.5, off=-2.2)
    nf.arrow(ax, op, (xs[0] - 6, 8), color=amber)
    nf.arrow(ax, op, (xs[0] + 6, 8), color=amber)
    nf.text(ax, xs[0] - 6, 4.5, "dx = d", fs=10)
    nf.text(ax, xs[0] + 6.5, 4.5, "dy = d", fs=10)
    # multiplication
    op = nf.box(ax, xs[1], 22, 12, 8, "z = x · y", fs=9.5)
    nf.arrow(ax, (xs[1], 34), op, "d", color=amber, tc=nf.INK, fs=10.5, off=-2.2)
    nf.arrow(ax, op, (xs[1] - 6, 8), color=amber)
    nf.arrow(ax, op, (xs[1] + 6, 8), color=amber)
    nf.text(ax, xs[1] - 6, 4.5, "dx = d·y", fs=10)
    nf.text(ax, xs[1] + 6.5, 4.5, "dy = d·x", fs=10)
    # relu
    op = nf.box(ax, xs[2], 22, 12, 8, "max(0, x)", fs=9.5)
    nf.arrow(ax, (xs[2], 34), op, "d", color=amber, tc=nf.INK, fs=10.5, off=-2.2)
    nf.arrow(ax, op, (xs[2], 8), color=amber)
    nf.text(ax, xs[2], 4.5, t("x > 0이면 d, 아니면 0", "d if x > 0, else 0"), fs=10)
    # used twice
    a = nf.node(ax, xs[3], 21, "a", r=4.2, fs=11)
    nf.arrow(ax, (xs[3] - 7, 34), a, "d1", color=amber, tc=nf.INK, fs=10.5, off=-2.4)
    nf.arrow(ax, (xs[3] + 7, 34), a, "d2", color=amber, tc=nf.INK, fs=10.5, off=2.4)
    nf.arrow(ax, a, (xs[3], 8), color=amber)
    nf.text(ax, xs[3], 4.5, t("da = d1 + d2 (더함)", "da = d1 + d2 (add)"), fs=10, bold=True)
    for x in (25, 50, 75):
        ax.plot([x, x], [2, 38], color=nf.LINE, lw=1, linestyle=":")


# ---------------------------------------------------------------- section 4

@nf.figure("xor-network", size=(8, 4.6))
def xor_network(ax, t):
    xs = (14, 50, 86)
    ins = [nf.node(ax, xs[0], y, s, r=3.6, fs=10) for y, s in [(37.5, "x1"), (21.5, "x2")]]
    hid = [nf.node(ax, xs[1], y, "", r=3.4, fc=nf.BLUE) for y in (45, 36, 27, 18)]
    out = nf.node(ax, xs[2], 31.5, "", r=3.6, fc=nf.GREEN)
    for i in ins:
        for h in hid:
            nf.line(ax, i, h, color=nf.LINE, lw=1.1, gap=0.2)
    for h in hid:
        nf.line(ax, h, out, color=nf.LINE, lw=1.1, gap=0.2)
    nf.text(ax, xs[0], 53, t("입력 2개", "2 inputs"), bold=True, fs=10.5)
    nf.text(ax, xs[1], 53, t("tanh 은닉 단위 4개", "4 tanh hidden units"), bold=True, fs=10.5)
    nf.text(ax, xs[2], 53, t("시그모이드 출력 1개", "1 sigmoid output"), bold=True, fs=10.5)
    nf.note(ax, 32, 11.5, t("W1: 2×4 = 8개\nb1: 4개", "W1: 2×4 = 8\nb1: 4"), fs=9.5)
    nf.note(ax, 68, 11.5, t("W2: 4×1 = 4개\nb2: 1개", "W2: 4×1 = 4\nb2: 1"), fs=9.5)
    nf.arrow(ax, (6, 5.5), (44, 5.5), t("순전파", "forward pass"), color=nf.INDIGO, tc=nf.INDIGO, off=2.3)
    nf.arrow(ax, (94, 5.5), (56, 5.5), t("역전파: 기울기", "backpropagation: gradients"), color=nf.AMBER, tc=nf.INK, off=2.3)
    nf.text(ax, 50, 1.6, t("가중치와 편향 모두 (2×4 + 4) + (4×1 + 1) = 17개", "weights and biases: (2×4 + 4) + (4×1 + 1) = 17"),
            fs=10, bold=True)


@nf.figure("gradient-check", size=(7, 3.6), kind="plot")
def gradient_check(ax, t):
    names = ["W1", "b1", "W2", "b2"]
    vals = [3.86e-10, 6.32e-11, 2.40e-10, 9.06e-11]
    ax.bar(range(4), vals, 0.55, color=nf.GREEN, bottom=0)
    for i, v in enumerate(vals):
        ax.text(i, v * 2.2, f"{v:.2e}", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(1e-2, color=nf.RED, lw=1.6, linestyle="--")
    ax.text(3.45, 1.6e-2, t("버그가 있다면 이 선(0.01) 위로 드러납니다", "a bug would show up above this line (0.01)"),
            ha="right", va="bottom", fontsize=10, color=nf.RED)
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 1e0)
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(4), names)
    nf.style(ax, t("매개변수", "parameter"), t("가장 큰 상대 차이 (로그 눈금)", "largest relative difference (log scale)"))


@nf.figure("xor-loss-curve", size=(7, 3.4), kind="plot")
def xor_loss_curve(ax, t):
    steps = [1, 100, 500, 2000]
    losses = [0.6630, 0.0379, 0.0051, 0.0012]
    ax.plot(steps, losses, "-o", color=nf.INDIGO, lw=2, ms=8)
    where = [(1.5, 0.66), (118, 0.125), (590, 0.07), (2400, 0.015)]
    for (st, l), pos in zip(zip(steps, losses), where):
        ax.text(pos[0], pos[1], t(f"{st}걸음: {l:.4f}", f"step {st}: {l:.4f}"), fontsize=10, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 40000)
    ax.set_ylim(-0.03, 0.78)
    nf.style(ax, t("경사하강법 걸음 수 (학습률 1.0, 로그 눈금)", "gradient descent steps (learning rate 1.0, log scale)"), t("손실", "loss"))


@nf.figure("hidden-rows", size=(8, 3.9))
def hidden_rows(ax, t):
    hidden = [[0.01, -0.07, -0.68, -0.78], [0.97, 0.97, -1.0, 0.95], [0.97, 0.98, 0.95, -1.0], [1.0, 1.0, -0.98, -0.98]]
    inputs = ["(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"]
    outputs = ["0.000", "0.999", "0.999", "0.002"]

    def colour(i, j, v):
        v = float(v)
        return nf.AMBER_SOFT if v > 0.5 else (nf.BLUE_SOFT if v < -0.5 else nf.GRAY_SOFT)

    x0, y0, cell = 24, 38, 9
    c = nf.grid(ax, x0, y0, [[f"{v:.2f}" for v in row] for row in hidden], cell=cell, cell_h=7.5, colors=colour,
                cols=[t(f"단위 {k}", f"unit {k}") for k in range(1, 5)])
    for i, s in enumerate(inputs):
        nf.text(ax, 18, c[i][0][1], s, fs=10.5, ha="right", bold=True)
    nf.text(ax, 12, y0 + 3.6, t("입력", "input"), fs=10, color=nf.MUTED, ha="center")
    nf.text(ax, 24 + 2 * cell, y0 + 7.0, t("은닉층의 출력 (은닉 표현)", "hidden-layer outputs (hidden representation)"),
            fs=10.5, bold=True)
    for i, s in enumerate(outputs):
        good = i in (1, 2)
        b = nf.box(ax, 82, c[i][0][1], 13, 6, s, fc=nf.GREEN_SOFT if good else nf.GRAY_SOFT,
                   ec=nf.GREEN if good else nf.LINE, fs=10.5, bold=True)
        nf.arrow(ax, (x0 + 4 * cell + 1, c[i][0][1]), b, color=nf.MUTED, lw=1.2)
    nf.text(ax, 82, y0 + 3.6, t("최종 출력", "final output"), fs=10, color=nf.MUTED)
    nf.note(ax, 50, 3.5, t("(0, 1)과 (1, 0)의 행은 서로 닮았고, (0, 0)과 (1, 1)의 행은 그 둘과 다릅니다",
                           "the rows of (0, 1) and (1, 0) resemble each other and differ from those of (0, 0) and (1, 1)"),
            fs=9.5)


@nf.figure("local-minimum", size=(8, 3.3))
def local_minimum(ax, t):
    x = np.linspace(4, 96, 300)
    y = 34 - 11 * np.exp(-((x - 30) / 9) ** 2) - 21 * np.exp(-((x - 72) / 10) ** 2) - 0.0 * x
    ax.fill_between(x, 5, y, color=nf.GRAY_SOFT, zorder=1)
    ax.plot(x, y, color=nf.INDIGO, lw=2.4, zorder=3)
    nf.node(ax, 30, y[np.argmin(abs(x - 30))] + 2.6, "", r=2.5, fc=nf.AMBER, ec=nf.INK, lw=1.2)
    nf.arrow(ax, (13, 36.5), (22, 31), color=nf.AMBER, lw=1.8, gap=0)
    nf.text(ax, 30, 14, t("지역 최솟값\n손실 약 0.35에서 멈춤", "local minimum\nstops at a loss of about 0.35"), fs=10.5, bold=True)
    nf.text(ax, 72, 11, t("더 낮은 곳\n(전체 최솟값)", "lower ground\n(the overall minimum)"), fs=10.5, bold=True)
    nf.text(ax, 4, 40, t("손실", "loss"), fs=10, color=nf.MUTED, ha="left")
    nf.note(ax, 50, 2, t("가중치가 바뀌는 방향 →", "direction the weights change →"), fs=9.5)


# ---------------------------------------------------------------- section 5

@nf.figure("layer-stack", size=(8, 3.9))
def layer_stack(ax, t):
    y = 25
    spec = [(17, 14, "Affine", t("x @ W + b", "x @ W + b"), nf.INDIGO_SOFT, nf.INDIGO),
            (37, 12, "ReLU", t("음수는 0", "negatives to 0"), nf.INDIGO_SOFT, nf.INDIGO),
            (57, 14, "Affine", t("x @ W + b", "x @ W + b"), nf.INDIGO_SOFT, nf.INDIGO),
            (82, 22, "Softmax\nWithLoss", t("softmax + 교차 엔트로피", "softmax + cross-entropy"), nf.RED_SOFT, nf.RED)]
    b = []
    for x, w, name, note, fc, ec in spec:
        b.append(nf.box(ax, x, y, w, 11, name, fc=fc, ec=ec, bold=True, fs=10.5))
        nf.note(ax, x, 14.5, note, fs=9.5)
    nf.text(ax, 4, y, t("입력", "input"), fs=10.5, bold=True)
    for p, q in zip(b, b[1:]):
        nf.arrow(ax, (p.x + p.w / 2, y + 2.5), (q.x - q.w / 2, y + 2.5), color=nf.INDIGO, gap=0.4, lw=1.8)
        nf.arrow(ax, (q.x - q.w / 2, y - 2.5), (p.x + p.w / 2, y - 2.5), color=nf.AMBER, gap=0.4, lw=1.8)
    nf.arrow(ax, (7.5, y + 2.5), (b[0].x - b[0].w / 2, y + 2.5), color=nf.INDIGO, gap=0.4, lw=1.8)
    nf.arrow(ax, (b[3].x - 3, y + 5.8), (b[3].x - 3, 38.5), color=nf.INDIGO, gap=0, lw=1.8)
    nf.arrow(ax, (b[3].x + 3, 38.5), (b[3].x + 3, y + 5.8), color=nf.AMBER, gap=0, lw=1.8)
    nf.text(ax, b[3].x, 42.2, t("손실", "loss"), fs=10.5, bold=True, color=nf.RED)
    nf.arrow(ax, (6, 5.5), (40, 5.5), t("순전파: 계층마다 forward()", "forward pass: forward() of each layer"),
             color=nf.INDIGO, tc=nf.INDIGO, off=2.3, fs=9.5)
    nf.arrow(ax, (94, 5.5), (60, 5.5), t("역전파: reversed로 backward()", "backward pass: backward() in reversed order"),
             color=nf.AMBER, tc=nf.INK, off=2.3, fs=9.5)


@nf.figure("affine-backward", size=(8, 3.3))
def affine_backward(ax, t):
    a = nf.box(ax, 50, 20, 26, 12, "Affine\nx @ W + b", fs=11, bold=True)
    nf.arrow(ax, (82, 20), a, t("위에서 온 기울기 d", "gradient d from above"), color=nf.AMBER, tc=nf.INK, off=2.6, lw=1.8)
    nf.arrow(ax, a, (18, 20), t("아래로 넘길 기울기\nd @ W.T", "gradient handed down\nd @ W.T"), color=nf.AMBER, tc=nf.INK, off=3.6,
             lw=1.8)
    nf.arrow(ax, a, (50, 34), color=nf.AMBER, lw=1.8)
    nf.text(ax, 50, 37.5, t("가중치 기울기  dW = x.T @ d", "weight gradient  dW = x.T @ d"), fs=11, bold=True)
    nf.arrow(ax, a, (50, 6), color=nf.AMBER, lw=1.8)
    nf.text(ax, 50, 2.6, t("편향 기울기  db = d의 합", "bias gradient  db = sum of d"), fs=11, bold=True)
    nf.note(ax, 82, 12, t("앞으로 갈 때\n기억해 둔 x를 씁니다", "uses the x saved\nin the forward pass"), fs=9.5)


@nf.figure("digit-gradient", size=(8.5, 3.6), kind="plot", panels=("plot", "plot"))
def digit_gradient(axes, t):
    ids = np.arange(10)
    colours = [nf.AMBER if i == 6 else nf.BLUE for i in ids]
    a, b = axes
    a.bar(ids, PROBS, 0.65, color=colours)
    a.set_ylim(0, 0.2)
    a.set_title(t("확률 (정답은 6)", "probabilities (true digit 6)"), fontsize=11)
    a.set_xticks(ids)
    a.text(6, 0.086, "0.08", ha="center", fontsize=10, fontweight="bold")
    nf.style(a, t("클래스", "class"), None)
    b.bar(ids, GRAD, 0.65, color=[nf.RED if g < 0 else nf.BLUE for g in GRAD])
    b.axhline(0, color=nf.INK, lw=0.8)
    b.set_ylim(-1.1, 0.4)
    b.set_title(t("기울기 (확률 − 정답)", "gradient (probability − answer)"), fontsize=11)
    b.set_xticks(ids)
    b.text(6, -1.02, "−0.92", ha="center", fontsize=10, fontweight="bold", color=nf.RED)
    nf.style(b, t("클래스", "class"), None)


@nf.figure("accuracy-curve", size=(7.5, 3.6), kind="plot")
def accuracy_curve(ax, t):
    ep = [1, 5, 10, 20, 30]
    train = [0.769, 0.926, 0.968, 0.982, 0.990]
    test = [0.774, 0.924, 0.956, 0.959, 0.967]
    ax.plot([0] + ep, [0.098] + test, "-o", color=nf.INDIGO, lw=2, ms=6, label=t("테스트 정확도", "test accuracy"))
    ax.plot(ep, train, "--s", color=nf.AMBER, lw=2, ms=6, label=t("학습 정확도", "train accuracy"))
    ax.annotate(t("학습 전 0.098\n(찍는 수준)", "before training: 0.098\n(chance level)"), xy=(0, 0.098), xytext=(3.2, 0.2),
                fontsize=10, arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.annotate("0.967", xy=(30, 0.967), xytext=(30, 0.80), ha="center", fontsize=10.5, fontweight="bold", color=nf.INDIGO,
                arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.legend(frameon=False, loc="center right", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-1, 31.5)
    nf.style(ax, t("에폭", "epoch"), t("정확도", "accuracy"))


# ---------------------------------------------------------------- section 6

def _autograd_layout(ax, t):
    s = {}
    s["x"] = nf.node(ax, 8, 24, f"x\n{XA:g}", r=4.6, fs=10)
    s["pow"] = nf.box(ax, 27, 36, 14, 9, t("거듭제곱\n(** 3)", "power\n(** 3)"), fs=9.5, bold=True)
    s["a"] = nf.node(ax, 47, 36, f"a\n{CUBE:g}", r=4.6, fs=10)
    s["mul"] = nf.box(ax, 27, 12, 14, 9, t("곱셈\n(2 *)", "multiply\n(2 *)"), fs=9.5, bold=True)
    s["b"] = nf.node(ax, 47, 12, f"b\n{TWICE:g}", r=4.6, fs=10)
    s["add"] = nf.box(ax, 68, 24, 12, 9, t("덧셈", "add"), fs=10, bold=True)
    s["y"] = nf.node(ax, 90, 24, f"y\n{CUBE + TWICE:g}", r=5, fs=10, fc=nf.RED)
    return s


@nf.figure("autograd-ledger", size=(8, 3.9))
def autograd_ledger(ax, t):
    s = _autograd_layout(ax, t)
    c = nf.INDIGO
    for p, q in [("x", "pow"), ("x", "mul"), ("pow", "a"), ("mul", "b"), ("a", "add"), ("b", "add"), ("add", "y")]:
        nf.arrow(ax, s[p], s[q], color=c, lw=1.8)
    nf.note(ax, 47, 44.8, t("a를 만든 것:\n거듭제곱", "made by:\npower"), fs=9)
    nf.note(ax, 47, 4.0, t("b를 만든 것: 곱셈", "made by: multiply"), fs=9)
    nf.note(ax, 90, 14.5, t("y를 만든 것:\n덧셈", "made by:\nadd"), fs=9)
    nf.text(ax, 8, 12, "y = x ** 3\n+ 2 * x", fs=10, color=nf.INDIGO)


@nf.figure("autograd-backward", size=(8, 3.9))
def autograd_backward(ax, t):
    s = _autograd_layout(ax, t)
    c = nf.AMBER
    for p, q, lab in [("y", "add", "1"), ("add", "a", "1"), ("add", "b", "1"), ("a", "pow", "1"),
                      ("b", "mul", "1"), ("pow", "x", f"{G_CUBE:g}"), ("mul", "x", f"{G_TWICE:g}")]:
        nf.arrow(ax, s[p], s[q], lab, color=c, tc=nf.INK, fs=10.5, off=2.3, lw=1.8)
    nf.note(ax, 27, 42.8, t("국소 기울기 3x² = 12", "local slope 3x² = 12"), fs=9.5)
    nf.note(ax, 27, 4.8, t("국소 기울기 2", "local slope 2"), fs=9.5)
    nf.text(ax, 9, 11, t("dx =\n12 + 2 = 14", "dx =\n12 + 2 = 14"), fs=10.5, bold=True)
    nf.text(ax, 78, 8, t("x가 두 길로 쓰였으니\n두 기울기를 더합니다", "x was used on two paths,\nso the two gradients add"), fs=10, color=nf.MUTED)


@nf.figure("grad-clearing", size=(8, 3.5))
def grad_clearing(ax, t):
    rows = [(34, t("지우지 않으면", "Without clearing"), nf.RED, nf.RED_SOFT, "W.grad = g1", "W.grad = g1 + g2",
             t("이전 기울기가 섞임", "old gradient mixed in"), None),
            (13, t("매 걸음 지우면", "Clearing every step"), nf.GREEN, nf.GREEN_SOFT, "W.grad = g1", "W.grad = g2",
             t("깨끗한 새 기울기", "a clean new gradient"), "W.grad = None")]
    for y, title, ec, fc, first, second, remark, clear in rows:
        nf.text(ax, 2, y + 8, title, bold=True, ha="left", fs=10.5)
        a = nf.box(ax, 20, y, 30, 8, t("걸음 1: ", "step 1: ") + first, fs=10)
        b = nf.box(ax, 78, y, 36, 8, t("걸음 2: ", "step 2: ") + second, fc=fc, ec=ec, fs=10, bold=True)
        nf.arrow(ax, a, b, clear or t("그대로 둠", "left as it is"), color=nf.MUTED if not clear else nf.GREEN,
                 tc=nf.INK, fs=10, off=2.6, lw=1.6)
        nf.note(ax, 78, y - 7, remark, fs=9.5, color=ec)


@nf.figure("newton-steps", size=(7, 3.6), kind="plot")
def newton_steps(ax, t):
    f = lambda v: v ** 4 - 2 * v ** 2                              # noqa: E731
    xs = np.linspace(0.6, 2.1, 200)
    ax.plot(xs, f(xs), color=nf.INDIGO, lw=2)
    pts = [2.0]
    for _ in range(5):
        v = pts[-1]
        pts.append(v - (4 * v ** 3 - 4 * v) / (12 * v ** 2 - 4))
    ax.plot(pts, [f(v) for v in pts], "o", color=nf.AMBER, ms=8, mec=nf.INK, zorder=4)
    ax.plot([pts[-1]], [f(pts[-1])], "o", color=nf.GREEN, ms=9, mec=nf.INK, zorder=5)
    where = [((1.93, 8.0), "right", False), ((1.5, 5.0), "right", True), ((1.07, 2.9), "right", True)]
    for k, (pos, ha, arrow) in enumerate(where):
        ax.annotate(t(f"걸음 {k}: x = {pts[k]:.6f}", f"step {k}: x = {pts[k]:.6f}"), xy=(pts[k], f(pts[k])), xytext=pos,
                    fontsize=10, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9) if arrow else None)
    ax.annotate(t("걸음 5: x = 1.000001\n최솟값 x = 1", "step 5: x = 1.000001\nminimum at x = 1"),
                xy=(pts[-1], f(pts[-1])), xytext=(0.64, -2.0), fontsize=10, ha="left", va="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=nf.MUTED, lw=0.9))
    ax.set_xlim(0.6, 2.2)
    ax.set_ylim(-3.0, 9)
    nf.style(ax, "x", "f(x) = x⁴ − 2x²")


# ---------------------------------------------------------------- the story box

@nf.figure("story-one-road", size=(8.5, 4.3))
def story_one_road(ax, t):
    srcs = [t("제어 공학 (1960년대 초)\n켈리·브라이슨·드레이퍼스: 로켓·비행기의 경로",
              "Control engineering (early 1960s)\nKelley, Bryson, Dreyfus: rocket and aircraft paths"),
            t("긴 계산의 미분 (1970)\n리나인마: 석사 학위 논문", "Derivative of a long calculation (1970)\nLinnainmaa: master's thesis"),
            t("워보스 (1974 박사 논문)\n1982년에 신경망에 적용", "Werbos (1974 PhD thesis)\napplied to neural networks in 1982"),
            t("파커 (1985)\n기술 보고서", "Parker (1985)\ntechnical report")]
    left = [nf.box(ax, 25, y, 46, 8.6, s, fc=nf.WHITE, fs=9.5) for y, s in zip((41, 30.5, 20, 9.5), srcs)]
    centre = nf.box(ax, 64, 25, 20, 17, t("같은 방법:\n연쇄 법칙을\n뒤에서부터", "the same method:\nthe chain rule,\nfrom the back"),
                    fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    for b in left:
        nf.arrow(ax, (b.x + b.w / 2 + 0.6, b.y), (centre.x - centre.w / 2 - 0.8, 25 + (b.y - 25) * 0.3), color=nf.MUTED, lw=1.3,
                 gap=0)
    right = nf.box(ax, 90, 25, 17, 21, t("1986\n《네이처》\n럼멜하트·\n힌턴·\n윌리엄스", "1986\nNature\nRumelhart,\nHinton,\nWilliams"),
                   fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, centre, right, color=nf.GREEN, lw=1.8)
    nf.note(ax, 25, 47, t("서로 다른 곳에서 출발", "different starting points"), fs=10)
    nf.note(ax, 64, 47, t("다 같은 길", "one road"), fs=10)
    nf.note(ax, 90, 47, t("널리 퍼짐", "spread widely"), fs=10)

nf.run(__file__)
