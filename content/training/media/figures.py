# Concept pictures for the notes of "Optimizers and initialization".
#   python3 content/training/media/figures.py              draw every picture (Korean and English)
#   python3 content/training/media/figures.py zigzag       draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (optimizers.out, init.out) or are computed here.
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# One colour per optimizer, the same in every picture of the chapter.
C_SGD, C_MOM, C_ADAGRAD, C_ADAM, C_ADAMW = nf.INDIGO, nf.BLUE, nf.GREEN, nf.AMBER, nf.INDIGO

# the SGD walk of the notes (optimizers.out): start (-7, 2), learning rate 0.95
SGD_PATH = [(-7.0, 2.0), (-6.335, -1.800), (-5.733, 1.620), (-5.189, -1.458)]

# layer 1, 4, 7, 10 (init.out)
LAYERS = [1, 4, 7, 10]
FWD_TANH = {"0.01": [9.87e-2, 9.76e-5, 1.04e-7, 1.05e-10], "1.0": [0.959, 0.957, 0.958, 0.958],
            "Xavier": [0.630, 0.353, 0.269, 0.227], "He": [0.719, 0.577, 0.552, 0.553]}
FWD_RELU = {"0.01": [5.80e-2, 2.26e-5, 7.49e-9, 4.11e-12], "1.0": [5.80, 2.11e3, 7.07e5, 2.42e8],
            "Xavier": [0.585, 0.180, 0.0478, 0.0172], "He": [0.825, 0.958, 1.40, 1.41]}
GRAD_TANH = {"0.01": [8.26e-11, 7.19e-8, 7.37e-5, 9.05e-2], "1.0": [4.65e3, 3.85e2, 2.99e1, 2.31],
             "Xavier": [0.212, 0.412, 0.581, 0.861]}
INIT_COLOR = {"0.01": nf.RED, "1.0": nf.AMBER, "Xavier": nf.BLUE, "He": nf.GREEN}


def init_label(t, key):
    return {"0.01": t("표준편차 0.01", "std 0.01"), "1.0": t("표준편차 1.0", "std 1.0"),
            "Xavier": "Xavier 1/√n", "He": "He √(2/n)"}[key]


# ---------------------------------------------------------------- section 0

@nf.figure("three-choices", size=(8, 3.2))
def three_choices(ax, t):
    nf.cloud(ax, 50, 16, w=98, h=34, fc=nf.GRAY_SOFT)
    p = nf.person(ax, 9, 8, s=14, color=nf.INDIGO)
    nf.note(ax, 9, 3.5, t("안개 속의 등산객", "hiker in the fog"), fs=9)
    g = nf.box(ax, 36, 26, 30, 8, t("방향: 기울기가 알려 줌", "direction: the gradient tells"), fc=nf.GREEN_SOFT,
               ec=nf.GREEN, fs=10)
    nf.arrow(ax, p, g, color=nf.GREEN)
    ch = [nf.box(ax, 78, y, 36, 7, s, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10) for y, s in
          [(25, t("보폭은 얼마로?", "how big a step?")), (16, t("어디서 출발?", "where to start?")),
           (7, t("가파른 곳 · 완만한 곳은?", "steep or gentle ground?"))]]
    nf.line(ax, (57, 7), (57, 25), color=nf.AMBER, lw=1.5)
    nf.arrow(ax, (16, 13), (56, 13), color=nf.AMBER, dashed=True, lw=1.4, gap=0)
    nf.note(ax, 78, 30.2, t("우리가 정해야 하는 것", "what we must still decide"), color=nf.INK, fs=9.5)


# ---------------------------------------------------------------- section 1

@nf.figure("zigzag", size=(8, 3.6), kind="plot")
def zigzag(ax, t):
    xs, ys = np.meshgrid(np.linspace(-8, 1, 200), np.linspace(-2.6, 2.6, 200))
    ax.contour(xs, ys, xs ** 2 / 20 + ys ** 2, levels=[0.5, 1, 2, 4, 6], colors=nf.LINE, linewidths=1)
    px, py = zip(*SGD_PATH)
    ax.plot(px, py, "-o", color=C_SGD, lw=2, ms=6)
    for k, (x, y) in enumerate(SGD_PATH):
        ax.annotate(t("출발", "start") if k == 0 else str(k), (x, y), textcoords="offset points",
                    xytext=(0, 9) if y > 0 else (0, -15), ha="center", fontsize=10, color=nf.INK)
    ax.plot([0], [0], marker="*", ms=14, color=nf.AMBER, ls="none")
    ax.annotate(t("골짜기 바닥", "valley floor"), (0, 0), textcoords="offset points", xytext=(-8, 12), ha="center",
                fontsize=10, color=nf.MUTED)
    ax.set_xlim(-8, 1.2)
    ax.set_ylim(-2.7, 2.9)
    nf.style(ax, t("x (완만한 방향)", "x (gentle direction)"), t("y (가파른 방향)", "y (steep direction)"))


@nf.figure("step-size", size=(8, 3.4), kind="plot")
def step_size(ax, t):
    steps = np.arange(0, 9)
    for eta, colour, label in [(0.05, nf.BLUE, t("너무 작은 보폭 0.05", "too small, 0.05")),
                               (0.45, nf.GREEN, t("알맞은 보폭 0.45", "about right, 0.45")),
                               (1.05, nf.RED, t("너무 큰 보폭 1.05", "too big, 1.05"))]:
        w = [1.0]
        for _ in steps[1:]:
            w.append(w[-1] - eta * 2 * w[-1])           # gradient of w² is 2w
        ax.plot(steps, w, "-o", ms=4, lw=2, color=colour, label=label)
    ax.axhline(0, color=nf.MUTED, lw=1)
    ax.set_ylim(-3.1, 2.3)
    ax.legend(frameon=False, loc="lower left", fontsize=10, ncol=1)
    nf.style(ax, t("걸음 수", "steps"), t("위치 w (0이 바닥)", "position w (0 is the floor)"))


# ---------------------------------------------------------------- section 2

@nf.figure("velocity", size=(8, 3.3), kind="plot", panels=("plot", "plot"))
def velocity(axes, t):
    sets = [(t("같은 방향으로 계속 (g = 1)", "pushed the same way (g = 1)"), [-0.1, -0.19, -0.271], nf.GREEN),
            (t("번갈아 (g = +1, −1, +1)", "pushed back and forth (g = +1, −1, +1)"), [-0.1, 0.01, -0.091], nf.RED)]
    for ax, (title, vals, colour) in zip(axes, sets):
        ax.bar([1, 2, 3], vals, color=colour, width=0.6)
        for k, v in enumerate(vals):
            ax.text(k + 1, v + (-0.03 if v < 0 else 0.015), f"{v:g}", ha="center", va="top" if v < 0 else "bottom",
                    fontsize=10)
        ax.axhline(0, color=nf.MUTED, lw=1)
        ax.set_ylim(-0.34, 0.1)
        ax.set_xticks([1, 2, 3])
        nf.style(ax, t("걸음", "step"), t("속도 v", "velocity v"), title=title)
        ax.title.set_fontsize(10)


# ---------------------------------------------------------------- section 3

@nf.figure("adagrad-step", size=(8, 2.8))
def adagrad_step(ax, t):
    heads = [(14, t("기울기 g", "gradient g")), (40, t("h = g²", "h = g²")), (66, t("g ÷ √h", "g ÷ √h")),
             (90, t("걸음", "step"))]
    for x, s in heads:
        nf.note(ax, x, 31.5, s, color=nf.INK, fs=10)
    rows = [(22, "x", "0.7", "0.49", "0.7 ÷ 0.7 = 1", nf.BLUE), (9, "y", "4", "16", "4 ÷ 4 = 1", nf.RED)]
    for y, name, g, h, ratio, col in rows:
        a = nf.box(ax, 14, y, 18, 9, f"{name}: {g}", fc=nf.WHITE, ec=col)
        b = nf.box(ax, 40, y, 18, 9, h, fc=nf.WHITE, ec=col)
        c = nf.box(ax, 66, y, 24, 9, ratio, fc=nf.WHITE, ec=col, fs=10)
        d = nf.box(ax, 90, y, 16, 9, t("학습률 × 1", "lr × 1"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
        nf.arrow(ax, a, b)
        nf.arrow(ax, b, c)
        nf.arrow(ax, c, d)
    nf.note(ax, 50, 2.0, t("기울기는 5배 넘게 달라도 보폭은 같습니다", "the gradients differ more than 5 times, the steps are equal"))


@nf.figure("bias-correction", size=(8, 2.8))
def bias_correction(ax, t):
    for x, s in [(14, t("처음 값", "first value")), (44, t("0에서 시작해서 작음", "small: it started at 0")),
                 (79, t("편향 보정", "bias correction"))]:
        nf.note(ax, x, 31.5, s, color=nf.INK, fs=10)
    rows = [(21, "m1", "0.1 × 2 = 0.2", "0.2 ÷ (1 − 0.9)", "2", nf.BLUE),
            (8, "v1", "0.001 × 4 = 0.004", "0.004 ÷ (1 − 0.999)", "4", nf.RED)]
    for y, name, small, calc, res, col in rows:
        a = nf.box(ax, 6, y, 9, 8, name, fc=nf.WHITE, ec=col, bold=True)
        b = nf.box(ax, 32, y, 32, 8, small, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
        c = nf.box(ax, 70, y, 30, 8, calc, fc=nf.WHITE, ec=col, fs=10)
        d = nf.box(ax, 93, y, 8, 8, res, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
        nf.arrow(ax, a, b)
        nf.arrow(ax, b, c)
        nf.arrow(ax, c, d)
    nf.note(ax, 50, 1.2, t("첫 걸음: 학습률 × 2 ÷ √4 = 학습률 × 1", "first step: learning rate × 2 ÷ √4 = learning rate × 1"),
            color=nf.INK)


@nf.figure("optimizer-results", size=(8, 3.1), kind="plot")
def optimizer_results(ax, t):
    names = ["SGD", t("모멘텀", "Momentum"), "AdaGrad", "Adam"]
    vals = [0.0133, 0.0479, 0.0007, 0.1022]
    cols = [C_SGD, C_MOM, C_ADAGRAD, C_ADAM]
    ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for k, v in enumerate(vals[::-1]):
        ax.text(v * 1.15, k, f"{v:g}", va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(4e-4, 0.6)
    nf.style(ax, t("30걸음 뒤 높이 f (작을수록 바닥에 가까움)", "height f after 30 steps (smaller is nearer the floor)"))


# ---------------------------------------------------------------- section 4

@nf.figure("weight-decay", size=(8, 3.3), kind="plot")
def weight_decay(ax, t):
    k = np.arange(0, 6)
    ax.plot(k, [1.0] * 6, "-o", color=C_ADAM, lw=2, ms=5, label=t("Adam: 기울기 0이면 그대로", "Adam: stays put at gradient 0"))
    w = 0.95 ** k
    ax.plot(k, w, "-o", color=C_ADAMW, lw=2, ms=5, label=t("AdamW: 매번 0.95배", "AdamW: ×0.95 each step"))
    for i in (1, 2, 3, 5):
        ax.text(i, w[i] - 0.035, f"{w[i]:.4f}", ha="center", va="top", fontsize=9.5)
    ax.set_ylim(0.68, 1.06)
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    nf.style(ax, t("걸음", "step"), t("가중치", "weight"))


# ---------------------------------------------------------------- section 5

@nf.figure("lr-schedule", size=(8, 3.6), kind="plot")
def lr_schedule(ax, t):
    total, warm, peak = 1000, 100, 0.001
    s = np.arange(0, total + 1)
    lr = np.where(s < warm, peak * s / warm, peak * 0.5 * (1 + np.cos(np.pi * (s - warm) / (total - warm))))
    ax.plot(s, lr * 1000, color=nf.INDIGO, lw=2.2)
    ax.axvspan(0, warm, color=nf.AMBER_SOFT, zorder=0)
    ax.text(30, 1.13, t("워밍업", "warm-up"), ha="center", fontsize=10, color=nf.INK)
    for step, v in [(0, 0.0), (50, 0.5), (100, 1.0), (325, 0.854), (550, 0.5), (775, 0.146), (1000, 0.0)]:
        ax.plot([step], [v], "o", color=nf.RED if step == 550 else nf.INDIGO, ms=6, zorder=4)
        if step == 0:
            ax.text(-12, 0.0, "0", ha="right", va="center", fontsize=9.5, color=nf.MUTED)
        elif step == 50:
            ax.text(38, 0.5, "50", ha="right", va="center", fontsize=9.5, color=nf.MUTED)
        else:
            ax.text(step, v + 0.09, str(step), ha="center", fontsize=9.5, color=nf.MUTED)
    ax.text(585, 0.5, t("진행도 0.5: 최고값의 절반", "progress 0.5: half the peak"), fontsize=10, color=nf.RED, va="center")
    ax.set_ylim(-0.05, 1.2)
    ax.set_xlim(-45, 1030)
    nf.style(ax, t("걸음", "step"), t("학습률 (× 0.001)", "learning rate (× 0.001)"))


# ---------------------------------------------------------------- section 6

@nf.figure("telephone", size=(8, 2.9))
def telephone(ax, t):
    rows = [(26, 0.5, "0.000977", nf.RED_SOFT, nf.RED, t("사람마다 소리 ×0.5", "each person ×0.5")),
            (15, 1.0, "1", nf.GREEN_SOFT, nf.GREEN, t("사람마다 ×1.0", "each person ×1.0")),
            (4, 2.0, "1024", nf.RED_SOFT, nf.RED, t("사람마다 ×2.0", "each person ×2.0"))]
    nf.note(ax, 9, 31.2, t("시작 소리 1", "start: 1"), color=nf.INK, fs=10)
    nf.note(ax, 90, 31.2, t("열 번 뒤", "after ten"), color=nf.INK, fs=10)
    for y, f, res, fc, ec, lab in rows:
        nf.text(ax, 9, y, "1", bold=True)
        prev = None
        for k in range(10):
            r = 1.8 if f == 1.0 else (2.6 - 1.6 * k / 9 if f < 1 else 1.0 + 1.6 * k / 9)      # a sketch: the dot shrinks or grows
            n = nf.node(ax, 22 + k * 5.6, y, r=r, fc=ec if f != 1.0 else nf.GREEN)
            if prev:
                nf.line(ax, prev, n, color=nf.MUTED, lw=1)
            prev = n
        nf.box(ax, 90, y, 16, 7, res, fc=fc, ec=ec, bold=True, fs=11)
        nf.note(ax, 47, y + 5.2, lab, color=nf.INK, fs=9.5)


@nf.figure("signal-by-layer", size=(8.4, 3.8), kind="plot", panels=("plot", "plot"))
def signal_by_layer(axes, t):
    for ax, data, title in zip(axes, [FWD_TANH, FWD_RELU], ["tanh", "ReLU"]):
        for key, vals in data.items():
            ax.plot(LAYERS, vals, "-o", ms=4, lw=2, color=INIT_COLOR[key], label=init_label(t, key))
        ax.axhline(1, color=nf.MUTED, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1e9)
        ax.set_xticks(LAYERS)
        nf.style(ax, t("층", "layer"), t("출력의 표준편차", "std of the outputs") if title == "tanh" else None,
                 title=title)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[0].text(5.5, 30, t("이상: 1 (점선)", "ideal: 1 (dashed)"), fontsize=9.5, color=nf.MUTED, ha="center", va="bottom")


@nf.figure("tanh-saturation", size=(8, 3.3), kind="plot", panels=("plot", "canvas"), widths=[1.2, 1])
def tanh_saturation(axes, t):
    ax, cv = axes
    x = np.linspace(-4, 4, 300)
    ax.plot(x, np.tanh(x), color=nf.INDIGO, lw=2.2)
    ax.axhspan(0.99, 1.1, color=nf.RED_SOFT)
    ax.axhspan(-1.1, -0.99, color=nf.RED_SOFT)
    ax.set_ylim(-1.1, 1.1)
    ax.text(-2.3, 0.62, t("±0.99 넘으면\n거의 평평", "past ±0.99\nnearly flat"), fontsize=9.5, ha="center", va="top", color=nf.RED)
    nf.style(ax, t("들어오는 값", "input"), t("tanh 출력", "tanh output"))
    h = nf.height(cv)
    nf.text(cv, 50, h - 8, t("표준편차 1.0, tanh", "std 1.0, tanh"), bold=True, fs=10.5)
    vals = [["" for _ in range(10)] for _ in range(10)]
    colors = {(i, j): (nf.RED_SOFT if i * 10 + j < 78 else nf.GRAY_SOFT) for i in range(10) for j in range(10)}
    nf.grid(cv, 17.5, h - 14, vals, cell=6.5, colors=colors)
    nf.note(cv, 50, 3, t("단위 100개 중 78개 포화 (붉은 칸)", "78 of 100 units saturated (red)"), color=nf.INK, fs=9)


@nf.figure("same-weights", size=(8, 2.9))
def same_weights(ax, t):
    nf.text(ax, 13, 30, t("모두 0.5로 시작", "all start at 0.5"), bold=True, fs=10.5)
    ins = [nf.node(ax, 8, y, f"x{i + 1}", r=3.6, fc=nf.INDIGO, fs=10) for i, y in enumerate([20, 8])]
    hid = [nf.node(ax, 30, y, f"h{i + 1}", r=3.6, fc=nf.AMBER, tc=nf.INK, fs=10) for i, y in enumerate([23, 14, 5])]
    for a in ins:
        for b in hid:
            nf.line(ax, a, b, color=nf.MUTED, lw=1.2)
    nf.text(ax, 54, 30, t("500걸음 뒤 W1 (열 = 은닉 단위)", "W1 after 500 steps (column = hidden unit)"), bold=True, fs=10)
    nf.grid(ax, 39, 26, [["2.033"] * 3] * 2, cell=10, cell_h=7, fs=10, colors=lambda i, j, v: nf.AMBER_SOFT,
            cols=["h1", "h2", "h3"])
    nf.text(ax, 58, 8.5, t("세 열이 똑같아서 세 단위가 하는 일도 같습니다", "equal columns: the three units do the same"),
            fs=9.5, color=nf.RED)
    nf.box(ax, 87, 18, 22, 7, "[0.5 0.66 0.66 0.66]", fs=9, fc=nf.RED_SOFT, ec=nf.RED)
    nf.note(ax, 87, 24.5, t("XOR 답", "XOR answers"), color=nf.INK, fs=9.5)


# ---------------------------------------------------------------- section 7

@nf.figure("gradient-by-layer", size=(8, 3.6), kind="plot")
def gradient_by_layer(ax, t):
    for key, vals in GRAD_TANH.items():
        ax.plot(LAYERS, vals, "-o", ms=5, lw=2, color=INIT_COLOR[key], label=init_label(t, key))
    ax.set_yscale("log")
    ax.set_xticks(LAYERS)
    ax.set_ylim(1e-14, 1e6)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.annotate(t("맨 앞 층: 8.26e−11 (소실)", "first layer: 8.26e−11 (vanishing)"), (1, 8.26e-11), xytext=(1.2, 3e-14),
                fontsize=9.5, color=nf.RED, arrowprops=dict(arrowstyle="-", color=nf.RED))
    ax.annotate(t("맨 앞 층: 4,650 (폭주)", "first layer: 4,650 (exploding)"), (1, 4.65e3), xytext=(1.2, 1e5),
                fontsize=9.5, color=nf.RED, arrowprops=dict(arrowstyle="-", color=nf.RED))
    nf.style(ax, t("층 (기울기는 오른쪽 끝에서 왼쪽으로 갑니다)", "layer (the gradient travels from the right end to the left)"),
             t("도착한 기울기의 표준편차", "std of the gradient that arrives"))


# ---------------------------------------------------------------- section 8

@nf.figure("many-counters", size=(8, 2.7))
def many_counters(ax, t):
    nf.text(ax, 22, 28.5, t("창구 한 개", "one counter"), bold=True)
    for k in range(5):
        nf.node(ax, 6 + k * 3.6, 14, r=1.3, fc=nf.AMBER)
    c = nf.box(ax, 32, 14, 12, 9, t("창구", "counter"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=10)
    nf.arrow(ax, (22, 14), c, color=nf.MUTED, gap=0)
    nf.note(ax, 22, 5, t("계산이 줄을 서서 하나씩", "calculations queue up, one by one"), fs=9.5)
    nf.text(ax, 71, 28.5, t("창구 수천 개 (GPU)", "thousands of counters (GPU)"), bold=True)
    nf.grid(ax, 46, 24, [["" for _ in range(12)] for _ in range(4)], cell=4.1, colors=lambda i, j, v: nf.GREEN_SOFT)
    nf.note(ax, 71, 5, t("계산을 나눠 동시에", "shared out, done at the same time"), fs=9.5)


@nf.figure("float-rounding", size=(8, 3.0))
def float_rounding(ax, t):
    unit = 6.0                                   # 0.0001 is drawn 6 units wide, so 0.001 is 60 units
    x0 = 22
    nf.text(ax, 8, 24, "float16", bold=True, fs=10.5)
    nf.line(ax, (x0 - 6, 24), (x0 + 10 * unit + 6, 24), color=nf.MUTED)
    for x, s in [(x0, "1.0"), (x0 + 10 * unit, "1.001")]:
        nf.line(ax, (x, 21.5), (x, 26.5), color=nf.INK, lw=2)
        nf.text(ax, x, 17.5, s, fs=10.5)
    nf.node(ax, x0 + unit, 24, r=1.2, fc=nf.PAPER, ec=nf.AMBER, lw=1.8)
    nf.text(ax, x0 + unit + 3, 31.5, t("1.0 + 0.0001: 두 눈금 사이", "1.0 + 0.0001: between two ticks"), fs=10,
            color=nf.AMBER, ha="left", bold=True)
    nf.arrow(ax, (x0 + unit - 1.4, 26.0), (x0 + 0.8, 26.0), color=nf.RED, lw=1.6, gap=0, rad=-0.5)
    nf.text(ax, x0 + unit + 3, 19.5, t("가까운 눈금 1.0으로 반올림: 갱신이 사라짐", "rounded to the nearer tick, 1.0: the update is lost"),
            fs=10, color=nf.RED, ha="left")
    nf.text(ax, 8, 5.5, "float32", bold=True, fs=10.5)
    nf.box(ax, 45, 5.5, 38, 6.5, "1.0 + 0.0001 = 1.0001", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8, 2.7))
def story_timeline(ax, t):
    nf.line(ax, (6, 17), (94, 17), color=nf.MUTED, lw=2)
    events = [(1847, t("코시: 방정식의 제곱합을 줄이려\n기울기의 반대로 걷는다", "Cauchy: walk against the slope\nto shrink the sum of squares"), nf.INDIGO),
              (1907, t("아다마르:\n비슷한 제안", "Hadamard:\na similar proposal"), nf.BLUE),
              (1944, t("커리:\n수렴 연구", "Curry: studied\nconvergence"), nf.GREEN)]
    for year, label, col in events:
        x = 16 + (year - 1847) / (1944 - 1847) * 68
        nf.node(ax, x, 17, r=1.8, fc=col)
        nf.text(ax, x, 23, str(year), bold=True, fs=11)
        nf.note(ax, x, 8, label, color=nf.INK, fs=9.5)


nf.run(__file__)
