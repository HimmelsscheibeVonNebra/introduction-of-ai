# Concept pictures for the notes of "Derivatives and gradient descent".
#   python3 content/calculus/media/figures.py              draw every picture (Korean and English)
#   python3 content/calculus/media/figures.py rise-run     draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (slope_and_derivative.out, gradient_descent.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402


def f(x):                      # the valley used all through the chapter
    return (x - 3) ** 2 + 1


def df(x):
    return 2 * (x - 3)


def bowl(x, y):                # f(x, y) = x^2 + 10 y^2
    return x ** 2 + 10 * y ** 2


def descend(x0, lr, n):
    xs = [x0]
    for _ in range(n):
        xs.append(xs[-1] - lr * df(xs[-1]))
    return xs


def bowl_path(lr, n):
    p = np.array([4.0, 1.5])
    path = [p.copy()]
    for _ in range(n):
        p = p - lr * np.array([2 * p[0], 20 * p[1]])
        path.append(p.copy())
    return np.array(path)


# ---------------------------------------------------------------- story

@nf.figure("story-chase", size=(8, 3.6))
def story_chase(ax, t):
    # Achilles runs twice as fast as the tortoise, which starts 1 ahead (numbers from the story text)
    x0, scale = 17, 27.0
    X = lambda p: x0 + p * scale
    rows = [(0, 1.0), (1.0, 1.5), (1.5, 1.75), (1.75, 1.875)]
    ys = [30, 21, 12, 3.5]
    nf.text(ax, X(1.0), 41, t("출발점에서의 거리", "distance from the start"), fs=9.5, color=nf.MUTED)
    ax.plot([X(2), X(2)], [1, 36], color=nf.GREEN, lw=1.5, linestyle="--", zorder=1)
    nf.text(ax, X(2), 41, "2", color=nf.GREEN, bold=True)
    for k, ((a, tt), y) in enumerate(zip(rows, ys)):
        ax.plot([X(0), X(2.1)], [y, y], color=nf.LINE, lw=1.5, zorder=1)
        nf.badge(ax, 4, y, k + 1)
        nf.node(ax, X(a), y, "A", r=2.3, fc=nf.INDIGO, fs=9.5)
        nf.node(ax, X(tt), y, "T", r=2.3, fc=nf.AMBER, tc=nf.INK, fs=9.5)
        gap = tt - a
        label = {0: "1", 1: "1/2", 2: "1/4", 3: "1/8"}[k]
        ax.plot([X(a), X(tt)], [y + 3.8, y + 3.8], color=nf.RED, lw=1.6, zorder=3)
        for e in (a, tt):
            ax.plot([X(e), X(e)], [y + 2.6, y + 5.0], color=nf.RED, lw=1.6, zorder=3)
        nf.text(ax, X((a + tt) / 2) + (1.5 if k == 3 else 0), y + 7.2, label, fs=9.5, color=nf.RED, bold=True)
    nf.node(ax, 83, 30, "A", r=2.3, fc=nf.INDIGO, fs=9.5)
    nf.text(ax, 92, 30, t("아킬레우스", "Achilles"), fs=9.5, ha="center")
    nf.node(ax, 83, 24.5, "T", r=2.3, fc=nf.AMBER, tc=nf.INK, fs=9.5)
    nf.text(ax, 92, 24.5, t("거북이", "tortoise"), fs=9.5, ha="center")
    nf.note(ax, 88, 14, t("빨간 괄호 =\n거북이와의 거리", "red bracket =\ngap to the tortoise"), fs=9)


# ---------------------------------------------------------------- section 0

@nf.figure("fog-hill", size=(8, 3.6))
def fog_hill(ax, t):
    xs = np.linspace(4, 96, 200)
    ys = 8 + 26 * (1 - np.clip((xs - 4) / 70, 0, 1)) ** 2
    ax.fill_between(xs, 0, ys, color=nf.GRAY_SOFT, zorder=0)
    ax.plot(xs, ys, color=nf.INDIGO, lw=2.4, zorder=1)
    pts = [(14, 0), (34, 0), (54, 0), (74, 0)]
    prev = None
    for k, (px, _) in enumerate(pts):
        py = 8 + 26 * (1 - np.clip((px - 4) / 70, 0, 1)) ** 2
        slope = -52 / 70 * (1 - (px - 4) / 70)
        dx = 6
        ax.plot([px - dx, px + dx], [py - slope * dx, py + slope * dx], color=nf.AMBER, lw=3, zorder=2)
        nf.node(ax, px, py, r=1.6, fc=nf.RED)
        nf.badge(ax, px, py + 7.5, k + 1)
        if k < 3:
            qx = pts[k + 1][0]
            qy = 8 + 26 * (1 - np.clip((qx - 4) / 70, 0, 1)) ** 2
            nf.arrow(ax, (px + 3, py - 1.6 + 3.5), (qx - 3, qy + 5.5), color=nf.GREEN, lw=1.6, rad=-0.15)
    nf.text(ax, 66, 40.5, t("1. 발밑의 기울기를 느낀다\n2. 내려가는 쪽으로 한 걸음\n3. 다시 느끼고 또 한 걸음",
                           "1. feel the slope under your feet\n2. one step downhill\n3. feel again, step again"),
            ha="left", fs=10.5)
    nf.note(ax, 50, 3, t("빨간 점 = 서 있는 곳, 주황 선 = 발밑의 기울기. 개념을 보여 주는 스케치입니다.",
                         "red dot = where you stand, orange line = the slope underfoot. A sketch of the idea."), fs=9.5)


@nf.figure("training-loop", size=(8.5, 3.4))
def training_loop(ax, t):
    a = nf.box(ax, 14, 18, 21, 11, t("모델의\n숫자들", "the model's\nnumbers"), fc=nf.WHITE)
    b = nf.box(ax, 41, 18, 21, 11, t("손실\n(얼마나 틀렸나)", "loss\n(how wrong)"), fc=nf.RED_SOFT, ec=nf.RED)
    c = nf.box(ax, 68, 18, 21, 11, t("미분\n(어느 쪽이 내리막)", "derivative\n(which way is down)"),
               fc=nf.AMBER_SOFT, ec=nf.AMBER)
    d = nf.box(ax, 90, 18, 15, 11, t("조금\n고친다", "nudge\nthem"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, a, b, color=nf.INK)
    nf.arrow(ax, b, c, color=nf.INK)
    nf.arrow(ax, c, d, color=nf.INK)
    nf.arrow(ax, d.T, a.T, color=nf.GREEN, rad=0.3, lw=2)
    nf.text(ax, 52, 28.5, t("되풀이 = 경사하강법", "repeat = gradient descent"), color=nf.GREEN, bold=True, fs=10.5)
    nf.note(ax, 50, 5, t("손실을 줄이는 쪽으로 조금씩 고치기를 되풀이합니다. 개념을 보여 주는 스케치입니다.",
                         "Keep nudging in the direction that lowers the loss. A sketch of the idea."))


# ---------------------------------------------------------------- section 1

@nf.figure("function-machine", size=(8, 2.9))
def function_machine(ax, t):
    nf.text(ax, 12, 28.5, t("입력 x", "input x"), fs=10, color=nf.MUTED)
    x = nf.node(ax, 12, 17, "0", r=5, fc=nf.WHITE, tc=nf.INK, ec=nf.INDIGO)
    m = nf.box(ax, 50, 17, 40, 15, "(x − 3)² + 1", fc=nf.INDIGO_SOFT, bold=True, fs=12.5)
    nf.text(ax, 50, 28.5, t("함수 f: 규칙대로 계산", "function f: calculate by the rule"), fs=10, color=nf.MUTED)
    nf.text(ax, 88, 28.5, t("출력 f(x)", "output f(x)"), fs=10, color=nf.MUTED)
    y = nf.node(ax, 88, 17, "10", r=5, fc=nf.GREEN)
    nf.arrow(ax, x, m, lw=2)
    nf.arrow(ax, m, y, lw=2)
    nf.note(ax, 50, 3.5, t("(0 − 3)² + 1 = 9 + 1 = 10", "(0 − 3)² + 1 = 9 + 1 = 10"), fs=10.5)


@nf.figure("valley-points", size=(7.5, 3.6), kind="plot")
def valley_points(ax, t):
    xs = np.linspace(-0.3, 6.3, 200)
    ax.plot(xs, f(xs), color=nf.INDIGO, lw=2.2)
    px = np.arange(7)
    ax.scatter(px, f(px), color=nf.INDIGO, zorder=3, s=36)
    ax.scatter([3], [1], color=nf.AMBER, zorder=4, s=90, edgecolor=nf.INK)
    for x in px:
        if x != 3:
            ax.annotate(f"{int(f(x))}", (x, f(x)), textcoords="offset points", xytext=(10 if x > 3 else -10, -10),
                        ha="left" if x > 3 else "right", fontsize=10, color=nf.MUTED)
    ax.annotate(t("가장 낮은 점\nx = 3, 높이 1", "lowest point\nx = 3, height 1"), (3, 1), xytext=(3, 6.3),
                ha="center", fontsize=10.5, color=nf.INK, arrowprops=dict(arrowstyle="->", color=nf.AMBER, lw=1.6))
    ax.set_ylim(-0.2, 11.5)
    ax.set_xticks(px)
    nf.style(ax, "x", "f(x)")


# ---------------------------------------------------------------- section 2

@nf.figure("rise-run", size=(7, 3.8), kind="plot")
def rise_run(ax, t):
    xs = np.linspace(2.2, 5.6, 100)
    ax.plot(xs, f(xs), color=nf.INDIGO, lw=2.2)
    ax.plot([3, 5], [1, 5], color=nf.RED, lw=2)
    ax.plot([3, 5], [1, 1], color=nf.BLUE, lw=2, linestyle="--")
    ax.plot([5, 5], [1, 5], color=nf.GREEN, lw=2, linestyle="--")
    ax.scatter([3, 5], [1, 5], color=nf.AMBER, edgecolor=nf.INK, s=70, zorder=4)
    ax.text(4, 0.45, t("간 거리 2", "run 2"), ha="center", color=nf.BLUE, fontsize=11)
    ax.text(5.1, 3, t("올라간 높이 4", "rise 4"), ha="left", va="center", color=nf.GREEN, fontsize=11)
    ax.text(3.9, 3.7, t("기울기\n= 4 ÷ 2 = 2", "slope\n= 4 ÷ 2 = 2"), ha="right", color=nf.RED, fontsize=11, fontweight="bold")
    ax.text(2.9, 1.6, "(3, 1)", ha="right", fontsize=10, color=nf.MUTED)
    ax.text(4.85, 5.5, "(5, 5)", ha="right", fontsize=10, color=nf.MUTED)
    ax.set_xlim(2.2, 6.4)
    ax.set_ylim(-0.2, 6.4)
    nf.style(ax, "x", "f(x)")


@nf.figure("slope-signs", size=(8, 2.9))
def slope_signs(ax, t):
    cases = [(17, (-8, 5), nf.GREEN, t("오르막", "uphill"), t("기울기 > 0", "slope > 0")),
             (50, (-8, 0), nf.MUTED, t("평평", "flat"), t("기울기 = 0", "slope = 0")),
             (83, (-8, -5), nf.RED, t("내리막", "downhill"), t("기울기 < 0", "slope < 0"))]
    for cx, (dx, dy), col, name, sl in cases:
        ax.plot([cx + dx, cx - dx], [18 - dy, 18 + dy], color=col, lw=3.5, solid_capstyle="round")
        nf.text(ax, cx, 28, name, bold=True)
        nf.text(ax, cx, 5, sl, color=col, bold=True)
    nf.note(ax, 50, 1.5, t("오른쪽으로 갈 때 기준입니다. 개념을 보여 주는 스케치입니다.",
                           "Reading from left to right. A sketch of the idea."), fs=9)


# ---------------------------------------------------------------- section 3

@nf.figure("zoom-in", size=(8.5, 3.0), panels=("plot", "plot", "plot"))
def zoom_in(axs, t):
    for ax, half in zip(axs, (3.0, 1.0, 0.2)):
        xs = np.linspace(5 - half, 5 + half, 100)
        ax.plot(xs, f(xs), color=nf.INDIGO, lw=2.4)
        ax.scatter([5], [5], color=nf.AMBER, edgecolor=nf.INK, s=60, zorder=4)
        ax.set_title(t(f"x = 5 둘레 ±{half:g}", f"around x = 5, ±{half:g}"), fontsize=10.5)
        ax.tick_params(labelsize=9)
        nf.style(ax, "x", None, title=ax.get_title())
    axs[0].set_ylabel("f(x)")
    axs[1].set_xticks([4, 5, 6])
    axs[2].set_xticks([4.8, 5.0, 5.2])


@nf.figure("shrinking-h", size=(7.5, 3.6), kind="plot")
def shrinking_h(ax, t):
    hs = [2, 1, 0.1, 0.01, 0.001]
    sl = [(f(5 + h) - f(5)) / h for h in hs]          # 6, 5, 4.1, 4.01, 4.001 as in slope_and_derivative.out
    ax.axhline(4, color=nf.GREEN, lw=1.8, linestyle="--")
    ax.plot(range(5), sl, color=nf.INDIGO, lw=2, marker="o", ms=7)
    for i, (h, s) in enumerate(zip(hs, sl)):
        ax.annotate(f"{s:.4f}".rstrip("0").rstrip(".") if s != 4.001 else "4.001", (i, s), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=10.5)
    ax.text(4.1, 3.55, t("4에 다가갑니다", "creeps toward 4"), ha="right", color=nf.GREEN, fontsize=10.5)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{h:g}" for h in hs])
    ax.set_ylim(3.2, 6.8)
    ax.set_xlim(-0.4, 4.4)
    nf.style(ax, t("두 점 사이 거리 h", "distance h between the two points"), t("기울기", "slope"))


@nf.figure("central-difference", size=(7.5, 3.8), kind="plot")
def central_difference(ax, t):
    xs = np.linspace(3.6, 6.4, 100)
    ax.plot(xs, f(xs), color=nf.INDIGO, lw=2.2)
    ax.plot([5, 6], [f(5), f(6)], color=nf.BLUE, lw=2.2)
    ax.plot([4, 6], [f(4), f(6)], color=nf.GREEN, lw=2.2)
    ax.plot([4.2, 5.8], [5 - 0.8 * 4, 5 + 0.8 * 4], color=nf.RED, lw=1.5, linestyle=":")
    ax.scatter([4, 5, 6], [f(4), f(5), f(6)], color=nf.AMBER, edgecolor=nf.INK, s=60, zorder=4)
    ax.text(3.7, 8.4, t("한쪽만: (f(6) − f(5)) ÷ 1 = 5", "one side: (f(6) − f(5)) ÷ 1 = 5"), color=nf.BLUE, fontsize=10.5, ha="left")
    ax.text(3.7, 9.8, t("양쪽: (f(6) − f(4)) ÷ 2 = 4", "both sides: (f(6) − f(4)) ÷ 2 = 4"), color=nf.GREEN, fontsize=10.5, ha="left")
    ax.text(5.9, 3.0, t("진짜 기울기 4\n(점선)", "true slope 4\n(dotted)"), color=nf.RED, fontsize=10, ha="center")
    ax.set_xlim(3.6, 6.4)
    ax.set_ylim(0, 11)
    ax.set_xticks([4, 5, 6])
    nf.style(ax, "x", "f(x)")


# ---------------------------------------------------------------- section 4

@nf.figure("slope-curve", size=(8.5, 3.5), panels=("plot", "plot"))
def slope_curve(axs, t):
    xs = np.linspace(-0.3, 6.3, 200)
    a, b = axs
    a.plot(xs, f(xs), color=nf.INDIGO, lw=2.2)
    b.plot(xs, df(xs), color=nf.AMBER, lw=2.2)
    b.axhline(0, color=nf.MUTED, lw=1)
    for x in (0, 3, 5):
        a.scatter([x], [f(x)], color=nf.AMBER, edgecolor=nf.INK, s=60, zorder=4)
        b.scatter([x], [df(x)], color=nf.AMBER, edgecolor=nf.INK, s=60, zorder=4)
        b.annotate(f"{df(x):g}", (x, df(x)), textcoords="offset points", xytext=(8, -4 if x == 0 else 6),
                   ha="left", fontsize=10.5)
    a.set_ylim(-0.2, 11.5)
    b.set_ylim(-8, 6)
    a.annotate(t("바닥", "bottom"), (3, 1), xytext=(3, 5), ha="center", fontsize=10.5,
               arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    b.annotate(t("기울기 0", "slope 0"), (3, 0), xytext=(1.9, 3.2), ha="center", fontsize=10.5,
               arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    nf.style(a, "x", "f(x)", title=t("골짜기 f", "the valley f"))
    nf.style(b, "x", "f′(x) = 2(x − 3)", title=t("각 점의 기울기 f′", "slope at each point, f′"))


# ---------------------------------------------------------------- section 5

@nf.figure("chain-machines", size=(8.5, 3.6))
def chain_machines(ax, t):
    x = nf.node(ax, 8, 24, "x = 1", r=5.2, fc=nf.WHITE, tc=nf.INK, ec=nf.INDIGO, fs=10)
    m1 = nf.box(ax, 32, 24, 20, 12, "u = 2x + 1", fc=nf.INDIGO_SOFT, bold=True)
    m2 = nf.box(ax, 62, 24, 20, 12, "u²", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    y = nf.node(ax, 91, 24, "9", r=5, fc=nf.GREEN)
    nf.arrow(ax, x, m1, lw=2)
    nf.arrow(ax, m1, m2, "u = 3", off=3.2, tc=nf.INDIGO, lw=2)
    nf.arrow(ax, m2, y, lw=2)
    nf.text(ax, 32, 36, t("안쪽 기계", "inner machine"), fs=10, color=nf.MUTED)
    nf.text(ax, 62, 36, t("바깥쪽 기계", "outer machine"), fs=10, color=nf.MUTED)
    nf.text(ax, 32, 11.5, t("기울기 2", "slope 2"), color=nf.INDIGO, bold=True)
    nf.text(ax, 62, 11.5, t("기울기 2u = 6", "slope 2u = 6"), color="#b26a00", bold=True)
    nf.text(ax, 47, 3.2, t("전체 기울기 = 2 × 6 = 12", "whole slope = 2 × 6 = 12"), color=nf.GREEN, bold=True, fs=12)


# ---------------------------------------------------------------- section 6

def _contours(ax):
    gx, gy = np.meshgrid(np.linspace(-1, 6.6, 200), np.linspace(-2.6, 2.6, 200))
    ax.contour(gx, gy, bowl(gx, gy), levels=[1, 4, 10, 20, 38.5], colors=[nf.LINE] * 4 + [nf.MUTED], linewidths=1.3)
    ax.scatter([0], [0], color=nf.GREEN, edgecolor=nf.INK, s=70, zorder=4)
    ax.set_xlim(-1, 6.6)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal")


@nf.figure("bowl-gradient", size=(7.5, 3.8), kind="plot")
def bowl_gradient(ax, t):
    _contours(ax)
    ax.scatter([4], [1.5], color=nf.AMBER, edgecolor=nf.INK, s=80, zorder=4)
    s = 0.03                                           # arrows are drawn at 0.03 x their real length
    ax.annotate("", (4 + 8 * s, 1.5 + 30 * s), (4, 1.5), arrowprops=dict(arrowstyle="-|>", color=nf.RED, lw=2.2))
    ax.annotate("", (4 + 8 * s, 1.5), (4, 1.5), arrowprops=dict(arrowstyle="-|>", color=nf.BLUE, lw=1.6))
    ax.annotate("", (4, 1.5 + 30 * s), (4, 1.5), arrowprops=dict(arrowstyle="-|>", color=nf.BLUE, lw=1.6))
    ax.text(4.35, 1.28, t("x 방향 8", "x: 8"), color=nf.BLUE, fontsize=10.5, ha="left", va="top")
    ax.text(3.88, 2.0, t("y 방향 30", "y: 30"), color=nf.BLUE, fontsize=10.5, ha="right", va="center")
    ax.text(4.55, 2.5, t("그래디언트 (8, 30)\n= 가장 가파른 오르막", "gradient (8, 30)\n= steepest uphill"), color=nf.RED,
            fontsize=10.5, ha="left", va="top")
    ax.text(0.15, 0.35, t("바닥 (0, 0)", "bottom (0, 0)"), fontsize=10, color=nf.GREEN)
    ax.text(3.88, 1.35, "(4, 1.5)", fontsize=10, ha="right", va="center", color=nf.INK)
    nf.style(ax, "x", "y")


# ---------------------------------------------------------------- section 7

@nf.figure("two-steps", size=(7.5, 3.8), kind="plot")
def two_steps(ax, t):
    xs = np.linspace(-0.3, 6.3, 200)
    ax.plot(xs, f(xs), color=nf.INDIGO, lw=2.2)
    pts = [0, 0.6, 1.08]
    for a, b in zip(pts[:-1], pts[1:]):
        ax.annotate("", (b, f(b) + 0.15), (a, f(a) + 0.15), arrowprops=dict(arrowstyle="-|>", color=nf.GREEN, lw=2, connectionstyle="arc3,rad=0.25"))
    ax.scatter(pts, [f(p) for p in pts], color=nf.AMBER, edgecolor=nf.INK, s=70, zorder=4)
    ax.text(0.15, 11.4, t("x = 0\n기울기 −6", "x = 0\nslope −6"), fontsize=10.5, ha="left", va="top")
    ax.text(0.9, 8.4, t("x = 0.6\n기울기 −4.8", "x = 0.6\nslope −4.8"), fontsize=10.5, ha="left", va="top")
    ax.text(1.4, 3.7, "x = 1.08", fontsize=10.5, ha="left", va="center")
    ax.text(4.8, 8.5, t("오른쪽으로 내리막\n= 기울기가 음수\n→ 빼면 오른쪽으로", "downhill to the right\n= negative slope\n→ subtracting goes right"),
            fontsize=10.5, ha="center", color=nf.GREEN)
    ax.axvline(3, color=nf.GREEN, lw=1, linestyle=":")
    ax.set_ylim(-0.2, 12)
    nf.style(ax, "x", "f(x)")


@nf.figure("bowl-step", size=(7.5, 3.6), kind="plot")
def bowl_step(ax, t):
    _contours(ax)
    p0 = np.array([4.0, 1.5])
    p1 = p0 - 0.09 * np.array([8, 30])                  # (3.28, -1.2)
    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], color=nf.AMBER, edgecolor=nf.INK, s=80, zorder=4)
    ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color=nf.GREEN, lw=2.4, shrinkA=6, shrinkB=6))
    ax.text(4.2, 1.5, t("(4, 1.5)\n높이 38.5", "(4, 1.5)\nheight 38.5"), fontsize=10.5, va="center", ha="left")
    ax.text(3.55, -1.25, t("(3.28, −1.2)\n높이 25.1584", "(3.28, −1.2)\nheight 25.1584"), fontsize=10.5, va="center", ha="left")
    ax.text(1.0, 2.2, t("(4, 1.5) − 0.09 × (8, 30)", "(4, 1.5) − 0.09 × (8, 30)"), fontsize=10.5, color=nf.GREEN)
    nf.style(ax, "x", "y")


# ---------------------------------------------------------------- section 8

@nf.figure("lr-paths", size=(8, 3.8), kind="plot")
def lr_paths(ax, t):
    ax.axhline(3, color=nf.GREEN, lw=1.5, linestyle="--")
    styles = [(0.1, nf.BLUE), (0.5, nf.GREEN), (0.9, nf.AMBER), (1.1, nf.RED)]
    for lr, col in styles:
        xs = descend(0.0, lr, 8)                        # the rows of gradient_descent.out
        ax.plot(range(9), xs, marker="o", ms=4, lw=1.8, color=col, label=f"η = {lr:g}")
    ax.set_ylim(-11, 14)
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper left")
    ax.text(8.1, 3.9, t("바닥 x = 3", "bottom x = 3"), ha="right", color=nf.GREEN, fontsize=10)
    ax.annotate(t("발산: −9.90", "diverges: −9.90"), (8, -9.9), xytext=(5.6, -9), fontsize=10, color=nf.RED, va="center",
                arrowprops=dict(arrowstyle="->", color=nf.RED))
    nf.style(ax, t("걸음 수", "step"), "x")


@nf.figure("factor-line", size=(8.5, 3.4))
def factor_line(ax, t):
    X = lambda v: 50 + v * 31                            # -1.2 .. 1 mapped onto the sheet
    ax.add_patch(Rectangle((X(-1), 17), X(1) - X(-1), 8, facecolor=nf.GREEN_SOFT, edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((X(-1.4), 17), X(-1) - X(-1.4), 8, facecolor=nf.RED_SOFT, edgecolor="none", zorder=0))
    ax.plot([X(-1.4), X(1.1)], [21, 21], color=nf.INK, lw=1.4, zorder=1)
    for v in (-1, 0, 1):
        ax.plot([X(v), X(v)], [19, 23], color=nf.INK, lw=1.4)
        nf.text(ax, X(v), 14.5, str(v), fs=10, color=nf.MUTED)
    for v, lr, col in [(0.8, "0.1", nf.BLUE), (0.0, "0.5", nf.GREEN), (-0.8, "0.9", nf.AMBER), (-1.2, "1.1", nf.RED)]:
        nf.node(ax, X(v), 21, r=2.2, fc=col)
        nf.text(ax, X(v), 28.5, f"η = {lr}", fs=10, color=nf.INK, bold=True)
        nf.text(ax, X(v), 8.5, f"{v:g}".replace("-", "−"), fs=10.5, color=col, bold=True)
    nf.text(ax, X(0), 36, t("걸음마다 거리에 곱해지는 수 1 − 2η", "number multiplied onto the distance each step: 1 − 2η"), bold=True, fs=10.5)
    nf.text(ax, X(0), 2.5, t("−1과 1 사이: 거리가 줄어든다 (수렴)", "between −1 and 1: the distance shrinks (converges)"),
            fs=10, color=nf.GREEN)
    nf.text(ax, 11, 3.5, t("−1보다 작으면\n커진다 (발산)", "below −1:\ngrows (diverges)"), fs=9.5, color=nf.RED)


@nf.figure("height-drop", size=(7.5, 3.6), kind="plot")
def height_drop(ax, t):
    path = bowl_path(0.09, 30)
    h = bowl(path[:, 0], path[:, 1])                    # 38.5, 25.1584, 16.4499, 10.7623, ..., 0.5617 (10), 0.0001 (30)
    ax.plot(range(31), h, color=nf.INDIGO, lw=2, marker="o", ms=3.5)
    for k in (0, 1, 2, 3, 10, 30):
        ax.scatter([k], [h[k]], color=nf.AMBER, edgecolor=nf.INK, s=50, zorder=4)
    ax.annotate("38.5", (0, h[0]), textcoords="offset points", xytext=(8, -2), fontsize=10.5)
    ax.annotate("25.1584", (1, h[1]), textcoords="offset points", xytext=(8, 3), fontsize=10.5)
    ax.annotate("0.5617", (10, h[10]), textcoords="offset points", xytext=(0, 12), fontsize=10.5, ha="center")
    ax.annotate("0.0001", (30, h[30]), textcoords="offset points", xytext=(0, 12), fontsize=10.5, ha="center")
    ax.text(18, 20, t("처음에는 빨리 내려가고,\n바닥 근처에서는 천천히", "fast at first,\nslow near the bottom"), fontsize=10.5, ha="center", color=nf.MUTED)
    ax.set_ylim(-2, 43)
    nf.style(ax, t("걸음", "step"), t("높이 (손실)", "height (loss)"))


nf.run(__file__)
