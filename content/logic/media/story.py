# Story figure: switches do logic (Shannon, 1937). Left: two switches in series = AND.
# Right: two switches in parallel = OR. The truth tables are computed from the circuit rule itself:
# series -> current flows only if both are closed; parallel -> current flows if at least one is closed.
import itertools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402


def series(a, b):
    return a and b


def parallel(a, b):
    return a or b


def switch(ax, x, y, label, horizontal=True, closed=False):
    """A drawn switch: two contacts and a lever (closed = lever touches the second contact)."""
    if horizontal:
        ax.plot([x - 0.5, x - 0.25], [y, y], color=sf.INK, lw=2.5)
        ax.plot([x + 0.25, x + 0.5], [y, y], color=sf.INK, lw=2.5)
        ax.plot([x - 0.25, x + 0.25], [y, y + (0 if closed else 0.28)], color=sf.INDIGO, lw=3)
        ax.plot([x - 0.25, x + 0.25], [y, y], "o", color=sf.INK, ms=5)
        ax.text(x, y + 0.55, label, ha="center", fontsize=11, fontweight="bold", color=sf.INDIGO)


def lamp(ax, x, y):
    ax.add_patch(Circle((x, y), 0.32, facecolor=sf.AMBER_SOFT, edgecolor=sf.INK, lw=2, zorder=3))
    ax.plot([x - 0.22, x + 0.22], [y - 0.22, y + 0.22], color=sf.INK, lw=1.5, zorder=4)
    ax.plot([x - 0.22, x + 0.22], [y + 0.22, y - 0.22], color=sf.INK, lw=1.5, zorder=4)


def battery(ax, x, y):
    ax.plot([x - 0.1, x - 0.1], [y - 0.35, y + 0.35], color=sf.INK, lw=3)
    ax.plot([x + 0.12, x + 0.12], [y - 0.2, y + 0.2], color=sf.INK, lw=3)


def table(ax, x0, y0, fn, t, name):
    ax.text(x0 + 1.55, y0 + 0.55, name, ha="center", fontsize=10, fontweight="bold")
    heads = ["A", "B", t("전구", "lamp")]
    xs = [x0 + 0.3, x0 + 1.2, x0 + 2.4]
    for x, h in zip(xs, heads):
        ax.text(x, y0, h, ha="center", va="center", fontsize=10, fontweight="bold", color=sf.MUTED)
    ax.plot([x0 - 0.1, x0 + 3.2], [y0 - 0.25, y0 - 0.25], color=sf.LINE, lw=1)
    for i, (a, b) in enumerate(itertools.product((0, 1), (0, 1))):
        y = y0 - 0.6 - i * 0.5
        on = fn(a, b)
        ax.text(xs[0], y, t("닫힘" if a else "열림", "closed" if a else "open"), ha="center", va="center", fontsize=9.5)
        ax.text(xs[1], y, t("닫힘" if b else "열림", "closed" if b else "open"), ha="center", va="center", fontsize=9.5)
        ax.text(xs[2], y, t("켜짐" if on else "꺼짐", "on" if on else "off"), ha="center", va="center", fontsize=9.5,
                color=sf.GREEN if on else sf.RED, fontweight="bold")


def draw(fig, ax, t):
    fig.clear()
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.92])
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 9.9)
    ax.axis("off")

    # --- series (AND) ---
    ax.text(5, 9.5, t("스위치 두 개를 한 줄로 (직렬) = AND", "Two switches in a row (series) = AND"),
            ha="center", fontsize=11.5, fontweight="bold")
    top = 7.2
    ax.plot([1.2, 1.2], [top - 1.6, top], color=sf.INK, lw=2.5)
    ax.plot([1.2, 3.0], [top, top], color=sf.INK, lw=2.5)
    switch(ax, 3.5, top, "A")
    ax.plot([4.0, 5.7], [top, top], color=sf.INK, lw=2.5)
    switch(ax, 6.2, top, "B")
    ax.plot([6.7, 8.8], [top, top], color=sf.INK, lw=2.5)
    ax.plot([8.8, 8.8], [top, top - 0.9], color=sf.INK, lw=2.5)
    lamp(ax, 8.8, top - 1.2)
    ax.plot([8.8, 8.8], [top - 1.5, top - 1.6], color=sf.INK, lw=2.5)
    ax.plot([1.2, 8.8], [top - 1.6, top - 1.6], color=sf.INK, lw=2.5)
    battery(ax, 1.2, top - 0.8)
    ax.text(0.9, top - 0.8, t("전지", "battery"), ha="right", va="center", fontsize=9.5, color=sf.MUTED)
    ax.text(9.35, top - 1.2, t("전구", "lamp"), ha="left", va="center", fontsize=9.5, color=sf.MUTED)
    table(ax, 3.0, 4.4, series, t, t("진리표: 둘 다 닫혀야 켜짐", "truth table: both closed to light"))

    # --- parallel (OR) ---
    ax.text(15, 9.5, t("스위치 두 개를 나란히 (병렬) = OR", "Two switches side by side (parallel) = OR"),
            ha="center", fontsize=11.5, fontweight="bold")
    x0 = 11.2
    ax.plot([x0, x0], [top - 1.6, top + 0.9], color=sf.INK, lw=2.5)
    ax.plot([x0, 14.0], [top + 0.9, top + 0.9], color=sf.INK, lw=2.5)
    switch(ax, 14.5, top + 0.9, "A")
    ax.plot([15.0, 17.2], [top + 0.9, top + 0.9], color=sf.INK, lw=2.5)
    ax.plot([x0, 14.0], [top - 0.4, top - 0.4], color=sf.INK, lw=2.5)
    switch(ax, 14.5, top - 0.4, "B")
    ax.plot([15.0, 17.2], [top - 0.4, top - 0.4], color=sf.INK, lw=2.5)
    ax.plot([17.2, 17.2], [top + 0.9, top - 0.9], color=sf.INK, lw=2.5)
    lamp(ax, 17.2, top - 1.0)
    ax.plot([17.2, 17.2], [top - 1.3, top - 1.6], color=sf.INK, lw=2.5)
    ax.plot([x0, 17.2], [top - 1.6, top - 1.6], color=sf.INK, lw=2.5)
    battery(ax, x0, top - 1.0)
    ax.text(x0 - 0.3, top - 1.0, t("전지", "battery"), ha="right", va="center", fontsize=9.5, color=sf.MUTED)
    ax.text(17.75, top - 1.0, t("전구", "lamp"), ha="left", va="center", fontsize=9.5, color=sf.MUTED)
    table(ax, 12.7, 4.4, parallel, t, t("진리표: 하나만 닫혀도 켜짐", "truth table: one closed is enough"))

    ax.text(10, 0.5, t("1937년 섀넌이 보인 것: 스위치 회로는 불 대수의 AND, OR을 그대로 계산한다 (스위치 닫힘=참, 열림=거짓)",
                       "What Shannon showed in 1937: switch circuits compute Boole's AND and OR (closed = true, open = false)"),
            ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(10, 5.1))
