# Story figure: Gauss and the lost Ceres (1801). A sketch of a sky chart, not real positions.
# Observed points (Piazzi, Jan-Feb 1801) -> gap near the Sun -> predicted path -> rediscovery (end of 1801).
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402


def draw(fig, ax, t):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title(t("잃어버린 케레스를 찾아서 (하늘 지도 스케치, 실제 위치가 아님)",
                   "Finding the lost Ceres (a sky-chart sketch, not real positions)"), fontsize=11.5)

    # the path across the sky: a gentle arc
    x = np.linspace(0.8, 11.2, 200)
    y = 1.6 + 2.4 * np.sin((x - 0.8) / 10.4 * np.pi * 0.9)
    f = lambda xv: 1.6 + 2.4 * np.sin((xv - 0.8) / 10.4 * np.pi * 0.9)

    # glare of the Sun
    ax.add_patch(Circle((6.2, 4.6), 1.5, color=sf.AMBER_SOFT, ec=sf.AMBER, lw=1.5, ls="--"))
    ax.add_patch(Circle((6.2, 4.6), 0.45, color=sf.AMBER))
    ax.text(6.2, 6.4, t("태양과 그 눈부심 (이 안에서는 관측 불가)", "the Sun and its glare (no observing here)"),
            ha="center", fontsize=9.5, color=sf.INK)

    # the true path (faint), the predicted path (dashed), the observed arc (dots)
    ax.plot(x, y, color=sf.LINE, lw=1)
    xp = np.linspace(2.9, 10.0, 100)
    ax.plot(xp, f(xp), color=sf.INDIGO, lw=2.5, ls="--")
    xo = np.linspace(0.9, 2.6, 8)
    ax.plot(xo, f(xo), "o", color=sf.RED, ms=7)
    ax.text(0.6, f(1.7) - 1.45, t("1801년 1~2월\n피아치의 관측 (짧은 구간)", "Jan-Feb 1801:\nPiazzi's short run of sightings"),
            ha="left", fontsize=9.5, color=sf.RED, fontweight="bold")

    ax.text(4.6, 0.5, t("그 뒤 몇 달: 하늘에서 사라짐", "the next months: lost in the Sun's glare"),
            ha="left", fontsize=9.5, color=sf.MUTED)
    ax.annotate("", xy=(8.0, 0.85), xytext=(4.6, 0.85), arrowprops=dict(arrowstyle="->", color=sf.MUTED))

    ax.text(8.6, f(8.6) - 1.45, t("가우스의 계산: 관측 점들에 가장 잘\n맞는 궤도로 앞으로의 길을 예측", "Gauss's calculation: the orbit that\nbest fits the sightings, run forward"),
            ha="center", fontsize=9.5, color=sf.INDIGO, fontweight="bold")
    ax.plot([10.0], [f(10.0)], marker="*", color=sf.GREEN, ms=20, mec=sf.INK)
    ax.text(10.1, f(10.0) + 0.85, t("1801년 말~1802년 초\n예측한 곳 근처에서\n다시 발견!", "end of 1801 - early 1802:\nfound again, near\nthe predicted place"),
            ha="center", fontsize=9.5, color=sf.GREEN, fontweight="bold")


sf.make(__file__, draw, size=(9.5, 4.6))
