# Story figure: a cell in the visual cortex that answers to an edge at one angle (Hubel and Wiesel).
# A SKETCH of the idea, not measured data: the curve is a smooth bump (a Gaussian wrapped around
# 180 degrees) computed by this script, peaking at 60 degrees with a width chosen for looks.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402

PREF, WIDTH = 60.0, 22.0


def response(angle):
    d = (angle - PREF + 90) % 180 - 90        # angular distance, wrapped to -90..90
    return np.exp(-0.5 * (d / WIDTH) ** 2)


def draw(fig, ax, t):
    fig.clear()
    top = fig.add_axes([0.07, 0.62, 0.9, 0.3])
    bot = fig.add_axes([0.07, 0.08, 0.9, 0.46])
    angles = np.arange(0, 180, 30)

    top.set_xlim(-15, 165)
    top.set_ylim(-1, 1)
    top.axis("off")
    for a in angles:
        r = response(a)
        col = sf.RED if r > 0.8 else sf.MUTED
        dx, dy = 14 * np.cos(np.radians(a)), 0.82 * np.sin(np.radians(a))
        top.plot([a - dx, a + dx], [-dy, dy], color=col, lw=7, solid_capstyle="butt")
    top.set_title(t("같은 자리에 막대를 여러 각도로 비춥니다 (붉은 막대: 이 세포가 크게 반응하는 각도)",
                    "The same spot is shown a bar at different angles (red: the angle this cell answers to)"),
                  fontsize=10.5)

    x = np.linspace(-15, 165, 400)
    bot.plot(x, response(x), color=sf.INDIGO, lw=2.6)
    bot.fill_between(x, response(x), color=sf.INDIGO_SOFT)
    for a in angles:
        bot.plot([a], [response(a)], "o", color=sf.RED if response(a) > 0.8 else sf.MUTED, ms=8, zorder=4)
        bot.text(a, -0.13, f"{a}°", ha="center", fontsize=9.5, color=sf.INK)
    bot.set_xlim(-15, 165)
    bot.set_ylim(-0.2, 1.15)
    bot.set_yticks([0, 1])
    bot.set_yticklabels([t("조용", "quiet"), t("활발", "firing")], fontsize=9.5)
    bot.set_xticks([])
    for s in ("top", "right"):
        bot.spines[s].set_visible(False)
    bot.set_xlabel(t("막대의 각도 → 반응(발화)의 세기: 한 각도에서 가장 크고, 벗어날수록 줄어듭니다 (스케치)",
                     "bar angle → strength of response: biggest at one angle, smaller away from it (sketch)"),
                   fontsize=9.5, color=sf.MUTED, labelpad=14)


sf.make(__file__, draw, size=(9, 4.6))
