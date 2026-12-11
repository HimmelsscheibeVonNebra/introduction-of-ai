# Story figure: Goethe's "The Sorcerer's Apprentice" (1797), a sketch of the idea (not data).
# Top: brooms (number doubles each time the apprentice chops one) and the water level they bring.
# The numbers come from a tiny model in this script: each broom carries one bucket per minute.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    ax = fig.add_axes([0.07, 0.14, 0.62, 0.70])
    side = fig.add_axes([0.72, 0.14, 0.27, 0.70])
    side.set_xlim(0, 10)
    side.set_ylim(0, 10)
    side.axis("off")

    # tiny model: one broom at the start; every 3 minutes the apprentice "fixes" it by chopping, and every broom becomes two.
    minutes = np.arange(0, 13)
    brooms, water, b, w = [], [], 1, 0.0
    for m in minutes:
        if m > 0 and m % 3 == 0:
            b *= 2
        brooms.append(b)
        w += b
        water.append(w)
    ax.step(minutes[:-1], brooms[:-1], where="post", color=sf.AMBER, lw=3, label=t("빗자루 수", "number of brooms"))
    for m in (0, 3, 6, 9):
        ax.text(m + 0.15, brooms[m] + 2.5, str(brooms[m]), color=sf.INK, fontsize=9.5, fontweight="bold")
    ax.plot(minutes, water, color=sf.BLUE, lw=3, label=t("바닥의 물 (양동이 수)", "water on the floor (buckets)"))
    ax.axhline(40, color=sf.RED, lw=1.6, ls="--")
    ax.text(0.2, 42, t("넘치는 선", "flood line"), color=sf.RED, fontsize=9.5)
    ax.axvline(3, color=sf.MUTED, lw=1.2, ls=":")
    ax.text(3.15, 66, t("도끼로 쪼갬:\n빗자루가 2배", "chopped with axe:\nbrooms double"), fontsize=9.5, va="top")
    ax.set_xlabel(t("시간 (분, 스케치용 가상 모형)", "time (minutes, a made-up model for the sketch)"), fontsize=9.5)
    ax.set_ylim(0, 70)
    ax.set_xlim(0, 12.3)
    ax.legend(fontsize=9.5, frameon=False, loc="upper left", bbox_to_anchor=(0.30, 0.78))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(t("멈추는 법을 모르는 빗자루 (스케치)", "A broom that will not stop (sketch)"), fontsize=11.5)

    # bucket and broom icons
    side.add_patch(Polygon([[1.0, 8.6], [3.6, 8.6], [3.1, 6.0], [1.5, 6.0]], fc=sf.INDIGO_SOFT, ec=sf.INDIGO, lw=1.8))
    th = np.linspace(0, np.pi, 30)
    side.plot(2.3 + 1.3 * np.cos(th), 8.6 + 1.0 * np.sin(th), color=sf.INDIGO, lw=1.6)
    side.text(2.3, 5.2, t("양동이", "bucket"), ha="center", fontsize=9.5)
    side.plot([5.5, 8.8], [9.2, 6.4], color="#8a5a2b", lw=4)
    side.add_patch(Polygon([[8.2, 6.9], [9.4, 6.0], [8.6, 5.3], [7.6, 6.2]], fc=sf.AMBER, ec="#8a5a2b", lw=1.4))
    side.text(7.3, 4.6, t("빗자루", "broom"), ha="center", fontsize=9.5)
    side.text(5.0, 2.0, t("목표: \"물을 길어 와라\"\n멈추는 방법은\n정하지 않았다", "Goal: \"fetch water\"\nNo way to stop\nwas specified"),
              ha="center", va="center", fontsize=9.5, color=sf.RED, fontweight="bold")


sf.make(__file__, draw, size=(9.5, 4.4))
