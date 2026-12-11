# Story figure: John Snow's cholera map (London, 1854) as a SCHEMATIC SKETCH.
# The streets, houses and counts are invented by this script (seeded random numbers, more cases nearer
# the central pump). It shows the idea of the map, not the real data.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

PUMPS = {"main": (5.0, 3.0), "b": (1.4, 5.2), "c": (8.6, 0.9)}


def draw(fig, ax, t):
    rng = np.random.default_rng(1854)
    fig.clear()
    a = fig.add_axes([0.0, 0.07, 1.0, 0.85])
    a.set_xlim(0, 10)
    a.set_ylim(0, 6)
    a.set_aspect("equal")
    a.axis("off")
    a.add_patch(Rectangle((0, 0), 10, 6, fc="white", ec=sf.LINE))
    streets_h = [1.5, 3.0, 4.5]
    streets_v = [2.0, 5.0, 8.0]
    for y in streets_h:
        a.add_patch(Rectangle((0, y - 0.12), 10, 0.24, color="#e4e1d6", zorder=1))
    for x in streets_v:
        a.add_patch(Rectangle((x - 0.12, 0), 0.24, 6, color="#e4e1d6", zorder=1))
    # houses along the streets: one little stack of bars per house
    total = 0
    pump = np.array(PUMPS["main"])
    houses = []
    for y in streets_h:
        for x in np.arange(0.4, 9.7, 0.55):
            for side in (-0.4, 0.4):
                houses.append((x, y + side))
    for x in streets_v:
        for y in np.arange(0.3, 5.8, 0.55):
            for side in (-0.4, 0.4):
                houses.append((x + side, y))
    for (x, y) in houses:
        d = np.hypot(x - pump[0], y - pump[1])
        n = rng.poisson(3.2 * np.exp(-d / 1.1))
        for k in range(min(n, 4)):
            a.add_patch(Rectangle((x - 0.13, y - 0.12 + 0.09 * k), 0.26, 0.06, color=sf.INK, zorder=3))
        total += min(n, 4)
    for k, (x, y) in PUMPS.items():
        main = k == "main"
        a.plot(x, y, "o", ms=13 if main else 9, color=sf.RED if main else sf.BLUE, mec=sf.INK, zorder=4)
    a.annotate(t("브로드 가 우물", "Broad Street pump"), (pump[0] + 0.12, pump[1] + 0.1), (6.4, 5.45),
               fontsize=10.5, color=sf.RED, fontweight="bold", zorder=5,
               arrowprops=dict(arrowstyle="->", color=sf.RED, lw=1.5))
    a.text(PUMPS["b"][0] + 0.3, PUMPS["b"][1] + 0.3, t("다른 우물", "other pump"), fontsize=9.5, color=sf.BLUE, zorder=5)
    a.text(PUMPS["c"][0] - 0.25, PUMPS["c"][1] + 0.35, t("다른 우물", "other pump"), fontsize=9.5, color=sf.BLUE,
           ha="right", zorder=5)
    a.set_title(t("스노의 지도의 아이디어: 사망 한 건마다 검은 막대 하나 (스케치)",
                  "The idea of Snow's map: one black bar per death (sketch)"), fontsize=11.5, loc="left")
    fig.text(0.01, 0.005, t(f"거리와 막대는 이 스크립트가 만든 가상의 그림입니다 (막대 {total}개). 실제 자료가 아닙니다.",
                            f"Streets and bars are invented by the script ({total} bars). This is not the real data."),
             fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(8.5, 5.0))
