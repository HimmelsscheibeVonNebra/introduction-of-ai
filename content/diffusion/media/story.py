# Story figure: Brownian motion (Brown 1827, Einstein 1905), simulated.
# Left: random-walk paths of a few grains from the same starting point, plus where many grains end up.
# Right: the typical distance from the start (root mean square, from 3000 simulated grains) grows like
# the square root of the number of steps, as Einstein's explanation says.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    rng = np.random.default_rng(1827)
    steps = 400
    left = fig.add_axes([0.0, 0.0, 0.46, 0.88])
    right = fig.add_axes([0.58, 0.12, 0.40, 0.70])

    # many grains, to see the cloud and the typical distance
    n = 3000
    walks = np.cumsum(rng.normal(size=(n, steps, 2)), axis=1)
    ends = walks[:, -1, :]
    left.scatter(ends[:, 0], ends[:, 1], s=4, color=sf.INDIGO, alpha=0.18, lw=0)
    colors = [sf.INDIGO, sf.RED, sf.GREEN, sf.AMBER, sf.BLUE, sf.INK]
    for k, c in enumerate(colors):
        p = np.vstack([[0, 0], walks[k]])
        left.plot(p[:, 0], p[:, 1], color=c, lw=1.1)
        left.plot(*p[-1], "o", color=c, ms=5)
    left.plot(0, 0, "o", color="white", mec=sf.INK, ms=8, zorder=5)
    left.annotate(t("출발점", "start"), (0, 0), xytext=(-52, 58), fontsize=10,
                  arrowprops=dict(arrowstyle="->", color=sf.INK), ha="center")
    left.set_aspect("equal")
    lim = 90
    left.set_xlim(-lim, lim)
    left.set_ylim(-lim, lim)
    left.set_xticks([])
    left.set_yticks([])
    for s in left.spines.values():
        s.set_color(sf.LINE)
    left.set_title(t("같은 곳에서 출발한 알갱이들 (시뮬레이션)\n색 선 6개: 이동 경로, 연한 점: 3000개의 도착 위치",
                     "grains starting at one point (simulated)\n6 coloured paths; faint dots: where 3000 grains ended"),
                   fontsize=10)

    k = np.arange(1, steps + 1)
    rms = np.sqrt((walks ** 2).sum(axis=2).mean(axis=0))
    right.plot(k, rms, color=sf.INDIGO, lw=2.4, label=t("시뮬레이션: 시작점에서 떨어진 거리", "simulation: distance from start"))
    right.plot(k, np.sqrt(2 * k), color=sf.AMBER, lw=1.8, ls="--", label=t("√(2×걸음 수)", "√(2 × steps)"))
    right.set_xlabel(t("걸음 수 (시간)", "steps (time)"), fontsize=10)
    right.set_ylabel(t("보통의 이동 거리", "typical distance from start"), fontsize=10)
    right.tick_params(labelsize=9)
    for s in ("top", "right"):
        right.spines[s].set_visible(False)
    right.legend(fontsize=9, frameon=False, loc="upper left")
    right.set_title(t("거리는 시간의 제곱근에 비례해 퍼집니다", "spread grows like the square root of time"),
                    fontsize=10.5)


sf.make(__file__, draw, size=(9.6, 4.6))
