# Story figure: a walker going downhill in fog (gradient descent, Cauchy 1847), on a contour map.
# The landscape f(x, y) = 0.5 * (x^2 + 6 y^2) is a simple bowl; the path is simulated here:
# at each step the walker feels only the local slope and moves against it by a fixed fraction.
# The fog hides the contours far from the places the walker has stood.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def f(x, y):
    return 0.5 * (x ** 2 + 6 * y ** 2)


def grad(x, y):
    return np.array([x, 6 * y])


def draw(fig, ax, t):
    p = np.array([-4.2, 1.6])
    lr = 0.25
    path = [p.copy()]
    for _ in range(9):
        p = p - lr * grad(*p)
        path.append(p.copy())
    path = np.array(path)

    gx, gy = np.meshgrid(np.linspace(-5, 5, 400), np.linspace(-2.6, 2.6, 260))
    z = f(gx, gy)
    ax.contour(gx, gy, z, levels=np.arange(0.5, 14, 1.2), colors=sf.INDIGO, linewidths=1.1, alpha=0.8)
    # fog: opaque far from every place the walker has been
    d = np.min(np.sqrt((gx[..., None] - path[:, 0]) ** 2 + (gy[..., None] - path[:, 1]) ** 2), axis=2)
    fog = np.clip((d - 0.7) / 1.0, 0, 1) * 0.93
    rgba = np.ones(gx.shape + (4,))
    rgba[..., :3] = [0.984, 0.980, 0.969]
    rgba[..., 3] = fog
    ax.imshow(rgba, extent=(-5, 5, -2.6, 2.6), origin="lower", aspect="auto", zorder=2)
    ax.plot(path[:, 0], path[:, 1], "-", color=sf.RED, lw=2, zorder=3)
    ax.plot(path[:, 0], path[:, 1], "o", color=sf.RED, ms=6, zorder=4)
    for i in (0, 1, 2, 3, 9):
        dx, dy = ((-1.15, -0.1) if i == 1 else (0.12, 0.28))
        ax.text(path[i, 0] + dx, path[i, 1] + dy, t(f"{i}걸음", f"step {i}") if i else t("출발", "start"),
                fontsize=9.5, color=sf.INK, fontweight="bold", zorder=5)
    ax.plot([0], [0], marker="*", ms=16, color=sf.AMBER, mec=sf.INK, zorder=5)
    ax.text(0.25, -0.62, t("골짜기 바닥", "valley floor"), fontsize=9.5, zorder=5)
    ax.text(-4.9, -2.4, t("안개 속에서는 발밑의 기울기만 느낄 수 있습니다", "In the fog you can only feel the slope under your feet"),
            fontsize=9.5, color=sf.MUTED, zorder=5)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(t("안개 낀 골짜기를 내려가는 길: 등고선 지도와 기울기 따라 걷기 (계산한 경로)",
                   "Walking down a foggy valley: a contour map and steps against the slope (computed path)"), fontsize=11)


sf.make(__file__, draw, size=(9, 4.6))
