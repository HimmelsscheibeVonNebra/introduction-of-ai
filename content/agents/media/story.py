# Story figure: Grey Walter's light-seeking tortoise (late 1940s), as a tiny simulation.
# Two rules only: (1) no bump -> turn toward the light and go; (2) bump -> back up, turn, go on.
# The path is computed here; it illustrates the idea and is not a recording of the real robots.
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

WALL = (4.6, 1.8, 5.4, 5.2)      # x0, y0, x1, y1 of the obstacle
LIGHT = (10.0, 3.6)
START = (1.0, 3.2)


def hits(x, y):
    return WALL[0] - 0.15 <= x <= WALL[2] + 0.15 and WALL[1] - 0.15 <= y <= WALL[3] + 0.15


def simulate():
    x, y = START
    h = 0.0                                  # heading in radians
    path, bumps = [(x, y)], []
    mode, count = "seek", 0
    for _ in range(3000):
        if math.hypot(LIGHT[0] - x, LIGHT[1] - y) < 0.4:
            break
        if mode == "seek":
            want = math.atan2(LIGHT[1] - y, LIGHT[0] - x)
            d = (want - h + math.pi) % (2 * math.pi) - math.pi
            h += max(-0.15, min(0.15, d))
            nx, ny = x + 0.08 * math.cos(h), y + 0.08 * math.sin(h)
            if hits(nx, ny):
                bumps.append((x, y))
                mode, count = "back", 12
            else:
                x, y = nx, ny
        elif mode == "back":                 # reverse a little
            x, y = x - 0.06 * math.cos(h), y - 0.06 * math.sin(h)
            count -= 1
            if count == 0:
                h += math.radians(70)        # turn away (always the same way)
                mode, count = "wander", 12
        else:                                # drive on, ignoring the light for a moment
            nx, ny = x + 0.08 * math.cos(h), y + 0.08 * math.sin(h)
            if hits(nx, ny):
                mode, count = "back", 12
                bumps.append((x, y))
            else:
                x, y = nx, ny
                count -= 1
                if count == 0:
                    mode = "seek"
        path.append((x, y))
    return path, bumps


def draw(fig, ax, t):
    path, bumps = simulate()
    fig.clear()
    a = fig.add_axes([0.0, 0.08, 1.0, 0.84])
    a.set_xlim(0, 12)
    a.set_ylim(0, 7)
    a.set_aspect("equal")
    a.axis("off")
    a.add_patch(Rectangle((0, 0), 12, 7, fc="white", ec=sf.LINE))
    a.add_patch(Rectangle((WALL[0], WALL[1]), WALL[2] - WALL[0], WALL[3] - WALL[1], color="#c9c3b3"))
    a.text(5.0, 3.5, t("장애물", "obstacle"), ha="center", va="center", rotation=90, fontsize=10)
    for r, al in ((1.1, 0.12), (0.7, 0.2), (0.35, 0.35)):
        a.add_patch(Circle(LIGHT, r, color=sf.AMBER, alpha=al, lw=0))
    a.plot(*LIGHT, "o", color=sf.AMBER, ms=12, mec=sf.INK)
    a.text(LIGHT[0], LIGHT[1] - 1.5, t("전등", "lamp"), ha="center", fontsize=10)
    xs, ys = zip(*path)
    a.plot(xs, ys, color=sf.INDIGO, lw=2.2)
    a.plot(*START, "s", color=sf.INDIGO, ms=11, mec=sf.INK)
    a.text(START[0], START[1] - 0.8, t("출발", "start"), ha="center", fontsize=10)
    bx, by = zip(*bumps)
    a.plot(bx, by, "x", color=sf.RED, ms=8, mew=2)
    a.text(bx[0] - 0.4, by[0] - 1.5, t("부딪힘\n(뒤로 물러나 방향을 바꿈)", "bump\n(back up and turn)"),
           ha="right", fontsize=9.5, color=sf.RED)
    a.set_title(t("규칙 두 개로 움직이는 거북이 (시뮬레이션)", "A tortoise driven by two rules (simulation)"),
                fontsize=12, loc="left")
    fig.text(0.02, 0.005, t("규칙 1: 부딪히지 않았으면 불빛 쪽으로 방향을 돌려 전진.   규칙 2: 부딪혔으면 뒤로 물러나 방향을 틀기.",
                            "Rule 1: no bump, steer toward the light and go.   Rule 2: bump, back up and turn."),
             fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9, 4.4))
