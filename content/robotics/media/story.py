# Story figure: dead reckoning at sea and the longitude problem (Longitude Act 1714; Harrison's sea clocks).
# A small simulation written for this page: a ship sails a gentle curve. Dead reckoning (speed x heading x time)
# adds a little noise and a small steady error each day, so the guess drifts away from the true path.
# From day 20 on, a sea-clock longitude fix is applied every 5 days and pulls the guess back.
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def simulate(seed=3, days=40, fix_start=20, fix_every=5):
    rng = random.Random(seed)
    tx = ty = 0.0           # true position (nautical miles)
    dx = dy = 0.0           # dead-reckoning position
    cx = cy = 0.0           # dead reckoning with fixes
    true_p, dr_p, fx_p = [(0, 0)], [(0, 0)], [(0, 0)]
    err_dr, err_fx = [0.0], [0.0]
    for d in range(1, days + 1):
        heading = math.radians(80 - 1.1 * d)          # gently turning course (degrees from north)
        speed = 100.0                                 # nautical miles per day
        mx, my = speed * math.sin(heading), speed * math.cos(heading)
        tx += mx
        ty += my
        # what the navigator computes: heading off by a steady 2.5 degrees plus noise, speed off by noise
        h_est = heading + math.radians(2.5 + rng.gauss(0, 1.5))
        s_est = speed * (1 + rng.gauss(0, 0.03))
        ex, ey = s_est * math.sin(h_est), s_est * math.cos(h_est)
        dx += ex
        dy += ey
        cx += ex
        cy += ey
        if d >= fix_start and (d - fix_start) % fix_every == 0:
            cx = tx + rng.gauss(0, 8)     # a clock fix is good to a few miles, not zero
            cy = ty + rng.gauss(0, 8)
        true_p.append((tx, ty))
        dr_p.append((dx, dy))
        fx_p.append((cx, cy))
        err_dr.append(math.hypot(dx - tx, dy - ty))
        err_fx.append(math.hypot(cx - tx, cy - ty))
    return true_p, dr_p, fx_p, err_dr, err_fx


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.10, 0.50, 0.74])
    right = fig.add_axes([0.60, 0.10, 0.39, 0.74])
    true_p, dr_p, fx_p, e1, e2 = simulate()
    left.plot(*zip(*true_p), color=sf.INK, lw=2.4, label=t("실제 항로", "true course"))
    left.plot(*zip(*dr_p), color=sf.RED, lw=2, ls="--", label=t("추측 항법만 (계속 어긋남)", "dead reckoning only (keeps drifting)"))
    left.plot(*zip(*fx_p), color=sf.GREEN, lw=2, label=t("20일째부터 시계로 위치 고침", "with clock fixes from day 20"))
    left.scatter([0], [0], color=sf.INDIGO, s=60, zorder=4)
    left.text(90, 90, t("출발", "start"), fontsize=9.5, color=sf.INDIGO)
    left.scatter([true_p[-1][0]], [true_p[-1][1]], color=sf.INK, s=50, zorder=4)
    left.set_aspect("equal")
    left.set_xlabel(t("동쪽으로 (해리)", "eastward (nautical miles)"), fontsize=9.5)
    left.set_ylabel(t("북쪽으로 (해리)", "northward (nautical miles)"), fontsize=9.5)
    left.tick_params(labelsize=9)
    left.grid(alpha=0.3)
    left.legend(fontsize=9, loc="upper left", frameon=True, facecolor=sf.PAPER, edgecolor=sf.LINE)
    left.set_title(t("항해 시뮬레이션: 위에서 본 항로", "A simulated voyage, seen from above"), fontsize=10.5)

    days = list(range(len(e1)))
    right.plot(days, e1, color=sf.RED, lw=2.2, ls="--", label=t("추측 항법만", "dead reckoning only"))
    right.plot(days, e2, color=sf.GREEN, lw=2.2, label=t("시계로 고침", "with clock fixes"))
    right.axvline(20, color=sf.MUTED, lw=1, ls=":")
    right.text(20.6, max(e1) * 0.92, t("고치기 시작", "fixes begin"), fontsize=9.5, color=sf.MUTED)
    right.set_xlabel(t("항해 일수", "days at sea"), fontsize=9.5)
    right.set_ylabel(t("실제 위치와의 거리 (해리)", "distance from true position (nautical miles)"), fontsize=9.5)
    right.tick_params(labelsize=9)
    right.grid(alpha=0.3)
    right.legend(fontsize=9, loc="upper left", frameon=False)
    right.set_title(t("오차는 쌓이다가, 고치면 줄어듭니다", "Error piles up, then fixes cut it back"), fontsize=10.5)
    fig.text(0.5, -0.03, t("이 글을 위해 만든 시뮬레이션입니다(실제 항해 기록이 아닙니다).",
                           "A simulation made for this page, not a record of a real voyage."),
             ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.8, 4.6))
