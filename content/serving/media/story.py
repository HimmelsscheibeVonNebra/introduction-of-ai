# Story figure: Erlang and queueing (Copenhagen telephone exchange, 1909 onward).
# Waiting time against load, computed in this script:
#   lines = textbook formulas for one server (M/M/1 and M/D/1), dots = a small simulation of M/M/1.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def simulate_mm1(rho, n=200_000, seed=1):
    """Mean wait in the queue (in units of the mean service time) by Lindley's recursion."""
    rng = np.random.default_rng(seed)
    arrive = rng.exponential(1.0 / rho, n)     # gaps between arrivals
    serve = rng.exponential(1.0, n)            # service times, mean 1
    w, total = 0.0, 0.0
    for a, s in zip(arrive[1:], serve[:-1]):
        w = max(0.0, w + s - a)
        total += w
    return total / (n - 1)


def draw(fig, ax, t):
    rho = np.linspace(0.02, 0.96, 300)
    mm1 = rho / (1 - rho)
    md1 = rho / (2 * (1 - rho))
    ax.plot(rho * 100, mm1, color=sf.RED, lw=2.4, label=t("통화 길이가 제각각일 때 (공식)", "random call lengths (formula)"))
    ax.plot(rho * 100, md1, color=sf.BLUE, lw=2.0, ls="--", label=t("통화 길이가 일정할 때 (공식)", "constant call length (formula)"))
    pts = [0.3, 0.5, 0.7, 0.8, 0.9]
    sim = [simulate_mm1(r) for r in pts]
    ax.scatter([p * 100 for p in pts], sim, color=sf.INK, zorder=5, s=34,
               label=t("작은 모의실험 (점)", "small simulation (dots)"))
    for r in (0.5, 0.8, 0.9):
        v = r / (1 - r)
        ax.annotate(t(f"부하 {int(r*100)}%: 평균 {v:.0f}배", f"load {int(r*100)}%: {v:.0f}x"),
                    (r * 100, v), textcoords="offset points", xytext=(-8, 12), ha="right", fontsize=9.5, color=sf.INK)
    ax.axvspan(85, 100, color=sf.AMBER_SOFT, zorder=0)
    ax.text(88.5, 17.5, t("가득 차기\n직전", "close to\nfull"), ha="center", va="top", fontsize=9.5, color=sf.MUTED)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.set_xlabel(t("부하: 회선(서버)이 바쁜 시간의 비율 (%)", "load: share of time the line (server) is busy (%)"), fontsize=10)
    ax.set_ylabel(t("평균 대기 시간 (통화 1회 길이의 몇 배)", "average wait (multiples of one call's length)"), fontsize=10)
    ax.set_title(t("부하가 100%에 가까워질수록 기다림은 급격히 늘어납니다",
                   "Waiting time shoots up as the load nears 100%"), fontsize=11.5)
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    ax.grid(color=sf.LINE, alpha=0.5, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


sf.make(__file__, draw, size=(8.5, 4.6))
