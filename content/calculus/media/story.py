# Story figure: Zeno's Achilles and the tortoise (5th century BC) and the idea of a limit.
# Achilles runs twice as fast as the tortoise; the tortoise starts 1 unit ahead (a made-up example).
# Each gap Achilles must close is half the previous one: 1, 1/2, 1/4, ... The script adds them up.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.05, 0.12, 0.40, 0.75])
    right = fig.add_axes([0.58, 0.12, 0.40, 0.75])
    n = 8
    steps = list(range(1, n + 1))
    gaps = [1 / 2 ** (k - 1) for k in steps]          # 1, 1/2, 1/4, ...
    totals = []
    s = 0.0
    for g in gaps:
        s += g
        totals.append(s)

    left.bar(steps, gaps, color=sf.AMBER, edgecolor=sf.INK, width=0.7)
    for k, g in zip(steps, gaps):
        left.text(k, g + 0.03, "1" if g == 1 else f"1/{int(round(1 / g))}", ha="center", fontsize=9)
    left.set_xticks(steps)
    left.set_xlabel(t("몇 번째 따라잡기", "catch-up round"), fontsize=10)
    left.set_ylabel(t("그 단계에서 줄여야 할 거리", "gap to close in that round"), fontsize=10)
    left.set_title(t("거리는 매번 절반이 됩니다", "Each gap is half the one before"), fontsize=11.5)
    left.set_ylim(0, 1.2)
    for sp in ("top", "right"):
        left.spines[sp].set_visible(False)

    right.axhline(2, color=sf.RED, ls="--", lw=1.8)
    right.text(n + 0.4, 2.04, t("한계: 2 (여기서 따라잡음)", "limit: 2 (the catch-up point)"),
               ha="right", va="bottom", fontsize=9.5, color=sf.RED, fontweight="bold")
    right.plot(steps, totals, "o-", color=sf.INDIGO, lw=2.2, ms=6)
    for k, v in zip(steps, totals):
        if k in (1, 2, 3, 8):
            right.text(k, v - 0.17, f"{v:.3f}".rstrip("0").rstrip("."), ha="center", fontsize=9, color=sf.INDIGO)
    right.set_xticks(steps)
    right.set_ylim(0, 2.35)
    right.set_xlabel(t("몇 번째 따라잡기", "catch-up round"), fontsize=10)
    right.set_ylabel(t("지금까지 달린 거리의 합", "running total of the gaps"), fontsize=10)
    right.set_title(t("끝없이 더해도 합은 2를 넘지 않습니다", "Added forever, the total never passes 2"), fontsize=11.5)
    for sp in ("top", "right"):
        right.spines[sp].set_visible(False)
    fig.text(0.5, -0.07, t("예: 아킬레우스가 거북이보다 두 배 빠르고, 거북이가 1만큼 앞에서 출발 (가정한 숫자)",
                         "Example: Achilles is twice as fast and the tortoise starts 1 unit ahead (assumed numbers)"),
             ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.4))
