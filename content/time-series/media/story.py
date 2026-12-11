# Story figure: Richardson's hand-made forecast for 20 May 1910 (published 1922) and a short timeline.
# Left (checked, Peter Lynch's account of Richardson's forecast): the 6-hour pressure change Richardson
# computed was +145 hPa, while the barometer was in fact steady; Lynch later showed that after the
# data are smoothed ("initialised") the same method gives -0.9 hPa per 6 hours.
# Right: dates only (1 Aug 1861 first public forecast in The Times, FitzRoy; 20 May 1910 observations;
# 1922 Weather Prediction by Numerical Process; 1950 ENIAC, first computer forecasts).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.06, 0.12, 0.40, 0.72])
    right = fig.add_axes([0.54, 0.12, 0.44, 0.72])

    vals = [145, 0, -0.9]
    cols = [sf.RED, sf.GREEN, sf.INDIGO]
    labels = [t("리처드슨이\n계산한 값", "Richardson's\ncalculation"),
              t("실제\n(기압계는 안정)", "what happened\n(barometer steady)"),
              t("자료를 매끄럽게\n다듬은 뒤 같은 방법", "same method, data\nsmoothed first")]
    left.bar(range(3), vals, color=cols, width=0.6, zorder=3)
    left.axhline(0, color=sf.INK, lw=1)
    left.text(0, 149, "+145", ha="center", fontsize=11, fontweight="bold", color=sf.RED)
    left.text(1, 5, t("≈ 0", "≈ 0"), ha="center", fontsize=11, fontweight="bold", color=sf.GREEN)
    left.text(2, 5, "−0.9", ha="center", fontsize=11, fontweight="bold", color=sf.INDIGO)
    left.set_xticks(range(3))
    left.set_xticklabels(labels, fontsize=9)
    left.set_ylim(-12, 168)
    left.set_ylabel(t("6시간 동안의 기압 변화 (hPa)", "pressure change in 6 hours (hPa)"), fontsize=9.5)
    left.grid(axis="y", color=sf.LINE, lw=0.6, zorder=0)
    for s in ("top", "right"):
        left.spines[s].set_visible(False)
    left.set_title(t("손으로 한 첫 수치 예보 (1910년 5월 20일 자료)", "The first hand-made numerical forecast (data of 20 May 1910)"),
                   fontsize=10.5)

    right.set_xlim(1850, 1960)
    right.set_ylim(0, 10)
    right.axis("off")
    right.plot([1855, 1955], [5, 5], color=sf.INK, lw=2)
    events = [(1861, t("1861\n피츠로이: 《타임스》에\n첫 공개 일기예보", "1861\nFitzRoy: first public\nforecast, in The Times"), 1, sf.AMBER),
              (1910, t("1910\n리처드슨이 예보에\n쓴 관측 자료", "1910\nobservations Richardson\nused"), -1, sf.MUTED),
              (1922, t("1922\n리처드슨의 책\n《수치적 방법에 의한\n날씨 예측》", "1922\nRichardson's book\nWeather Prediction by\nNumerical Process"), 1, sf.RED),
              (1950, t("1950\nENIAC: 컴퓨터가 만든\n첫 일기예보", "1950\nENIAC: first forecasts\nmade by computer"), -1, sf.INDIGO)]
    for x, label, side, c in events:
        right.plot([x], [5], "o", ms=11, color=c, zorder=4)
        y0, y1 = (5.4, 6.5) if side > 0 else (4.6, 3.5)
        right.plot([x, x], [y0, y1], color=c, lw=1.6)
        right.text(x, y1 + (0.25 if side > 0 else -0.25), label, ha="center", va="bottom" if side > 0 else "top",
                   fontsize=9, color=sf.INK)
    right.set_title(t("날짜로 본 이야기", "The story in dates"), fontsize=10.5)


sf.make(__file__, draw, size=(10, 4.8))
