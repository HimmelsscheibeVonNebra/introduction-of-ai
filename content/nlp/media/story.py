# Story figure: machine translation, promise versus progress (timeline of checked dates).
# Dates (checked): 7 Jan 1954 Georgetown-IBM demonstration (>60 Russian sentences, about 250 word
# stems/endings, 6 rules; the authors said the problem could be solved in 3-5 years, i.e. 1957-1959);
# 1966 ALPAC report (funding cut sharply); 28 Apr 2006 Google Translate starts (statistical);
# 15 Nov 2016 Google announces the switch to neural machine translation.
# The promise band is simply 1954+3 to 1954+5 years. Heights are not data.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


def draw(fig, ax, t):
    ax.set_xlim(1948, 2024)
    ax.set_ylim(-5.2, 5.2)
    ax.axis("off")
    ax.plot([1950, 2020], [0, 0], color=sf.INK, lw=2.2)
    for y in range(1950, 2021, 10):
        ax.plot([y, y], [-0.15, 0.15], color=sf.INK, lw=1.5)
        ax.text(y, -0.55, str(y), ha="center", fontsize=9.5, color=sf.MUTED)

    # the promise
    ax.add_patch(Rectangle((1957, 0.1), 2, 0.9, color=sf.AMBER, zorder=2))
    ax.text(1960, 0.2, t("약속: \"3~5년 안에\"\n(1957~1959)", "Promise: \"in 3 to 5 years\"\n(1957 to 1959)"),
            ha="left", va="bottom", fontsize=10, fontweight="bold")
    ax.plot([1954, 1954], [0, 3.2], color=sf.AMBER, lw=1.6)
    ax.plot([1954], [0], "o", color=sf.AMBER, ms=11, zorder=4)
    ax.text(1954.6, 3.6, t("1954 조지타운-IBM 시연\n러시아어 문장 60여 개, 낱말 약 250개,\n규칙 6개", 
                           "1954 Georgetown-IBM demo\n60+ Russian sentences, about\n250 words and endings, 6 rules"),
            ha="left", va="center", fontsize=9.5)

    # what followed
    events = [(1966, -3.0, sf.RED, t("1966 ALPAC 보고서\n기대에 못 미침 → 연구비\n대폭 삭감", "1966 ALPAC report\nfell short of hopes → funding\ncut sharply")),
              (2006, -3.0, sf.INDIGO, t("2006 구글 번역 시작\n(통계 방식)", "2006 Google Translate\nstarts (statistical)")),
              (2016, -1.6, sf.GREEN, t("2016 신경망\n번역으로 전환", "2016 switch to\nneural translation"))]
    for x, yy, c, label in events:
        ax.plot([x, x], [0, yy + 0.5], color=c, lw=1.6)
        ax.plot([x], [0], "o", color=c, ms=11, zorder=4)
        ax.text(x, yy, label, ha="center", va="top", fontsize=9.5)
    ax.set_title(t("기계 번역: 약속과 현실 (날짜는 확인된 것, 높이는 의미 없음)",
                   "Machine translation: promise and reality (dates checked, heights mean nothing)"),
                 fontsize=11.5)


sf.make(__file__, draw, size=(9.5, 4.6))
