# Story figure: Dartmouth 1956 and the AI summers and winters.
# The wavy line is a SKETCH of enthusiasm (not data); the dated milestones are checked.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
import numpy as np  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    a = fig.add_axes([0.04, 0.12, 0.94, 0.72])
    a.set_xlim(1950, 2030)
    a.set_ylim(0, 10.8)

    # hand-made enthusiasm sketch: sum of smooth bumps
    x = np.linspace(1950, 2028, 600)

    def bump(c, w, h):
        return h * np.exp(-((x - c) / w) ** 2)

    y = 1.0 + bump(1962, 6, 5.5) + bump(1985, 5, 5.0) + bump(2021, 9, 8.5) + bump(2012, 4, 1.5)
    a.axvspan(1974, 1980, color=sf.INDIGO_SOFT, zorder=0)
    a.axvspan(1987, 2000, color=sf.INDIGO_SOFT, zorder=0)
    a.fill_between(x, 0, y, color=sf.AMBER_SOFT, zorder=1)
    a.plot(x, y, color=sf.AMBER, lw=2.8, zorder=2)

    a.text(1977, 9.6, t("첫 번째\nAI 겨울", "first\nAI winter"), ha="center", va="center",
           fontsize=9.5, color=sf.INDIGO, fontweight="bold")
    a.text(1993.5, 9.6, t("두 번째 AI 겨울", "second AI winter"), ha="center", va="center",
           fontsize=9.5, color=sf.INDIGO, fontweight="bold")

    marks = [
        (1956, t("1956 다트머스\n여름 연구 계획", "1956 Dartmouth\nsummer project"), 6.2, 3.1),
        (1973, t("1973 라이트힐\n보고서", "1973 Lighthill\nreport"), 3.0, 1.2),
        (1987, t("1987 리스프 머신\n시장 붕괴", "1987 Lisp-machine\nmarket collapse"), 6.7, 2.0),
        (2012, t("2012 AlexNet", "2012 AlexNet"), 4.4, 2.6),
        (2022, t("2022 ChatGPT", "2022 ChatGPT"), 9.2, 5.6),
    ]
    for yr, label, ty, ymark in marks:
        yy = float(np.interp(yr, x, y))
        a.plot([yr, yr], [yy, ty - 0.6], color=sf.MUTED, lw=1, zorder=3)
        a.plot([yr], [yy], "o", color=sf.RED, ms=7, zorder=4)
        ha = "right" if yr == 2022 else "center"
        a.text(yr - (1 if yr == 2022 else 0), ty, label, ha=ha, va="bottom", fontsize=9.5,
               color=sf.INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=sf.LINE))

    a.set_yticks([])
    a.set_xticks(range(1950, 2031, 10))
    a.tick_params(labelsize=9.5)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.set_ylabel(t("기대와 관심 (스케치)", "hope and interest (sketch)"), fontsize=10, color=sf.MUTED)
    a.set_title(t("다트머스 이후: AI의 여름과 겨울", "After Dartmouth: the summers and winters of AI"),
                fontsize=12, loc="left")
    fig.text(0.04, 0.01, t("굴곡진 선은 분위기를 그린 스케치이고, 빨간 점의 연도는 확인된 사건입니다. 겨울의 기간은 자료마다 조금씩 다릅니다.",
                           "The wavy line is a sketch of the mood; the years at the red dots are checked events. Winter dates vary a little between sources."),
             fontsize=9, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.8))
