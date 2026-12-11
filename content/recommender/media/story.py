# Story figure: progress toward the Netflix Prize's 10% line.
# Checked numbers (Wikipedia "Netflix Prize"): Cinematch quiz-set RMSE 0.9514; milestone quiz RMSEs below.
# The percent improvement is computed here as (0.9514 - rmse) / 0.9514, which reproduces the published
# 8.43% (2007 Progress Prize), 10.05% (BellKor's Pragmatic Chaos, 26 Jun 2009), 10.09% and 10.10% (final board).
# The steps are equally spaced (not to a time scale).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402

BASE = 0.9514


def pct(rmse):
    return 100 * (BASE - rmse) / BASE


def draw(fig, ax, t):
    steps = [
        (t("2006.10\n시작", "Oct 2006\nstart"), 0.9514),
        (t("2007.11\n1차 진보상", "Nov 2007\nProgress Prize"), 0.8712),
        (t("2008\n2차 진보상", "2008\nProgress Prize"), 0.8616),
        (t("2009.6.26\nBellKor's\nPragmatic Chaos", "26 Jun 2009\nBellKor's\nPragmatic Chaos"), 0.8558),
        (t("2009.7.26\n마감", "26 Jul 2009\nclosing day"), 0.8553),
    ]
    xs = list(range(len(steps)))
    ys = [pct(r) for _, r in steps]
    ax.plot(xs, ys, color=sf.INDIGO, lw=2.5, marker="o", ms=8, zorder=3)
    ax.axhline(10, color=sf.RED, lw=1.8, ls="--")
    ax.text(0.0, 10.25, t("목표: 넷플릭스 자체 시스템보다 10% 개선 (상금 100만 달러)",
                          "goal: 10% better than Netflix's own system ($1 million)"),
            fontsize=9.5, color=sf.RED, ha="left")
    for x, y in zip(xs, ys):
        if x == 0:
            ax.text(x + 0.06, y + 0.35, f"{y:.2f}%", ha="left", fontsize=10.5, fontweight="bold")
        elif x == len(xs) - 1:
            ax.text(x - 0.08, y - 1.0, t(f"앙상블 {y:.2f}%\n(BellKor 팀 10.09%)", f"The Ensemble {y:.2f}%\n(BellKor team 10.09%)"),
                    ha="right", fontsize=9.5, fontweight="bold", va="top")
        elif x == 3:
            ax.text(x, y + 0.55, f"{y:.2f}%", ha="center", fontsize=10.5, fontweight="bold")
        else:
            ax.text(x + 0.05, y - 0.9, f"{y:.2f}%", ha="left", fontsize=10.5, fontweight="bold", va="top")
    ax.annotate(t("제출 시각이 20분 빨랐던\nBellKor 팀이 우승", "BellKor's team submitted\n20 minutes earlier and won"),
                xy=(4, pct(0.8554)), xytext=(3.1, 4.2), fontsize=9.5, color=sf.INK,
                arrowprops=dict(arrowstyle="->", color=sf.MUTED))
    ax.set_xticks(xs)
    ax.set_xticklabels([s for s, _ in steps], fontsize=9.5)
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(-0.5, 12)
    ax.set_ylabel(t("넷플릭스 시스템 대비 개선율 (%)", "improvement over Netflix's system (%)"), fontsize=10)
    ax.set_title(t("넷플릭스 프라이즈: 10% 선을 향한 길 (단계 간격은 시간 비례가 아님)",
                   "The Netflix Prize: the road to the 10% line (steps not to a time scale)"), fontsize=11.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


sf.make(__file__, draw, size=(9, 4.8))
