# Story figure: Deep Space 1 / Remote Agent (May 1999).
# A sketch (not data) of a plan timeline: the plan runs, one step stalls, the planner makes a new plan.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402


def bar(ax, x, y, w, label, color, text="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.7, boxstyle="round,pad=0.02,rounding_size=0.12",
                                color=color, lw=0))
    ax.text(x + w / 2, y + 0.35, label, ha="center", va="center", fontsize=9.5, color=text)


def draw(fig, ax, t):
    fig.clear()
    ax = fig.add_axes([0, 0, 1, 0.9])
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(t("계획이 멈추고, 새 계획을 세우다 (스케치, 실제 일정이 아님)",
                   "The plan stalls and a new plan is made (sketch, not the real schedule)"), fontsize=11.5)

    # time axis
    ax.annotate("", xy=(19.6, 0.9), xytext=(0.4, 0.9), arrowprops=dict(arrowstyle="->", color=sf.MUTED, lw=1.5))
    ax.text(19.6, 0.35, t("시간", "time"), ha="right", fontsize=9.5, color=sf.MUTED)

    # first plan
    ax.text(0.4, 7.4, t("계획 1", "Plan 1"), fontsize=10.5, fontweight="bold", color=sf.INDIGO)
    bar(ax, 0.4, 6.2, 3.2, t("카메라 촬영", "take pictures"), sf.INDIGO)
    bar(ax, 3.8, 6.2, 3.0, t("이온 엔진 켜기", "ion engine on"), sf.INDIGO)
    bar(ax, 7.0, 6.2, 3.0, t("이온 엔진 끄기", "ion engine off"), sf.INDIGO_SOFT, sf.INK)
    ax.add_patch(Rectangle((7.0, 6.2), 3.0, 0.7, fill=False, ls="--", ec=sf.INDIGO, lw=1.2))
    ax.text(8.5, 5.75, t("이 단계가 실행되지 않음", "this step never ran"), ha="center", fontsize=9, color=sf.RED)

    # problem marker
    ax.plot([7.0, 7.0], [1.3, 7.1], color=sf.RED, lw=2, ls=":")
    ax.text(7.0, 4.7, t("문제:\n소프트웨어 안의 타이밍 오류로\n프로그램이 멈춤", "the problem:\na timing error inside the software\nleft the program waiting"),
            ha="center", va="center", fontsize=9.5, color=sf.RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc=sf.PAPER, ec=sf.RED))

    # earth team
    ax.text(12.4, 4.7, t("지상 팀: 대기 모드로 두고\n기록을 내려받아 원인 확인", "ground team: put it on standby,\nread the logs, find the cause"),
            ha="left", va="center", fontsize=9.5, color=sf.INK,
            bbox=dict(boxstyle="round,pad=0.4", fc=sf.AMBER_SOFT, ec=sf.AMBER))

    # second plan
    ax.text(10.8, 3.3, t("계획 2 (새로 세움)", "Plan 2 (made anew)"), fontsize=10.5, fontweight="bold", color=sf.GREEN)
    bar(ax, 10.8, 2.0, 4.2, t("남은 목표 다시 계획", "plan the remaining goals"), sf.GREEN)
    bar(ax, 15.2, 2.0, 4.0, t("계획대로 실행", "run the plan"), sf.GREEN)
    ax.annotate("", xy=(10.7, 2.35), xytext=(10.2, 6.5), arrowprops=dict(arrowstyle="->", color=sf.GREEN, lw=1.5,
                                                                       connectionstyle="arc3,rad=0.3"))
    ax.text(0.4, 3.0, t("계획 1은 5월 17~18일,\n계획 2는 5월 21일", "Plan 1: 17-18 May,\nplan 2: 21 May"),
            fontsize=9.5, color=sf.MUTED, va="center")


sf.make(__file__, draw, size=(9.5, 4.6))
