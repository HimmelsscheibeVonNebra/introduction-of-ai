# Story figure: a timeline of the repeated discoveries of backpropagation.
# Checked years (Wikipedia "Backpropagation" and "History of artificial neural networks"; Nature 323, Oct 1986):
# Kelley 1960, Dreyfus 1962, Linnainmaa 1970 (master's thesis), Werbos 1974 (PhD thesis), Parker 1985 (report),
# Rumelhart-Hinton-Williams 1986 (Nature). The chain rule itself goes back to Leibniz (1676).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def draw(fig, ax, t):
    ax.set_xlim(1956, 1992)
    ax.set_ylim(-4.6, 4.6)
    ax.axis("off")
    ax.plot([1957, 1991], [0, 0], color=sf.INK, lw=2.2, zorder=1)
    for yr in range(1960, 1991, 10):
        ax.plot([yr, yr], [-0.15, 0.15], color=sf.INK, lw=2)
        ax.text(yr, -0.55, str(yr), ha="center", va="top", fontsize=10, color=sf.MUTED)
    events = [
        (1960, -2.0, t("켈리 1960\n(최적 비행 경로)", "Kelley 1960\n(optimal flight paths)"), sf.BLUE),
        (1962, 2.2, t("드레이퍼스 1962\n(연쇄 법칙으로 유도)", "Dreyfus 1962\n(derived with the chain rule)"), sf.BLUE),
        (1970, -3.7, t("리나인마 1970\n(석사 논문, 핀란드)", "Linnainmaa 1970\n(master's thesis, Finland)"), sf.INDIGO),
        (1974, 2.2, t("워보스 1974\n(박사 논문, 하버드)", "Werbos 1974\n(PhD thesis, Harvard)"), sf.INDIGO),
        (1985, -2.0, t("파커 1985\n(기술 보고서)", "Parker 1985\n(technical report)"), sf.BLUE),
        (1986, 2.2, t("럼멜하트·힌턴·윌리엄스 1986\n(《네이처》 논문)", "Rumelhart, Hinton, Williams 1986\n(paper in Nature)"), sf.RED),
    ]
    for yr, y, label, color in events:
        ax.plot([yr, yr], [0, y - (0.55 if y > 0 else -0.55)], color=color, lw=1.4, zorder=1)
        ax.plot([yr], [0], marker="o", ms=9, color=color, zorder=3)
        ax.text(yr, y, label, ha="center", va="center", fontsize=9.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1))
    ax.text(1991.5, 4.3, t("연쇄 법칙 자체는 라이프니츠(1676)까지 거슬러 올라갑니다",
                            "The chain rule itself goes back to Leibniz (1676)"),
            fontsize=9.5, color=sf.MUTED, ha="right")
    ax.set_title(t("역전파: 여러 번 따로 발견되었다 (연도는 확인한 값)",
                   "Backpropagation: found again and again (years checked)"), fontsize=11.5)


sf.make(__file__, draw, size=(9.5, 4.6))
