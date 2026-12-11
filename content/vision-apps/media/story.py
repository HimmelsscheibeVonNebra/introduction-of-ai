# Story figure: winning top-5 error of the ImageNet challenge (ILSVRC), 2010-2015.
# Numbers (checked): Russakovsky et al., "ImageNet Large Scale Visual Recognition Challenge"
# (arXiv:1409.0575) for 2010-2014 (28.2, 25.8, 16.42, 11.74, 6.66) and He et al., "Deep Residual
# Learning" (arXiv:1512.03385) for 2015 (3.57). The 2012 runner-up (ISI) had 26.17 (26.2).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402

YEARS = [2010, 2011, 2012, 2013, 2014, 2015]
ERR = [28.2, 25.8, 16.42, 11.74, 6.66, 3.57]
WINNER = {2010: "NEC", 2011: "XRCE", 2012: "AlexNet", 2013: "Clarifai", 2014: "GoogLeNet", 2015: "ResNet"}
RUNNER_UP_2012 = 26.17


def draw(fig, ax, t):
    colors = [sf.MUTED, sf.MUTED, sf.RED, sf.INDIGO, sf.INDIGO, sf.INDIGO]
    bars = ax.bar(range(len(YEARS)), ERR, color=colors, width=0.62, zorder=3)
    for i, (y, e) in enumerate(zip(YEARS, ERR)):
        ax.text(i, e + 0.6, f"{e:.1f}%" if y != 2015 else f"{e:.2f}%", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(len(YEARS)))
    ax.set_xticklabels([f"{y}\n{WINNER[y]}" for y in YEARS], fontsize=10)
    ax.tick_params(axis="x", pad=6, length=0)
    ax.set_ylim(0, 33)
    ax.set_ylabel(t("1위 팀의 top-5 오류율 (%)", "winner's top-5 error (%)"), fontsize=10)
    ax.grid(axis="y", color=sf.LINE, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # 2012 runner-up marker and the drop
    ax.plot([1.69, 2.31], [RUNNER_UP_2012] * 2, color=sf.AMBER, lw=3, zorder=4)
    ax.text(2.35, RUNNER_UP_2012, t("2012년 2위 26.2%", "2012 runner-up 26.2%"),
            va="center", fontsize=9.5, color=sf.INK)
    ax.annotate("", xy=(2, 17.8), xytext=(1, 25.8 + 0.2), arrowprops=dict(arrowstyle="->", color=sf.RED, lw=2))
    ax.text(2.45, 19.2, t("한 해에\n9.4%p 하락", "a drop of\n9.4 points\nin one year"), fontsize=10, color=sf.RED,
            fontweight="bold", ha="left")
    ax.set_title(t("ImageNet 대회: 해마다 1위 팀의 top-5 오류율 (낮을수록 좋음)",
                   "ImageNet challenge: each year's winning top-5 error (lower is better)"), fontsize=11.5)


sf.make(__file__, draw, size=(9, 4.8))
