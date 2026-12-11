# Story figure: Hearsay-II and its blackboard (Carnegie Mellon, 1970s).
# A sketch (not data): four blackboard levels, specialists that read and write them, and a made-up example of
# competing guesses (real Hearsay-II had more levels and many more specialists).
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


def rbox(ax, x, y, w, h, fc, ec, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=fc, ec=ec, lw=lw))


def draw(fig, ax, t):
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # the blackboard
    ax.add_patch(Rectangle((3.4, 1.0), 6.2, 6.4, fc="#2f4a40", ec="#8a5a2b", lw=4))
    ax.text(6.5, 7.75, t("칠판 (모두가 함께 보는 공간)", "the blackboard (shared by all)"),
            ha="center", fontsize=10.5, fontweight="bold")
    levels = [  # (y, label)
        (1.25, t("소리 조각", "sound")),
        (2.95, t("음절", "syllables")),
        (4.65, t("단어", "words")),
        (6.0, t("구절", "phrases"))]
    for i, (y, lab) in enumerate(levels):
        ax.plot([3.5, 9.5], [y + (1.55 if i < 3 else 1.25)] * 2, color="#9db3a8", lw=1, ls=":") if i < 3 else None
    chalk = "#f3f0e6"
    # level 1: sound (a made-up waveform)
    xs = np.linspace(3.8, 9.2, 200)
    ys = 1.9 + 0.28 * np.sin(xs * 9) * np.sin(xs * 1.7) ** 2
    ax.plot(xs, ys, color=chalk, lw=1.4)
    # level 2: syllables
    for k, s in enumerate(["wich", "ships", "ar", "in", "port"]):
        ax.text(4.3 + k * 1.2, 3.55, s, ha="center", va="center", fontsize=9.5, color=chalk,
                bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=chalk, lw=1))
    # level 3: words, with a rival guess in grey
    ax.text(4.3, 5.3, "which", ha="center", fontsize=10, color=chalk, bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=chalk))
    ax.text(4.3, 4.85, "witch", ha="center", fontsize=9, color="#8aa097")
    ax.text(5.9, 5.3, "ships", ha="center", fontsize=10, color=chalk, bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=chalk))
    ax.text(5.9, 4.85, "chips", ha="center", fontsize=9, color="#8aa097")
    ax.text(7.5, 5.3, "are", ha="center", fontsize=10, color=chalk, bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=chalk))
    ax.text(7.5, 4.85, "our", ha="center", fontsize=9, color="#8aa097")
    ax.text(9.0, 5.3, "in port", ha="center", fontsize=10, color=chalk, bbox=dict(boxstyle="round,pad=0.25", fc="none", ec=chalk))
    # level 4: phrases
    ax.text(5.1, 6.65, "which ships", ha="center", va="center", fontsize=10, color=sf.AMBER,
            bbox=dict(boxstyle="round,pad=0.3", fc="none", ec=sf.AMBER, lw=1.5))
    ax.text(8.0, 6.65, "are in port", ha="center", va="center", fontsize=10, color=sf.AMBER,
            bbox=dict(boxstyle="round,pad=0.3", fc="none", ec=sf.AMBER, lw=1.5))
    # level names on the left edge of the board
    for y, lab in [(2.2, t("소리 조각", "sound")), (3.55, t("음절", "syllables")), (5.1, t("단어", "words")), (6.65, t("구절", "phrases"))]:
        ax.text(3.2, y, lab, ha="right", va="center", fontsize=9.5, fontweight="bold", color=sf.INK)

    # specialists on the right
    ax.text(11.0, 7.55, t("전문가들", "the specialists"), ha="center", fontsize=10.5, fontweight="bold", color=sf.INDIGO)
    spec = [(2.2, t("소리 전문가", "sound expert")), (3.55, t("음절 전문가", "syllable expert")),
            (5.1, t("단어 전문가", "word expert")), (6.65, t("문법 전문가", "grammar expert"))]
    for y, name in spec:
        rbox(ax, 10.0, y - 0.35, 2.4, 0.7, sf.INDIGO_SOFT, sf.INDIGO)
        ax.text(11.2, y, name, ha="center", va="center", fontsize=9.5)
        ax.add_patch(FancyArrowPatch((10.0, y), (9.65, y), arrowstyle="<|-|>", mutation_scale=12, color=sf.INDIGO, lw=1.8))
    ax.text(6.5, 0.45, t("전문가는 서로 부르지 않고, 칠판만 보고 쓴다", "experts do not call each other: they only read and write the board"),
            ha="center", fontsize=9.5, color=sf.INK)
    ax.text(6.5, -0.15, t("스케치입니다. 예시 문장은 지어낸 것이고, 실제 시스템은 층과 전문가가 더 많았습니다.",
                          "A sketch. The example is made up; the real system had more levels and experts."),
            ha="center", fontsize=9, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 5.2))
