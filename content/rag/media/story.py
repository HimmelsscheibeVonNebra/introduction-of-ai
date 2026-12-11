# Story figure: Vannevar Bush's memex ("As We May Think", 1945).
# A sketch (not data) of the desk as Bush described it: a store of documents, a screen, and "trails" linking documents.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402


def draw(fig, ax, t):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # the desk
    ax.add_patch(Polygon([(0.3, 0.6), (11.7, 0.6), (11.2, 1.5), (0.8, 1.5)], fc="#d9c3a0", ec=sf.INK, lw=1.5))
    ax.add_patch(Rectangle((1.0, 0.0), 0.3, 0.6, fc="#b99a6b", ec=sf.INK, lw=1.2))
    ax.add_patch(Rectangle((10.7, 0.0), 0.3, 0.6, fc="#b99a6b", ec=sf.INK, lw=1.2))
    ax.text(6.0, 0.95, t("메멕스 (책상 모양의 기억 보조 기계)", "the memex (a desk-shaped memory aid)"), ha="center", va="center", fontsize=9.5)

    # the store of documents (inside the desk)
    ax.add_patch(FancyBboxPatch((0.5, 1.8), 3.6, 4.8, boxstyle="round,pad=0.05,rounding_size=0.15", fc="white", ec=sf.INDIGO, lw=2))
    ax.text(2.3, 6.95, t("저장된 문서 (마이크로필름)", "store of documents (microfilm)"), ha="center", fontsize=10, fontweight="bold", color=sf.INDIGO)
    docs = {"A": (1.1, 5.0), "B": (2.9, 5.4), "C": (1.2, 3.2), "D": (2.9, 3.3), "E": (2.0, 2.2)}
    for k, (x, y) in docs.items():
        ax.add_patch(Rectangle((x, y), 0.9, 0.9, fc=sf.INDIGO_SOFT, ec=sf.INDIGO, lw=1.3))
        ax.text(x + 0.45, y + 0.45, k, ha="center", va="center", fontsize=10, fontweight="bold")

    # trails
    trail = [("A", "C", 0.3, sf.RED), ("C", "D", -0.3, sf.RED), ("D", "B", 0.3, sf.RED), ("A", "B", -0.3, sf.GREEN),
             ("C", "E", 0.3, sf.GREEN)]
    for a, b, rad, col in trail:
        pa = (docs[a][0] + 0.45, docs[a][1] + 0.45)
        pb = (docs[b][0] + 0.45, docs[b][1] + 0.45)
        ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle="-|>", mutation_scale=12, lw=2.0, color=col,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=16, shrinkB=16))

    # the screen
    ax.add_patch(FancyBboxPatch((5.2, 3.0), 3.0, 3.0, boxstyle="round,pad=0.05,rounding_size=0.15", fc="#f1faf5", ec=sf.GREEN, lw=2))
    ax.text(6.7, 6.95, t("화면", "screen"), ha="center", fontsize=10, fontweight="bold", color=sf.GREEN)
    ax.text(6.7, 5.5, t("문서 C", "document C"), ha="center", fontsize=10, fontweight="bold")
    for i in range(4):
        ax.plot([5.5, 7.9 - (0.5 if i == 3 else 0)], [4.9 - i * 0.4] * 2, color=sf.LINE, lw=3)
    ax.text(6.7, 3.25, t("다음: D  ·  E", "next: D  ·  E"), ha="center", fontsize=9, color=sf.MUTED)
    ax.add_patch(FancyArrowPatch((4.2, 4.0), (5.15, 4.5), arrowstyle="-|>", mutation_scale=16, lw=2, color=sf.INK))

    # the reader's request
    ax.add_patch(FancyBboxPatch((9.0, 4.6), 2.8, 1.4, boxstyle="round,pad=0.05,rounding_size=0.15", fc=sf.AMBER_SOFT, ec=sf.AMBER, lw=2))
    ax.text(10.4, 5.3, t("주제를 말하면\n관련 문서가 바로 나옴", "name a topic and\nrelated items appear"), ha="center", va="center", fontsize=9.5)
    ax.add_patch(FancyArrowPatch((9.0, 5.0), (8.3, 4.7), arrowstyle="-|>", mutation_scale=16, lw=2, color=sf.INK))

    # legend
    ax.add_patch(FancyArrowPatch((8.9, 3.6), (9.7, 3.6), arrowstyle="-|>", mutation_scale=12, lw=2.0, color=sf.RED))
    ax.text(9.85, 3.6, t("내가 만든 길(트레일)", "a trail I made"), va="center", fontsize=9.5)
    ax.add_patch(FancyArrowPatch((8.9, 3.0), (9.7, 3.0), arrowstyle="-|>", mutation_scale=12, lw=2.0, color=sf.GREEN))
    ax.text(9.85, 3.0, t("다른 길", "another trail"), va="center", fontsize=9.5)
    ax.text(6.0, 7.75, t("이야기를 줄여 그린 스케치입니다.", "A sketch of the idea, not data."), ha="center", fontsize=9, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 5.0))
