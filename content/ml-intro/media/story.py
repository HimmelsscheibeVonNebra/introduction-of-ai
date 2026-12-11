# Story figure: Arthur Samuel's checkers program (IBM, 1950s).
# Left: a small drawn checkers board (a made-up position). Right: the learning loop, a sketch of the idea.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.02, 0.36, 0.86])
    right = fig.add_axes([0.40, 0.0, 0.60, 0.9])
    left.set_xlim(0, 8)
    left.set_ylim(0, 8)
    left.set_aspect("equal")
    left.axis("off")
    left.set_title(t("체커판 (예시 장면)", "a checkers board (made-up position)"), fontsize=11)
    for r in range(8):
        for c in range(8):
            dark = (r + c) % 2 == 1
            left.add_patch(Rectangle((c, r), 1, 1, color="#8a5a2b" if dark else "#efe6d2"))
    red = [(0, 1), (2, 1), (1, 2), (4, 3), (3, 2), (6, 1)]      # (col,row) on dark squares
    blue = [(1, 6), (3, 6), (5, 6), (4, 5), (2, 5), (6, 5)]
    for c, r in red:
        left.add_patch(Circle((c + 0.5, r + 0.5), 0.34, color=sf.RED, ec=sf.INK, lw=1))
    for c, r in blue:
        left.add_patch(Circle((c + 0.5, r + 0.5), 0.34, color=sf.BLUE, ec=sf.INK, lw=1))
    left.add_patch(Circle((1.5, 7.5), 0.34, color=sf.BLUE, ec=sf.INK, lw=1))
    left.add_patch(Circle((1.5, 7.5), 0.16, fill=False, ec="white", lw=2))   # a "king" marked by a ring
    left.text(4, -0.55, t("고리가 있는 말 = 왕", "ring = a king"), ha="center", fontsize=9.5, color=sf.MUTED)

    right.set_xlim(0, 10)
    right.set_ylim(0, 8)
    right.axis("off")
    right.set_title(t("배우는 순환 (아이디어를 그린 스케치)", "the learning loop (a sketch of the idea)"), fontsize=11)
    boxes = [
        (5.0, 6.2, t("1. 둔다", "1. Play"), t("프로그램이 한 판을 둔다\n(자기 자신과도)", "the program plays a game\n(also against itself)"), sf.INDIGO),
        (8.0, 2.8, t("2. 점수 매기기", "2. Score"), t("말 수, 왕, 왕이 되기까지의\n거리 등으로 장면에 점수", "rate each position: pieces,\nkings, distance to a king"), sf.AMBER),
        (2.0, 2.8, t("3. 고치기", "3. Adjust"), t("이긴 쪽에 도움이 된 요소의\n비중(가중치)을 조금 올림", "raise the weight of the factors\nthat helped the winning side"), sf.GREEN),
    ]
    for x, y, title, body, col in boxes:
        right.add_patch(FancyBboxPatch((x - 1.9, y - 0.95), 3.8, 1.9, boxstyle="round,pad=0.03,rounding_size=0.2",
                                       fc="white", ec=col, lw=2.5))
        right.text(x, y + 0.5, title, ha="center", va="center", fontsize=11, fontweight="bold", color=sf.INK)
        right.text(x, y - 0.3, body, ha="center", va="center", fontsize=9, color=sf.INK)
    for a, b, rad in [((6.2, 5.35), (8.0, 3.85), -0.25), ((6.1, 2.8), (3.9, 2.8), 0.0), ((2.0, 3.85), (3.8, 5.35), -0.25)]:
        right.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=18, lw=2.2, color=sf.MUTED,
                                        connectionstyle=f"arc3,rad={rad}"))
    right.text(5, 0.7, t("이 순환을 되풀이할수록 점수 매기는 솜씨가 나아집니다",
                         "the more times the loop repeats, the better the scoring gets"),
               ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.4))
