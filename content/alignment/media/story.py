# Story figure: King Midas and the golden touch (Greek myth).
# A simple sketch (not data): the wish as spoken -> what it literally did -> what Midas really wanted.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

GOLD = "#e0a800"


def card(ax, x, title, color):
    ax.add_patch(FancyBboxPatch((x, 0.8), 3.0, 5.2, boxstyle="round,pad=0.05,rounding_size=0.2",
                                fc="white", ec=color, lw=2))
    ax.text(x + 1.5, 6.5, title, ha="center", va="center", fontsize=11, fontweight="bold", color=color)


def hand(ax, cx, cy, color):
    # a plain generic hand: palm and four fingers
    ax.add_patch(Rectangle((cx - 0.45, cy - 0.4), 0.9, 0.7, color=color))
    for i in range(4):
        ax.add_patch(Rectangle((cx - 0.45 + i * 0.25, cy + 0.3), 0.18, 0.55, color=color))
    ax.add_patch(Polygon([(cx - 0.45, cy - 0.1), (cx - 0.9, cy + 0.25), (cx - 0.75, cy + 0.4), (cx - 0.45, cy + 0.2)],
                         color=color))


def draw(fig, ax, t):
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # 1: the wish
    card(ax, 0.1, t("1. 소원", "1. The wish"), sf.INDIGO)
    hand(ax, 1.6, 4.3, GOLD)
    for dx, dy in [(-0.9, 1.0), (0.9, 1.0), (0.0, 1.3)]:
        ax.plot([1.6 + dx * 0.3, 1.6 + dx], [5.3, 5.3 + dy * 0.4], color=GOLD, lw=2)
    ax.text(1.6, 3.1, t("\"내가 만지는 것은\n모두 금이 되게 해 주소서\"", "\"Let everything I touch\nturn to gold\""),
            ha="center", va="center", fontsize=9.5, style="italic")
    ax.text(1.6, 1.4, t("말한 그대로의 소원", "the wish, as spoken"), ha="center", fontsize=9, color=sf.MUTED)

    # 2: the literal result
    card(ax, 3.9, t("2. 소원이 한 일", "2. What it did"), sf.RED)
    ax.add_patch(Ellipse((4.9, 4.7), 1.3, 0.8, fc=GOLD, ec=sf.INK, lw=1.5))            # a loaf, now gold
    ax.add_patch(Polygon([(5.95, 5.1), (6.6, 5.1), (6.45, 4.35), (6.1, 4.35)], fc=GOLD, ec=sf.INK, lw=1.5))
    ax.text(4.9, 4.7, t("빵", "bread"), ha="center", va="center", fontsize=9)
    ax.text(6.28, 3.95, t("물", "water"), ha="center", fontsize=9)
    ax.text(5.4, 3.35, t("먹을 수도 마실 수도 없는 금덩이", "gold he cannot eat or drink"),
            ha="center", va="center", fontsize=9.5)
    ax.text(5.4, 2.5, t("배는 고프고 목은 마름", "hungry and thirsty"), ha="center", fontsize=9.5,
            color=sf.RED, fontweight="bold")
    ax.text(5.4, 1.4, t("소원은 글자 그대로 이루어짐", "the wish came true, literally"), ha="center",
            fontsize=9, color=sf.MUTED)

    # 3: what he wanted
    card(ax, 7.7, t("3. 정말 원한 것", "3. What he wanted"), sf.GREEN)
    ax.add_patch(Ellipse((8.8, 4.6), 1.1, 0.7, fc="#e8c48a", ec=sf.INK, lw=1.5))       # ordinary bread
    ax.add_patch(Polygon([(9.75, 5.0), (10.35, 5.0), (10.2, 4.3), (9.9, 4.3)], fc="#cfe3f5", ec=sf.INK, lw=1.5))
    ax.text(9.2, 3.75, t("부유함, 먹고 마시기,\n평범한 일상", "wealth, food and drink,\nan ordinary life"),
            ha="center", va="center", fontsize=9.5)
    ax.text(9.2, 2.7, t("말하지 않은\n\"당연한 조건\"", "the unspoken\n\"obvious conditions\""), ha="center",
            fontsize=9.5, color=sf.GREEN, fontweight="bold")
    ax.text(9.2, 1.4, t("소원에는 들어 있지 않았음", "never put into the wish"), ha="center", fontsize=9, color=sf.MUTED)

    for x0, x1 in [(3.2, 3.95), (7.0, 7.75)]:
        ax.add_patch(FancyArrowPatch((x0, 3.4), (x1, 3.4), arrowstyle="-|>", mutation_scale=18, color=sf.INK, lw=2))

    ax.text(5.4, 0.2, t("그림은 이야기를 줄여 그린 스케치입니다.", "A sketch of the story, not data."),
            ha="center", fontsize=9, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.6))
