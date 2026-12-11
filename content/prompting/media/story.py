# Story figure: commedia dell'arte (16th-century Italy).
# A sketch (not data): a short scenario card + stock roles -> improvised scenes that differ each night.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


def box(ax, x, y, w, h, fc="white", ec=sf.LINE, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15", fc=fc, ec=ec, lw=lw))


def draw(fig, ax, t):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    # 1: the scenario card
    ax.text(1.7, 7.0, t("1. 줄거리 카드", "1. The scenario card"), ha="center", fontsize=11, fontweight="bold", color=sf.INDIGO)
    box(ax, 0.2, 1.0, 3.0, 5.4, fc="#fffdf5", ec=sf.INDIGO, lw=2)
    lines = [t("장소: 광장", "Place: the square"),
             t("1. 하인이 배가 고프다", "1. The servant is hungry"),
             t("2. 노인은 돈을 아낀다", "2. The old man is stingy"),
             t("3. 하녀가 꾀를 낸다", "3. The maid has a plan"),
             t("4. 모두 소동, 해피엔딩", "4. Chaos, happy ending")]
    for i, s in enumerate(lines):
        ax.text(0.45, 5.7 - i * 0.78, s, fontsize=9.5, va="center")
    ax.text(1.7, 1.45, t("대사는 없음, 줄거리만", "no lines, only the outline"), ha="center", fontsize=9, color=sf.MUTED)

    # 2: stock roles
    ax.text(5.7, 7.0, t("2. 정해진 배역", "2. Stock roles"), ha="center", fontsize=11, fontweight="bold", color="#b9770e")
    roles = [(t("아를레키노", "Arlecchino"), t("재빠르고 배고픈 하인", "hungry servant")),
             (t("판탈로네", "Pantalone"), t("깐깐한 늙은 상인", "stingy old man")),
             (t("콜롬비나", "Colombina"), t("영리한 하녀", "clever maid"))]
    for i, (name, desc) in enumerate(roles):
        y = 4.9 - i * 1.75
        box(ax, 4.1, y, 3.2, 1.45, ec=sf.AMBER, lw=2)
        ax.add_patch(Circle((4.75, y + 0.72), 0.34, fc=sf.AMBER_SOFT, ec=sf.AMBER, lw=1.5))   # plain mask-shaped disc
        ax.text(5.2, y + 1.0, name, fontsize=10, fontweight="bold", va="center")
        ax.text(5.2, y + 0.45, desc, fontsize=9, va="center", color=sf.MUTED)

    # 3: improvised scenes
    ax.text(10.0, 7.0, t("3. 즉흥 공연", "3. Improvised scenes"), ha="center", fontsize=11, fontweight="bold", color=sf.GREEN)
    for i, (night, s1, s2) in enumerate([
            (t("월요일 공연", "Monday show"), t("\"빵 냄새가 나는데요, 나리?\"", "\"Is that bread I smell, sir?\""),
             t("\"빵은 없다. 나가라!\"", "\"No bread. Out!\"")),
            (t("금요일 공연", "Friday show"), t("\"수프 한 숟갈만요!\"", "\"Just one spoon of soup!\""),
             t("\"숟가락도 돈이다!\"", "\"Spoons cost money!\""))]):
        y0 = 4.0 - i * 2.9          # bottom of this scene box
        box(ax, 8.4, y0, 3.4, 2.4, fc="#f1faf5", ec=sf.GREEN, lw=2)
        ax.text(10.1, y0 + 2.0, night, ha="center", va="center", fontsize=9.5, fontweight="bold", color=sf.GREEN)
        ax.text(8.6, y0 + 1.3, s1, fontsize=9, va="center")
        ax.text(8.6, y0 + 0.75, s2, fontsize=9, va="center")
        ax.text(10.1, y0 + 0.25, t("같은 줄거리, 다른 말", "same plot, different words"), ha="center",
                va="center", fontsize=8.5, color=sf.MUTED)

    for x0, x1 in [(3.3, 4.0), (7.4, 8.3)]:
        ax.add_patch(FancyArrowPatch((x0, 3.7), (x1, 3.7), arrowstyle="-|>", mutation_scale=18, color=sf.INK, lw=2))
    ax.text(6.0, 0.35, t("이야기를 줄여 그린 스케치입니다. 대사는 지어낸 예입니다.",
                         "A sketch of the idea, not data. The lines are made-up examples."),
            ha="center", fontsize=9, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.8))
