# Story figure: the seven bridges of Königsberg (Euler, 1736).
# Left: a simplified map (two river banks, two islands, seven bridges).
# Right: what Euler kept, four points and seven lines, with each point's number of bridges.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.52, 0.92])
    right = fig.add_axes([0.55, 0.0, 0.45, 0.92])
    for a in (left, right):
        a.set_xlim(0, 10)
        a.set_ylim(0, 8)
        a.axis("off")
        a.set_facecolor(sf.PAPER)

    # --- the map ---
    left.add_patch(Rectangle((0, 2.2), 10, 3.6, color="#cfe3f5"))          # the river
    left.add_patch(Rectangle((0, 5.8), 10, 2.2, color="#efe6d2"))          # north bank
    left.add_patch(Rectangle((0, 0), 10, 2.2, color="#efe6d2"))            # south bank
    left.add_patch(Ellipse((3.3, 4.0), 3.0, 1.6, color="#efe6d2"))         # Kneiphof
    left.add_patch(Ellipse((7.6, 4.0), 2.6, 2.4, color="#efe6d2"))         # Lomse
    bridges = [(2.6, 5.15, 5.85), (4.0, 5.15, 5.85),                        # Kneiphof - north (2)
               (2.6, 2.15, 2.85), (4.0, 2.15, 2.85),                        # Kneiphof - south (2)
               (7.6, 5.15, 5.85), (7.6, 2.15, 2.85)]                        # Lomse - north / south
    for x, y0, y1 in bridges:
        left.add_patch(Rectangle((x - 0.18, y0 - 0.05), 0.36, y1 - y0 + 0.1, color="#8a5a2b"))
    left.add_patch(Rectangle((4.75, 3.82), 1.6, 0.36, color="#8a5a2b"))  # Kneiphof - Lomse
    left.text(5, 6.9, t("북쪽 강변", "north bank"), ha="center", fontsize=11)
    left.text(5, 1.0, t("남쪽 강변", "south bank"), ha="center", fontsize=11)
    left.text(3.3, 4.0, t("크나이프호프\n섬", "Kneiphof\nisland"), ha="center", va="center", fontsize=9.5)
    left.text(7.6, 4.0, t("롬제\n섬", "Lomse\nisland"), ha="center", va="center", fontsize=9.5)
    left.text(0.3, 3.0, t("프레겔강", "river Pregel"), fontsize=9, color=sf.BLUE, style="italic")
    left.set_title(t("쾨니히스베르크의 다리 일곱 개 (간략한 지도)",
                     "Königsberg's seven bridges (simplified map)"), fontsize=11.5)

    # --- the graph ---
    pos = {"N": (5, 7.0), "S": (5, 1.0), "K": (2.0, 4.0), "L": (8.0, 4.0)}
    edges = [("K", "N", 0.25), ("K", "N", -0.25), ("K", "S", 0.25), ("K", "S", -0.25),
             ("K", "L", 0.0), ("L", "N", 0.0), ("L", "S", 0.0)]
    for a, b, rad in edges:
        right.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle="-", lw=2.2, color=sf.INK,
                                        connectionstyle=f"arc3,rad={rad}", shrinkA=14, shrinkB=14))
    names = {"N": t("북", "N"), "S": t("남", "S"), "K": t("크", "K"), "L": t("롬", "L")}
    degree = {"N": 3, "S": 3, "K": 5, "L": 3}
    for k, (x, y) in pos.items():
        right.add_patch(Ellipse((x, y), 1.1, 1.1, color=sf.INDIGO))
        right.text(x, y, names[k], ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        dx = -0.9 if k == "K" else 0.9
        right.text(x + dx, y + 0.55, t(f"다리 {degree[k]}개", f"{degree[k]} bridges"),
                   ha="center", fontsize=9.5, color=sf.RED, fontweight="bold")
    right.set_title(t("오일러가 남긴 것: 점 4개, 선 7개", "What Euler kept: 4 points, 7 lines"), fontsize=11.5)
    right.text(5, -0.3, t("네 점 모두 다리가 홀수 개 → 모든 다리를 한 번씩만 건너는 길은 없다",
                          "every point has an odd number of bridges → no walk crosses each bridge once"),
               ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.4))
