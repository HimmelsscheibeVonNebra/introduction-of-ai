# Story figure: the Mechanical Turk (Wolfgang von Kempelen, 1770).
# A sketch (not data, not to scale): the "chess machine" seen from the audience and a cross-section of the cabinet.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

WOOD = "#d9c3a0"
DARK = "#8a5a2b"


def gear(ax, cx, cy, r, color):
    ax.add_patch(Circle((cx, cy), r, fc="#cfd3dc", ec=color, lw=1.5))
    ax.add_patch(Circle((cx, cy), r * 0.3, fc="white", ec=color, lw=1.2))
    for k in range(8):
        import math
        a = k * math.pi / 4
        ax.plot([cx + r * 0.7 * math.cos(a), cx + r * 1.2 * math.cos(a)],
                [cy + r * 0.7 * math.sin(a), cy + r * 1.2 * math.sin(a)], color=color, lw=2.5)


def cabinet(ax, x0, inside):
    """Draw the cabinet at left x0 (width 4.6). inside=False: what the audience sees; True: the secret."""
    ax.add_patch(Rectangle((x0, 0.6), 4.6, 3.0, fc=WOOD, ec=DARK, lw=2))                  # cabinet
    ax.add_patch(Rectangle((x0 - 0.2, 3.6), 5.0, 0.25, fc=DARK, ec=DARK))                 # table top
    for i in range(8):                                                                     # chessboard
        for j in range(2):
            if (i + j) % 2 == 0:
                ax.add_patch(Rectangle((x0 + 0.5 + i * 0.45, 3.85 + j * 0.0), 0.45, 0.12, fc="#444"))
    ax.add_patch(Rectangle((x0 + 1.5, 3.85), 0.9, 1.5, fc="#7b4a3a", ec=sf.INK, lw=1.5))   # figure's body (plain shape)
    ax.add_patch(Circle((x0 + 1.95, 5.65), 0.38, fc="#e8c48a", ec=sf.INK, lw=1.5))         # figure's head (blank)
    ax.add_patch(Polygon([(x0 + 2.4, 4.9), (x0 + 3.3, 4.2), (x0 + 3.4, 4.35), (x0 + 2.5, 5.1)], fc="#7b4a3a", ec=sf.INK, lw=1.5))
    if not inside:
        gear(ax, x0 + 1.3, 2.4, 0.6, sf.MUTED)
        gear(ax, x0 + 2.4, 2.0, 0.45, sf.MUTED)
        gear(ax, x0 + 3.3, 2.5, 0.55, sf.MUTED)
        ax.text(x0 + 2.3, 1.0, t_clock, ha="center", fontsize=9.5)
    else:
        # hidden compartment with a generic seated silhouette
        ax.add_patch(Rectangle((x0 + 0.5, 0.8), 3.6, 2.6, fc="#e9e4f7", ec=sf.INDIGO, lw=1.8, ls="--"))
        ax.add_patch(Circle((x0 + 2.0, 2.9), 0.32, fc=sf.INDIGO))                          # silhouette head
        ax.add_patch(Polygon([(x0 + 1.5, 1.2), (x0 + 1.55, 2.5), (x0 + 2.45, 2.5), (x0 + 2.5, 1.2)], fc=sf.INDIGO))
        ax.add_patch(Rectangle((x0 + 2.5, 1.2), 1.2, 0.3, fc=sf.INDIGO))                   # a seat that slides
        ax.add_patch(Rectangle((x0 + 2.6, 2.7), 1.1, 0.35, fc=sf.AMBER, ec=sf.INK, lw=1))  # small board with levers
        ax.add_patch(FancyArrowPatch((x0 + 3.1, 3.05), (x0 + 3.0, 3.6), arrowstyle="-|>", mutation_scale=12, color=sf.RED, lw=2))
        ax.text(x0 + 2.3, 0.2, t_hid, ha="center", fontsize=9.5, color=sf.INDIGO, fontweight="bold")


def draw(fig, ax, t):
    global t_clock, t_hid
    t_clock = t("태엽 장치처럼 보이는 칸", "gears the audience was shown")
    t_hid = t("숨은 칸: 체스를 두는 사람", "hidden: a chess player")
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    cabinet(ax, 0.6, False)
    cabinet(ax, 7.0, True)
    ax.text(2.9, 6.9, t("관객이 본 것: 스스로 체스 두는 기계", "What people saw: a chess machine"),
            ha="center", fontsize=10.5, fontweight="bold", color=sf.INK)
    ax.text(9.3, 6.9, t("실제 구조 (단면 스케치)", "What was inside (cross-section)"),
            ha="center", fontsize=10.5, fontweight="bold", color=sf.INDIGO)
    ax.add_patch(FancyArrowPatch((5.55, 2.6), (6.9, 2.6), arrowstyle="-|>", mutation_scale=18, color=sf.INK, lw=2))
    ax.text(6.25, 3.0, t("속을 보면", "look inside"), ha="center", fontsize=9, color=sf.MUTED)
    ax.text(6.2, -0.4, t("스케치입니다. 실제 크기나 구조와는 다르고, 사람 모습은 일반적인 실루엣입니다.",
                          "A sketch, not to scale or exact. The person is a plain generic silhouette."),
            ha="center", fontsize=9, color=sf.MUTED)


t_clock = t_hid = ""
sf.make(__file__, draw, size=(9.5, 4.9))
