# Story figure: Mendeleev's periodic table (1869). A simplified grid, not the real 1869 table.
# Elements of similar behaviour sit in one column; empty cells are gaps with a predicted atomic mass,
# and the arrow shows the element later found there (mass and years as listed on Wikipedia, "Mendeleev's predicted elements").
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402


def cell(ax, x, y, text, kind, w=6.6, h=1.05, color=None):
    if kind == "known":
        fc, ec, ls = sf.INDIGO_SOFT, sf.INDIGO, "-"
    else:
        fc, ec, ls = sf.AMBER_SOFT, sf.AMBER, "--"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color=color or sf.INK,
            fontweight="bold" if color else "normal")


def draw(fig, ax, t):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.4)
    ax.axis("off")
    ax.set_title(t("비슷한 것끼리 한 줄에, 빈칸은 예측으로 (간략한 표, 실제 1869년 표가 아님)",
                   "Similar things in one column, gaps as predictions (simplified, not the real 1869 table)"), fontsize=11.5)

    colx = [1.3, 8.6]
    ax.text(colx[0] + 3.3, 7.75, t("성질이 비슷한 묶음 A", "group A (alike)"), ha="center", fontsize=10.5, fontweight="bold", color=sf.INDIGO)
    ax.text(colx[1] + 3.3, 7.75, t("성질이 비슷한 묶음 B", "group B (alike)"), ha="center", fontsize=10.5, fontweight="bold", color=sf.INDIGO)
    ax.annotate("", xy=(0.6, 0.6), xytext=(0.6, 7.3), arrowprops=dict(arrowstyle="->", color=sf.MUTED, lw=1.5))
    ax.text(0.35, 4.0, t("원자량이 커지는 순서", "heavier atoms"), rotation=90, ha="right", va="center", fontsize=9.5, color=sf.MUTED)

    ys = [6.0, 4.8, 3.6, 2.4, 1.2]
    cell(ax, colx[0], ys[0], t("붕소 (알려짐)", "boron (known)"), "known")
    cell(ax, colx[0], ys[1], t("알루미늄 (알려짐)", "aluminium (known)"), "known")
    cell(ax, colx[0], ys[2], t("빈칸: 예측한 질량 약 44\n→ 스칸듐, 1879년 발견 (실제 약 45)",
                               "gap: predicted mass 44\n→ scandium, 1879 (real: about 45)"), "gap", color=sf.GREEN)
    cell(ax, colx[0], ys[3], t("빈칸: 예측한 질량 약 68\n→ 갈륨, 1875년 발견 (실제 약 70)",
                               "gap: predicted mass 68\n→ gallium, 1875 (real: about 70)"), "gap", color=sf.GREEN)
    cell(ax, colx[1], ys[0], t("탄소 (알려짐)", "carbon (known)"), "known")
    cell(ax, colx[1], ys[1], t("규소 (알려짐)", "silicon (known)"), "known")
    cell(ax, colx[1], ys[2], t("빈칸: 예측한 질량 약 72\n→ 저마늄, 1886년 발견 (실제 약 73)",
                               "gap: predicted mass 72\n→ germanium, 1886 (real: about 73)"), "gap", color=sf.GREEN)
    ax.text(8.0, 0.4, t("파란 칸: 이미 알려진 원소 · 점선 칸: 아직 발견되지 않은 원소의 자리",
                        "solid: elements already known · dashed: a place for an element not yet found"),
            ha="center", fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.6))
