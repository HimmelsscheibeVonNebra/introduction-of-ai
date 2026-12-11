# Story figure: the moth in the Harvard Mark II log book (9 September 1947).
# A drawn log-book page (not a copy of the real page): the real entry is "First actual case of bug being found",
# written at 15:45; the grey bars stand for other lines that are left out. The moth is a simple drawn icon.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Ellipse, Polygon, Rectangle  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    a = fig.add_axes([0, 0, 1, 0.9])
    a.set_xlim(0, 10)
    a.set_ylim(0, 6)
    a.set_aspect("equal")
    a.axis("off")
    # page
    a.add_patch(Rectangle((0.3, 0.2), 9.4, 5.6, fc="#fffdf6", ec=sf.INK, lw=1.5))
    a.add_patch(Rectangle((0.3, 0.2), 0.5, 5.6, fc="#e9e4d4", ec=sf.INK, lw=1.5))   # binding
    a.text(1.2, 5.3, t("하버드 마크 II 작업 일지", "Harvard Mark II log book"), fontsize=12, fontweight="bold")
    a.text(9.4, 5.3, "9/9/1947", fontsize=11, ha="right", color=sf.INDIGO, fontweight="bold")
    for y in (4.7, 4.2, 3.7, 3.2, 2.7, 2.2, 1.7, 1.2, 0.7):
        a.plot([1.2, 9.4], [y, y], color="#d7e3f0", lw=1)
    # time column
    a.plot([2.5, 2.5], [0.5, 4.85], color="#e7a5a3", lw=1.2)
    a.text(1.35, 4.35, t("시각", "time"), fontsize=9.5, color=sf.MUTED)
    # grey placeholder lines
    for y, w in ((3.85, 5.0), (3.35, 3.6), (1.35, 4.2), (0.85, 2.8)):
        a.add_patch(Rectangle((2.7, y - 0.07), w, 0.14, color="#d9dbe3"))
    # the entry
    a.text(1.35, 2.78, "15:45", fontsize=11, fontweight="bold", color=sf.INK)
    a.text(2.7, 2.78, "First actual case of bug being found.", fontsize=11, color=sf.INK, style="italic")
    a.text(2.7, 2.35, t("(\"벌레가 실제로 발견된 첫 사례\")", "(the first time a real bug was found)"),
           fontsize=9.5, color=sf.MUTED)
    # the moth, taped
    cx, cy = 7.9, 1.55
    a.add_patch(Ellipse((cx - 0.45, cy + 0.2), 0.95, 0.55, angle=25, fc="#cdbb9a", ec=sf.INK, lw=1.2))
    a.add_patch(Ellipse((cx + 0.45, cy + 0.2), 0.95, 0.55, angle=-25, fc="#cdbb9a", ec=sf.INK, lw=1.2))
    a.add_patch(Ellipse((cx, cy), 0.28, 0.85, fc="#8a6f4a", ec=sf.INK, lw=1.2))
    a.plot([cx - 0.05, cx - 0.4], [cy + 0.4, cy + 0.85], color=sf.INK, lw=1.2)
    a.plot([cx + 0.05, cx + 0.4], [cy + 0.4, cy + 0.85], color=sf.INK, lw=1.2)
    for dx, ang in ((-0.7, 1), (0.7, -1)):                      # two strips of tape
        x0 = cx + dx
        a.add_patch(Polygon([[x0 - 0.45, cy + 0.2 + 0.1 * ang], [x0 + 0.45, cy + 0.2 - 0.1 * ang],
                             [x0 + 0.45, cy + 0.5 - 0.1 * ang], [x0 - 0.45, cy + 0.5 + 0.1 * ang]],
                            fc=sf.AMBER, alpha=0.55, ec=sf.AMBER, lw=1))
    a.annotate(t("테이프로 붙인 나방", "the moth, taped in"), (cx + 0.1, cy - 0.45), (cx + 0.1, 0.62),
               ha="center", fontsize=10, color=sf.RED, arrowprops=dict(arrowstyle="->", color=sf.RED))
    a.set_title(t("일지에 붙은 \"버그\" (그린 그림)", "The \"bug\" in the log book (a drawing)"),
                fontsize=12, loc="left")


sf.make(__file__, draw, size=(8.5, 4.9))
