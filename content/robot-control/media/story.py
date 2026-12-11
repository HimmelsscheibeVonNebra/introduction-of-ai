# Story figure: James Watt's flyball governor (1788) and its feedback loop (sketch, not to scale).
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402


def box(a, x, y, w, h, text, fc, ec, fs=9.5):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.2",
                               fc=fc, ec=ec, lw=1.8))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(a, p, q, rad=0.0, color=sf.INK):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=1.8, color=color,
                                connectionstyle=f"arc3,rad={rad}"))


def governor(a, t):
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")
    a.set_title(t("원심 조속기 (스케치)", "A centrifugal governor (sketch)"), fontsize=10.5)
    cx = 4.0
    a.add_patch(Rectangle((cx - 0.12, 1.6), 0.24, 7.4, color=sf.MUTED))                       # spindle
    a.add_patch(Circle((cx, 9.0), 0.2, color=sf.INK))                                       # top pivot
    ang = math.radians(35)
    L = 3.3
    for s in (-1, 1):
        bx, by = cx + s * L * math.sin(ang), 9.0 - L * math.cos(ang)
        a.plot([cx, bx], [9.0, by], color=sf.INK, lw=3)
        a.add_patch(Circle((bx, by), 0.55, color=sf.INDIGO))
        mx, my = cx + s * 0.5 * L * math.sin(ang), 9.0 - 0.5 * L * math.cos(ang)
        sy = 4.9
        a.plot([mx, cx], [my, sy], color=sf.INK, lw=2)
    a.add_patch(Rectangle((cx - 0.4, 4.6), 0.8, 0.6, color=sf.AMBER, ec=sf.INK))             # sleeve
    a.plot([cx, cx], [4.6, 3.2], color=sf.INK, lw=2.4)                                      # rod
    a.plot([cx, 8.35], [3.2, 3.2], color=sf.INK, lw=2.4)                                     # lever to valve
    a.add_patch(Rectangle((7.4, 1.0), 2.0, 1.0, color="#cfe3f5"))                           # steam pipe
    a.add_patch(Rectangle((8.2, 0.8), 0.3, 1.4, color=sf.RED))                              # valve plate
    a.plot([8.35, 8.35], [2.2, 3.2], color=sf.INK, lw=2.4)
    a.text(5.4, 5.1, t("속도가 오르면\n공이 바깥으로 올라가고", "faster spin:\nballs swing out and up"),
           fontsize=9, color=sf.INDIGO, ha="left", va="center")
    a.text(4.8, 3.75, t("고리가 올라가며 밸브를 닫음", "sleeve rises, valve closes"),
           fontsize=9, color=sf.RED, ha="left")
    a.text(8.4, 0.35, t("증기 밸브", "steam valve"), fontsize=9, ha="center")
    a.text(cx, 0.9, t("엔진이 축을 돌림", "engine turns the spindle"), fontsize=9, ha="center", color=sf.MUTED)


def loop(a, t):
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")
    a.set_title(t("같은 일을 피드백 고리로 그리면", "The same thing as a feedback loop"), fontsize=10.5)
    box(a, 5.0, 8.4, 5.6, 1.2, t("원하는 속도", "wanted speed"), sf.AMBER_SOFT, sf.AMBER)
    box(a, 5.0, 6.2, 5.6, 1.2, t("오차 = 원하는 속도 - 실제 속도", "error = wanted - actual speed"), "white", sf.INDIGO)
    box(a, 5.0, 4.0, 5.6, 1.2, t("밸브 조절 (증기량)", "valve setting (steam flow)"), sf.INDIGO_SOFT, sf.INDIGO)
    box(a, 5.0, 1.8, 5.6, 1.2, t("엔진 → 실제 속도", "engine → actual speed"), "#eef6f0", sf.GREEN)
    arrow(a, (5.0, 7.8), (5.0, 6.8))
    arrow(a, (5.0, 5.6), (5.0, 4.6))
    arrow(a, (5.0, 3.4), (5.0, 2.4))
    arrow(a, (7.9, 1.8), (7.9, 6.0), rad=-0.0, color=sf.RED)
    a.plot([7.9, 7.9], [1.8, 6.0], color=sf.RED, lw=1.8)
    a.text(8.5, 3.6, t("조속기가\n속도를 잰다", "governor\nmeasures speed"), fontsize=9, color=sf.RED, ha="left", va="center")


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.02, 0.48, 0.9])
    right = fig.add_axes([0.52, 0.02, 0.48, 0.9])
    governor(left, t)
    loop(right, t)


sf.make(__file__, draw, size=(9.6, 4.6))
