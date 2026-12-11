# Story figure: the ladder of abstraction, from switches to plain-language requests.
# FORTRAN (1957, IBM) is the rung the 1950s skeptics doubted. Python's first release was in 1991.
# The example lines are short illustrations of the same idea at each rung, not real program listings.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    a = fig.add_axes([0, 0, 1, 0.95])
    a.set_xlim(0, 12.8)
    a.set_ylim(0, 8.0)
    a.axis("off")
    rungs = [  # bottom to top: label, example, colour
        (t("전기 스위치 (켜짐/꺼짐)", "electrical switches (on / off)"), t("1 = 켜짐, 0 = 꺼짐", "1 = on, 0 = off"), sf.MUTED),
        (t("기계어", "machine code"), t("0과 1의 긴 줄", "long strings of 0s and 1s"), sf.MUTED),
        (t("어셈블리", "assembly language"), t("기계어에 이름을 붙인 짧은 명령", "short named commands, one per machine step"), sf.BLUE),
        (t("FORTRAN (1957)", "FORTRAN (1957)"), "C = A + B", sf.RED),
        (t("Python", "Python"), "c = a + b", sf.GREEN),
        (t("사람의 말로 하는 요청", "a request in plain language"), t("\"두 수를 더해 줘\"", "\"add these two numbers\""), sf.INDIGO),
    ]
    h = 1.0
    for i, (name, ex, col) in enumerate(rungs):
        y = 0.7 + i * (h + 0.08)
        x0 = 0.3 + (5 - i) * 0.0
        w = 4.1 + i * 0.28
        a.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=col, lw=2.2))
        a.text(x0 + 0.2, y + h / 2, name, va="center", fontsize=10.5, fontweight="bold", color=col)
        a.text(x0 + w + 0.3, y + h / 2, ex, va="center", fontsize=10,
               family="monospace" if i in (3, 4) else None, color=sf.INK)
    a.annotate("", xy=(12.5, 6.8), xytext=(12.5, 1.0), arrowprops=dict(arrowstyle="->", color=sf.MUTED, lw=1.8))
    a.text(12.3, 3.9, t("사람에게 더 가깝다", "closer to people"), rotation=90, va="center", ha="right", fontsize=9.5, color=sf.MUTED)
    a.text(0.3, 7.7, t("추상화의 사다리: 한 칸 올라갈 때마다 사람이 적을 것이 줄어듭니다",
                        "The ladder of abstraction: each rung up means less for a person to write"),
           fontsize=11.5, fontweight="bold", va="center")
    a.text(7.0, 0.7 + 3 * 1.08 + 0.5, t("\u25c0 1957년의 회의론자들이 믿지 않은 칸:\n    \"기계가 만든 코드가 사람 것만큼 좋을까?\"",
                                       "\u25c0 the rung the skeptics doubted in 1957:\n    \"can a machine write code as good as a person's?\""),
           fontsize=9.5, color=sf.RED, ha="left", va="center")
    a.text(6.0, 0.2, t("Python의 첫 공개는 1991년. 칸마다 보여 준 예는 같은 생각의 짧은 예시일 뿐 실제 코드 목록이 아닙니다.",
                        "Python's first release was in 1991. The example on each rung is a short illustration, not a real program listing."),
           fontsize=9, color=sf.MUTED, ha="center")


sf.make(__file__, draw, size=(9.5, 5.4))
