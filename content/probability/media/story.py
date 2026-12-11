# Story figure: the Monty Hall problem.
# Left: three doors; your first pick has 1/3, the other two doors together 2/3.
# Right: a simulation (computed here, 10,000 games, fixed seed) of "stay" versus "switch".
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

N = 10000


def simulate(n=N, seed=1975):
    rng = random.Random(seed)
    stay = switch = 0
    for _ in range(n):
        car = rng.randrange(3)
        pick = rng.randrange(3)
        opened = rng.choice([d for d in range(3) if d != pick and d != car])  # host opens a goat door
        other = next(d for d in range(3) if d != pick and d != opened)
        stay += pick == car
        switch += other == car
    return stay / n, switch / n


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.58, 0.9])
    right = fig.add_axes([0.66, 0.12, 0.32, 0.70])
    left.set_xlim(0, 12)
    left.set_ylim(0, 8)
    left.axis("off")
    left.set_title(t("문 세 개: 처음 고른 문과 나머지", "Three doors: your pick and the rest"), fontsize=11.5)

    xs = [1.0, 4.5, 8.0]
    for i, x in enumerate(xs):
        col = sf.INDIGO if i == 0 else sf.AMBER
        left.add_patch(FancyBboxPatch((x, 2.6), 3.0, 4.2, boxstyle="round,pad=0.02,rounding_size=0.2",
                                      fc=col, ec=sf.INK, lw=1.5))
        left.text(x + 1.5, 5.4, str(i + 1), ha="center", va="center", fontsize=22, fontweight="bold",
                  color="white" if i == 0 else sf.INK)
        left.add_patch(Rectangle((x + 2.4, 4.3), 0.3, 0.3, color=sf.INK))  # door knob
    left.text(2.5, 2.0, t("내가 고른 문\n차가 있을 확률 1/3", "my pick\nchance of the car: 1/3"),
              ha="center", va="center", fontsize=10, color=sf.INDIGO, fontweight="bold")
    left.annotate("", xy=(8.0, 1.2), xytext=(4.5, 1.2), arrowprops=dict(arrowstyle="-", color=sf.AMBER, lw=3))
    left.annotate("", xy=(11.0, 1.2), xytext=(8.0, 1.2), arrowprops=dict(arrowstyle="-", color=sf.AMBER, lw=3))
    left.text(7.75, 0.45, t("나머지 두 문을 합치면 2/3 → 진행자가 염소 문 하나를 열면, 2/3가 남은 문 하나에 몰립니다",
                            "the other two together: 2/3 → the host opens a goat door,\nso all of the 2/3 sits on the one door left"),
              ha="center", va="center", fontsize=9, color=sf.INK)
    left.text(6, 7.55, t("(문 뒤에는 차 한 대와 염소 두 마리)", "(behind them: one car and two goats)"),
              ha="center", fontsize=9, color=sf.MUTED)

    stay, switch = simulate()
    bars = right.bar([t("그대로", "stay"), t("바꾸기", "switch")], [stay * 100, switch * 100],
                     color=[sf.INDIGO, sf.GREEN], width=0.55)
    for b, v in zip(bars, (stay, switch)):
        right.text(b.get_x() + b.get_width() / 2, v * 100 + 2, f"{v*100:.1f}%", ha="center",
                   fontsize=10, fontweight="bold")
    right.set_facecolor(sf.PAPER)
    right.set_ylim(0, 100)
    right.set_ylabel(t("차를 얻은 비율 (%)", "games won (%)"), fontsize=9.5)
    right.tick_params(labelsize=9.5)
    right.spines[["top", "right"]].set_visible(False)
    right.set_title(t(f"컴퓨터로 {N:,}번 해 본 결과", f"simulation of {N:,} games"), fontsize=10.5)


sf.make(__file__, draw, size=(9.5, 4.3))
