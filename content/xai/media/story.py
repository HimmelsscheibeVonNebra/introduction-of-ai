# Story figure: Clever Hans (Berlin, 1904; Oskar Pfungst's tests, 1907).
# Left: the cue loop (a sketch). Right: Pfungst's checked results, horse able / unable to see the questioner
# (50 of 56 and 2 of 35 answers correct, as reported on Wikipedia's "Clever Hans" page).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.54, 0.9])
    right = fig.add_axes([0.62, 0.12, 0.36, 0.70])
    left.set_xlim(-0.3, 10.3)
    left.set_ylim(0, 8)
    left.axis("off")

    boxes = {
        "q": (1.6, 6.2, t("1. 질문\n\"3 + 2는?\"", "1. Question\n\"3 + 2?\""), sf.INDIGO_SOFT),
        "t": (8.4, 6.2, t("2. 질문자가\n긴장함", "2. Questioner\ngrows tense"), sf.AMBER_SOFT),
        "p": (8.4, 1.8, t("3. 말이 발굽으로\n두드림", "3. Horse\ntaps its hoof"), sf.INDIGO_SOFT),
        "r": (1.6, 1.8, t("4. 5번째에서\n긴장이 풀림", "4. Tension eases\nat tap 5"), sf.AMBER_SOFT),
    }
    for k, (x, y, label, col) in boxes.items():
        left.add_patch(FancyBboxPatch((x - 1.55, y - 0.85), 3.1, 1.7, boxstyle="round,pad=0.05",
                                      fc=col, ec=sf.INDIGO, lw=1.6))
        left.text(x, y, label, ha="center", va="center", fontsize=9.5)
    arrows = [((3.25, 6.2), (6.75, 6.2)), ((8.4, 5.3), (8.4, 2.7)),
              ((6.75, 1.8), (3.25, 1.8)), ((1.6, 2.7), (1.6, 5.3))]
    for a, b in arrows:
        left.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=2, color=sf.INK))
    left.text(5, 4.0, t("말은 계산한 것이 아니라\n질문자의 신호를 읽었다\n(스케치)", "The horse did not do sums:\nit read the questioner's signal\n(sketch)"),
              ha="center", va="center", fontsize=10, color=sf.RED, fontweight="bold")
    left.set_title(t("신호의 고리", "The cue loop"), fontsize=11.5, y=0.97)

    labels = [t("말이 질문자를\n볼 수 있을 때", "Horse can see\nthe questioner"),
              t("볼 수 없을 때", "Horse cannot see\nthe questioner")]
    vals = [50 / 56 * 100, 2 / 35 * 100]
    bars = right.bar(labels, vals, color=[sf.GREEN, sf.RED], width=0.55)
    for b, v, txt in zip(bars, vals, ("50 / 56", "2 / 35")):
        right.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%  ({txt})", ha="center", fontsize=10, fontweight="bold")
    right.set_ylim(0, 112)
    right.set_ylabel(t("정답률 (%)", "correct answers (%)"), fontsize=9.5)
    right.tick_params(axis="x", labelsize=9.5)
    for s in ("top", "right"):
        right.spines[s].set_visible(False)
    right.set_title(t("푸풍스트의 실험 결과", "Pfungst's test results"), fontsize=11.5)


sf.make(__file__, draw, size=(9.5, 4.4))
