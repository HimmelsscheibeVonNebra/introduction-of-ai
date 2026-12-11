# Story figure: TD-Gammon (Gerald Tesauro, IBM, early 1990s).
# Left: the self-play loop (a sketch of the idea). Right: checked results of the three early
# versions against top human players, as net points lost (Tesauro 1995, "Temporal Difference
# Learning and TD-Gammon").
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402


def box(a, x, y, w, h, text, fc, ec, fs=10):
    a.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                               fc=fc, ec=ec, lw=1.8))
    a.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(a, p, q, rad=0.0, color=sf.INK):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=color,
                                connectionstyle=f"arc3,rad={rad}"))


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.55, 0.88])
    right = fig.add_axes([0.66, 0.16, 0.32, 0.62])
    left.set_xlim(0, 12)
    left.set_ylim(0, 9)
    left.axis("off")
    left.set_title(t("스스로 두며 배우는 고리 (개념도)", "The self-play loop (a sketch of the idea)"), fontsize=11)

    box(left, 3.0, 7.0, 4.6, 1.5, t("신경망\n판 → 이길 확률 추측", "neural network:\nboard → winning chance"),
        sf.INDIGO_SOFT, sf.INDIGO, 9.5)
    box(left, 9.0, 7.0, 4.6, 1.5, t("가장 높게 보이는\n수를 고른다", "pick the move that\nlooks best"),
        sf.AMBER_SOFT, sf.AMBER, 9.5)
    box(left, 9.0, 3.6, 4.6, 1.5, t("자기 자신과 한 판\n(양쪽 모두 같은 망)", "play a whole game\nagainst itself (same net)"),
        "#eef6f0", sf.GREEN, 9.5)
    box(left, 3.0, 3.6, 4.6, 1.5, t("결과: 이김 / 짐", "result: win / loss"), "#fbeaea", sf.RED, 9.5)
    box(left, 6.0, 0.9, 9.6, 1.3, t("추측을 결과와 다음 추측에 맞게\n조금 고친다 (TD 학습)",
                                    "nudge the guesses toward the result\nand the next guess (TD learning)"),
        "white", sf.INDIGO, 9.2)
    arrow(left, (5.4, 7.0), (6.6, 7.0))
    arrow(left, (9.0, 6.2), (9.0, 4.4))
    arrow(left, (6.6, 3.6), (5.4, 3.6))
    arrow(left, (3.0, 2.8), (4.0, 1.6), rad=0.15)
    arrow(left, (1.6, 1.4), (1.6, 6.2), rad=-0.35, color=sf.INDIGO)
    left.text(-0.2, 4.2, t("다시", "again"), fontsize=9.5, color=sf.INDIGO, rotation=90, va="center")

    data = [("1991\nv1.0", 13, 51), ("1992\nv2.0", 7, 38), ("1993\nv2.1", 1, 40)]
    xs = range(3)
    right.bar(xs, [d[1] for d in data], color=[sf.RED, sf.AMBER, sf.GREEN], width=0.6)
    for x, d in zip(xs, data):
        right.text(x, d[1] + 0.4, t(f"{d[2]}판", f"{d[2]} games"), ha="center", fontsize=9.5)
    right.set_xticks(list(xs))
    right.set_xticklabels([d[0] for d in data], fontsize=9.5)
    right.set_ylim(0, 16)
    right.tick_params(axis="y", labelsize=9)
    right.set_ylabel(t("잃은 점수 (순)", "net points lost"), fontsize=9.5)
    right.set_title(t("버전별 성적 (Tesauro 1995)", "Results by version (Tesauro 1995)"), fontsize=10.5)
    right.grid(axis="y", alpha=0.3)
    for s in ("top", "right"):
        right.spines[s].set_visible(False)


sf.make(__file__, draw, size=(9.8, 4.4))
