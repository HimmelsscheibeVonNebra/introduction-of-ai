# Story figure: the cocktail party problem (Cherry, 1953).
# Top: four overlapping voices and what the ear receives (their sum).
# Bottom: a listener who gives most weight to one voice, like attention does.
# The weights are an illustrative sketch (softmax of made-up scores), not measured data.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    gs = fig.add_gridspec(5, 2, width_ratios=[2.3, 1.0], hspace=0.55, wspace=0.18,
                          left=0.0, right=1.0, top=0.88, bottom=0.0)
    x = np.linspace(0, 1, 800)
    colors = [sf.INDIGO, sf.GREEN, sf.BLUE, sf.AMBER]
    names = [t("목소리 A", "voice A"), t("목소리 B", "voice B"),
             t("목소리 C", "voice C"), t("목소리 D", "voice D")]
    freqs, phases = [9, 14, 21, 31], [0.3, 1.1, 2.0, 0.7]
    voices = []
    for f, p in zip(freqs, phases):
        env = 0.55 + 0.45 * np.sin(2 * np.pi * (f / 5.0) * x + p) ** 2
        voices.append(env * np.sin(2 * np.pi * f * x + p))
    scores = np.array([3.0, 1.0, 0.2, 0.0])         # made-up "interest" scores
    w = np.exp(scores) / np.exp(scores).sum()        # softmax: weights add up to 1
    mix = sum(voices) / 4
    picked = sum(wi * v for wi, v in zip(w, voices))

    for i, (v, c, n) in enumerate(zip(voices, colors, names)):
        a = fig.add_subplot(gs[i, 0])
        a.plot(x, v, color=c, lw=1.2)
        a.set_ylim(-1.3, 1.3)
        a.axis("off")
        a.text(-0.01, 0, n, ha="right", va="center", fontsize=10, color=c, fontweight="bold",
               transform=a.transAxes)
    a = fig.add_subplot(gs[4, 0])
    a.plot(x, mix, color=sf.INK, lw=1.2)
    a.set_ylim(-1.3, 1.3)
    a.axis("off")
    a.text(-0.01, 0, t("귀에 닿는 소리\n(모두 섞임)", "what the ear gets\n(all mixed)"), ha="right",
           va="center", fontsize=10, fontweight="bold", transform=a.transAxes)

    b = fig.add_subplot(gs[0:3, 1])
    b.barh(range(4), w[::-1], color=colors[::-1])
    b.set_yticks(range(4))
    b.set_yticklabels(names[::-1], fontsize=10)
    for i, val in enumerate(w[::-1]):
        b.text(val + 0.02, i, f"{val:.2f}", va="center", fontsize=10)
    b.set_xlim(0, 1.1)
    b.set_xticks([])
    for s in ("top", "right", "bottom"):
        b.spines[s].set_visible(False)
    b.set_title(t("귀 기울이는 정도 (가중치, 합 1)", "how much we listen (weights, sum 1)"),
                fontsize=10.5)

    c = fig.add_subplot(gs[3:5, 1])
    c.plot(x, picked, color=sf.INDIGO, lw=1.2)
    c.set_ylim(-1.3, 1.3)
    c.axis("off")
    c.set_title(t("가중치로 섞은 소리: 목소리 A가 또렷함", "weighted mix: voice A stands out"),
                fontsize=10.5)
    fig.suptitle(t("칵테일 파티: 여러 목소리 중 하나에 주목하기 (가중치는 설명용 스케치)",
                   "The cocktail party: attending to one voice among many (weights are an illustrative sketch)"),
                 fontsize=11.5, fontweight="bold", x=0.5, y=0.98)


sf.make(__file__, draw, size=(9.5, 4.8))
