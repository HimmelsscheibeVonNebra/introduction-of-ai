# Story figure: Markov's two-state chain for the first 20,000 letters of Eugene Onegin (1913).
# Checked counts (Hayes, American Scientist, "First Links in the Markov Chain"; IEEE Spectrum):
# 8,638 vowels, 11,362 consonants, 1,104 vowel-vowel pairs, 3,827 consonant-consonant pairs and
# 15,069 mixed pairs. The probabilities are computed here from those counts.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

VOW, CON = 8638, 11362
VV, CC, MIXED = 1104, 3827, 15069
VC = VOW - VV          # vowel followed by consonant (each vowel is followed by a vowel or a consonant)
CV = MIXED - VC                                                 # consonant followed by vowel
P_VV = VV / VOW
P_VC = VC / VOW
P_CV = CV / CON
P_CC = CC / CON


def draw(fig, ax, t):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")
    pos = {"V": (2.6, 2.4), "C": (7.4, 2.4)}
    ax.add_patch(Circle(pos["V"], 0.95, color=sf.AMBER))
    ax.add_patch(Circle(pos["C"], 0.95, color=sf.INDIGO_SOFT, ec=sf.INDIGO, lw=2))
    ax.text(*pos["V"], t("모음", "vowel"), ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(*pos["C"], t("자음", "consonant"), ha="center", va="center", fontsize=13, fontweight="bold",
            color=sf.INDIGO)

    def arrow(p, q, rad, color):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=2.2, color=color,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))

    arrow((3.45, 3.0), (6.55, 3.0), -0.35, sf.RED)
    arrow((6.55, 1.8), (3.45, 1.8), -0.35, sf.GREEN)
    ax.text(5, 4.05, t(f"모음 다음에 자음: {P_VC:.3f}", f"vowel, then consonant: {P_VC:.3f}"),
            ha="center", fontsize=11, color=sf.RED, fontweight="bold")
    ax.text(5, 0.75, t(f"자음 다음에 모음: {P_CV:.3f}", f"consonant, then vowel: {P_CV:.3f}"),
            ha="center", fontsize=11, color=sf.GREEN, fontweight="bold")
    # self loops
    for key, p, color, ha_ in (("V", P_VV, sf.MUTED, "right"), ("C", P_CC, sf.MUTED, "left")):
        x, y = pos[key]
        dx = -1 if key == "V" else 1
        ax.add_patch(FancyArrowPatch((x + dx * 0.8, y + 0.5), (x + dx * 0.8, y - 0.5), arrowstyle="-|>",
                                     mutation_scale=16, lw=2, color=color,
                                     connectionstyle=f"arc3,rad={-1.3 * dx}", shrinkA=0, shrinkB=0))
        ax.text(x + dx * 1.75, y, f"{p:.3f}", ha=ha_, va="center", fontsize=11, color=sf.INK, fontweight="bold")
    ax.text(0.1, 4.9, t("푸시킨 《예브게니 오네긴》 첫 글자 20,000개를 손으로 센 결과",
                        "Counted by hand in the first 20,000 letters of Pushkin's Eugene Onegin"),
            fontsize=11.5, fontweight="bold")
    ax.text(0.1, 0.05,
            t(f"모음 {VOW:,}개, 자음 {CON:,}개. 모음이 이어진 짝은 {VV:,}쌍뿐입니다. "
              f"글자가 서로 무관하다면 모음 뒤 모음은 {VOW / 20000:.2f}여야 하는데 실제로는 {P_VV:.3f}입니다.",
              f"{VOW:,} vowels, {CON:,} consonants. Only {VV:,} pairs are vowel-vowel. If letters were independent, "
              f"a vowel after a vowel would be {VOW / 20000:.2f}, but it is {P_VV:.3f}."),
            fontsize=9.5, color=sf.MUTED)


sf.make(__file__, draw, size=(9.5, 4.6))
