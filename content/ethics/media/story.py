# Story figure: Latanya Sweeney and "anonymous" records (1997).
# A small simulation (made-up people, random seed fixed): 20,000 people live in one ZIP code, with a random sex and a
# random birth date over 80 years. We add the three facts one at a time and count how many people still share
# them with a typical person. The 87% figure is Sweeney's estimate for the whole US population, not from this simulation.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
import numpy as np  # noqa: E402


def simulate(n=20000, years=80, seed=7):
    rng = np.random.default_rng(seed)
    sex = rng.integers(0, 2, n)
    day = rng.integers(0, years * 365, n)          # birth date as a day number
    year = day // 365
    sizes = []
    uniq = []
    for key in (np.zeros(n, int), sex, sex * 1000 + year, sex * 100000 + day):
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        group = cnt[inv]                              # how many people share this person's facts
        sizes.append(float(np.mean(group)))
        uniq.append(float(np.mean(group == 1) * 100))
    return sizes, uniq


def draw(fig, ax, t):
    sizes, uniq = simulate()
    labels = [t("같은 우편번호", "same ZIP code"), t("+ 성별", "+ sex"), t("+ 출생 연도", "+ birth year"), t("+ 생년월일", "+ full birth date")]
    ax.barh(range(4), sizes, color=[sf.MUTED, sf.BLUE, sf.AMBER, sf.RED], height=0.6)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 60000)
    ax.set_yticks(range(4))
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel(t("이 사람과 같은 정보를 가진 사람 수 (평균, 로그 눈금)", "people sharing this person's facts (average, log scale)"), fontsize=9.5)
    for i, (s, u) in enumerate(zip(sizes, uniq)):
        txt = f"{s:,.0f}" if s >= 10 else f"{s:.1f}"
        extra = t(f"  (혼자뿐인 사람 {u:.0f}%)", f"  ({u:.0f}% are unique)") if i == 3 else ""
        ax.text(s * 1.25, i, txt + extra, va="center", fontsize=10, fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(t("정보 세 가지로 2만 명이 한 명으로 좁혀진다 (모의 실험)", "Three facts narrow 20,000 people to one (simulation)"), fontsize=11.5)
    fig.text(0.5, -0.04, t("가상의 마을 2만 명, 무작위로 만든 자료입니다. 미국 전체에서는 스위니가 약 87%가 이렇게 유일하다고 추정했습니다.",
                         "Made-up town of 20,000 people. For the whole US, Sweeney estimated about 87% are unique this way."),
            fontsize=9.5, color=sf.MUTED, va="top", ha="center")


sf.make(__file__, draw, size=(9.5, 4.4))
