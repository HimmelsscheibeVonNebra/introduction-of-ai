# Story figure: Student (W. S. Gosset), small samples (1908).
# Left: Student's t curves for small samples against the normal curve (computed with scipy).
# Right: the 95% two-sided cut-off value for a sample of n numbers (computed): small n needs a wider margin.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.06, 0.12, 0.42, 0.74])
    right = fig.add_axes([0.58, 0.12, 0.40, 0.74])

    x = np.linspace(-5, 5, 600)
    left.plot(x, stats.norm.pdf(x), color=sf.INK, lw=2.4, label=t("정규분포 (표본이 아주 큼)", "normal curve (huge sample)"))
    for n, col in ((2, sf.RED), (5, sf.AMBER), (10, sf.GREEN)):
        left.plot(x, stats.t.pdf(x, df=n - 1), color=col, lw=2.0, label=t(f"t 분포, 표본 {n}개", f"t curve, sample of {n}"))
    left.set_xlim(-5, 5)
    left.set_xlabel(t("표본 평균이 참값에서 벗어난 정도 (표준오차 단위)", "how far the sample mean is from the truth (in standard errors)"), fontsize=9.5)
    left.set_yticks([])
    left.set_title(t("표본이 작을수록 꼬리가 두껍다", "The smaller the sample, the fatter the tails"), fontsize=11.5)
    left.set_ylim(0, 0.62)
    left.legend(fontsize=9, frameon=False, loc="upper center", ncol=2)
    for s in ("top", "right", "left"):
        left.spines[s].set_visible(False)

    ns = np.arange(2, 31)
    crit = stats.t.ppf(0.975, df=ns - 1)
    right.plot(ns, crit, color=sf.INDIGO, lw=2.4)
    right.axhline(stats.norm.ppf(0.975), color=sf.INK, lw=1.4, ls="--")
    right.text(30, stats.norm.ppf(0.975) + 0.4, t("정규분포 기준 1.96", "normal-curve value 1.96"), ha="right", fontsize=9.5)
    for n in (2, 5, 10, 30):
        v = stats.t.ppf(0.975, df=n - 1)
        right.plot([n], [v], "o", color=sf.RED, ms=6)
        right.annotate(f"{v:.2f}", (n, v), textcoords="offset points", xytext=(8, 6), fontsize=9.5, color=sf.RED)
    right.set_ylim(0, 14)
    right.set_xlim(0, 33)
    right.set_xlabel(t("표본의 크기 n", "sample size n"), fontsize=9.5)
    right.set_ylabel(t("95% 구간에 곱하는 수", "multiplier for a 95% interval"), fontsize=9.5)
    right.set_title(t("표본 2개면 여유를 12.7배, 30개면 2.05배", "n = 2: margin x12.7; n = 30: x2.05"), fontsize=11.5)
    for s in ("top", "right"):
        right.spines[s].set_visible(False)


sf.make(__file__, draw, size=(9.5, 4.4))
