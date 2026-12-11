# Story figure: Amdahl's law (Gene Amdahl, 1967), computed from the formula
#   speedup(N) = 1 / (s + (1 - s) / N)   with s = the share of the work that cannot be split.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def speedup(s, n):
    return 1.0 / (s + (1.0 - s) / n)


def draw(fig, ax, t):
    fig.clear()
    ax = fig.add_axes([0.08, 0.14, 0.74, 0.74])
    ns = [2 ** k for k in range(0, 15)]          # 1 ... 16384 processors
    series = [(0.50, sf.MUTED), (0.25, sf.RED), (0.10, sf.AMBER), (0.05, sf.GREEN), (0.01, sf.INDIGO)]
    ax.plot(ns, ns, color=sf.LINE, lw=2, ls="--", label=t("이상적인 경우 (속도 = 프로세서 수)", "ideal (speedup = processors)"))
    for s, col in series:
        ys = [speedup(s, n) for n in ns]
        ax.plot(ns, ys, color=col, lw=2.4)
        ax.text(ns[-1] * 1.25, ys[-1], t(f"나눌 수 없는 일 {s * 100:g}%  →  한계 {1 / s:g}배",
                                         f"{s * 100:g}% cannot be split  →  limit {1 / s:g}x"),
                color=col, fontsize=9.5, va="center", fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(1, 16384)
    ax.set_ylim(1, 300)
    ax.set_xticks([1, 8, 64, 512, 4096])
    ax.set_xticklabels(["1", "8", "64", "512", "4096"])
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 300])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100", "300"])
    ax.tick_params(labelsize=9)
    ax.set_xlabel(t("프로세서(또는 GPU) 수", "number of processors (or GPUs)"), fontsize=10)
    ax.set_ylabel(t("빨라진 정도 (배)", "speedup (times)"), fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9.5, loc="upper left", frameon=False)
    ax.set_title(t("일의 일부를 나눌 수 없으면, 프로세서를 아무리 늘려도 한계가 있다 (암달의 법칙, 계산한 값)",
                   "If part of the work cannot be split, more processors hit a ceiling (Amdahl's law, computed)"),
                 fontsize=10.5)


sf.make(__file__, draw, size=(10, 4.6))
