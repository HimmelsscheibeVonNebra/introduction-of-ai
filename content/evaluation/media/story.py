# Story figure: the 1936 Literary Digest poll vs Gallup's poll vs the election result.
# Numbers (checked, Wikipedia "The Literary Digest" and randomservices.org):
#   Digest: ~10 million sent, 2.38 million returned, predicted Landon 57.08% -> Roosevelt 42.92%.
#   Gallup: about 50,000 respondents, final poll Roosevelt 55.7%.
#   Actual: Roosevelt 60.8% of the popular vote.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402


def draw(fig, ax, t):
    labels = [t("리터러리 다이제스트\n(약 238만 명 응답)", "Literary Digest\n(about 2.38 million replies)"),
              t("갤럽\n(약 5만 명)", "Gallup\n(about 50,000 people)"),
              t("실제 선거 결과", "Actual election")]
    vals = [100 - 57.08, 55.7, 60.8]
    colors = [sf.RED, sf.BLUE, sf.GREEN]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold")
    ax.axhline(50, color=sf.INK, lw=1.4, ls="--")
    ax.text(-0.4, 51.0, t("50% (넘으면 루스벨트 승리)", "50% (above: Roosevelt wins)"),
            ha="left", fontsize=9.5, color=sf.INK)
    ax.set_ylim(0, 72)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(t("루스벨트 득표율 (%)", "Roosevelt's share (%)"), fontsize=10)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_title(t("1936년 미국 대통령 선거: 예측과 결과 (루스벨트 득표율)",
                   "1936 US presidential election: predictions and result (Roosevelt's share)"), fontsize=11.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


sf.make(__file__, draw, size=(8.5, 4.6))
