# Story figure: how long copyright lasts, from the Statute of Anne (1710) to today.
# Checked terms: Statute of Anne 1710 = 14 years + 14 if the author is alive (28 max); US 1790 = 14 + 14 (28 max);
# US 1909-1976 = 28 + renewal, 56 max; US 1976 Act = author's life + 50; US 1998 Act = author's life + 70.
# For "life + N" terms the bar assumes an author who lives 30 years after publication (an example chosen here).
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402

AFTER = 30  # years the example author lives after publication


def draw(fig, ax, t):
    rows = [
        (t("영국 앤 여왕법 (1710)", "UK Statute of Anne (1710)"), [(14, sf.INDIGO), (14, sf.BLUE)], "14 + 14"),
        (t("미국 첫 저작권법 (1790)", "US first copyright act (1790)"), [(14, sf.INDIGO), (14, sf.BLUE)], "14 + 14"),
        (t("미국 1909년법", "US 1909 act"), [(28, sf.INDIGO), (28, sf.BLUE)], "28 + 28"),
        (t("미국 1976년법", "US 1976 act"), [(AFTER, sf.AMBER), (50, sf.RED)], t("저자 사후 50년", "life + 50")),
        (t("미국 1998년법", "US 1998 act"), [(AFTER, sf.AMBER), (70, sf.RED)], t("저자 사후 70년", "life + 70")),
    ]
    for i, (name, parts, note) in enumerate(rows):
        left = 0
        for w, col in parts:
            ax.barh(i, w, left=left, color=col, height=0.6, edgecolor="white")
            left += w
        ax.text(left + 1.5, i, f"{left}" + t("년", " yrs") + f"  ({note})", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 135)
    ax.set_xlabel(t("출판 뒤 보호되는 기간 (년)", "years protected after publication"), fontsize=9.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(t("저작권 보호 기간은 28년에서 100년으로", "Copyright terms grew from 28 years to 100"), fontsize=11.5)
    fig.text(0.5, -0.07, t(f"남보라는 첫 기간, 파랑은 갱신 기간, 노랑은 저자 생존 기간(예: 출판 뒤 {AFTER}년 생존), 빨강은 사후 기간입니다. 1976·1998년 막대는 이 예시 저자 기준입니다.",
                           f"Indigo = first term; blue = renewal; amber = author's lifetime after publication (example: {AFTER} years); red = after death. "
                           "The 1976 and 1998 bars use this example author."),
             ha="center", va="top", fontsize=9.5, color=sf.MUTED, wrap=True)


sf.make(__file__, draw, size=(9.5, 4.4))
