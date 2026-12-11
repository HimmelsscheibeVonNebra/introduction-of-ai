# Story figure: from "Attention Is All You Need" (June 2017) to today's language models.
# A timeline with checked dates (arXiv / OpenAI announcements), and the paper's eight authors listed.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402


def draw(fig, ax, t):
    ax.set_xlim(2017.0, 2023.9)
    ax.set_ylim(-4.2, 4.6)
    ax.axis("off")
    ax.set_title(t("트랜스포머에서 오늘의 언어 모델까지 (날짜는 확인된 값)",
                   "From the Transformer to today's language models (dates checked)"), fontsize=11.5)
    ax.plot([2017.0, 2023.9], [0, 0], color=sf.INK, lw=2.2, zorder=1)
    for yr in range(2017, 2024):
        ax.plot([yr, yr], [-0.12, 0.12], color=sf.INK, lw=1.5)
        ax.text(yr, -0.3, str(yr), ha="center", va="top", fontsize=10, color=sf.MUTED, zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc=sf.PAPER, ec="none"))

    # (decimal year, label ko, label en, height, colour)
    ev = [
        (2017 + 5.4 / 12, "2017.6.12\n트랜스포머 논문\n(저자 8명, 구글)", "12 Jun 2017\nTransformer paper\n(8 authors, Google)", 2.7, sf.RED),
        (2018 + 5.3 / 12, "2018.6\nGPT-1", "Jun 2018\nGPT-1", -2.3, sf.INDIGO),
        (2018 + 9.3 / 12, "2018.10\nBERT", "Oct 2018\nBERT", 1.6, sf.GREEN),
        (2019 + 1.4 / 12, "2019.2\nGPT-2\n(15억 매개변수)", "Feb 2019\nGPT-2\n(1.5 billion parameters)", 3.5, sf.INDIGO),
        (2020 + 4.9 / 12, "2020.5\nGPT-3\n(1750억 매개변수)", "May 2020\nGPT-3\n(175 billion parameters)", 2.2, sf.INDIGO),
        (2022 + 10.97 / 12, "2022.11.30\nChatGPT 공개", "30 Nov 2022\nChatGPT released", -2.3, sf.AMBER),
        (2023 + 2.45 / 12, "2023.3\nGPT-4", "Mar 2023\nGPT-4", 2.2, sf.INDIGO),
    ]
    for x, ko, en, h, c in ev:
        ax.plot([x, x], [0, h * 0.78], color=c, lw=1.6, zorder=2)
        ax.plot([x], [0], "o", color=c, ms=9, zorder=3)
        ax.text(x, h, t(ko, en), ha="center", va="center", fontsize=9.5, color=sf.INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=c, lw=1.5))
    ax.text(2017.0, -3.95, t("저자: Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin",
                             "Authors: Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin"),
            fontsize=9.5, color=sf.MUTED, ha="left")


sf.make(__file__, draw, size=(9.5, 4.8))
