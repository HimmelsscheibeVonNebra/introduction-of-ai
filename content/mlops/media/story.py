# Story figure: Knight Capital, 1 August 2012.
# Left: eight order-routing servers, seven with the new code and one still running the old code.
# Right: a SKETCH of the loss growing during the roughly 45 minutes. Checked facts: about 45 minutes,
# loss of more than $460 million (SEC press release 2013-222). The curve's shape between is illustrative only.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import storyfig as sf  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402


def draw(fig, ax, t):
    fig.clear()
    left = fig.add_axes([0.0, 0.0, 0.46, 0.9])
    right = fig.add_axes([0.58, 0.12, 0.40, 0.70])
    left.set_xlim(0, 10)
    left.set_ylim(0, 8)
    left.axis("off")
    for i in range(8):
        col, row = i % 4, i // 4
        x, y = 0.4 + col * 2.4, 4.4 - row * 3.4
        bad = i == 7
        color = sf.RED if bad else sf.GREEN
        left.add_patch(FancyBboxPatch((x, y), 2.0, 2.4, boxstyle="round,pad=0.05", fc=color, ec=sf.INK, lw=1.2))
        left.text(x + 1.0, y + 1.5, t(f"서버 {i + 1}", f"server {i + 1}"), ha="center", color="white",
                  fontsize=10, fontweight="bold")
        left.text(x + 1.0, y + 0.6, t("옛 코드", "old code") if bad else t("새 코드", "new code"),
                  ha="center", color="white", fontsize=9.5)
    left.text(5, 7.6, t("배포 후: 여덟 대 중 한 대만 옛 코드", "After the rollout: one of eight still runs old code"),
              ha="center", fontsize=10.5, fontweight="bold")
    left.text(5, 0.4, t("그 한 대가 오래된 기능(Power Peg)을 깨웠습니다", "That one server woke an old function (Power Peg)"),
              ha="center", fontsize=9.5, color=sf.MUTED)

    m = np.linspace(0, 45, 200)
    loss = 460 * (m / 45) ** 1.3            # illustrative shape only
    right.plot(m, loss, color=sf.RED, lw=2.5)
    right.fill_between(m, loss, color=sf.RED, alpha=0.12)
    right.axhline(460, color=sf.MUTED, lw=1, ls=":")
    right.text(1, 475, t("4억 6천만 달러 이상", "more than $460 million"), fontsize=9.5, color=sf.INK)
    right.set_facecolor(sf.PAPER)
    right.set_xlim(0, 47)
    right.set_ylim(0, 540)
    right.set_xlabel(t("개장 후 시간 (분), 약 45분", "minutes after the open (about 45)"), fontsize=10)
    right.set_ylabel(t("누적 손실 (백만 달러)", "loss so far ($ million)"), fontsize=10)
    right.set_title(t("손실이 불어난 모습 (스케치: 곡선 모양은 어림)", "How the loss grew (sketch: curve shape approximate)"),
                    fontsize=10.5)
    for s in ("top", "right"):
        right.spines[s].set_visible(False)


sf.make(__file__, draw, size=(9.5, 4.4))
