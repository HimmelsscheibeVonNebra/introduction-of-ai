# Concept pictures for the notes of "VAE and GAN" (generative models).
#   python3 content/generative/media/figures.py              draw every picture (Korean and English)
#   python3 content/generative/media/figures.py gan-penalties  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (vae_digits.out, gan_2d.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the coin example of section 2
HEADS, TAILS = 7, 3
# the VAE example of section 3 (vae_digits.out)
MU = [1.0, -0.5]
LOGVAR = [0.0, -1.0]
EPS = [0.5, -1.0]
EPOCHS = [1, 10, 50, 200]
RECON = [31.60, 26.00, 23.50, 22.01]
KL = [1.44, 0.72, 1.79, 2.45]
NEG_ELBO = [33.03, 26.72, 25.30, 24.47]
MEANS = {0: (-0.05, -0.45), 1: (-0.05, 0.30), 2: (-0.57, -1.42), 3: (-1.22, -0.20), 4: (1.71, 0.47),
         5: (-0.44, 0.49), 6: (1.08, -1.07), 7: (0.45, 1.52), 8: (0.00, 0.17), 9: (-1.01, 0.15)}
# the GAN example of section 4 (gan_2d.out)
FAIR = {1: (0, 0), 500: (21, 2), 1000: (54, 8), 2000: (84, 8), 3000: (90, 8)}      # step: (% in a blob, blobs covered)
LAZY = {1000: (9, 1), 2000: (6, 1), 3000: (36, 1)}


def _blend(c1, c2, k):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(a, b))


def _cat(ax, x, y, s=14):
    """A plain cat face (circle, two ears, eyes, whiskers) centred on (x, y), about s units wide."""
    ax.add_patch(Polygon([(x - s * 0.34, y + s * 0.12), (x - s * 0.36, y + s * 0.46), (x - s * 0.1, y + s * 0.3)],
                         closed=True, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO, linewidth=1.3, zorder=3))
    ax.add_patch(Polygon([(x + s * 0.34, y + s * 0.12), (x + s * 0.36, y + s * 0.46), (x + s * 0.1, y + s * 0.3)],
                         closed=True, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO, linewidth=1.3, zorder=3))
    ax.add_patch(Circle((x, y), s * 0.36, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO, linewidth=1.3, zorder=4))
    for dx in (-0.14, 0.14):
        ax.add_patch(Circle((x + dx * s, y + s * 0.06), s * 0.045, color=nf.INK, zorder=5))
    for dy in (-0.02, -0.1):
        for k in (-1, 1):
            ax.plot([x + k * s * 0.1, x + k * s * 0.42], [y - s * 0.07, y + dy * s - s * 0.07], color=nf.INDIGO,
                    lw=1.0, zorder=5)


def _bars(ax, x, y, w, h, heights, color=nf.INDIGO, fc=nf.INDIGO_SOFT):
    """A tiny bar chart standing on (x, y) (left end), w wide, h tall at most."""
    k = len(heights)
    bw = w / k
    top = max(heights)
    for i, v in enumerate(heights):
        ax.add_patch(Rectangle((x + i * bw + 0.3, y), bw - 0.6, h * v / top, facecolor=fc, edgecolor=color,
                               linewidth=1.1, zorder=3))
    ax.plot([x, x + w], [y, y], color=nf.MUTED, lw=1.2, zorder=3)


# ---------------------------------------------------------------- section 0

@nf.figure("recognise-vs-create", size=(8, 3.4))
def recognise_vs_create(ax, t):
    nf.text(ax, 25, 38, t("알아보기", "Recognising"), bold=True)
    nf.text(ax, 75, 38, t("만들어 내기", "Creating"), bold=True)
    ax.plot([50, 50], [4, 40], color=nf.LINE, lw=1.2, ls="--", zorder=1)
    # left: a picture goes in, a word comes out
    pic = nf.box(ax, 12, 21, 18, 18, "", fc=nf.WHITE, ec=nf.MUTED)
    _cat(ax, 12, 20, 13)
    ans = nf.bubble(ax, 38, 21, 17, 9, t("고양이다", "a cat"), tail=None)
    nf.arrow(ax, pic, ans, color=nf.INK)
    nf.note(ax, 25, 6, t("보고 알아봅니다: 쉬운 쪽", "look and tell: the easier side"))
    # right: a word goes in, a picture has to be drawn
    word = nf.bubble(ax, 62, 21, 17, 9, t("고양이", "cat"), tail=None)
    pic2 = nf.box(ax, 89, 21, 18, 18, "", fc=nf.WHITE, ec=nf.AMBER, lw=2)
    _cat(ax, 89, 20, 13)
    nf.arrow(ax, word, pic2, t("그린다", "draw it"), color=nf.AMBER, off=3.2)
    nf.note(ax, 75, 6, t("눈, 귀, 수염, 털의 결을 모두 알아야 합니다", "needs eyes, ears, whiskers and fur all at once"))


@nf.figure("story-who-sets-probability", size=(8, 3.4))
def story_who_sets_probability(ax, t):
    sums = list(range(2, 13))
    counts = [6 - abs(s - 7) for s in sums]            # ways to roll each sum with two dice: 1, 2, ..., 6, ..., 2, 1
    nf.text(ax, 25, 38.5, t("주사위 놀이", "The dice game"), bold=True)
    nf.text(ax, 75, 38.5, t("이 장의 VAE와 GAN", "VAE and GAN in this chapter"), bold=True)
    ax.plot([50, 50], [4, 41], color=nf.LINE, lw=1.2, ls="--", zorder=1)
    p = nf.person(ax, 7, 20, s=10)
    _bars(ax, 22, 14, 24, 14, counts)
    nf.note(ax, 34, 10.2, t("어느 마디가 얼마나 자주", "how often each measure comes up"), fs=9)
    nf.arrow(ax, (12.5, 24), (21, 24), color=nf.INK)
    nf.text(ax, 7, 15.5, t("사람", "a person"), fs=10)
    nf.note(ax, 25, 4.5, t("확률을 사람이 정해 놓았습니다", "the person fixed the probabilities"), color=nf.RED)
    d = nf.cylinder(ax, 59, 22, w=11, h=12, label=t("데이터", "data"), fs=9.5)
    m = nf.robot(ax, 77, 22, s=10)
    nf.text(ax, 77, 12.6, t("모델", "model"), fs=10)
    nf.arrow(ax, (65, 22), (71.5, 22), color=nf.INK)
    nf.arrow(ax, (83, 22), (87, 22), color=nf.INK)
    _bars(ax, 87, 15, 11, 14, [2, 5, 9, 4, 7, 3], color=nf.GREEN, fc=nf.GREEN_SOFT)
    nf.note(ax, 75, 4.5, t("확률을 데이터에서 스스로 배웁니다", "the probabilities are learned from data"), color=nf.GREEN)


# ---------------------------------------------------------------- section 1

@nf.figure("discriminative-vs-generative", size=(8.4, 3.8))
def discriminative_vs_generative(ax, t):
    nf.text(ax, 25, 43, t("판별 모델", "Discriminative model"), bold=True)
    nf.text(ax, 75, 43, t("생성 모델", "Generative model"), bold=True)
    ax.plot([50, 50], [4, 46], color=nf.LINE, lw=1.2, ls="--", zorder=1)
    # left: input -> model -> answer
    pic = nf.box(ax, 8, 26, 12, 12, "", fc=nf.WHITE, ec=nf.MUTED)
    _cat(ax, 8, 25.5, 9)
    mod = nf.box(ax, 26, 26, 14, 10, t("판별\n모델", "model"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    ans = nf.box(ax, 43, 26, 12, 12, t("고양이\n90%", "cat\n90%"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, pic, mod)
    nf.arrow(ax, mod, ans)
    nf.note(ax, 25, 10, t("배우는 것: 입력이 주어졌을 때의 답", "learns: the answer for a given input"))
    # right: the shape of the data -> draw a new one
    rng = np.random.default_rng(3)
    centre = np.array([66, 26])
    pts = rng.normal(0, 1, (200, 2)) * np.array([4.2, 3.0])
    pts = pts[(pts[:, 0] / 10) ** 2 + (pts[:, 1] / 7.2) ** 2 < 1][:40] + centre
    ax.add_patch(Polygon([(centre[0] + 11 * math.cos(a), centre[1] + 8.2 * math.sin(a))
                          for a in np.linspace(0, 2 * math.pi, 60)], closed=True, facecolor=nf.GRAY_SOFT,
                         edgecolor=nf.MUTED, linestyle="--", linewidth=1.1, zorder=1))
    ax.scatter(pts[:, 0], pts[:, 1], s=8, color=nf.INDIGO, zorder=3)
    nf.note(ax, 66, 38, t("데이터의 분포", "the distribution of the data"))
    new = [(71.5, 29.5), (60.5, 22.0)]
    ax.scatter([p[0] for p in new], [p[1] for p in new], s=70, color=nf.AMBER, marker="*", zorder=4)
    out = nf.box(ax, 92, 26, 12, 12, "", fc=nf.WHITE, ec=nf.AMBER, lw=2)
    _cat(ax, 92, 25.5, 9)
    nf.arrow(ax, (78, 26), out, t("뽑기", "sample"), color=nf.AMBER, off=3.0)
    nf.note(ax, 75, 10, t("배우는 것: 데이터 자체의 모양(분포)", "learns: the shape of the data itself"))
    nf.note(ax, 75, 5.5, t("★ = 분포에서 뽑은 새 데이터", "★ = new data drawn from it"), color="#b26a00", fs=9)


# ---------------------------------------------------------------- section 2

@nf.figure("coin-likelihood", size=(7.4, 3.5), kind="plot")
def coin_likelihood(ax, t):
    p = np.linspace(0, 1, 201)
    L = p ** HEADS * (1 - p) ** TAILS
    ax.plot(p, L, color=nf.INDIGO, lw=2.2)
    ax.fill_between(p, L, color=nf.INDIGO_SOFT, alpha=0.7)
    for pv, dx, dy, colour in [(0.5, -0.05, 0.0007, nf.MUTED), (0.7, -0.17, 0.0003, nf.GREEN), (0.9, 0.0, 0.0007, nf.MUTED)]:
        v = pv ** HEADS * (1 - pv) ** TAILS
        ax.scatter([pv], [v], s=60, color=colour, zorder=4)
        ax.annotate(f"p = {pv}\n{v:.5f}", xy=(pv, v), xytext=(pv + dx, v + dy), fontsize=10, color=colour,
                    ha="center", va="bottom" if pv != 0.7 else "center", fontweight="bold" if pv == 0.7 else "normal")
    ax.annotate(t("가능도가 가장 큽니다", "the largest likelihood"), xy=(0.7, 0.00222), xytext=(0.2, 0.0021), fontsize=10,
                color=nf.GREEN, arrowprops=dict(arrowstyle="->", color=nf.GREEN), ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.0031)
    ax.set_title(t("앞 7번, 뒤 3번이 나올 확률", "chance of 7 heads and 3 tails"))
    nf.style(ax, t("앞면 확률 p로 가정", "the assumed chance of heads, p"),
             t("가능도", "likelihood"))


@nf.figure("hidden-coin-box", size=(8.4, 3.8))
def hidden_coin_box(ax, t):
    for x, s in [(11, t("동전 상자", "coin box")), (37, t("숨은 선택 z", "hidden choice z")),
                 (62, t("그때 앞면 확률", "chance of heads then")), (88, t("곱", "product"))]:
        nf.note(ax, x, 42, s, fs=9.5)
    root = nf.box(ax, 11, 21.5, 18, 12, t("A, B가\n반반", "half A,\nhalf B"), fc=nf.WHITE, ec=nf.MUTED)
    rows = [("A", 0.9, 33.5, nf.AMBER_SOFT, nf.AMBER), ("B", 0.2, 9.5, nf.BLUE_SOFT, nf.BLUE)]
    prods = []
    for name, ph, y, fc, ec in rows:
        c = nf.box(ax, 37, y, 17, 9, t(f"동전 {name}", f"coin {name}"), fc=fc, ec=ec, bold=True)
        h = nf.box(ax, 62, y, 15, 9, f"{ph}", fc=nf.WHITE, ec=ec)
        pr = nf.box(ax, 88, y, 19, 9, f"0.5 × {ph} = {0.5 * ph:.2f}", fc=nf.WHITE, ec=ec, fs=10)
        nf.arrow(ax, root, c, "0.5", off=2.6, tc=nf.INDIGO)
        nf.arrow(ax, c, h)
        nf.arrow(ax, h, pr)
        prods.append(pr)
    total = nf.box(ax, 88, 21.5, 19, 9, "0.45 + 0.10 = 0.55", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, prods[0], total, color=nf.GREEN)
    nf.arrow(ax, prods[1], total, color=nf.GREEN)
    nf.note(ax, 38, 21.5, t("먼저 어느 동전인지 나누고,\n각각 계산해 더합니다", "split by which coin it is,\ncompute each, then add"), fs=9.5)
    nf.text(ax, 62, 21.5, t("앞면이 나올 확률 →", "chance of heads →"), fs=9.5, color=nf.GREEN, bold=True, ha="center")


# ---------------------------------------------------------------- section 3

@nf.figure("autoencoder", size=(8.6, 3.1))
def autoencoder(ax, t):
    digit = np.zeros((8, 8))
    digit[1, 1:7] = 1
    for k in range(6):
        digit[2 + k, 5 - k if k < 5 else 1] = 1
    digit[7, 1] = 0
    blur = digit.copy()
    for i in range(8):
        for j in range(8):
            nb = digit[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            blur[i, j] = 0.6 * digit[i, j] + 0.4 * nb.mean()
    shade = lambda v: _blend("#ffffff", nf.INDIGO, min(1.0, v))                       # noqa: E731
    nf.text(ax, 13.4, 33.5, t("그림 (숫자 64개)", "picture (64 numbers)"), fs=10)
    nf.grid(ax, 3, 31, [[""] * 8] * 8, cell=2.6, colors=lambda i, j, v: shade(digit[i, j]))
    enc = nf.box(ax, 33, 20.2, 11, 8, t("인코더", "encoder"), fc=nf.BLUE_SOFT, ec=nf.BLUE, bold=True)
    code = nf.box(ax, 48.5, 20.2, 14, 12, t("코드\n(1.2, −0.5)", "code\n(1.2, −0.5)"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    dec = nf.box(ax, 64, 20.2, 11, 8, t("디코더", "decoder"), fc=nf.BLUE_SOFT, ec=nf.BLUE, bold=True)
    nf.arrow(ax, (24.2, 20.2), enc, lw=1.6)
    nf.arrow(ax, enc, code)
    nf.arrow(ax, code, dec)
    nf.arrow(ax, dec, (75.2, 20.2), lw=1.6)
    nf.text(ax, 86.6, 33.5, t("복원한 그림", "reconstruction"), fs=10)
    nf.grid(ax, 76.2, 31, [[""] * 8] * 8, cell=2.6, colors=lambda i, j, v: shade(blur[i, j]))
    nf.note(ax, 48.5, 11.5, t("숫자 2개만 거칩니다", "only two numbers pass through"), fs=9.5)
    nf.note(ax, 50, 3.6, t("넣은 그림과 나온 그림이 같아지도록 학습 → 다른 만큼이 재구성 오차(손실)",
                          "train so output matches input → the difference is the reconstruction error (loss)"), fs=9.5)


@nf.figure("code-space-clouds", size=(8.4, 3.8))
def code_space_clouds(ax, t):
    rng = np.random.default_rng(7)
    for x0, title in [(2, t("보통의 오토인코더: 점", "Plain autoencoder: points")),
                      (52, t("VAE: 구름", "VAE: clouds"))]:
        nf.box(ax, x0 + 23, 25, 46, 28, "", fc=nf.WHITE, ec=nf.LINE)
        nf.text(ax, x0 + 23, 42.5, title, bold=True)
    # left: tight groups of points with empty land between them
    for (cx, cy), colour in [((12, 17), nf.INDIGO), ((38, 16), nf.BLUE), ((14, 33), nf.GREEN), ((39, 33), "#e08a00")]:
        p = rng.normal(0, 1.4, (9, 2)) + (cx, cy)
        ax.scatter(p[:, 0], p[:, 1], s=14, color=colour, zorder=3)
    ax.scatter([25.5], [25], s=90, color=nf.RED, marker="x", linewidths=2.5, zorder=4)
    nf.text(ax, 25.5, 20, t("빈 땅", "empty land"), fs=10, color=nf.RED, bold=True, bg=nf.WHITE)
    nf.note(ax, 25, 5, t("빈 땅의 코드를 넣으면\n알아볼 수 없는 그림", "a code from the empty land\ngives an unreadable picture"), fs=9.5)
    # right: overlapping clouds around the origin, inside the standard bell
    ax.add_patch(Circle((75, 26.5), 11.5, facecolor="none", edgecolor=nf.MUTED, linestyle="--", linewidth=1.3, zorder=2))
    for dx, dy, r, colour in [(-4.5, -3.2, 5, nf.INDIGO), (4, -4.5, 4.8, nf.BLUE), (-4, 4.5, 4.8, nf.GREEN),
                              (5, 4, 5, "#e08a00"), (0, 0, 4.5, nf.RED)]:
        ax.add_patch(Circle((75 + dx, 26.5 + dy), r, facecolor=colour, edgecolor="none", alpha=0.28, zorder=3))
    ax.scatter([75], [26.5], s=40, color=nf.INK, marker="+", zorder=5)
    nf.text(ax, 75, 12.8, t("점선: 표준 종 모양 곡선 (평균 0, 퍼짐 1)", "dashed: standard bell (mean 0, spread 1)"), fs=9, color=nf.MUTED)
    nf.note(ax, 75, 5, t("구름이 겹쳐 빈틈이 없으니\n아무 점을 뽑아도 그럴듯한 그림", "clouds overlap with no gaps, so any\npoint gives a believable picture"), fs=9.5)


@nf.figure("reparameterise", size=(8.4, 3.5), kind="plot", panels=("plot", "plot"))
def reparameterise(axes, t):
    names = t(["첫째 코드 숫자", "둘째 코드 숫자"], ["first code number", "second code number"])
    xs = np.linspace(-3.6, 3.6, 300)
    for k, ax in enumerate(axes):
        mu, sigma, eps = MU[k], math.exp(LOGVAR[k] / 2), EPS[k]
        z = mu + sigma * eps
        kl = -0.5 * (1 + LOGVAR[k] - mu ** 2 - math.exp(LOGVAR[k]))
        pdf = lambda m, s: np.exp(-0.5 * ((xs - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))      # noqa: E731
        ax.plot(xs, pdf(0, 1), color=nf.MUTED, lw=1.6, ls="--", label=t("표준 곡선", "standard bell"))
        ax.plot(xs, pdf(mu, sigma), color=nf.INDIGO, lw=2.2, label=t("인코더의 구름", "encoder's cloud"))
        ax.fill_between(xs, pdf(mu, sigma), color=nf.INDIGO_SOFT, alpha=0.6)
        ax.scatter([z], [0], s=90, color=nf.AMBER, zorder=5, clip_on=False)
        sgn = lambda v: f"−{abs(v):.4g}" if v < 0 else f"{v:.4g}"                              # noqa: E731
        calc = f"z = {sgn(mu)} + {sigma:.3g} × {'(' + sgn(eps) + ')' if eps < 0 else sgn(eps)}"
        ax.annotate(f"{calc}\n= {sgn(z)}" if k == 0 else f"z = {sgn(mu)}\n+ {sigma:.3g} × ({sgn(eps)})\n= {sgn(z)}",
                    xy=(z, 0), xytext=(z + (1.0 if k == 0 else -1.0), 0.5 if k == 0 else 0.5),
                    fontsize=10, color="#b26a00", ha="center", arrowprops=dict(arrowstyle="->", color=nf.AMBER))
        ax.set_ylim(0, 0.8)
        ax.set_xlim(-3.6, 3.6)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
        nf.style(ax, f"{names[k]}  (μ = {mu:g}, σ = {sigma:.3g})", t("가능성의 높이", "height = how likely") if k == 0 else None,
                 title=t(f"KL 벌점 {kl:.3g}", f"KL penalty {kl:.3g}"))
        if k == 0:
            ax.legend(frameon=False, fontsize=9.5, loc="upper left")


@nf.figure("vae-loss-over-training", size=(8.4, 3.5), kind="plot", panels=("plot", "plot"), widths=[1.25, 1])
def vae_loss_over_training(axes, t):
    ax, ax2 = axes
    pos = range(len(EPOCHS))
    ax.plot(pos, NEG_ELBO, marker="o", color=nf.INDIGO, lw=2.2, label="−ELBO")
    ax.plot(pos, RECON, marker="s", color=nf.BLUE, lw=2, ls="--", label=t("재구성 오차", "reconstruction"))
    for i, v in enumerate(NEG_ELBO):
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9.5, color=nf.INDIGO)
    ax.set_xticks(list(pos), [str(e) for e in EPOCHS])
    ax.set_ylim(18, 36)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    nf.style(ax, t("에포크", "epoch"), t("이미지 한 장당 손실", "loss per image"), title=t("−ELBO는 계속 줄어듭니다", "−ELBO keeps falling"))
    ax2.plot(pos, KL, marker="o", color=nf.AMBER, lw=2.2)
    for i, v in enumerate(KL):
        ax2.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9.5, color="#b26a00")
    ax2.set_xticks(list(pos), [str(e) for e in EPOCHS])
    ax2.set_ylim(0, 3.2)
    nf.style(ax2, t("에포크", "epoch"), "KL", title=t("KL은 줄었다가 다시 늘어납니다", "KL falls, then rises again"))


@nf.figure("digit-means-walk", size=(7.2, 4.3), kind="plot")
def digit_means_walk(ax, t):
    a, b = np.array(MEANS[0]), np.array(MEANS[7])
    walk = np.array([a + (b - a) * k / 7 for k in range(8)])
    ax.plot(walk[:, 0], walk[:, 1], color=nf.AMBER, lw=2, zorder=2)
    ax.scatter(walk[:, 0], walk[:, 1], s=34, color=nf.AMBER, zorder=3, label=t("0에서 7로 걷는 8개 지점", "8 steps from 0 to 7"))
    offsets = {0: (-12, -4), 7: (10, 4), 1: (-13, 3), 8: (-13, -9), 2: (0, -13), 3: (-13, 0), 4: (11, 0), 5: (-11, 6),
               6: (11, 0), 9: (-11, 0)}
    for d, (x, y) in MEANS.items():
        big = d in (0, 7)
        ax.scatter([x], [y], s=140 if big else 90, color=nf.INDIGO if not big else nf.RED, zorder=4)
        ax.annotate(str(d), (x, y), textcoords="offset points", xytext=offsets[d], ha="center", va="center", fontsize=12,
                    fontweight="bold", color=nf.INK)
    ax.axhline(0, color=nf.LINE, lw=1)
    ax.axvline(0, color=nf.LINE, lw=1)
    ax.set_xlim(-1.9, 2.3)
    ax.set_ylim(-1.8, 2.0)
    ax.set_xticks([-1, 0, 1, 2])
    ax.set_yticks([-1, 0, 1, 2])
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    nf.style(ax, t("코드 숫자 1", "code number 1"), t("코드 숫자 2", "code number 2"))
    ax.set_title(t("숫자마다의 평균 코드", "the mean code of each digit"))


# ---------------------------------------------------------------- section 4

@nf.figure("forger-detective", size=(8.8, 3.9))
def forger_detective(ax, t):
    noise = nf.box(ax, 9, 29, 14, 9, t("무작위\n숫자 2개", "2 random\nnumbers"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    gen = nf.box(ax, 31, 29, 18, 11, t("생성자\n(위조범)", "generator\n(forger)"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    fake = nf.box(ax, 53, 29, 14, 9, t("가짜 점", "fake point"), fc=nf.WHITE, ec=nf.AMBER, fs=10)
    real = nf.box(ax, 53, 8, 14, 9, t("진짜 점", "real point"), fc=nf.WHITE, ec=nf.GREEN, fs=10)
    det = nf.box(ax, 76, 18, 19, 11, t("판별자\n(탐정)", "discriminator\n(detective)"), fc=nf.BLUE_SOFT, ec=nf.BLUE, bold=True)
    out = nf.box(ax, 94, 18, 10, 12, t("진짜일\n확률", "chance\nit is\nreal"), fc=nf.WHITE, ec=nf.BLUE, fs=9.5)
    nf.arrow(ax, noise, gen)
    nf.arrow(ax, gen, fake)
    nf.arrow(ax, fake, det)
    nf.arrow(ax, real, det)
    nf.arrow(ax, det, out)
    nf.arrow(ax, det.T, gen.T, t("위조범은 탐정이 속을수록 좋습니다", "the forger does better the more the detective is fooled"),
             color=nf.RED, dashed=True, rad=0.42, pos=0.5, off=1.8, fs=9.5, gap=0.4, tc=nf.RED)
    nf.note(ax, 3, 15, t("한 판은 두 차례입니다", "one round has two turns"), fs=9.5, ha="left")
    nf.badge(ax, 4.5, 10.5, 1, fc=nf.BLUE, tc=nf.WHITE)
    nf.badge(ax, 4.5, 5, 2, fc=nf.AMBER)
    nf.note(ax, 8.5, 10.5, t("탐정만 조금 배웁니다", "only the detective\nlearns a little"), fs=9, ha="left")
    nf.note(ax, 8.5, 5, t("위조범만 조금 배웁니다", "then only the forger\nlearns a little"), fs=9, ha="left")


@nf.figure("gan-penalties", size=(7.6, 3.7), kind="plot")
def gan_penalties(ax, t):
    p = np.linspace(0.04, 1, 300)
    ax.plot(p, -np.log(p), color=nf.INDIGO, lw=2.2)
    pts = [(0.8, nf.GREEN, t("탐정 · 진짜 점", "detective · real point"), (0.9, 0.62)),
           (0.7, nf.BLUE, t("탐정 · 가짜 점 (1 − 0.3)", "detective · fake point (1 − 0.3)"), (0.66, 1.2)),
           (0.3, nf.RED, t("위조범 · 가짜 점", "forger · fake point"), (0.42, 1.75))]
    for pv, colour, label, xy in pts:
        v = -math.log(pv)
        ax.scatter([pv], [v], s=70, color=colour, zorder=4)
        ax.annotate(f"{label}\np = {pv:g} → {v:.3f}", xy=(pv, v), xytext=xy, fontsize=10, color=colour, ha="center",
                    arrowprops=dict(arrowstyle="->", color=colour))
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 2.3)
    nf.style(ax, t("정답에 준 확률 p", "probability given to the right answer, p"), t("벌점 −log(p)", "penalty −log(p)"))


@nf.figure("gan-progress", size=(8.6, 3.5), kind="plot", panels=("plot", "plot"))
def gan_progress(axes, t):
    ax, ax2 = axes
    for a, idx, title, ylabel, top in [(ax, 0, t("덩어리 안에 들어온 가짜 점", "fake points inside a blob"), t("가짜 점의 비율 (%)", "share of fake points (%)"), 100),
                                       (ax2, 1, t("채워진 덩어리", "blobs covered"), t("덩어리 수", "blobs"), 8)]:
        fx, fy = list(FAIR), [v[idx] for v in FAIR.values()]
        lx, ly = list(LAZY), [v[idx] for v in LAZY.values()]
        a.plot(fx, fy, marker="o", color=nf.GREEN, lw=2.2, label=t("공평한 게임", "balanced game"))
        a.plot(lx, ly, marker="s", color=nf.RED, lw=2.2, ls="--", label=t("게으른 탐정", "lazy detective"))
        a.set_ylim(-top * 0.04, top * 1.08)
        a.set_xlim(-100, 3150)
        a.set_xticks([0, 1000, 2000, 3000])
        nf.style(a, t("학습 횟수", "training step"), ylabel, title=title)
    ax.annotate("90%", (3000, 90), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=10, color=nf.GREEN)
    ax.annotate("36%", (3000, 36), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=10, color=nf.RED)
    ax2.annotate("8/8", (2000, 8), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10, color=nf.GREEN)
    ax2.annotate("1/8", (3000, 1), textcoords="offset points", xytext=(-4, 8), ha="right", fontsize=10, color=nf.RED)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")


@nf.figure("blobs-covered", size=(8.2, 3.7))
def blobs_covered(ax, t):
    for cx, title, covered, colour, soft, verdict in [
            (25, t("공평한 게임", "balanced game"), 8, nf.GREEN, nf.GREEN_SOFT, t("덩어리 8개 중 8개를 채움", "8 of 8 blobs covered")),
            (75, t("게으른 탐정", "lazy detective"), 1, nf.RED, nf.RED_SOFT, t("덩어리 8개 중 1개만 채움", "only 1 of 8 blobs covered"))]:
        nf.text(ax, cx, 43.5, title, bold=True)
        ax.add_patch(Circle((cx, 22.5), 14, facecolor="none", edgecolor=nf.LINE, linewidth=1.2, linestyle="--", zorder=1))
        for k in range(8):
            a = math.radians(90 - 45 * k)                                             # like the numbers on a clock face
            x, y = cx + 14 * math.cos(a), 22.5 + 14 * math.sin(a)
            filled = k < covered
            ax.add_patch(Circle((x, y), 3.3, facecolor=soft if filled else nf.WHITE, edgecolor=colour if filled else nf.MUTED,
                                linewidth=1.6, linestyle="-" if filled else "--", zorder=2))
            if filled:
                rng = np.random.default_rng(k + 11)
                p = np.clip(rng.normal(0, 0.9, (7, 2)), -2.2, 2.2) + (x, y)
                ax.scatter(p[:, 0], p[:, 1], s=8, color=colour, zorder=3)
        nf.text(ax, cx, 22.5, f"{covered}/8", fs=15, bold=True, color=colour)
        nf.note(ax, cx, 2.2, verdict, fs=10)
    ax.plot([50, 50], [4, 44], color=nf.LINE, lw=1.2, ls="--", zorder=1)


# ---------------------------------------------------------------- section 5

@nf.figure("trade-off-map", size=(7.8, 3.8))
def trade_off_map(ax, t):
    nf.arrow(ax, (12, 7), (92, 7), lw=2, color=nf.MUTED)
    nf.arrow(ax, (12, 7), (12, 44), lw=2, color=nf.MUTED)
    nf.note(ax, 52, 2.5, t("학습의 안정성  →  더 안정적", "how stable the training is  →  more stable"), fs=10)
    nf.text(ax, 3, 26, t("결과의 선명함  →  더 선명", "how sharp the result is  →  sharper"), fs=10, color=nf.MUTED, rot=90)
    vae = nf.box(ax, 70, 20, 34, 15, t("VAE\n안정적 · 흐릿한 경향", "VAE\nstable · tends to blur"), fc=nf.BLUE_SOFT, ec=nf.BLUE, bold=True, fs=10.5)
    gan = nf.box(ax, 34, 35, 34, 15, t("GAN\n선명함 · 불안정", "GAN\nsharp · unstable"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True, fs=10.5)
    nf.note(ax, 70, 9.8, t("실패 모습: 흐릿한 평균", "failure: a blurry average"), fs=9.5, color=nf.RED)
    nf.note(ax, 34, 26, t("실패 모습: 모드 붕괴", "failure: mode collapse"), fs=9.5, color=nf.RED)


nf.run(__file__)
