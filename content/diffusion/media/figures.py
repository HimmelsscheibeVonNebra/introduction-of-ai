# Concept pictures for the notes of "Diffusion models".
#   python3 content/diffusion/media/figures.py               draw every picture (Korean and English)
#   python3 content/diffusion/media/figures.py one-step      draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (noising_by_hand.out, diffusion_2d.out) or are computed here.
# Colours: INDIGO = data / signal, BLUE = noise, AMBER = what we look at, GREEN = result, RED = warning.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the 5-step schedule of the notes (beta = 0.1 ... 0.5)
BETAS = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
ALPHA_BAR = np.cumprod(1 - BETAS)
SIGNAL = np.sqrt(ALPHA_BAR)
NOISE = np.sqrt(1 - ALPHA_BAR)

RING = np.array([[0, 0, 1, 1, 1, 1, 0, 0],
                 [0, 1, 1, 0, 0, 1, 1, 0],
                 [1, 1, 0, 0, 0, 0, 1, 1],
                 [1, 0, 0, 0, 0, 0, 0, 1],
                 [1, 0, 0, 0, 0, 0, 0, 1],
                 [1, 1, 0, 0, 0, 0, 1, 1],
                 [0, 1, 1, 0, 0, 1, 1, 0],
                 [0, 0, 1, 1, 1, 1, 0, 0]], dtype=float)


def pixels(ax, x, y, img, cell=3.2):
    """Draw a small grey picture with its top-left corner at (x, y); dark = high value."""
    for i, row in enumerate(img):
        for j, v in enumerate(row):
            g = float(np.clip(0.97 - 0.62 * v, 0.0, 1.0))
            ax.add_patch(Rectangle((x + j * cell, y - (i + 1) * cell), cell, cell, facecolor=(g, g, g * 1.02 if g < 0.98 else g),
                                   edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((x, y - len(img) * cell), cell * len(img[0]), cell * len(img), facecolor="none",
                           edgecolor=nf.LINE, linewidth=1.2, zorder=3))


def moons(n=140, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, np.pi, n)
    m0 = np.c_[np.cos(a), np.sin(a)]
    b = rng.uniform(0, np.pi, n)
    m1 = np.c_[1 - np.cos(b), 0.5 - np.sin(b)]
    return m0 + rng.normal(0, 0.05, m0.shape), m1 + rng.normal(0, 0.05, m1.shape)


# ---------------------------------------------------------------- section 0

@nf.figure("forward-reverse", size=(8, 4.2))
def forward_reverse(ax, t):
    rng = np.random.default_rng(5)
    eps = rng.normal(size=RING.shape)
    x0 = RING * 2 - 1
    levels = [1.0, 0.85, 0.5, 0.0]
    names = t(["깨끗한 그림", "조금 흐려짐", "거의 안 보임", "순수한 노이즈"],
              ["clean picture", "a little blurred", "barely visible", "pure noise"])
    centres = [14, 38, 62, 86]
    for c, s, name in zip(centres, levels, names):
        img = (s * x0 + np.sqrt(1 - s ** 2) * eps) * 0.8 + 0.5
        pixels(ax, c - 11.2, 40, img, cell=2.8)
        nf.note(ax, c, 11.2, name, fs=10)
    nf.arrow(ax, (6, 47), (94, 47), t("순방향: 규칙대로 노이즈를 더함 (배울 것 없음)",
                                       "forward: add noise by a fixed rule (nothing to learn)"),
             color=nf.BLUE, lw=2.2, off=0, tc=nf.BLUE, fs=10.5)
    nf.arrow(ax, (94, 4.5), (6, 4.5), t("역방향: 노이즈를 걷어 냄 (확산 모델이 배우는 것)",
                                         "reverse: remove the noise (what the diffusion model learns)"),
             color=nf.GREEN, lw=2.2, off=0, tc=nf.GREEN, fs=10.5)


# ---------------------------------------------------------------- section 1

@nf.figure("one-step", size=(8, 3.8))
def one_step(ax, t):
    old = nf.box(ax, 13, 36, 22, 9, t("옛 점\n(2, 1)", "old point\n(2, 1)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    noise = nf.box(ax, 13, 12, 22, 9, t("노이즈\n(0.5, −1.0)", "noise\n(0.5, −1.0)"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    keep = nf.box(ax, 51, 36, 26, 9, "(1.8974, 0.9487)", fc=nf.WHITE, ec=nf.INDIGO)
    add = nf.box(ax, 51, 12, 26, 9, "(0.1581, −0.3162)", fc=nf.WHITE, ec=nf.BLUE)
    new = nf.box(ax, 87, 24, 22, 13, t("새 점\n(2.0555, 0.6325)", "new point\n(2.0555, 0.6325)"), fc=nf.GREEN_SOFT, ec=nf.GREEN,
                 bold=True)
    nf.arrow(ax, old, keep, "× 0.9487", color=nf.INDIGO, tc=nf.INDIGO, off=2.6)
    nf.arrow(ax, noise, add, "× 0.3162", color=nf.BLUE, tc=nf.BLUE, off=-2.6)
    nf.arrow(ax, keep, new, color=nf.INDIGO)
    nf.arrow(ax, add, new, color=nf.BLUE)
    nf.text(ax, 70, 24, "+", fs=16, bold=True)
    nf.note(ax, 51, 43, t("옛 점을 조금 줄이고 …", "shrink the old point a little ..."))
    nf.note(ax, 51, 3.5, t("… 노이즈를 조금 섞습니다", "... and mix in a little noise"))


@nf.figure("signal-noise", size=(7, 3.6), kind="plot")
def signal_noise(ax, t):
    steps = np.arange(0, 6)
    sig = np.r_[1.0, SIGNAL]
    noi = np.r_[0.0, NOISE]
    ax.plot(steps, sig, marker="o", ms=5, lw=2.2, color=nf.INDIGO, label=t("신호 √ᾱ (원본이 남은 정도)", "signal √ᾱ (how much original is left)"))
    ax.plot(steps, noi, marker="o", ms=5, lw=2.2, color=nf.BLUE, label=t("노이즈 √(1 − ᾱ)", "noise √(1 − ᾱ)"))
    for k in (1, 3, 5):
        ax.annotate(f"{sig[k]:.3f}", (k, sig[k]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=10, color=nf.INDIGO)
        ax.annotate(f"{noi[k]:.3f}", (k, noi[k]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=10, color=nf.BLUE)
    ax.set_ylim(-0.1, 1.2)
    ax.set_xticks(steps)
    ax.legend(frameon=False, loc="upper center", fontsize=10, ncol=1, bbox_to_anchor=(0.62, 1.0))
    nf.style(ax, t("단계 t (β = 0.1, 0.2, 0.3, 0.4, 0.5)", "step t (β = 0.1, 0.2, 0.3, 0.4, 0.5)"), t("비율", "share"))


@nf.figure("jump-formula", size=(7.5, 3.6), kind="plot")
def jump_formula(ax, t):
    rng = np.random.default_rng(11)
    n = 20000
    x = np.full(n, 2.0)
    for beta in BETAS[:3]:
        x = np.sqrt(1 - beta) * x + np.sqrt(beta) * rng.normal(size=n)
    y = SIGNAL[2] * 2.0 + NOISE[2] * rng.normal(size=n)
    bins = np.linspace(-1, 4, 60)
    ax.hist(x, bins=bins, color=nf.INDIGO, alpha=0.45, label=t(f"작은 걸음 세 번 (평균 {x.mean():.2f}, 퍼짐 {x.std():.2f})",
                                                           f"three small steps (mean {x.mean():.2f}, spread {x.std():.2f})"))
    ax.hist(y, bins=bins, histtype="step", lw=2.2, color=nf.AMBER, label=t(f"한 번에 건너뛰기 (공식: 평균 {SIGNAL[2] * 2:.2f}, 퍼짐 {NOISE[2]:.2f})",
                                                                         f"one jump (formula: mean {SIGNAL[2] * 2:.2f}, spread {NOISE[2]:.2f})"))
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_ylim(0, 1650)
    ax.set_yticks([])
    nf.style(ax, t("숫자 2.0의 사본 20000개가 3단계 뒤에 가진 값", "values of 20000 copies of the number 2.0 after step 3"),
             t("사본의 수", "number of copies"))


# ---------------------------------------------------------------- section 2

@nf.figure("recover-original", size=(8, 4.2))
def recover_original(ax, t):
    x0 = nf.box(ax, 11, 30, 16, 9, t("원본\nx0 = 2.0", "original\nx0 = 2.0"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    x3 = nf.box(ax, 43, 30, 18, 9, t("노이즈 낀 점\nx3 = 1.772", "noisy point\nx3 = 1.772"), fc=nf.WHITE, ec=nf.INDIGO)
    bot = nf.robot(ax, 80, 32, s=10, color=nf.INDIGO, label=t("신경망", "network"))
    eps = nf.box(ax, 27, 47, 22, 7, t("진짜 노이즈 = 0.5", "true noise = 0.5"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    nf.arrow(ax, x0, x3, "0.710 × 2.0\n+ 0.704 × 0.5", color=nf.INDIGO, tc=nf.INK, off=-6.5, fs=9)
    nf.arrow(ax, eps, (27, 31.5), color=nf.BLUE)
    nf.arrow(ax, x3, (74.5, 30), t("x3와 t = 3", "x3 and t = 3"), color=nf.INDIGO, off=2.4, fs=9.5)
    guess = nf.box(ax, 85, 10, 22, 8, t("추측 = 0.5", "guess = 0.5"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5)
    nf.arrow(ax, (80, 24.5), guess, color=nf.BLUE, rad=-0.1)
    back = nf.box(ax, 28, 10, 48, 8, "(1.772 − 0.704 × 0.5) ÷ 0.710 = 2.0", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11)
    nf.arrow(ax, guess, back, t("추측이 맞으면\n거꾸로 계산", "if right,\ncompute back"), color=nf.GREEN, tc=nf.GREEN,
             off=4.2, fs=9.5)


@nf.figure("training-loop", size=(8.5, 3.3))
def training_loop(ax, t):
    labels = t(["진짜 데이터에서\n점 x0 뽑기", "단계 t를\n무작위로 고르기", "노이즈를 뽑아\nx_t 만들기", "신경망이 (x_t, t)를\n보고 노이즈 추측",
                "추측과 진짜 노이즈의\n차이 = 손실로 고치기"],
               ["draw a point x0\nfrom real data", "pick a step t\nat random", "draw noise and\nmake x_t", "network guesses the\nnoise from (x_t, t)",
                "guess vs true noise:\nthe gap is the loss"])
    fcs = [nf.INDIGO_SOFT, nf.WHITE, nf.BLUE_SOFT, nf.WHITE, nf.GREEN_SOFT]
    ecs = [nf.INDIGO, nf.INDIGO, nf.BLUE, nf.INDIGO, nf.GREEN]
    xs = [9, 29.5, 50, 70.5, 91]
    b = []
    for k, (x, s) in enumerate(zip(xs, labels)):
        b.append(nf.box(ax, x, 22, 16, 15, s, fc=fcs[k], ec=ecs[k], fs=9.5))
        nf.badge(ax, x - 6.2, 31.6, k + 1)
    for k in range(4):
        nf.arrow(ax, b[k], b[k + 1], color=nf.MUTED)
    nf.arrow(ax, (91, 12.5), (9, 12.5), t("256개 점마다 이 다섯 단계를 되풀이", "repeat these five steps, 256 points at a time"),
             color=nf.AMBER, lw=2, rad=-0.0, off=-0.0, tc=nf.INK)
    nf.note(ax, 50, 4.5, t("앞 절의 공식 덕분에 2번에서 t단계로 곧장 건너뜁니다", "thanks to the jump formula, step 2 goes straight to t"))


@nf.figure("loss-curve", size=(7, 3.4), kind="plot")
def loss_curve(ax, t):
    steps = [1, 1000, 4000]
    loss = [0.985, 0.210, 0.180]
    ax.plot(steps, loss, color=nf.LINE, lw=1.4, zorder=1)
    ax.scatter(steps, loss, s=60, color=nf.INDIGO, zorder=3)
    for s, l, dx in zip(steps, loss, (260, 0, -60)):
        ax.annotate(f"{l:.3f}", (s, l), textcoords="offset points", xytext=(30 if s == 1 else 0, 9), ha="center", fontsize=10.5, color=nf.INDIGO,
                    fontweight="bold")
    ax.axhline(1.0, color=nf.RED, lw=1.2, linestyle="--")
    ax.text(4000, 1.04, t("아무것도 모르고 0을 찍을 때 ≈ 1", "knowing nothing, guessing 0: about 1"), color=nf.RED, ha="right", fontsize=10)
    ax.set_ylim(0, 1.25)
    ax.set_xlim(-200, 4300)
    ax.set_xticks([1, 1000, 4000])
    nf.style(ax, t("학습 횟수", "training step"), t("노이즈 맞히기 손실", "noise-prediction loss"))


# ---------------------------------------------------------------- section 3

@nf.figure("sampling-loop", size=(8.5, 4.4))
def sampling_loop(ax, t):
    rng = np.random.default_rng(8)
    nf.box(ax, 12, 25, 21, 22, fc=nf.WHITE, ec=nf.LINE)
    p = rng.normal(size=(120, 2))
    ax.scatter(12 + p[:, 0] * 3.2, 25 + p[:, 1] * 3.2, s=5, color=nf.BLUE, zorder=3, lw=0)
    nf.note(ax, 12, 10.5, t("순수한 노이즈 점 x_T", "a pure-noise point x_T"), fs=9.5)
    nf.box(ax, 88, 25, 21, 22, fc=nf.WHITE, ec=nf.LINE)
    m0, m1 = moons(110)
    for m in (m0, m1):
        ax.scatter(88 + (m[:, 0] - 0.5) * 5.6, 25 + (m[:, 1] - 0.25) * 5.6, s=5, color=nf.INDIGO, zorder=3, lw=0)
    nf.note(ax, 88, 10.5, t("새 데이터 x0", "new data x0"), fs=9.5)
    s2 = nf.box(ax, 50, 40, 30, 7.5, t("② 노이즈를 추측", "② guess the noise"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5)
    s3 = nf.box(ax, 50, 28, 30, 7.5, t("③ 추측의 몫을 뺌", "③ subtract its share"), fc=nf.WHITE, ec=nf.INDIGO, fs=10.5)
    s4 = nf.box(ax, 50, 16, 30, 7.5, t("④ 무작위를 조금 더함", "④ add a little randomness"), fc=nf.WHITE, ec=nf.INDIGO, fs=10.5)
    nf.arrow(ax, s2, s3, color=nf.MUTED)
    nf.arrow(ax, s3, s4, color=nf.MUTED)
    nf.arrow(ax, (12 + 10.5 + 0.8, 33), s2, t("① 시작", "① start"), color=nf.AMBER, tc=nf.INK, off=1.8)
    nf.arrow(ax, (66.2, 13.2), (76.2, 17), t("끝", "done"), color=nf.GREEN, tc=nf.GREEN, off=-2.4)
    nf.arrow(ax, (66.2, 18.8), (66.2, 41.5), color=nf.AMBER, rad=0.3, lw=2)
    nf.text(ax, 50, 4.5, t("⑤ 단계를 하나 줄이고 ②로 돌아감: 100번 되풀이", "⑤ lower the step by one and go back to ②: 100 times"),
            fs=10, color=nf.INK)


@nf.figure("noise-to-moons", size=(8.5, 3.3))
def noise_to_moons(ax, t):
    rng = np.random.default_rng(21)
    m0, m1 = moons(120)
    data = np.vstack([m0, m1]) - np.array([0.5, 0.25])
    eps = rng.normal(size=data.shape)
    sigs = [0.005, 0.277, 0.955, 1.0]
    labels = t(["100단계 뒤\n(신호 0.005)", "50단계 뒤\n(신호 0.277)", "10단계 뒤\n(신호 0.955)", "깨끗한 데이터\n(신호 1)"],
               ["after step 100\n(signal 0.005)", "after step 50\n(signal 0.277)", "after step 10\n(signal 0.955)", "clean data\n(signal 1)"])
    cx = [13, 38, 63, 88]
    shapes = []
    for c, s, lab in zip(cx, sigs, labels):
        nf.box(ax, c, 21, 21, 21, fc=nf.WHITE, ec=nf.LINE)
        pts = s * data + np.sqrt(1 - s ** 2) * eps
        ax.scatter(c + pts[:, 0] * 3.0, 21 + pts[:, 1] * 3.0, s=5, color=nf.INDIGO if s > 0.9 else nf.BLUE, zorder=3, lw=0)
        nf.note(ax, c, 4.5, lab, fs=9.5)
        shapes.append((c, 21))
    for k in range(3):
        nf.arrow(ax, (cx[k] + 11.2, 21), (cx[k + 1] - 11.2, 21), color=nf.GREEN, lw=2)
    nf.text(ax, 50, 36.5, t("표본추출은 노이즈 구름에서 시작해 이 길을 거꾸로 걷습니다", "sampling starts at the noise cloud and walks this road backwards"),
            fs=10.5, color=nf.GREEN, bold=True)


# ---------------------------------------------------------------- section 4

@nf.figure("guidance-push", size=(8, 3.4))
def guidance_push(ax, t):
    def X(v):
        return 8 + v * 70
    nf.arrow(ax, (6, 11), (96, 11), color=nf.MUTED, lw=1.4)
    ax.plot([X(0), X(0)], [9.8, 12.2], color=nf.MUTED, lw=1.4, zorder=3)
    nf.note(ax, X(0), 6.5, "0", fs=10)
    for v in (0.5, 0.8, 1.1):
        nf.note(ax, X(v), 6.5, f"{v:g}", fs=10)
    nf.note(ax, 96, 2.8, t("노이즈 추측의 크기", "size of the noise guess"), fs=9.5, ha="right")
    for v, col in ((0.5, nf.BLUE), (0.8, nf.INDIGO), (1.1, nf.GREEN)):
        nf.node(ax, X(v), 11, r=1.8, fc=col)
        ax.plot([X(v), X(v)], [13.2, 28.5], color=col, lw=1.2, linestyle=":", zorder=1)
    nf.box(ax, X(0.5), 33, 19, 9, t("조건 없음\n0.5", "no condition\n0.5"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10.5)
    nf.box(ax, X(0.8), 33, 19, 9, t("조건 있음\n0.8", "with condition\n0.8"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10.5)
    nf.box(ax, X(1.1), 33, 19, 9, t("가이드\n1.1", "guided\n1.1"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.arrow(ax, (X(0.5) + 1, 17), (X(0.8) - 1, 17), t("차이 0.3", "gap 0.3"), color=nf.AMBER, lw=2, off=2.4, tc=nf.INK)
    nf.arrow(ax, (X(0.8) + 1, 17), (X(1.1) - 1, 17), t("w × 차이 = 1 × 0.3", "w × gap = 1 × 0.3"), color=nf.GREEN, lw=2, off=2.4,
             tc=nf.GREEN)


@nf.figure("guidance-scale", size=(8, 3.5), panels=("plot", "plot"))
def guidance_scale(axs, t):
    ws = ["0", "1", "3"]
    pct = [98.5, 100.0, 100.0]
    dist = [0.042, 0.026, 0.044]
    cols = [nf.GRAY_SOFT, nf.GREEN, nf.RED]
    cols = [nf.MUTED, nf.GREEN, nf.RED]
    for ax, vals, fmt, ylim, xl, yl in [
        (axs[0], pct, "{:.1f}%", 120, "", t("요청한 반달에 놓인 비율 (%)", "share on the requested moon (%)")),
        (axs[1], dist, "{:.3f}", 0.06, "", t("진짜 데이터까지 평균 거리", "mean distance to real data")),
    ]:
        ax.bar(ws, vals, color=cols, width=0.6)
        for k, v in enumerate(vals):
            ax.text(k, v + ylim * 0.02, fmt.format(v), ha="center", fontsize=10.5)
        ax.set_ylim(0, ylim)
        nf.style(ax, t("가이던스 세기 w", "guidance scale w"), yl)
    axs[0].set_yticks([0, 50, 100])
    axs[1].text(2, 0.052, t("너무 세면\n다시 멀어짐", "too strong:\nfarther again"), ha="center", fontsize=10, color=nf.RED)


@nf.figure("text-to-image", size=(8.5, 3.9))
def text_to_image(ax, t):
    ax.add_patch(Rectangle((1.5, 3.5), 56, 20.5, facecolor=nf.AMBER_SOFT, edgecolor=nf.AMBER, linestyle="--", linewidth=1.2, zorder=0))
    nf.note(ax, 29.5, 1.0, t("작은 숫자 묶음의 공간 (잠재 공간)", "the small space of codes (latent space)"), fs=9.5, color=nf.INK)
    prompt = nf.bubble(ax, 12, 36, 18, 9, t("설명 글", "text prompt"), tail=None)
    enc = nf.box(ax, 42, 36, 22, 9, t("텍스트 인코더", "text encoder"), fc=nf.WHITE, ec=nf.INDIGO)
    cond = nf.box(ax, 76, 36, 24, 9, t("숫자 목록 (조건)", "list of numbers (condition)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10)
    nf.arrow(ax, prompt, enc, color=nf.MUTED)
    nf.arrow(ax, enc, cond, color=nf.MUTED)
    noise = nf.box(ax, 12, 13, 18, 9, t("노이즈", "noise"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    den = nf.box(ax, 43, 13, 24, 11, t("노이즈 제거기\n+ 가이던스 척도", "denoiser\n+ guidance scale"), fc=nf.WHITE, ec=nf.INDIGO, fs=10)
    dec = nf.box(ax, 76, 13, 14, 9, t("디코더", "decoder"), fc=nf.WHITE, ec=nf.INDIGO)
    pic = nf.box(ax, 93.5, 13, 11, 9, t("큰 그림", "big\npicture"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, noise, den, color=nf.BLUE)
    nf.arrow(ax, cond, den, color=nf.INDIGO, rad=-0.15)
    nf.arrow(ax, den, dec, t("작은 코드", "small code"), color=nf.MUTED, off=2.4, fs=9, pos=0.6)
    nf.arrow(ax, dec, pic, color=nf.MUTED)


# ---------------------------------------------------------------- section 5

@nf.figure("flow-path", size=(7.5, 3.8), kind="plot")
def flow_path(ax, t):
    noise_pt = np.array([-2.0, 0.0])
    data_pt = np.array([1.0, 1.0])
    v = data_pt - noise_pt
    ax.plot([noise_pt[0], data_pt[0]], [noise_pt[1], data_pt[1]], color=nf.LINE, lw=2, zorder=1)
    for k in range(3):
        p = noise_pt + v * k / 3
        q = p + v / 3
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=nf.GREEN, lw=2.2, shrinkA=4, shrinkB=4))
        ax.text(p[0] + 0.5 * v[0] / 3 + 0.05, p[1] + 0.5 * v[1] / 3 - 0.14, "(1, 0.333)", fontsize=9.5, color=nf.GREEN, ha="center", va="top")
    pts = [noise_pt + v * k / 3 for k in range(4)]
    cols = [nf.BLUE, nf.INDIGO, nf.INDIGO, nf.GREEN]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=70, c=cols, zorder=3)
    labs = ["(−2, 0)", "(−1, 0.333)", "(0, 0.667)", "(1, 1)"]
    names = t(["노이즈 (t = 0)", "t = 1/3", "t = 2/3", "데이터 (t = 1)"], ["noise (t = 0)", "t = 1/3", "t = 2/3", "data (t = 1)"])
    for k, (p, l, nme) in enumerate(zip(pts, labs, names)):
        if k < 3:
            ax.text(p[0] - 0.1, p[1] + 0.2, f"{nme}\n{l}", fontsize=9.5, ha="center", va="bottom", color=nf.INK)
        else:
            ax.text(p[0] + 0.15, p[1], f"{nme}\n{l}", fontsize=9.5, ha="left", va="center", color=nf.INK)
    ax.set_xlim(-2.8, 2.6)
    ax.set_ylim(-0.6, 1.9)
    nf.style(ax, "x", "y")


@nf.figure("straight-vs-curved", size=(8, 2.9))
def straight_vs_curved(ax, t):
    nf.text(ax, 25, 30, t("구불구불한 길", "a winding road"), bold=True)
    s = np.linspace(0, 1, 15)
    cx = 6 + 38 * s
    cy = 14 + 6 * np.sin(s * 3 * np.pi)
    ax.plot(cx, cy, color=nf.LINE, lw=2, zorder=1)
    ax.scatter(cx[1:-1], cy[1:-1], s=22, color=nf.INDIGO, zorder=3)
    ax.scatter(cx[[0]], cy[[0]], s=80, color=nf.BLUE, zorder=3)
    ax.scatter(cx[[-1]], cy[[-1]], s=80, color=nf.GREEN, zorder=3)
    nf.note(ax, 25, 3.5, t("걸음을 잘게 쪼개야 합니다", "needs many small steps"), fs=10)
    nf.text(ax, 75, 30, t("곧은 길 (flow matching)", "a straight road (flow matching)"), bold=True)
    x = np.linspace(56, 94, 4)
    ax.plot([x[0], x[-1]], [14, 14], color=nf.LINE, lw=2, zorder=1)
    ax.scatter(x[1:-1], [14, 14], s=60, color=nf.INDIGO, zorder=3)
    ax.scatter([x[0]], [14], s=80, color=nf.BLUE, zorder=3)
    ax.scatter([x[-1]], [14], s=80, color=nf.GREEN, zorder=3)
    for a, b in zip(x[:-1], x[1:]):
        nf.arrow(ax, (a + 0.8, 19), (b - 0.8, 19), color=nf.GREEN, lw=1.8)
    nf.note(ax, 75, 3.5, t("큰 걸음 세 번이면 충분합니다", "three big steps are enough"), fs=10)
    nf.note(ax, 6, 22.5, t("노이즈", "noise"), fs=9.5, color=nf.BLUE)
    nf.note(ax, 44, 22.5, t("데이터", "data"), fs=9.5, color=nf.GREEN)
    nf.note(ax, 56, 22.5, t("노이즈", "noise"), fs=9.5, color=nf.BLUE)
    nf.note(ax, 94, 22.5, t("데이터", "data"), fs=9.5, color=nf.GREEN)


# ---------------------------------------------------------------- section 6

@nf.figure("three-families", size=(8.5, 3.6))
def three_families(ax, t):
    cols = [17, 50, 83]
    titles = ["VAE", "GAN", t("확산", "diffusion")]
    ideas = t(["압축과 복원 연습", "위조범과 탐정의 대결", "노이즈를 걷는 연습"], ["practice compressing and restoring", "forger against detective", "practice removing noise"])
    for c, ti, idea in zip(cols, titles, ideas):
        nf.box(ax, c, 21, 31, 38, fc=nf.WHITE, ec=nf.LINE, lw=1.2)
        nf.text(ax, c, 36.5, ti, bold=True, fs=12)
        nf.note(ax, c, 4.5, idea, fs=9.5, color=nf.INK)
    # VAE
    a = nf.box(ax, 8, 21, 7.5, 7, t("그림", "image"), fc=nf.INDIGO_SOFT, fs=9)
    z = nf.box(ax, 17, 21, 6.5, 7, "z", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    b = nf.box(ax, 26, 21, 7.5, 7, t("그림", "image"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9)
    nf.arrow(ax, a, z, color=nf.MUTED, gap=0.3)
    nf.arrow(ax, z, b, color=nf.MUTED, gap=0.3)
    nf.note(ax, 12.5, 14, t("압축", "compress"), fs=9)
    nf.note(ax, 21.5, 14, t("복원", "restore"), fs=9)
    # GAN
    f = nf.robot(ax, 41, 23, s=8, color=nf.RED, label=t("위조범", "forger"), fs=9)
    d = nf.magnifier(ax, 59, 23, s=8, color=nf.INDIGO)
    nf.text(ax, 59, 17.2, t("탐정", "detective"), fs=9)
    nf.arrow(ax, (44.5, 23), (54.5, 23), t("가짜", "fake"), color=nf.MUTED, off=2.3, fs=9, gap=0)
    # diffusion
    n = nf.box(ax, 75, 21, 8, 7, t("노이즈", "noise"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=9)
    r = nf.box(ax, 91, 21, 8, 7, t("그림", "image"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9)
    nf.arrow(ax, n, r, t("걷어 냄", "remove"), color=nf.GREEN, tc=nf.GREEN, off=2.4, fs=9, gap=0.4)


@nf.figure("sampling-cost", size=(8, 3.1))
def sampling_cost(ax, t):
    rows = [(t("VAE", "VAE"), 1, nf.INDIGO), (t("GAN", "GAN"), 1, nf.INDIGO), (t("확산", "diffusion"), 12, nf.BLUE),
            (t("확산 + flow matching\n(작은 예)", "diffusion + flow matching\n(the small example)"), 3, nf.GREEN)]
    for k, (name, n, col) in enumerate(rows):
        y = 33.5 - k * 9
        nf.text(ax, 2, y, name, fs=10.5, ha="left", bold=True)
        for i in range(n):
            w = 3.2 if n > 3 else 12
            x = 36 + i * (w + 0.9)
            nf.box(ax, x + w / 2, y, w, 5, fc=nf.WHITE if col == nf.INDIGO else col, ec=col, lw=1.2, square=True)
        end = 36 + n * ((3.2 if n > 3 else 12) + 0.9)
        lab = t({1: "한 번 통과", 12: "여러 단계", 3: "큰 걸음 몇 번"}[n], {1: "one pass", 12: "many steps", 3: "a few big steps"}[n])
        nf.text(ax, end + 1.5, y, lab, fs=10, ha="left", color=nf.MUTED)


# ---------------------------------------------------------------- story

@nf.figure("story-timeline", size=(8, 3.5))
def story_timeline(ax, t):
    def X(year):
        return 7 + (year - 1820) / 90 * 86
    y0 = 19
    nf.arrow(ax, (4, y0), (96, y0), color=nf.MUTED, lw=1.6)
    for yr, bx, w, col, fc, txt in [
        (1827, 20, 33, nf.INDIGO, nf.INDIGO_SOFT, t("브라운이 현미경으로\n꽃가루 알갱이의 떨림을 봄", "Brown sees pollen grains\njiggle under a microscope")),
        (1858, 52, 24, nf.MUTED, nf.GRAY_SOFT, t("브라운 세상을 떠남\n(이유는 설명 못 함)", "Brown dies, unable\nto say why")),
        (1905, 82, 33, nf.GREEN, nf.GREEN_SOFT, t("아인슈타인: 물 분자가\n알갱이를 때리기 때문", "Einstein: water molecules\nkeep hitting the grains")),
    ]:
        nf.node(ax, X(yr), y0, r=1.6, fc=col)
        nf.text(ax, X(yr), y0 - 4.6, str(yr), bold=True, fs=11)
        b = nf.box(ax, bx, 34, w, 11, txt, fc=fc, ec=col, fs=10)
        nf.line(ax, (X(yr), y0 + 1.8), (X(yr) + (bx - X(yr)) * 0.3, 28), color=col, lw=1.2, gap=0)
    nf.arrow(ax, (X(1827), 6), (X(1905), 6), t("78년", "78 years"), color=nf.AMBER, lw=2, both=True, off=0, tc=nf.INK, fs=11)


nf.run(__file__)
