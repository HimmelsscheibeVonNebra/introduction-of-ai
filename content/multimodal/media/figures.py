# Concept pictures for the notes of "Multimodal AI".
#   python3 content/multimodal/media/figures.py              draw every picture (Korean and English)
#   python3 content/multimodal/media/figures.py patches      draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (clip_digits.out, audio_spectrogram.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# One colour per kind of data, the same in every picture: text = indigo, picture = blue, sound = amber.
TEXT_C, PIC_C, SOUND_C = nf.INDIGO, nf.BLUE, nf.AMBER

# the hand-sized contrastive example of clip_digits.py (3 pictures, 3 captions)
SIM = np.array([[0.96, 0.28, 0.60], [0.28, 0.96, 0.80], [0.80, 0.936, 1.00]])
RIGHT = np.array([0.834, 0.674, 0.478])                 # probability of the right caption, as in clip_digits.out
PENALTY = np.array([0.181, 0.395, 0.738])               # -log of those (rounded as in the notes); mean 0.438
MEAN_LOSS = 0.438


# ---------------------------------------------------------------- section 0

@nf.figure("one-number-world", size=(8, 3.7))
def one_number_world(ax, t):
    nf.text(ax, 12, 43, t("서로 다른 모양", "Different shapes"), bold=True)
    pic = nf.box(ax, 12, 32, 20, 9, t("강아지 사진", "dog photo"), fc=nf.BLUE_SOFT, ec=PIC_C)
    word = nf.box(ax, 12, 14, 20, 9, t("“강아지”라는 글", "the word “dog”"), fc=nf.INDIGO_SOFT, ec=TEXT_C)
    e1 = nf.box(ax, 37, 32, 15, 9, t("그림 인코더", "picture encoder"), fc=nf.WHITE, fs=10)
    e2 = nf.box(ax, 37, 14, 15, 9, t("글 인코더", "text encoder"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, pic, e1)
    nf.arrow(ax, word, e2)
    nf.text(ax, 76, 43, t("같은 숫자의 세계", "One world of numbers"), bold=True)
    ax.add_patch(Rectangle((55, 4), 41, 35, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1.5, zorder=1))
    a = nf.node(ax, 68, 28, r=2.3, fc=PIC_C)
    b = nf.node(ax, 74, 24, r=2.3, fc=TEXT_C)
    ax.add_patch(Circle((71, 26), 6.2, facecolor="none", edgecolor=nf.GREEN, linestyle="--", linewidth=1.6, zorder=1))
    nf.text(ax, 76, 36, t("뜻이 같으면 가까이", "same meaning, close together"), fs=9.5, color=nf.GREEN, bold=True)
    nf.text(ax, 63.6, 28, t("사진", "photo"), fs=9.5, color=PIC_C, ha="right")
    nf.text(ax, 78.4, 24, t("글", "word"), fs=9.5, color=TEXT_C, ha="left")
    nf.node(ax, 90, 10, r=1.8, fc=PIC_C)
    nf.node(ax, 60, 8, r=1.8, fc=TEXT_C)
    nf.text(ax, 79, 14.5, t("다른 뜻은 멀리", "other meanings far away"), fs=9.5, color=nf.MUTED, ha="right")
    nf.arrow(ax, e1.R, (55, 32), color=nf.MUTED, gap=0.8)
    nf.arrow(ax, e2.R, (55, 14), color=nf.MUTED, gap=0.8)


# ---------------------------------------------------------------- section 1

@nf.figure("encoders", size=(8.5, 3.9))
def encoders(ax, t):
    rows = [
        (t("글\n글자", "Text\nletters"), t("토큰 + 트랜스포머", "tokens + transformer"), TEXT_C, nf.INDIGO_SOFT),
        (t("그림\n픽셀 격자", "Picture\npixel grid"), t("합성곱 신경망 /\n비전 트랜스포머", "CNN /\nvision transformer"), PIC_C, nf.BLUE_SOFT),
        (t("소리\n파형", "Sound\nwaveform"), t("스펙트로그램 +\n신경망", "spectrogram +\nneural network"), SOUND_C, nf.AMBER_SOFT),
        (t("영상\n프레임", "Video\nframes"), t("프레임마다\n이미지 인코더", "image encoder\nper frame"), PIC_C, nf.BLUE_SOFT),
    ]
    nf.text(ax, 10, 44.5, t("데이터", "data"), bold=True, fs=10)
    nf.text(ax, 36, 44.5, t("인코더", "encoder"), bold=True, fs=10)
    nf.text(ax, 63, 44.5, t("결과: 벡터의 줄", "result: a row of vectors"), bold=True, fs=10)
    ys = [36, 26, 16, 6]
    for (name, enc, col, soft), y in zip(rows, ys):
        a = nf.box(ax, 10, y, 16, 8, name, fc=soft, ec=col, fs=10)
        b = nf.box(ax, 36, y, 28, 8, enc, fc=nf.WHITE, ec=nf.MUTED, fs=10)
        nf.arrow(ax, a, b)
        for k in range(4):
            ax.add_patch(Rectangle((55 + k * 4.4, y - 2), 3.4, 4, facecolor=col, edgecolor="none", zorder=2))
        nf.arrow(ax, (51.3, y), (54.2, y), lw=1.3)
        nf.arrow(ax, (73.5, y), (79.5, 21), lw=1.2, color=nf.MUTED, gap=0)
    nf.box(ax, 90, 21, 17, 34, t("같은\n트랜스\n포머", "the\nsame\ntransformer"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)


@nf.figure("patches", size=(8, 3.6))
def patches(ax, t):
    tints = [nf.INDIGO_SOFT, nf.BLUE_SOFT, nf.AMBER_SOFT, nf.GREEN_SOFT]
    edge = [TEXT_C, PIC_C, SOUND_C, nf.GREEN]
    cell = 4.1
    x0, y0 = 6, 38
    nf.text(ax, x0 + 4 * cell, 42.5, t("8×8 그림 = 픽셀 64개", "8×8 picture = 64 pixels"), bold=True, fs=10.5)
    nf.grid(ax, x0, y0, [[""] * 8] * 8, cell=cell,
            colors=lambda i, j, v: tints[(i // 4) * 2 + (j // 4)])
    for k in range(4):
        ox, oy = x0 + (k % 2) * 4 * cell, y0 - (k // 2) * 4 * cell
        ax.add_patch(Rectangle((ox, oy - 4 * cell), 4 * cell, 4 * cell, facecolor="none", edgecolor=edge[k],
                               linewidth=2.4, zorder=4))
        nf.badge(ax, ox + 2 * cell, oy - 2 * cell, k + 1, fc=nf.WHITE, r=2.6)
    nf.note(ax, x0 + 4 * cell, 2.5, t("4×4 패치 4개 (2×2 배치)", "4 patches of 4×4 (laid out 2×2)"), fs=9.5)
    boxes = []
    for k in range(4):
        boxes.append(nf.box(ax, 62, 36 - k * 9.5, 25, 7, t(f"패치 {k + 1}: 숫자 16개", f"patch {k + 1}: 16 numbers"),
                            fc=tints[k], ec=edge[k], fs=10))
    out = nf.box(ax, 91, 22, 14, 18, t("트랜스\n포머", "trans-\nformer"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    for b in boxes:
        nf.arrow(ax, b, out, lw=1.3, color=nf.MUTED)
    nf.note(ax, 70, 2.5, t("길이 16의 벡터 4개로 된 줄", "a row of 4 vectors of length 16"), fs=9.5)


# ---------------------------------------------------------------- section 2

@nf.figure("similarity-table", size=(8, 3.5))
def similarity_table(ax, t):
    cell = 9.5
    x0, y0 = 22, 37
    caps = [t(f"캡션 {j}", f"caption {j}") for j in range(3)]
    pics = [t(f"그림 {i}", f"picture {i}") for i in range(3)]

    def fmt(v):
        s_ = f"{v:.3f}".rstrip("0")
        return s_ + "0" * (4 - len(s_))

    def col(i, j, v):
        if i == j:
            return nf.GREEN_SOFT
        return nf.AMBER_SOFT if (i, j) == (2, 1) else None
    nf.grid(ax, x0, y0, [[fmt(v) for v in row] for row in SIM], cell=cell, rows=pics, cols=caps, colors=col,
            bold={(0, 0), (1, 1), (2, 2)}, fs=11)
    nf.note(ax, x0 + 1.5 * cell, 2.5, t("칸 = 그림 i와 캡션 j의 내적", "cell = dot product of picture i and caption j"), fs=9.5)
    for k, (colr, ec, s) in enumerate([
            (nf.GREEN_SOFT, nf.GREEN, t("맞는 짝(대각선): 점수를 높입니다", "right pair (diagonal): push the score up")),
            (nf.AMBER_SOFT, nf.AMBER, t("틀린 짝인데 가깝다 (0.936):\n점수를 낮춰야 합니다", "wrong pair that looks close (0.936):\npull it down")),
            (nf.WHITE, nf.LINE, t("나머지 틀린 짝: 낮춥니다", "other wrong pairs: pull them down"))]):
        y = 33 - k * 11
        ax.add_patch(Rectangle((58, y - 2.5), 5, 5, facecolor=colr, edgecolor=ec, linewidth=1.4, zorder=2))
        nf.text(ax, 66, y, s, ha="left", fs=10)


@nf.figure("softmax-loss", size=(8, 3.5), kind="plot", panels=("plot", "plot"))
def softmax_loss(axes, t):
    a, b = axes
    xs = np.arange(3)
    a.bar(xs, RIGHT, color=nf.GREEN, width=0.55)
    for x, v in zip(xs, RIGHT):
        a.text(x, v + 0.03, f"{v:.3f}", ha="center", fontsize=10.5)
    a.set_ylim(0, 1.05)
    a.set_xticks(xs, [t(f"그림 {i}", f"picture {i}") for i in xs])
    nf.style(a, None, t("정답 캡션이 받은 확률", "probability of the right caption"), t("① 소프트맥스(온도 5)로 얻은 확률", "1. probability from softmax (temperature 5)"))
    b.bar(xs, PENALTY, color=nf.RED, width=0.55)
    for x, v in zip(xs, PENALTY):
        b.text(x, v - 0.03, f"{v:.3f}", ha="center", va="top", fontsize=10.5, color="white")
    mean = MEAN_LOSS
    b.axhline(mean, color=nf.INK, linestyle="--", linewidth=1.3)
    b.text(-0.42, mean + 0.03, t(f"평균 {mean:.3f} = 손실", f"mean {mean:.3f} = loss"), ha="left", va="bottom", fontsize=10)
    b.set_ylim(0, 1.05)
    b.set_xticks(xs, [t(f"그림 {i}", f"picture {i}") for i in xs])
    nf.style(b, None, "−log(" + t("확률", "probability") + ")", t("② 벌점 = −log(확률)", "2. penalty = −log(probability)"))


@nf.figure("loss-curve", size=(7.5, 3.4), kind="plot")
def loss_curve(ax, t):
    steps = [1, 500, 1500]
    loss = [5.384, 1.613, 1.284]
    ax.axhline(math.log(128), color=nf.RED, linestyle="--", linewidth=1.5)
    ax.text(1500, math.log(128) + 0.12, t(f"아무렇게나 128개 중 하나를 찍을 때 ln 128 ≈ {math.log(128):.2f}",
                                         f"guessing 1 of 128 at random: ln 128 ≈ {math.log(128):.2f}"),
            ha="right", va="bottom", fontsize=10, color=nf.RED)
    ax.plot(steps, loss, marker="o", color=nf.INDIGO, linewidth=2.2, markersize=7)
    for s, v, dy in zip(steps, loss, (0.28, 0.38, 0.38)):
        ax.text(s + (30 if s in (1, 500) else 0), v + dy, f"{v:.3f}", ha="left" if s in (1, 500) else "center", fontsize=11, color=nf.INK)
    ax.set_ylim(0, 6.3)
    ax.set_xlim(-60, 1600)
    nf.style(ax, t("학습 단계", "training step"), t("대조 손실", "contrastive loss"))
    ax.text(900, 3.1, t("많이 배웠다", "learned a lot"), fontsize=10, color=nf.GREEN, ha="center")


# ---------------------------------------------------------------- section 3

@nf.figure("zero-shot-search", size=(8.5, 3.9))
def zero_shot_search(ax, t):
    nf.text(ax, 12, 45, t("시험 그림", "test picture"), bold=True, fs=10)
    pic = nf.box(ax, 12, 37, 20, 8, t("손글씨 숫자", "handwritten digit"), fc=nf.BLUE_SOFT, ec=PIC_C, fs=10)
    nf.text(ax, 12, 28, t("종류 이름을 글로 씀", "class names written as words"), fs=9.5, color=nf.MUTED)
    caps = [("the digit zero", 22), ("the digit one", 15), ("the digit nine", 4.5)]
    for s, y in caps:
        nf.box(ax, 12, y, 20, 5.6, s, fc=nf.INDIGO_SOFT, ec=TEXT_C, fs=9.5)
    nf.text(ax, 12, 9.8, "…", fs=12, color=nf.MUTED)
    e1 = nf.box(ax, 37, 37, 14, 8, t("그림\n인코더", "picture\nencoder"), fc=nf.WHITE, fs=10)
    e2 = nf.box(ax, 37, 13, 14, 21, t("글\n인코더", "text\nencoder"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, pic, e1)
    ax.plot([24.5, 24.5], [4.5, 22], color=nf.MUTED, linewidth=1.5, zorder=2)
    nf.arrow(ax, (24.5, 13), e2.L, lw=1.5, gap=0.4)
    nf.text(ax, 69, 45, t("같은 숫자의 세계", "the shared number world"), bold=True, fs=10)
    ax.add_patch(Rectangle((52, 3), 34, 39, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1.5, zorder=1))
    pts = {"zero": (58, 12), "one": (62, 36), "two": (66, 20), "three": (81, 14), "four": (57, 27), "five": (73, 9),
           "six": (80, 30), "seven": (68, 28), "eight": (77, 22), "nine": (60, 20)}
    for k, (x, y) in pts.items():
        if k == "seven":
            continue
        nf.node(ax, x, y, r=1.4, fc=TEXT_C)
    seven = nf.node(ax, *pts["seven"], r=1.9, fc=nf.GREEN)
    me = nf.node(ax, 71.5, 31.5, r=1.9, fc=PIC_C)
    nf.text(ax, 78.5, 35.3, t("그림", "picture"), fs=9.5, color=PIC_C)
    nf.note(ax, 76, 40, t("보라 점 = 캡션", "purple dot = caption"), fs=9)
    nf.text(ax, 63.5, 24.7, "seven", fs=9.5, color=nf.GREEN, bold=True)
    nf.line(ax, me, seven, color=nf.GREEN, lw=2, gap=0.4)
    nf.arrow(ax, e1, me, color=nf.MUTED, gap=0.8)
    nf.arrow(ax, (44.2, 15), (53.8, 17), color=nf.MUTED)
    res = nf.box(ax, 94, 28, 10, 18, t("답: 7", "answer: 7"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, (86.6, 28), res.L, color=nf.GREEN)


@nf.figure("prompt-accuracy", size=(7.5, 2.9), kind="plot")
def prompt_accuracy(ax, t):
    prompts = ["the digit {n}", "a photo of the number {n}", "{n}"]
    acc = [0.867, 0.930, 0.943]
    colours = [nf.BLUE, nf.GREEN, nf.GREEN]
    ys = np.arange(3)[::-1]
    ax.barh(ys, acc, color=colours, height=0.55)
    for y, v in zip(ys, acc):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=11)
    ax.set_yticks(ys, prompts)
    ax.set_xlim(0, 1.12)
    nf.style(ax, t("제로샷 정확도", "zero-shot accuracy"), None)
    ax.text(0.01, -0.62, t("파랑: 학습에 쓴 틀    초록: 학습 때 본 적 없는 틀", "blue: the template used in training    green: templates never seen"),
            fontsize=9.5, color=nf.MUTED)
    ax.set_ylim(-0.9, 2.5)


@nf.figure("odd-shortcut", size=(8.5, 3.5), panels=("plot", "canvas"), widths=[1, 1])
def odd_shortcut(axes, t):
    a, c = axes
    found = [8, 8, 8, 8, 8, 8, 6, 9, 8, 8]               # top-10 for "an odd number" in clip_digits.out
    digits = sorted(set(found))
    counts = [found.count(d) for d in digits]
    a.bar(range(len(digits)), counts, color=[nf.GREEN if d % 2 else nf.RED for d in digits], width=0.55)
    for i, v in enumerate(counts):
        a.text(i, v + 0.15, str(v), ha="center", fontsize=11)
    a.set_xticks(range(len(digits)), [str(d) for d in digits])
    a.set_ylim(0, 9.5)
    nf.style(a, t("찾아낸 그림의 숫자", "digit of the pictures found"), t("그림 수 (10개 중)", "pictures (out of 10)"),
             t("“an odd number”로 찾은 10개", "top 10 for “an odd number”"))
    a.text(2.45, 7.2, t("초록: 홀수\n빨강: 홀수 아님", "green: odd\nred: not odd"), ha="right", va="center", fontsize=9.5, color=nf.MUTED)
    h = nf.height(c)
    nf.text(c, 50, h - 5, t("모델이 배운 지름길", "the shortcut the model learned"), bold=True, fs=10.5)
    a1 = nf.box(c, 50, h * 0.66, 60, 13, t("캡션 속 숫자 이름\n(seven 등)", "digit name in the caption\n(seven, ...)"),
                fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    a2 = nf.box(c, 50, h * 0.36, 60, 13, t("odd / even", "odd / even"), fc=nf.GRAY_SOFT, ec=nf.MUTED, dashed=True, fs=10)
    nf.text(c, 50, h * 0.36 - 11, t("짝을 맞히는 데 필요 없었음", "never needed to match pairs"), fs=9.5, color=nf.MUTED)
    nf.text(c, 50, h * 0.66 + 11.5, t("이것만으로 충분", "enough on its own"), fs=9.5, color=nf.GREEN)
    nf.note(c, 50, 4, t("그래서 홀짝의 뜻은 배우지 못함", "so the meaning of odd and even was not learned"), fs=9.5)


# ---------------------------------------------------------------- section 4

@nf.figure("vlm-pipeline", size=(8.5, 3.5))
def vlm_pipeline(ax, t):
    pic = nf.box(ax, 8, 28, 12, 10, t("그림", "picture"), fc=nf.BLUE_SOFT, ec=PIC_C)
    enc = nf.box(ax, 26, 28, 16, 12, t("이미지\n인코더", "image\nencoder"), fc=nf.WHITE, fs=10)
    nf.badge(ax, 19.5, 35.5, 1)
    nf.arrow(ax, pic, enc)
    for k in range(3):
        ax.add_patch(Rectangle((37 + k * 4, 26), 3.2, 4, facecolor=PIC_C, edgecolor="none", zorder=2))
    nf.arrow(ax, (34.8, 28), (36.2, 28), lw=1.3)
    nf.note(ax, 41, 22, t("그림 벡터", "picture\nvectors"), fs=9)
    proj = nf.box(ax, 56, 28, 12, 12, t("투영", "projection"), fc=nf.WHITE, fs=10)
    nf.badge(ax, 51.5, 35.5, 2)
    nf.arrow(ax, (49.5, 28), proj.L, lw=1.3)
    for k in range(3):
        ax.add_patch(Rectangle((66 + k * 4, 26), 3.2, 4, facecolor=nf.AMBER, edgecolor="none", zorder=2))
    nf.arrow(ax, proj.R, (65.2, 28), lw=1.3, gap=0.3)
    nf.note(ax, 70, 22, t("그림 토큰", "picture\ntokens"), fs=9)
    lm = nf.box(ax, 90, 28, 15, 16, t("언어\n모델", "language\nmodel"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.badge(ax, 83.5, 38, 3)
    nf.arrow(ax, (79.5, 28), lm.L, lw=1.3)
    q = nf.box(ax, 45, 8, 46, 8, t("질문 글: “이 그래프는 무슨 뜻이야?”", "question: “What does this graph mean?”"),
               fc=nf.INDIGO_SOFT, ec=TEXT_C, fs=10)
    nf.arrow(ax, q.R, (85.5, 20.2), color=TEXT_C, lw=1.5, gap=0.6)
    ans = nf.box(ax, 91, 8, 14, 8, t("답", "answer"), fc=nf.WHITE, ec=nf.GREEN, fs=10, bold=True)
    nf.arrow(ax, (94, 19.8), (94, 12.5), color=nf.GREEN, lw=1.5, gap=0.2)
    nf.note(ax, 91, 2, t("한 단어씩", "one word at a time"), fs=9)


# ---------------------------------------------------------------- section 5

@nf.figure("tiny-fourier", size=(8, 3.3), panels=("plot", "plot"), kind="plot")
def tiny_fourier(axes, t):
    a, b = axes
    x = np.array([0, 1, 0, -1, 0, 1, 0, -1])
    energy = np.abs(np.fft.rfft(x)) ** 2               # [0, 0, 16, 0, 0] as in audio_spectrogram.out
    a.plot(range(8), x, color=nf.MUTED, linewidth=1, zorder=1)
    a.stem(range(8), x, linefmt=nf.AMBER, markerfmt="o", basefmt=" ")
    a.axhline(0, color=nf.LINE, linewidth=1)
    a.set_xticks(range(8))
    a.set_ylim(-1.5, 1.5)
    nf.style(a, t("몇 번째 숫자", "which number"), t("값", "value"), t("숫자 8개짜리 “소리”", "an 8-number “sound”"))
    a.text(3.5, 1.28, t("정확히 2번 출렁임", "wobbles exactly 2 times"), ha="center", fontsize=10, color=nf.MUTED)
    b.bar(range(5), energy, color=[nf.GREEN if v else nf.LINE for v in energy], width=0.55)
    for i, v in enumerate(energy):
        b.text(i, v + 0.4, f"{v:.0f}", ha="center", fontsize=11)
    b.set_xticks(range(5))
    b.set_ylim(0, 19.5)
    b.set_yticks([0, 4, 8, 12, 16])
    nf.style(b, t("반복 횟수", "number of repeats"), t("세기", "energy"), t("푸리에 변환의 답", "the Fourier transform"))


@nf.figure("spectrogram-frames", size=(8.5, 3.9))
def spectrogram_frames(ax, t):
    nf.text(ax, 50, 44.5, t("소리 4000샘플", "sound: 4000 samples"), bold=True, fs=10.5)
    x0, x1, yw = 6, 94, 37
    xs = np.linspace(x0, x1, 400)
    sig = 3.2 * np.sin(2 * math.pi * np.linspace(0, 1, 400) ** 1.6 * 14) * (0.5 + 0.5 * np.sin(np.linspace(0, 3.2, 400)))
    ax.plot(xs, yw + sig, color=nf.MUTED, linewidth=1.1, zorder=2)
    unit = (x1 - x0) / 4000
    cols = [nf.INDIGO, nf.BLUE, nf.AMBER]
    for k in range(3):
        left = x0 + k * 128 * unit
        yy = 31.5 - k * 2.6
        ax.add_patch(Rectangle((left, yy), 256 * unit, 2.0, facecolor=cols[k], alpha=0.35, edgecolor=cols[k], linewidth=1.4, zorder=2))
        nf.text(ax, left + 256 * unit + 1.2, yy + 1, t(f"창 {k + 1}", f"window {k + 1}"), fs=9, ha="left", color=cols[k])
    nf.note(ax, 60, 28.2, t("길이 256샘플의 창을 128샘플씩 밀면서 푸리에 변환", "slide a 256-sample window by 128 samples; Fourier transform each"), fs=9.5)
    # the spectrogram: 30 time frames x 129 frequency bins
    gx0, gx1, gy0, gy1 = 16, 80, 3.5, 21
    n_t = 30
    w = (gx1 - gx0) / n_t
    for k in range(n_t):
        ax.add_patch(Rectangle((gx0 + k * w, gy0), w, gy1 - gy0, facecolor=cols[k] if k < 3 else nf.WHITE, alpha=0.5 if k < 3 else 1,
                               edgecolor=nf.LINE, linewidth=0.8, zorder=2))
    nf.text(ax, (gx0 + gx1) / 2 + 5, 12, t("스펙트로그램 (시간 틀 30개)", "spectrogram (30 time frames)"), fs=10.5, bold=True)
    nf.note(ax, (gx0 + gx1) / 2, 1.5, t("창마다 시간 틀(열) 하나: 같은 색끼리 짝", "each window gives one time frame (column): same colour = same window"), fs=9.5)
    nf.text(ax, gx0 - 1.2, (gy0 + gy1) / 2, t("주파수 칸\n129개", "129\nfrequency\nbins"), fs=9.5, ha="right", color=nf.MUTED)
    nf.note(ax, 90, 12, t("칸 하나\n= 31.2 Hz\n× 16 ms", "one cell\n= 31.2 Hz\n× 16 ms"), fs=9.5)


@nf.figure("spectrogram-accuracy", size=(7.5, 2.7), kind="plot")
def spectrogram_accuracy(ax, t):
    labels = [t("스펙트로그램에 적용", "on spectrograms"), t("파형에 적용", "on raw waveforms")]
    acc = [1.000, 0.644]
    ys = [1, 0]
    ax.barh(ys, acc, color=[nf.GREEN, nf.RED], height=0.55)
    for y, v in zip(ys, acc):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=11.5)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 1.12)
    ax.set_ylim(-0.6, 1.6)
    nf.style(ax, t("시험 정확도 (같은 로지스틱 회귀)", "test accuracy (the same logistic regression)"), None)


# ---------------------------------------------------------------- section 6

@nf.figure("text-to-image", size=(8.5, 3.4))
def text_to_image(ax, t):
    y = 22
    p = nf.box(ax, 10, y, 15, 10, t("프롬프트", "prompt"), fc=nf.INDIGO_SOFT, ec=TEXT_C, fs=10)
    te = nf.box(ax, 31, y, 15, 10, t("텍스트\n인코더", "text\nencoder"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, p, te)
    for k in range(2):
        ax.add_patch(Rectangle((51 + 4 * k, y - 2), 3.2, 4, facecolor=TEXT_C, edgecolor="none", zorder=2))
    nf.arrow(ax, te.R, (50.2, y), lw=1.3, gap=0.6)
    nf.note(ax, 55, y - 6, t("조건(벡터)", "condition\n(vectors)"), fs=9)
    df = nf.box(ax, 73, y, 18, 12, t("확산 모델", "diffusion\nmodel"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, (59.5, y), df.L, lw=1.3, gap=0.4)
    gd = nf.box(ax, 73, 34, 18, 6, t("가이던스", "guidance"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, gd, df, color=nf.AMBER)
    nf.note(ax, 84, 34, t("얼마나 엄격히\n따를까", "how strictly\nto follow"), fs=9, ha="left")
    img = nf.box(ax, 92, y, 11, 10, t("그림", "picture"), fc=nf.BLUE_SOFT, ec=PIC_C, fs=10)
    nf.arrow(ax, df.R, img.L, lw=1.4, gap=0.4)
    nf.text(ax, 14, 7, t("영상", "video"), bold=True, fs=10.5)
    for k in range(4):
        ax.add_patch(Rectangle((26 + k * 9, 4.5), 7, 5, facecolor=nf.BLUE_SOFT, edgecolor=PIC_C, linewidth=1.2, zorder=2))
    nf.arrow(ax, (63, 7), (74, 7), lw=1.4, gap=0)
    nf.text(ax, 78, 7, t("시간", "time"), fs=10, ha="left", color=nf.MUTED)
    nf.note(ax, 50, 1.2, t("같은 생각을 시간 방향으로 넓혀서, 계산 비용이 몇 배로 늘어납니다",
                           "the same idea stretched along time, so the cost is several times higher"), fs=9.5, va="center")


# ---------------------------------------------------------------- the story box: the years of the decipherment

@nf.figure("story-timeline", size=(8.5, 3.3))
def story_timeline(ax, t):
    y = 21
    ax.plot([4, 23], [y, y], color=nf.MUTED, linewidth=2.2, zorder=1)
    ax.plot([31, 90], [y, y], color=nf.MUTED, linewidth=2.2, zorder=1)
    nf.text(ax, 27, y, "//", fs=13, color=nf.MUTED, bold=True)

    def pos(year):                                      # 1799 -> 1822 drawn to scale (23 years over 40 units)
        return 42 + (year - 1799) * 40 / 23
    events = [
        (13, t("기원전 196", "196 BC"), t("멤피스 사제들의\n포고문을 돌에 새김", "priests at Memphis:\ndecree carved in stone"), 1),
        (pos(1799), "1799", t("프랑스군이 로제타\n근처 요새에서 발견", "French soldiers find it\nnear Rosetta"), -1),
        (pos(1814), "1814", t("토머스 영: 타원 안에서\n“프톨레마이오스” 읽음", "Thomas Young reads\n“Ptolemy” in an oval"), 1),
        (pos(1822), "1822", t("샹폴리옹: 상형문자는\n소리 글자를 쓴다고 발표", "Champollion: hieroglyphs\nuse sound signs"), -1),
    ]
    for x, label, desc, side in events:
        nf.node(ax, x, y, r=1.7, fc=nf.AMBER)
        nf.text(ax, x, y + 5 * side, label, bold=True, fs=11)
        nf.text(ax, x, y + 11.5 * side, desc, fs=9.5)
    nf.note(ax, 50, 3.2, t("1799–1822 구간은 햇수에 맞춰 그렸고, 기원전 196년은 줄임표(//) 앞에 따로 두었습니다",
                           "1799–1822 is drawn to scale; 196 BC sits apart, before the break (//)"), fs=9.5)


nf.run(__file__)
