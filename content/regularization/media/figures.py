# Concept pictures for the notes of "Preventing overfitting".
#   python3 content/regularization/media/figures.py              draw every picture (Korean and English)
#   python3 content/regularization/media/figures.py learning-curve   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (overfitting.out, batchnorm.out, augment_and_search.out)
# or are computed here (the shrinking factor 0.997**k, the share of random draws per decade).
# Colours: BLUE = training, AMBER = validation / the thing in focus, RED = overfitting or a warning, GREEN = good result.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# overfitting.out: the five epochs that the notes print
EPOCHS = [25, 50, 100, 200, 300]
TRAIN = {"plain": [0.842, 0.129, 0.019, 0.003, 0.001], "wd": [0.964, 0.182, 0.049, 0.020, 0.011],
         "drop": [1.114, 0.261, 0.069, 0.012, 0.003], "both": [1.232, 0.345, 0.123, 0.052, 0.034]}
VAL = {"plain": [0.910, 0.258, 0.212, 0.238, 0.259], "wd": [1.025, 0.300, 0.212, 0.212, 0.212],
       "drop": [1.166, 0.374, 0.220, 0.194, 0.203], "both": [1.278, 0.448, 0.256, 0.208, 0.200]}

VALUES = [2, 4, 6, 12]                                   # batchnorm.py: one feature of four pictures
NORMED = [-1.069, -0.535, 0.0, 1.604]                    # batchnorm.out


# ---------------------------------------------------------------- section 0

@nf.figure("memorise-or-understand", size=(8.5, 3.6))
def memorise_or_understand(ax, t):
    # the student
    nf.text(ax, 50, 39, t("기출문제를 통째로 외운 학생", "A student who memorised old answers"),
            bold=True, fs=11)
    d = nf.doc(ax, 9, 28, w=9, h=11, lines=4, color=nf.BLUE)
    nf.text(ax, 9, 17.5, t("기출문제 300개", "300 old questions"), fs=9.5)
    s = nf.person(ax, 33, 22, s=11, color=nf.INDIGO)
    nf.arrow(ax, (15.5, 28), (27.5, 28), color=nf.MUTED)
    nf.text(ax, 21.5, 31, t("외움", "memorise"), fs=9.5, color=nf.MUTED)
    a = nf.box(ax, 70, 32, 40, 8.5, t("기출문제 → 100점", "old questions → 100 points"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    b = nf.box(ax, 70, 19, 40, 8.5, t("새 문제 → 당황", "a new question → panic"), fc=nf.RED_SOFT, ec=nf.RED)
    nf.arrow(ax, (39, 28), a.L, color=nf.MUTED)
    nf.arrow(ax, (39, 25), b.L, color=nf.MUTED)
    # the network
    nf.text(ax, 50, 9.2, t("신경망도 같습니다: 학습 데이터에서는 완벽하고, 처음 보는 데이터에서는 틀립니다",
                           "A neural network is the same: perfect on the training data, wrong on data it has never seen"),
            fs=9.5, color=nf.MUTED)


@nf.figure("toolbox-map", size=(8.5, 4.3))
def toolbox_map(ax, t):
    h = nf.height(ax)
    y0 = 15
    stages = [(13, t("학습 데이터", "training data")), (38, t("신경망", "network")), (63, t("손실", "loss")),
              (88, t("검증 데이터", "validation data"))]
    boxes = [nf.box(ax, x, y0, 21, 10, s, fc=nf.WHITE, ec=nf.INDIGO, bold=True) for x, s in stages]
    for a, b in zip(boxes, boxes[1:]):
        nf.arrow(ax, a, b, color=nf.MUTED, lw=1.8)
    tools = {0: [t("6. 데이터 증강", "6. Data augmentation")],
             1: [t("5. 배치 정규화", "5. Batch normalization"), t("3. 드롭아웃", "3. Dropout")],
             2: [t("2. 가중치 감쇠", "2. Weight decay")],
             3: [t("4. 조기 종료", "4. Early stopping"), t("7. 설정 탐색", "7. Settings search")]}
    for i, names in tools.items():
        for k, s in enumerate(names):
            y = 30 + k * 10 if len(names) > 1 else 30
            tb = nf.box(ax, stages[i][0], y, 23, 7.6, s, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
            if k == 0:
                nf.arrow(ax, tb, boxes[i], color=nf.AMBER, lw=1.6)
    nf.note(ax, 50, 4.2, t("도구마다 일하는 자리가 다릅니다. 앞의 숫자는 이 장의 절 번호입니다",
                           "each tool works in a different place; the number is the section of this chapter"))


# ---------------------------------------------------------------- section 1

@nf.figure("data-split", size=(8, 2.9))
def data_split(ax, t):
    total = 300 + 600 + 897
    x = 5.0
    spec = [(300, nf.BLUE_SOFT, nf.BLUE, t("학습", "train"), t("신경망이 배웁니다", "the network learns")),
            (600, nf.AMBER_SOFT, nf.AMBER, t("검증", "validation"), t("설정을 고르고\n멈출 때를 정합니다", "choose settings,\ndecide when to stop")),
            (897, nf.GREEN_SOFT, nf.GREEN, t("테스트", "test"), t("마지막에 딱 한 번 잽니다", "measured once, at the very end"))]
    for n, fc, ec, name, what in spec:
        w = 90 * n / total
        b = nf.box(ax, x + w / 2, 21, w - 0.8, 11, f"{name}  {n}", fc=fc, ec=ec, bold=True, fs=10.5)
        nf.note(ax, x + w / 2, 10.5, what, fs=9)
        x += w
    nf.note(ax, 50, 3.2, t("손글씨 숫자 그림 1,797개를 세 묶음으로 나눕니다 (너비는 개수에 비례)",
                           "1,797 handwritten digit pictures split into three groups (width proportional to the count)"))
    nf.text(ax, 50, 31, t("그림 300 + 600 + 897개", "pictures: 300 + 600 + 897"), fs=10)


@nf.figure("learning-curve", size=(7.5, 3.8), kind="plot")
def learning_curve(ax, t):
    ax.plot(EPOCHS, TRAIN["plain"], marker="o", lw=2, color=nf.BLUE, label=t("학습 손실", "training loss"))
    ax.plot(EPOCHS, VAL["plain"], marker="o", lw=2, color=nf.AMBER, label=t("검증 손실", "validation loss"))
    ax.axvline(100, color=nf.MUTED, ls="--", lw=1.2)
    ax.annotate(t("검증 손실이 가장 낮은 곳\n(에폭 100, 0.212)", "lowest validation loss\n(epoch 100, 0.212)"), xy=(100, 0.212),
                xytext=(105, 0.62), fontsize=10, color=nf.MUTED, arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.annotate("", xy=(290, 0.265), xytext=(290, 0.005), arrowprops=dict(arrowstyle="<->", color=nf.RED, lw=1.6))
    ax.text(285, 0.14, t("벌어지는 틈\n= 과적합", "growing gap\n= overfitting"), color=nf.RED, fontsize=10, ha="right", va="center")
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlim(15, 310)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, t("에폭", "epoch"), t("손실", "loss"))


# ---------------------------------------------------------------- section 2

@nf.figure("weight-shrink", size=(9, 3.6), panels=("canvas", "plot"), widths=[1.45, 1])
def weight_shrink(axes, t):
    ax, pl = axes
    a = nf.box(ax, 15, 33, 22, 9, t("옛 w", "old w"), fc=nf.WHITE, bold=True, fs=10.5)
    m = nf.box(ax, 50, 33, 28, 9, "× 0.997", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    g = nf.box(ax, 85, 33, 22, 9, t("− 기울기", "− gradient"), fc=nf.WHITE, fs=10)
    nf.arrow(ax, a, m, color=nf.MUTED)
    nf.arrow(ax, m, g, color=nf.MUTED)
    n = nf.box(ax, 50, 12, 28, 9, t("새 w", "new w"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    nf.arrow(ax, g, n, color=nf.MUTED, rad=-0.2)
    nf.note(ax, 50, 4, t("w ← w × 0.997 − (기울기에 따른 이동)", "w ← w × 0.997 − (move from the gradient)"), fs=9.5)
    nf.note(ax, 50, 47, t("(1 − 0.001 × 3) = 0.997, 걸음마다 한 번", "(1 − 0.001 × 3) = 0.997, once per step"), fs=9.5)
    k = np.arange(0, 301)
    pl.plot(k, 0.997 ** k, color=nf.AMBER, lw=2.2)
    pl.plot([100], [0.997 ** 100], "o", color=nf.RED, ms=7)
    pl.annotate(t("100걸음 뒤 약 0.74배", "after 100 steps: about 0.74×"), xy=(100, 0.997 ** 100), xytext=(130, 0.85), fontsize=10,
                color=nf.RED, arrowprops=dict(arrowstyle="->", color=nf.RED))
    pl.set_ylim(0, 1.05)
    nf.style(pl, t("걸음 수", "steps"), t("처음 가중치에 곱해진 비율", "fraction of the original weight left"))


# ---------------------------------------------------------------- section 3

@nf.figure("dropout-mask", size=(8.5, 3.45))
def dropout_mask(ax, t):
    rows = [(33, [2, 4, 6, 8], None, t("원래 출력", "original outputs")),
            (21, [2, 0, 6, 0], {1, 3}, t("무작위로 끄기 (p = 0.5)", "switch off at random (p = 0.5)")),
            (9, [4, 0, 12, 0], {1, 3}, t("켜진 값 × 2", "the ones left × 2"))]
    centres = []
    for y, vals, off, label in rows:
        nf.text(ax, 3, y - 3.5, label, ha="left", fs=10, bold=True)
        c = nf.grid(ax, 34, y + 0.3, [vals], cell=9, cell_h=7,
                    colors=lambda i, j, v, off=off: (nf.GRAY_SOFT if off and j in off else nf.INDIGO_SOFT) if True else None,
                    bold={(0, j) for j in range(4)})
        centres.append(c[0])
    nf.arrow(ax, (38, 26), (38, 21.6), color=nf.MUTED, lw=1.4)
    nf.arrow(ax, (38, 14), (38, 9.6), color=nf.MUTED, lw=1.4)
    nf.text(ax, 79, 18, t("둘째와 넷째가\n꺼졌습니다", "units 2 and 4\nwere switched off"), color=nf.RED, fs=10)
    nf.text(ax, 79, 5.5, t("합계의 평균이\n꺼지기 전과 같아집니다", "the average total\nstays as before"), color=nf.GREEN, fs=9.5)
    nf.note(ax, 79, 36.5, t("단위 네 개", "four hidden units"), fs=9.5)


@nf.figure("val-loss-compare", size=(7.5, 3.8), kind="plot")
def val_loss_compare(ax, t):
    style = {"plain": (nf.RED, t("대책 없음", "plain")), "wd": (nf.BLUE, t("가중치 감쇠 3", "weight decay 3")),
             "drop": (nf.GREEN, t("드롭아웃 0.5", "dropout 0.5")), "both": (nf.INDIGO, t("둘 다", "both"))}
    for k, (col, name) in style.items():
        ax.plot(EPOCHS[2:], VAL[k][2:], marker="o", ms=6, lw=2, color=col, label=f"{name}  ({VAL[k][-1]:.3f})")
    ax.set_ylim(0.18, 0.275)
    ax.set_xlim(90, 400)
    ax.set_xticks([100, 200, 300])
    ax.legend(frameon=False, loc="center right", fontsize=9.5, title=t("(괄호: 에폭 300의 값)", "(in brackets: epoch 300)"),
              title_fontsize=9)
    nf.style(ax, t("에폭 (100부터 확대)", "epoch (zoomed in from 100)"), t("검증 손실", "validation loss"))


# ---------------------------------------------------------------- section 4

@nf.figure("early-stop", size=(9, 3.6), panels=("plot", "plot"), widths=[1.25, 1])
def early_stop(axes, t):
    pl, bars = axes
    pl.plot(EPOCHS, VAL["plain"], marker="o", lw=2, color=nf.AMBER, label=t("검증 손실", "validation loss"))
    pl.plot([100], [0.212], "o", ms=10, color=nf.GREEN, zorder=5)
    pl.annotate(t("여기서 멈춤", "stop here"), xy=(100, 0.212), xytext=(110, 0.5), fontsize=10, color=nf.GREEN,
                arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    pl.annotate(t("끝까지 학습", "train to the end"), xy=(300, 0.259), xytext=(215, 0.4), fontsize=10, color=nf.RED,
                arrowprops=dict(arrowstyle="->", color=nf.RED))
    pl.set_ylim(0.1, 1.0)
    pl.set_xlim(15, 320)
    nf.style(pl, t("에폭", "epoch"), t("검증 손실", "validation loss"))
    names = [t("300에폭\n학습", "trained\n300 epochs"), t("에폭 100에서\n멈춤", "stopped at\nepoch 100")]
    vals = [0.936, 0.941]
    bars.bar(names, vals, color=[nf.RED, nf.GREEN], width=0.55)
    for i, v in enumerate(vals):
        bars.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=10.5)
    bars.set_ylim(0.9, 0.96)
    nf.style(bars, None, t("테스트 정확도 (세로축은 0.9부터)", "test accuracy (axis starts at 0.9)"))


# ---------------------------------------------------------------- section 5

@nf.figure("batchnorm-steps", size=(8.5, 3.7), kind="plot")
def batchnorm_steps(ax, t):
    ax.axhline(1, color=nf.LINE, lw=1)
    ax.axhline(0, color=nf.LINE, lw=1)
    ax.scatter(VALUES, [1] * 4, s=150, color=nf.INDIGO, zorder=3)
    ax.scatter(NORMED, [0] * 4, s=150, color=nf.GREEN, zorder=3)
    for v, n in zip(VALUES, NORMED):
        ax.text(v, 1.17, str(v), ha="center", fontsize=10.5)
        ax.text(n, [-0.3, -0.55, -0.8, -0.3][NORMED.index(n)], f"{n:.3f}", ha="center", fontsize=10)
        ax.annotate("", xy=(n, 0.12), xytext=(v, 0.88), arrowprops=dict(arrowstyle="->", color=nf.MUTED, lw=1.1))
    ax.plot([6], [1], marker="|", ms=26, color=nf.AMBER, mew=3, zorder=4)
    ax.plot([0], [0], marker="|", ms=26, color=nf.AMBER, mew=3, zorder=4)
    ax.text(6.4, 0.62, t("평균 6", "mean 6"), color="#b26a00", fontsize=10, ha="left")
    ax.text(3.0, -0.3, t("평균 0", "mean 0"), color="#b26a00", fontsize=10, ha="left")
    ax.set_yticks([1, 0], [t("원래 값", "original"), t("정규화한 값", "normalised")])
    ax.set_ylim(-1.0, 1.5)
    ax.set_xlim(-3, 14)
    ax.set_xlabel(t("(평균을 빼고 표준편차 3.742로 나눕니다)", "(subtract the mean, divide by the standard deviation 3.742)"))


@nf.figure("batch-or-layer", size=(8.5, 3.9))
def batch_or_layer(ax, t):
    def table(x0, pictures, features, picked, title, note):
        nf.text(ax, x0 + features * 4.2, 43.5, title, bold=True, fs=10.5)
        vals = [["…"] * features for _ in range(pictures)]
        for k, v in enumerate(VALUES):
            if picked == "col":
                vals[k][0] = str(v)
            else:
                vals[0][k] = str(v)
        cols = [t(f"특징 {j + 1}", f"feat. {j + 1}") for j in range(features)]
        rows = [t(f"그림 {i + 1}", f"pic. {i + 1}") for i in range(pictures)]
        nf.grid(ax, x0, 35, vals, cell=8.4, cell_h=6.2, fs=10.5, rows=rows, cols=cols,
                colors=lambda i, j, v: nf.AMBER_SOFT if (j == 0 if picked == "col" else i == 0) else None,
                bold={(k, 0) for k in range(4)} if picked == "col" else {(0, k) for k in range(4)})
        nf.note(ax, x0 + features * 4.2, 6.2, note, fs=9.5)
    table(14, 4, 3, "col", t("배치 정규화: 열마다", "Batch normalization: per column"),
          t("같은 특징을 그림 4장에 걸쳐\n평균 6, 표준편차 3.742", "one feature across the 4 pictures:\nmean 6, standard deviation 3.742"))
    table(59, 3, 4, "row", t("층 정규화: 행마다", "Layer normalization: per row"),
          t("그림 한 장의 특징 네 개끼리 계산:\n결과는 같은 −1.069 … 1.604", "computed among the 4 features of one picture:\nthe same −1.069 … 1.604"))


@nf.figure("depth-spread", size=(8, 3.8), kind="plot")
def depth_spread(ax, t):
    labels = [t("표준편차 0.01", "std 0.01"), t("표준편차 1.0", "std 1.0"), "Xavier 1/√n", "He √(2/n)"]
    without = [2.20e-12, 2.20e08, 2.20e-02, 0.703]
    withbn = [0.594, 0.595, 0.595, 0.595]
    ys = np.arange(4)[::-1]
    ax.axvspan(0.3, 1.0, color=nf.GREEN_SOFT, zorder=0)
    ax.hlines(ys, without, withbn, color=nf.LINE, lw=1.5, zorder=1)
    ax.scatter(without, ys, s=90, color=nf.RED, zorder=3, label=t("배치 정규화 없이", "without batch norm"))
    ax.scatter(withbn, ys, s=90, color=nf.GREEN, zorder=3, label=t("배치 정규화 있음", "with batch norm"))
    for w, y in zip(without, ys):
        ax.text(w, y + 0.27, f"{w:.2e}", ha="center", fontsize=9, color=nf.RED)
    ax.set_xscale("log")
    ax.set_xlim(1e-13, 1e10)
    ax.set_ylim(-0.6, 3.7)
    ax.set_yticks(ys, labels)
    ax.legend(frameon=False, loc="lower left", fontsize=9.5)
    nf.style(ax, t("마지막 층 출력의 퍼짐 (로그 눈금)", "spread of the last layer's outputs (log scale)"), t("초기 가중치 크기", "initial weight size"))


# ---------------------------------------------------------------- section 6

def _digit(shift=(0, 0)):
    img = np.zeros((8, 8), dtype=int)
    for (i, j) in [(1, 3), (1, 4), (2, 2), (2, 5), (3, 2), (3, 5), (4, 2), (4, 5), (5, 2), (5, 5), (6, 3), (6, 4)]:
        img[i, j] = 1
    return np.roll(img, shift, axis=(0, 1))


@nf.figure("shift-copies", size=(8.5, 3.9))
def shift_copies(ax, t):
    cell = 3.6
    base = _digit()
    moved = _digit((0, 1))
    nf.text(ax, 17.5, 43.5, t("원래 그림 (8×8)", "original picture (8×8)"), bold=True, fs=10.5)
    nf.grid(ax, 3, 40, base.tolist() and [[""] * 8 for _ in range(8)], cell=cell, cell_h=cell,
            colors=lambda i, j, v: nf.INDIGO if base[i, j] else None)
    nf.text(ax, 51.5, 43.5, t("한 픽셀 옮긴 복사본", "copy shifted by one pixel"), bold=True, fs=10.5)
    nf.grid(ax, 37, 40, [[""] * 8 for _ in range(8)], cell=cell, cell_h=cell,
            colors=lambda i, j, v: nf.AMBER if moved[i, j] else None)
    nf.arrow(ax, (32.5, 26), (36.5, 26), color=nf.MUTED, lw=1.8)
    nf.note(ax, 33, 5.8, t("한 픽셀 = 그림의 8분의 1", "one pixel = 1/8 of the picture"), fs=9.5)
    box = nf.box(ax, 84, 33, 23, 17, t("위·아래\n왼쪽·오른쪽\n네 방향", "up, down,\nleft, right:\nfour ways"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    out = nf.box(ax, 84, 12, 23, 12, t("300 × (1 + 4)\n= 1,500개", "300 × (1 + 4)\n= 1,500"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.arrow(ax, box, out, color=nf.MUTED, lw=1.8)


@nf.figure("augment-result", size=(7.5, 3.6), kind="plot")
def augment_result(ax, t):
    plain = [0.935, 0.937, 0.925]
    aug = [0.912, 0.912, 0.915]
    x = np.arange(3)
    ax.bar(x - 0.19, plain, 0.36, color=nf.BLUE, label=t("증강 없음", "no augmentation"))
    ax.bar(x + 0.19, aug, 0.36, color=nf.RED, label=t("옮긴 복사본 포함", "with shifted copies"))
    for i in range(3):
        ax.text(i - 0.19, plain[i] + 0.002, f"{plain[i]:.3f}", ha="center", fontsize=9.5)
        ax.text(i + 0.19, aug[i] + 0.002, f"{aug[i]:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(x, [t(f"시드 {i}", f"seed {i}") for i in range(3)])
    ax.set_ylim(0.88, 0.95)
    ax.set_xlim(-0.6, 2.6)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5, bbox_to_anchor=(1.0, 1.1))
    nf.style(ax, None, t("검증 정확도 (세로축은 0.88부터)", "validation accuracy (axis starts at 0.88)"))


# ---------------------------------------------------------------- section 7

GRID_LR = [1e-4, 1e-3, 1e-2]
GRID_WD = [0.01, 0.1, 1.0]
RAND = [(0.00814, 0.064), (0.00013, 0.011), (0.02753, 5.474), (0.00661, 1.543), (0.00427, 6.386),
        (0.02803, 0.010), (0.03734, 0.013), (0.01545, 0.034), (0.03886, 0.421)]


@nf.figure("grid-vs-random", size=(9, 3.9), panels=("plot", "plot"))
def grid_vs_random(axes, t):
    g, r = axes
    pts = [(a, b) for a in GRID_LR for b in GRID_WD]
    g.scatter([p[0] for p in pts], [p[1] for p in pts], s=70, color=nf.INDIGO, zorder=3)
    g.scatter([1e-2], [1.0], s=170, facecolor="none", edgecolor=nf.GREEN, lw=2.5, zorder=4)
    r.scatter([p[0] for p in RAND], [p[1] for p in RAND], s=70, color=nf.INDIGO, zorder=3)
    r.scatter([0.00661], [1.543], s=170, facecolor="none", edgecolor=nf.GREEN, lw=2.5, zorder=4)
    for a, title in ((g, t("격자 탐색: 학습률 3가지", "Grid search: 3 learning rates")),
                     (r, t("무작위 탐색: 학습률 9가지", "Random search: 9 learning rates"))):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(5e-5, 1e-1)
        a.set_ylim(4e-3, 20)
        nf.style(a, t("학습률", "learning rate"), t("가중치 감쇠", "weight decay"), title=title)
    r.set_ylabel("")
    r.tick_params(labelleft=False)
    g.text(1.2e-2, 1.7, "0.945", color=nf.GREEN, fontsize=10, fontweight="bold")
    r.text(0.0045, 0.5, "0.948", color=nf.GREEN, fontsize=10, fontweight="bold")


@nf.figure("log-scale-draws", size=(7.5, 3.6), kind="plot")
def log_scale_draws(ax, t):
    # share of 0.0001 .. 0.1 that lies in each power-of-ten interval (uniform draw) versus a draw of the exponent
    edges = [1e-4, 1e-3, 1e-2, 1e-1]
    uniform = [(edges[i + 1] - edges[i]) / (edges[-1] - edges[0]) * 100 for i in range(3)]
    log = [100 / 3] * 3
    x = np.arange(3)
    ax.bar(x - 0.19, uniform, 0.36, color=nf.RED, label=t("그냥 무작위로 뽑기", "plain random draw"))
    ax.bar(x + 0.19, log, 0.36, color=nf.GREEN, label=t("지수를 뽑기: 10 ** uniform(−4, −1)", "draw the exponent: 10 ** uniform(−4, −1)"))
    for i in range(3):
        ax.text(i - 0.19, uniform[i] + 1.5, f"{uniform[i]:.1f}%", ha="center", fontsize=10)
        ax.text(i + 0.19, log[i] + 1.5, f"{log[i]:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(x, ["0.0001 ~ 0.001", "0.001 ~ 0.01", "0.01 ~ 0.1"])
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    nf.style(ax, t("학습률의 구간", "learning-rate interval"), t("뽑힐 확률 (%)", "chance of being drawn (%)"))


# ---------------------------------------------------------------- the story box: Ptolemy to Kepler

@nf.figure("story-timeline", size=(8.5, 3.3))
def story_timeline(ax, t):
    ax.plot([5, 95], [22, 22], color=nf.MUTED, lw=2.5, zorder=1)
    items = [(18, t("2세기", "2nd century"), t("프톨레마이오스\n주전원: 원 위를 도는 원", "Ptolemy\nepicycles: circles on circles"), nf.BLUE),
             (50, t("17세기 초", "early 1600s"), t("케플러, 약 10년\n원 모형은 8분쯤 어긋남", "Kepler, about 10 years\ncircle model off by ~8 arcminutes"), nf.AMBER),
             (82, "1609", t("《신천문학》\n타원 하나", "Astronomia nova\none ellipse"), nf.GREEN)]
    for x, when, what, col in items:
        nf.node(ax, x, 22, "", r=2.0, fc=col)
        nf.text(ax, x, 30, when, bold=True, fs=11)
        nf.box(ax, x, 11.5, 30, 12, what, fc=nf.WHITE, ec=col, fs=9.5)
    nf.arrow(ax, (18, 22), (50, 22), t("천 년 넘게 쓰임", "used for over a thousand years"), color=nf.BLUE, off=2.8, fs=9.5, lw=1.6, gap=3)
    nf.note(ax, 50, 38, t("시간 간격은 축척과 다릅니다. 개념을 보여 주는 스케치입니다.", "Spacing is not to scale. A sketch of the idea."))


nf.run(__file__)
