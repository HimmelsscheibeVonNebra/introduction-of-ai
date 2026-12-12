# Concept pictures for the notes of "Transfer learning and vision applications".
#   python3 content/vision-apps/media/figures.py              draw every picture (Korean and English)
#   python3 content/vision-apps/media/figures.py iou-example  draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (architecture_ideas.out, transfer_digits.out, boxes_iou.out)
# or are computed here.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

# transfer_digits.out: accuracy with 5 labelled pictures per digit (average of 6 random picks)
METHODS = ["from scratch", "random filters, frozen", "pretrained, frozen", "pretrained, fine-tuned"]
ACC_CENTRED = [0.919, 0.817, 0.894, 0.903]
ACC_OFF = [0.604, 0.526, 0.695, 0.655]
# architecture_ideas.out: size of d(output)/d(input), averaged over 20 random networks
LAYERS = [2, 10, 30, 60]
GRAD_PLAIN = [2.2e-01, 1.8e-03, 1.1e-08, 2.8e-16]
GRAD_SKIP = [1.0e+00, 1.9e+00, 3.5e+00, 8.5e+00]
# boxes_iou.py: boxes are (left, top, right, bottom)
BOX_A, BOX_B = (0, 0, 4, 4), (2, 2, 6, 6)
TRUTH = {"cat": (10, 10, 50, 50), "dog": (60, 30, 100, 80)}
GUESSES = [((12, 11, 52, 49), 0.95), ((8, 14, 48, 54), 0.80), ((14, 8, 56, 46), 0.60),
           ((62, 32, 98, 82), 0.90), ((58, 26, 104, 76), 0.70), ((30, 60, 70, 95), 0.30)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def frozen(ax, x, y, w, h, s, fs=10):
    return nf.box(ax, x, y, w, h, s, fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=fs)


def pre(ax, x, y, w, h, s, fs=10):
    return nf.box(ax, x, y, w, h, s, fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=fs)


def fresh(ax, x, y, w, h, s, fs=10):
    return nf.box(ax, x, y, w, h, s, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=fs)


# ---------------------------------------------------------------- section 0

@nf.figure("reuse-idea", size=(8.5, 3.3))
def reuse_idea(ax, t):
    big = nf.cylinder(ax, 11, 28, w=14, h=14, color=nf.BLUE, fc=nf.BLUE_SOFT)
    nf.note(ax, 11, 15.5, t("큰 데이터\n(사진 수백만 장)", "big data\n(millions of photos)"))
    net = pre(ax, 45, 28, 28, 12, t("사진 보는 법을\n배운 신경망", "a network that\nlearned to see"))
    nf.arrow(ax, big, net, t("미리 학습", "pretrain"), color=nf.BLUE, off=3.0)
    small = nf.doc(ax, 45, 5.8, w=7, h=8, color=nf.AMBER)
    nf.note(ax, 66, 5.8, t("피부 사진 몇백 장\n(양성/악성 이름표)", "a few hundred skin photos\n(benign / malignant labels)"))
    nf.arrow(ax, small, net, t("조금 고침", "adjust a little"), color=nf.AMBER, off=-6.2)
    out = fresh(ax, 85, 28, 24, 12, t("피부암을\n가려내는 AI", "skin-cancer\nAI"))
    nf.arrow(ax, net, out, color=nf.INK)
    nf.note(ax, 85, 15.5, t("양성 / 악성", "benign / malignant"))


# ---------------------------------------------------------------- section 1

@nf.figure("architecture-timeline", size=(8.5, 3.6))
def architecture_timeline(ax, t):
    items = [("1998", "LeNet-5", t("합성곱 → 풀링 →\n완전 연결", "conv → pooling →\nfully connected")),
             ("2012", "AlexNet", t("GPU로 학습한\n깊은 CNN, ReLU,\n드롭아웃", "deep CNN on GPU,\nReLU, dropout")),
             ("2014", "VGG", t("작은 3×3 필터를\n여러 겹 쌓기", "stack many\nsmall 3×3 filters")),
             ("2015", "ResNet", t("건너뛰기 연결\nx + F(x)", "skip connection\nx + F(x)"))]
    prev = None
    for k, (year, name, idea) in enumerate(items):
        x = 13 + k * 25
        nf.text(ax, x, 40, year, bold=True, color=nf.INDIGO)
        head = nf.box(ax, x, 32.5, 20, 7, name, fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE, bold=True)
        body = nf.box(ax, x, 17.5, 22, 14, idea, fc=nf.WHITE, fs=10)
        nf.line(ax, head, body, color=nf.LINE, lw=1.4)
        if prev:
            nf.arrow(ax, prev, head, color=nf.MUTED, lw=1.4)
        prev = head
    nf.note(ax, 50, 3, t("연도 간격은 같지 않지만 시간 순서로 늘어놓았습니다", "the years are not evenly spaced; the boxes are in time order"))


@nf.figure("lenet-frame", size=(8.5, 2.1))
def lenet_frame(ax, t):
    xs = [11, 30, 50, 71, 91]
    labels = [t("손글씨 숫자\n그림", "a picture of a\nhandwritten digit"), t("합성곱", "convolution"), t("풀링", "pooling"),
              t("완전 연결\n층", "fully connected\nlayer"), t("읽은 숫자", "the digit\nread")]
    colours = [(nf.WHITE, nf.INDIGO), (nf.INDIGO_SOFT, nf.INDIGO), (nf.INDIGO_SOFT, nf.INDIGO),
               (nf.INDIGO_SOFT, nf.INDIGO), (nf.GREEN_SOFT, nf.GREEN)]
    prev = None
    for x, s, (fc, ec) in zip(xs, labels, colours):
        b = nf.box(ax, x, 14, 16.5, 13, s, fc=fc, ec=ec, fs=10.5)
        if prev:
            nf.arrow(ax, prev, b, color=nf.INK)
        prev = b
    nf.note(ax, 50, 3.2, t("LeNet-5의 기본 틀: 합성곱 → 풀링 → 완전 연결 층 (은행 수표의 손글씨 숫자를 읽음)",
                           "LeNet-5's basic frame: convolution → pooling → fully connected (read digits on bank cheques)"))


# ---------------------------------------------------------------- section 2

@nf.figure("weights-count", size=(7.5, 2.8), kind="plot")
def weights_count(ax, t):
    counts = [18432, 25600]
    labels = [t("3×3 층 두 개\n2 × (3×3×32×32)", "two 3×3 layers\n2 × (3×3×32×32)"),
              t("5×5 층 하나\n5×5×32×32", "one 5×5 layer\n5×5×32×32")]
    ax.barh([0, 1], counts, color=[nf.GREEN, nf.INDIGO], height=0.55, zorder=3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, 33000)
    ax.text(18432 + 500, 0, t("18,432 (72%)", "18,432 (72%)"), va="center", fontsize=11, fontweight="bold", color=nf.GREEN)
    ax.text(25600 + 500, 1, "25,600", va="center", fontsize=11, fontweight="bold", color=nf.INDIGO)
    nf.style(ax, t("가중치 수 (편향 제외, C = 32)", "number of weights (no biases, C = 32)"))
    ax.grid(axis="y", visible=False)


@nf.figure("receptive-field", size=(8.5, 3.4))
def receptive_field(ax, t):
    cell = 5.0
    tops = 34.0
    xs = [3.0, 38.0, 73.0]

    def centre3(i, j):
        return 1 <= i <= 3 and 1 <= j <= 3

    layers = [(t("입력", "input"), lambda i, j, v: nf.AMBER_SOFT),
              (t("첫 층의 출력", "first layer's output"), lambda i, j, v: nf.BLUE_SOFT if centre3(i, j) else None),
              (t("둘째 층의 출력", "second layer's output"), lambda i, j, v: nf.GREEN if (i, j) == (2, 2) else None)]
    for x, (name, col) in zip(xs, layers):
        nf.grid(ax, x, tops, [[""] * 5] * 5, cell=cell, colors=col)
        nf.text(ax, x + 2.5 * cell, tops + 3.2, name, bold=True, fs=10.5)
    nf.arrow(ax, (xs[0] + 5 * cell + 1, 21.5), (xs[1] - 1.5, 21.5), t("3×3 필터", "3×3 filter"), color=nf.INDIGO, off=2.6)
    nf.arrow(ax, (xs[1] + 5 * cell + 1, 21.5), (xs[2] - 1.5, 21.5), t("3×3 필터", "3×3 filter"), color=nf.INDIGO, off=2.6)
    nf.note(ax, xs[2] + 12.5, 5.5, t("출력 픽셀 1개", "1 output pixel"))
    nf.note(ax, xs[1] + 12.5, 5.5, t("그 픽셀이 보는 값: 3×3 = 9개", "values it looks at: 3×3 = 9"))
    nf.note(ax, xs[0] + 12.5, 5.5, t("결국 보는 입력: 5×5 = 25개", "inputs it ends up seeing: 5×5 = 25"))


# ---------------------------------------------------------------- section 3

@nf.figure("skip-connection", size=(8.5, 3.9))
def skip_connection(ax, t):
    nf.text(ax, 6, 40.5, t("기본형", "plain"), bold=True, ha="left")
    x0 = nf.box(ax, 10, 33, 9, 7, "x", fc=nf.WHITE, bold=True)
    f0 = nf.box(ax, 42, 33, 22, 8, "tanh(Wx)", fc=nf.INDIGO_SOFT)
    o0 = nf.box(ax, 82, 33, 24, 8, "tanh(Wx)", fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, x0, f0)
    nf.arrow(ax, f0, o0, t("출력", "output"), off=2.6)
    nf.text(ax, 6, 22.5, t("건너뛰기형", "with a skip"), bold=True, ha="left")
    x1 = nf.box(ax, 10, 11, 9, 7, "x", fc=nf.WHITE, bold=True)
    f1 = nf.box(ax, 38, 11, 22, 8, "tanh(Wx)", fc=nf.INDIGO_SOFT)
    plus = nf.node(ax, 62, 11, "+", r=3.2, fc=nf.AMBER, tc=nf.INK, fs=14)
    o1 = nf.box(ax, 86, 11, 24, 8, "x + tanh(Wx)", fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, x1, f1)
    nf.arrow(ax, f1, plus)
    nf.arrow(ax, plus, o1)
    ax.plot([10, 10, 62], [14.7, 20, 20], color=nf.AMBER, lw=2, zorder=1, solid_joinstyle="round")
    nf.arrow(ax, (62, 20), (62, 14.8), color=nf.AMBER, lw=2, gap=0)
    nf.text(ax, 36, 23.2, t("샛길: x를 그대로 더함", "shortcut: add x as it is"), fs=10, color=nf.AMBER, bold=True, bg=nf.PAPER)
    nf.note(ax, 50, 2.0, t("기울기도 샛길로 층을 거치지 않고 곧장 거슬러 갈 수 있습니다", "the gradient can also run back along the shortcut without passing the layer"))


@nf.figure("gradient-depth", size=(7.5, 3.6), kind="plot")
def gradient_depth(ax, t):
    ax.plot(LAYERS, GRAD_PLAIN, marker="o", lw=2, color=nf.RED, label=t("기본형", "plain"))
    ax.plot(LAYERS, GRAD_SKIP, marker="o", lw=2, color=nf.GREEN, label=t("건너뛰기형", "with skip"))
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 1e2)
    for x, y, s in zip(LAYERS, GRAD_PLAIN, ["2.2e-01", "1.8e-03", "1.1e-08", "2.8e-16"]):
        ax.annotate(s, (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, color=nf.RED)
    for x, y, s in zip(LAYERS, GRAD_SKIP, ["1.0", "1.9", "3.5", "8.5"]):
        ax.annotate(s, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9, color=nf.GREEN)
    ax.legend(frameon=False, loc="center left", fontsize=10)
    ax.set_xticks(LAYERS)
    nf.style(ax, t("층 수", "number of layers"), t("기울기의 크기 (로그 눈금)", "size of the gradient (log scale)"))
    ax.annotate(t("60층에서는 0과 다름없음", "almost zero at 60 layers"), xy=(60, 2.8e-16), xytext=(33, 1e-14), fontsize=10,
                color=nf.MUTED, ha="center", arrowprops=dict(arrowstyle="->", color=nf.MUTED))


# ---------------------------------------------------------------- section 4

@nf.figure("transfer-recipe", size=(8.5, 4.5))
def transfer_recipe(ax, t):
    rows = [(46, 1, t("사전 학습된\n신경망을 가져옴", "take a pretrained\nnetwork")),
            (33, 2, t("마지막 층을\n새 층으로 바꿈", "swap the last layer\nfor a new one")),
            (18, 3, t("특징 추출", "feature extraction")),
            (5.5, 3, t("미세 조정", "fine-tuning"))]
    for y, n, label in rows:
        nf.badge(ax, 4, y, n)
        nf.text(ax, 8.5, y, label, ha="left", fs=10, bold=n == 3)
    fx, fw, lx, lw_ = 50, 26, 73.5, 17
    pre(ax, fx, 46, fw, 8, t("사전 학습된 필터", "pretrained filters"), fs=9.5)
    frozen(ax, lx, 46, lw_, 8, t("옛 마지막 층", "old last layer"), fs=9.5)
    pre(ax, fx, 33, fw, 8, t("사전 학습된 필터", "pretrained filters"), fs=9.5)
    fresh(ax, lx, 33, lw_, 8, t("새 마지막 층", "new last layer"), fs=9.5)
    frozen(ax, fx, 18, fw, 8, t("필터: 고정", "filters: frozen"), fs=9.5)
    fresh(ax, lx, 18, lw_, 8, t("새 층: 학습", "new layer: trained"), fs=9.5)
    fresh(ax, fx, 5.5, fw, 8, t("필터: 작은 학습률로 학습", "filters: small rate"), fs=9.5)
    fresh(ax, lx, 5.5, lw_, 8, t("새 층: 학습", "new layer: trained"), fs=9.5)
    nf.note(ax, 84.5, 18, t("5,445개 중\n645개 학습", "trains 645\nof 5,445"), ha="left", fs=9)
    nf.note(ax, 84.5, 5.5, t("5,445개\n모두 학습", "trains all\n5,445"), ha="left", fs=9)
    nf.text(ax, 50, 39.7, "▼", fs=10, color=nf.MUTED)
    nf.text(ax, 50, 26, "▼", fs=10, color=nf.MUTED)


@nf.figure("offcentre-gain", size=(8.5, 3.6), panels=("plot", "plot"))
def offcentre_gain(axes, t):
    cols = [nf.INDIGO, nf.MUTED, nf.GREEN, nf.BLUE]
    names = [t("처음부터", "from scratch"), t("무작위 필터\n고정", "random filters\nfrozen"),
             t("사전 학습\n고정", "pretrained\nfrozen"), t("사전 학습\n미세 조정", "pretrained\nfine-tuned")]
    for ax, vals, title in zip(axes, [ACC_CENTRED, ACC_OFF], [t("가운데 놓인 시험 그림 (숫자마다 이름표 그림 5개)", "centred test pictures (5 labelled per digit)"),
                                                              t("가운데에서 벗어난 시험 그림", "off-centre test pictures")]):
        ax.bar(range(4), vals, color=cols, width=0.65, zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylim(0, 1.05)
        nf.style(ax, None, t("정확도", "accuracy") if ax is axes[0] else None, title)
        ax.grid(axis="x", visible=False)
        ax.title.set_fontsize(11)
    axes[1].patches[2].set_edgecolor(nf.AMBER)
    axes[1].patches[2].set_linewidth(2.5)


# ---------------------------------------------------------------- section 5

def scene(ax, x, y, mode):
    """A frame 21 wide and 17 tall with two cats (circles) and a dog (square), drawn generically."""
    ax.add_patch(Rectangle((x, y), 21, 17, facecolor=nf.WHITE, edgecolor=nf.LINE, linewidth=1.2, zorder=1))
    objs = [("cat", x + 5.5, y + 8.5, 3.4), ("cat", x + 11.5, y + 5.5, 2.8), ("dog", x + 16, y + 11, 3.0)]
    for k, (kind, cx, cy, r) in enumerate(objs):
        base = nf.BLUE if kind == "cat" else nf.AMBER
        colour = "#b8bcc8"
        if mode == "semantic":
            colour = base
        elif mode == "instance":
            colour = [nf.BLUE, nf.INDIGO, nf.AMBER][k]
        if kind == "cat":
            ax.add_patch(Ellipse((cx, cy), 2 * r, 2 * r, facecolor=colour, edgecolor="none", zorder=2))
        else:
            ax.add_patch(Rectangle((cx - r, cy - r), 2 * r, 2 * r, facecolor=colour, edgecolor="none", zorder=2))
        if mode == "detect":
            ax.add_patch(Rectangle((cx - r - 0.8, cy - r - 0.8), 2 * r + 1.6, 2 * r + 1.6, facecolor="none", edgecolor=base,
                                   linewidth=1.8, linestyle="--", zorder=3))


@nf.figure("task-ladder", size=(8.5, 3.5))
def task_ladder(ax, t):
    modes = [("classify", t("분류", "classification"), t("사진 한 장에\n이름표 하나", "one label\nfor the photo")),
             ("detect", t("객체 탐지", "object detection"), t("물체마다\n상자와 이름표", "a box and a label\nper object")),
             ("semantic", t("의미 분할", "semantic segmentation"), t("픽셀마다\n이름표", "a label\nper pixel")),
             ("instance", t("인스턴스 분할", "instance segmentation"), t("물체마다 따로 된\n마스크", "a separate mask\nper object"))]
    for k, (mode, name, out) in enumerate(modes):
        x = 3 + k * 24.5
        scene(ax, x, 18.5, mode)
        nf.text(ax, x + 10.5, 38.5, name, bold=True, fs=10)
        nf.note(ax, x + 10.5, 12.5, out)
    nf.note(ax, 50, 3.2, t("파랑은 고양이, 주황은 개, 회색은 아직 이름이 없는 물체입니다 (일반 도형으로 그렸습니다)", "blue is a cat, orange is a dog, grey has no name yet (plain shapes)"))


@nf.figure("iou-example", size=(8.5, 3.8))
def iou_example(ax, t):
    u = 6.0
    ox, oy = 5.0, 41.0

    def rect(b, fc, ec):
        ax.add_patch(Rectangle((ox + b[0] * u, oy - b[3] * u), (b[2] - b[0]) * u, (b[3] - b[1]) * u, facecolor=fc,
                               edgecolor=ec, linewidth=2, alpha=0.9, zorder=2))
    rect(BOX_A, nf.BLUE_SOFT, nf.BLUE)
    rect(BOX_B, nf.GREEN_SOFT, nf.GREEN)
    ax.add_patch(Rectangle((ox + 2 * u, oy - 4 * u), 2 * u, 2 * u, facecolor=nf.AMBER, edgecolor=nf.AMBER, alpha=0.75, zorder=3))
    nf.text(ax, ox + 1.2 * u, oy - 0.8 * u, "A", bold=True, color=nf.BLUE, fs=13)
    nf.text(ax, ox + 4.8 * u, oy - 5.2 * u, "B", bold=True, color=nf.GREEN, fs=13)
    nf.text(ax, ox + 3 * u, oy - 3 * u, t("겹침", "overlap"), fs=9.5, bold=True)
    nf.note(ax, 22, 2.5, "A = (0, 0, 4, 4)    B = (2, 2, 6, 6)")
    rows = [(t("겹친 넓이", "overlap area"), "2 × 2 = 4", nf.AMBER_SOFT, nf.AMBER),
            (t("A와 B의 넓이", "area of A and of B"), "16,  16", nf.WHITE, nf.INDIGO),
            (t("합집합", "union"), "16 + 16 − 4 = 28", nf.WHITE, nf.INDIGO),
            ("IoU", "4 / 28 = 0.1429", nf.GREEN_SOFT, nf.GREEN)]
    for k, (name, val, fc, ec) in enumerate(rows):
        y = 37.5 - k * 10.5
        nf.text(ax, 58, y, name, ha="right", fs=10.5, color=nf.MUTED)
        nf.box(ax, 80, y, 36, 8, val, fc=fc, ec=ec, bold=k == 3, fs=11)


def mini_pair(ax, cx, cy, a, b, s):
    """Two boxes (left, top, right, bottom) drawn with their middle at (cx, cy); s is units per coordinate."""
    x0 = min(a[0], b[0])
    x1 = max(a[2], b[2])
    y0 = min(a[1], b[1])
    y1 = max(a[3], b[3])
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    for box, col in [(a, nf.BLUE), (b, nf.GREEN)]:
        ax.add_patch(Rectangle((cx + (box[0] - mx) * s, cy - (box[3] - my) * s), (box[2] - box[0]) * s,
                               (box[3] - box[1]) * s, facecolor="none", edgecolor=col, linewidth=2, zorder=3))


@nf.figure("iou-scale", size=(8.5, 3.3))
def iou_scale(ax, t):
    far = (10, 10, 14, 14)
    cat, g0 = TRUTH["cat"], GUESSES[0][0]
    cards = [(BOX_A, far, 0.9, t("멀리 떨어진 상자", "boxes far apart"), iou(BOX_A, far)),
             (BOX_A, BOX_B, 1.9, t("조금 겹침 (예제의 A와 B)", "a little overlap (A and B)"), iou(BOX_A, BOX_B)),
             (cat, g0, 0.3, t("고양이와 추측 0", "the cat and guess 0"), iou(cat, g0)),
             (BOX_A, BOX_A, 2.4, t("자기 자신", "a box with itself"), iou(BOX_A, BOX_A))]
    cards[0] = (BOX_A, far, 0.9, cards[0][3], 0.0)
    for k, (a, b, s, name, v) in enumerate(cards):
        x = 12.5 + k * 25
        nf.box(ax, x, 27, 22, 17, "", fc=nf.WHITE, ec=nf.LINE, lw=1.2)
        mini_pair(ax, x, 27, a, b, s)
        nf.text(ax, x, 14.5, name, fs=9.5, color=nf.MUTED)
        nf.text(ax, x, 9.5, f"IoU {v:.4g}" if v == 0.1429 or v in (0.0, 1.0) and False else (f"IoU {v:.2f}" if v < 0.9 and v > 0.5 else (f"IoU {v:.4f}" if 0 < v < 0.5 else f"IoU {v:.1f}")), bold=True, fs=10.5)
    nf.note(ax, 50, 3, t("0은 전혀 안 겹침, 1은 똑같음. 탐지기는 정답 상자와 0.5 이상이면 보통 '맞았다'고 봅니다",
                           "0 = no overlap, 1 = identical. A detector usually counts a box as correct at 0.5 or more"))


@nf.figure("nms-order", size=(8.5, 4.0))
def nms_order(ax, t):
    order = sorted(range(6), key=lambda i: -GUESSES[i][1])
    kept = []
    nf.text(ax, 50, 46, t("점수가 높은 순서로 한 장씩 봅니다", "look at the guesses from the highest score down"), bold=True, fs=10.5)
    for k, i in enumerate(order):
        box, score = GUESSES[i]
        overlaps = [iou(box, GUESSES[j][0]) for j in kept]
        drop = bool(overlaps) and max(overlaps) > 0.5
        x = 9 + k * 16.4
        nf.box(ax, x, 33, 14, 11, f"{i}\n({score:.2f})", fc=nf.RED_SOFT if drop else nf.GREEN_SOFT,
               ec=nf.RED if drop else nf.GREEN, bold=True, fs=11)
        nf.text(ax, x, 23.3, t("버림", "drop") if drop else t("남김", "keep"), bold=True, color=nf.RED if drop else nf.GREEN, fs=10.5)
        if not kept:
            why = t("첫 상자", "first box")
        elif drop:
            why = t(f"남긴 상자와\nIoU {max(overlaps):.2f}", f"IoU {max(overlaps):.2f}\nwith a kept box")
        else:
            why = t("겹치지 않음", "overlaps nothing")
        nf.note(ax, x, 16.5, why, fs=9)
        if not drop:
            kept.append(i)
    nf.arrow(ax, (3, 41.5), (97, 41.5), color=nf.MUTED, lw=1.2, gap=0)
    nf.note(ax, 50, 6.2, t("NMS 뒤에 남은 것: 0, 3, 5  →  점수 0.5 미만(5)을 버리면 최종 결과: 0, 3",
                           "left after NMS: 0, 3, 5  →  drop scores below 0.5 (guess 5): final result 0, 3"), fs=10.5, color=nf.INK)


# ---------------------------------------------------------------- section 6

@nf.figure("pixel-labels", size=(8.5, 3.5))
def pixel_labels(ax, t):
    rows = ["..........", ".AAA.BBB..", ".AAA.BBB..", ".......DDD", ".......DDD"]
    nf.text(ax, 25, 38.5, t("의미 분할", "semantic segmentation"), bold=True, fs=10.5)
    nf.text(ax, 75, 38.5, t("인스턴스 분할", "instance segmentation"), bold=True, fs=10.5)
    sem = {"A": nf.BLUE, "B": nf.BLUE, "D": nf.AMBER}
    ins = {"A": nf.BLUE, "B": nf.INDIGO, "D": nf.AMBER}
    for x0, pal in [(3, sem), (53, ins)]:
        nf.grid(ax, x0, 34.5, [[""] * 10 for r in rows], cell=4.4,
                colors=lambda i, j, v, pal=pal: pal.get(rows[i][j]))
    nf.note(ax, 25, 7.5, t("고양이 두 마리가 모두 파랑: 몇 마리인지는 모름", "both cats are blue: the count is lost"))
    nf.note(ax, 75, 7.5, t("고양이가 파랑과 남색: 하나씩 셀 수 있음", "cats in blue and indigo: they can be counted"))
    nf.note(ax, 50, 2.3, t("배경(흰색)을 제외하면 파랑 = 고양이, 주황 = 개입니다", "apart from the white background, blue = cat, orange = dog"))


@nf.figure("shared-backbone", size=(8.5, 3.9))
def shared_backbone(ax, t):
    pic = nf.box(ax, 8, 24, 11, 10, t("사진", "photo"), fc=nf.WHITE, ec=nf.INDIGO)
    body = pre(ax, 37, 24, 24, 22, t("사전 학습된 CNN의\n앞부분\n(그림 보는 법)", "front part of a\npretrained CNN\n(how to see)"), fs=10.5)
    nf.arrow(ax, pic, body)
    heads = [(t("분류", "classification"), t("이름표 하나", "one label")),
             (t("탐지", "detection"), t("물체마다 상자", "a box per object")),
             (t("분할", "segmentation"), t("픽셀마다 이름표", "a label per pixel"))]
    for k, (name, out) in enumerate(heads):
        y = 40 - k * 14
        h = fresh(ax, 70, y, 22, 9, name, fs=10.5)
        nf.arrow(ax, body, h, color=nf.INK, gap=0.6)
        nf.note(ax, 90, y, out, fs=9, ha="left") if False else nf.text(ax, 70, y - 6.3, out, fs=9, color=nf.MUTED)
    nf.note(ax, 70, 1.5, t("뒷부분만 목적에 맞게 갈아 끼웁니다", "only the back part is swapped to fit the goal"))
    nf.note(ax, 37, 7.5, t("그대로 다시 씀 (전이 학습)", "reused as it is (transfer learning)"), color=nf.BLUE)


# ---------------------------------------------------------------- story box

@nf.figure("story-top5", size=(8.5, 3.4))
def story_top5(ax, t):
    nf.text(ax, 50, 37.5, t("1,000가지 이름 중 후보 다섯 개를 댑니다", "five candidates out of 1,000 names"), bold=True, fs=10.5)
    for r, (hit, verdict) in enumerate([(2, True), (None, False)]):
        y = 25 - r * 14
        nf.note(ax, 1.5, y, t("사진 " + "ⅠⅡ"[r], "photo " + "12"[r]), ha="left", fs=10)
        for k in range(5):
            good = hit == k
            nf.box(ax, 23 + k * 12.5, y, 11, 8, t(f"후보 {k + 1}", f"guess {k + 1}"), fc=nf.GREEN_SOFT if good else nf.WHITE,
                   ec=nf.GREEN if good else nf.LINE, bold=good, fs=9.5)
        if verdict:
            nf.text(ax, 23 + 2 * 12.5, y - 6.2, t("진짜 이름", "the true name"), fs=9, color=nf.GREEN, bold=True)
        nf.box(ax, 89, y, 18, 8, t("맞음", "correct") if verdict else t("틀림", "wrong"),
               fc=nf.GREEN_SOFT if verdict else nf.RED_SOFT, ec=nf.GREEN if verdict else nf.RED, bold=True)
    nf.note(ax, 50, 3.2, t("다섯 후보 안에 진짜 이름이 없으면 틀린 것으로 칩니다. 개념을 보여 주는 스케치입니다.",
                           "if the true name is not among the five, it counts as wrong. A sketch of the idea."))


nf.run(__file__)
