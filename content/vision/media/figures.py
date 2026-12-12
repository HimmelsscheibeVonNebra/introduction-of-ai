# Concept pictures for the notes of "Convolution and CNNs".
#   python3 content/vision/media/figures.py              draw every picture (Korean and English)
#   python3 content/vision/media/figures.py max-pool     draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (conv_by_hand.out, conv_im2col.out, cnn_vs_mlp.out).
import math
import pathlib
import sys

import numpy as np
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

DARK = "#aab1c3"                                     # a dark pixel (0) in the 7x7 picture
IMAGE = np.array([[0, 0, 0, 9, 9, 9, 9]] * 7)        # the 7x7 picture of conv_by_hand.py
EDGE = np.array([[-1, 0, 1]] * 3)                    # its vertical-edge filter
FMAP = np.array([[1, 3, 0, 2], [4, 2, 1, 0], [0, 1, 5, 6], [2, 0, 7, 1]])     # the 4x4 map of the pooling example
TINY = np.arange(9).reshape(3, 3)                    # the 3x3 picture of the im2col example
LEARNED = [                                          # the four learned filters printed by cnn_vs_mlp.out
    [[0.51, 0.55, -0.51], [-0.05, 0.36, 0.39], [-0.13, 0.64, 0.44]],
    [[0.14, -0.57, -0.21], [-0.47, -0.66, -0.01], [0.36, 0.73, 0.62]],
    [[-0.51, -0.41, 0.31], [0.63, 0.26, 0.63], [0.26, 0.37, 0.49]],
    [[-0.70, 0.11, 0.46], [0.20, 0.85, -0.11], [0.03, -0.58, -0.76]],
]


def mix(color, other, a):
    """a of `color` on top of `other` (both colour names or hex)."""
    c, o = np.array(to_rgb(color)), np.array(to_rgb(other))
    return to_hex(o + (c - o) * a)


def pixel_color(v):
    return nf.WHITE if v >= 5 else DARK


def frame(ax, x, y, cell, rows, cols, color=nf.AMBER, lw=2.4, row0=0, col0=0):
    """An outline around a block of cells of a grid whose top-left corner is (x, y)."""
    ax.add_patch(Rectangle((x + col0 * cell, y - (row0 + rows) * cell), cols * cell, rows * cell, fill=False,
                           edgecolor=color, linewidth=lw, zorder=4))


# ---------------------------------------------------------------- section 0

@nf.figure("fully-connected-vs-local", size=(8, 3.6))
def fully_connected_vs_local(ax, t):
    xs = [6 + 8.4 * i for i in range(6)]
    for off, title, note in [(0, t("일반 신경망", "Ordinary network"),
                               t("모든 입력이 모든 뉴런에 연결\n가중치 6 × 4 = 24개", "every input feeds every neuron\n6 × 4 = 24 weights")),
                             (49, t("합성곱", "Convolution"),
                              t("뉴런마다 이웃 3칸만, 같은 색 = 같은 가중치\n가중치 3개를 모두가 함께 씁니다",
                                "each neuron sees 3 neighbours\nsame colour = same weight; 3 weights in all"))]:
        nf.text(ax, off + 24, 41.5, title, bold=True)
        nf.note(ax, off + 24, 4.5, note, fs=9)
        ins = [nf.node(ax, off + x - 2, 14, r=2.1, fc=nf.GRAY_SOFT, ec=nf.MUTED) for x in xs]
        outs = [nf.node(ax, ins[k + 1].x, 34, r=2.6, fc=nf.INDIGO) for k in range(4)]
        if off == 0:
            for o in outs:
                for i in ins:
                    nf.line(ax, i, o, color=nf.LINE, lw=1.0)
        else:
            for k, o in enumerate(outs):
                for j in range(3):
                    nf.line(ax, ins[k + j], o, color=[nf.INDIGO, nf.AMBER, nf.GREEN][j], lw=1.7)


# ---------------------------------------------------------------- section 1

@nf.figure("pixel-grid", size=(8, 3.6))
def pixel_grid(ax, t):
    cell = 4.7
    nf.text(ax, 4 + 3.5 * cell, 43, t("눈에 보이는 그림", "What we see"), bold=True)
    nf.grid(ax, 4, 39, [[""] * 7] * 7, cell=cell, colors=lambda i, j, v: pixel_color(IMAGE[i, j]))
    nf.text(ax, 61 + 3.5 * cell, 43, t("컴퓨터가 보는 숫자 표", "What the computer sees"), bold=True)
    nf.grid(ax, 61, 39, IMAGE.tolist(), cell=cell,
            colors=lambda i, j, v: nf.GRAY_SOFT if v == 0 else nf.WHITE)
    nf.arrow(ax, (41, 22), (58.5, 22), t("칸마다 밝기를\n숫자로 적기", "write each cell's\nbrightness"), color=nf.INDIGO, off=4.2)
    for x0 in (4, 61):
        ax.plot([x0 + 3 * cell] * 2, [5.5, 40.5], color=nf.AMBER, lw=2, linestyle="--", zorder=5)
    nf.note(ax, 50, 2.2, t("점선: 어둠과 밝음의 경계선 (왼쪽 세 열 0, 나머지 9)", "dashed line: the edge (left three columns 0, the rest 9)"),
            fs=9)


@nf.figure("channels", size=(8, 3.6))
def channels(ax, t):
    c = 3.0
    nf.text(ax, 20, 42, t("흑백 사진", "Grey-scale photo"), bold=True)
    nf.grid(ax, 8, 31, [[""] * 8] * 8, cell=c, colors=lambda i, j, v: nf.GRAY_SOFT if (i + j) % 3 else DARK)
    nf.text(ax, 20, 4.5, t("모양 (1, 8, 8): 1겹", "shape (1, 8, 8): 1 layer"), fs=10)
    nf.text(ax, 62, 42, t("컬러 사진", "Colour photo"), bold=True)
    layers = [(nf.BLUE_SOFT, nf.BLUE, t("파랑", "blue")), (nf.GREEN_SOFT, nf.GREEN, t("초록", "green")),
              (nf.RED_SOFT, nf.RED, t("빨강", "red"))]
    for k, (fc, ec, name) in enumerate(layers):
        nf.grid(ax, 46 + 5 * (2 - k), 31 + 3 * (2 - k), [[""] * 8] * 8, cell=c, fc=fc, ec=nf.MUTED)
    for k, (fc, ec, name) in enumerate(layers):
        ax.add_patch(Rectangle((86, 29 - 6 * k), 3, 3, facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3))
        nf.note(ax, 90.5, 30.5 - 6 * k, name, ha="left", fs=9.5)
    nf.text(ax, 62, 4.5, t("모양 (3, 8, 8): 빨강·초록·파랑 3겹", "shape (3, 8, 8): red, green, blue layers"), fs=10)


# ---------------------------------------------------------------- section 2

@nf.figure("conv-one-spot", size=(8.5, 3.9))
def conv_one_spot(ax, t):
    cell = 4.6
    nf.text(ax, 4 + 3.5 * cell, 42.5, t("그림 (7×7)", "picture (7 × 7)"), bold=True, fs=10.5)
    nf.grid(ax, 4, 39, [[""] * 7] * 7, cell=cell, colors=lambda i, j, v: pixel_color(IMAGE[i, j]))
    frame(ax, 4, 39, cell, 3, 3, col0=1)
    nf.text(ax, 51.3, 42.5, t("조각 (0행 1열에서 시작)", "patch (from row 0, col 1)"), bold=True, fs=9.5)
    patch = IMAGE[0:3, 1:4]
    nf.grid(ax, 44, 34, patch.tolist(), cell=5, colors=lambda i, j, v: nf.AMBER_SOFT)
    nf.arrow(ax, (4 + 4 * cell + 0.6, 39 - 1.5 * cell), (43, 26.5), None, color=nf.AMBER, lw=1.8)
    nf.text(ax, 66.5, 26.5, "×", fs=17, bold=True)
    nf.text(ax, 76, 42.5, t("필터", "filter"), bold=True, fs=10.5)
    nf.grid(ax, 69, 34, [[str(v).replace("-", "−") for v in r] for r in EDGE.tolist()], cell=5, colors=lambda i, j, v: sign_color(EDGE[i, j]))
    nf.text(ax, 88.5, 26.5, "=", fs=17, bold=True)
    nf.box(ax, 94, 26.5, 9, 9, "27", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=13)
    nf.note(ax, 66, 13, t("같은 자리끼리 곱해서 모두 더합니다", "multiply the same positions, add everything"), fs=9.5)
    nf.note(ax, 66, 7.5, t("한 줄: 0·(−1) + 0·0 + 9·1 = 9, 세 줄이면 27", "one row: 0·(−1) + 0·0 + 9·1 = 9; three rows: 27"), fs=9.5)


@nf.figure("feature-map", size=(8.5, 3.7))
def feature_map(ax, t):
    cell = 4.6
    nf.text(ax, 4 + 3.5 * cell, 42.5, t("그림 (7×7)", "picture (7 × 7)"), bold=True, fs=10.5)
    nf.grid(ax, 4, 39, [[""] * 7] * 7, cell=cell, colors=lambda i, j, v: pixel_color(IMAGE[i, j]))
    frame(ax, 4, 39, cell, 3, 3, col0=1)
    nf.arrow(ax, (38.5, 22), (47.5, 22), t("세로 경계선\n필터를\n모든 자리에", "vertical-edge\nfilter at\nevery spot"),
             color=nf.INDIGO, off=7.5, fs=9)
    fm = np.zeros((5, 5), dtype=int)
    fm[:, 1:3] = 27
    nf.text(ax, 49.5 + 12.5, 42.5, t("특징 지도 (5×5)", "feature map (5 × 5)"), bold=True, fs=10.5)
    nf.grid(ax, 49.5, 39, fm.tolist(), cell=5, colors=lambda i, j, v: nf.GREEN_SOFT if v else nf.WHITE, bold={(i, j) for i in range(5) for j in (1, 2)})
    nf.note(ax, 62, 10.5, t("27: 경계선이 있는 두 열", "27: the two columns on the edge"), fs=9.5)
    nf.text(ax, 90, 33, t("가로 경계선\n필터의 답", "horizontal-edge\nfilter's answer"), bold=True, fs=9.5)
    nf.grid(ax, 82, 28, [[0] * 5] * 5, cell=3.4, fc=nf.WHITE, fs=8.5)
    nf.note(ax, 90, 7.5, t("전부 0", "all 0"), fs=9.5)


@nf.figure("shared-weights", size=(8, 3.8))
def shared_weights(ax, t):
    cell = 5.0
    nf.text(ax, 4 + 3.5 * cell, 44.5, t("그림 (7×7)", "picture (7 × 7)"), bold=True, fs=10.5)
    nf.grid(ax, 4, 41, [[""] * 7] * 7, cell=cell, colors=lambda i, j, v: pixel_color(IMAGE[i, j]))
    frame(ax, 4, 41, cell, 3, 3, col0=0, color=nf.AMBER)
    frame(ax, 4, 41, cell, 3, 3, row0=4, col0=4, color=nf.BLUE)
    filt = nf.box(ax, 60, 23.5, 22, 14, t("같은 필터\n가중치 9개", "the same filter\n9 weights"), fc=nf.INDIGO_SOFT, bold=True, fs=10.5)
    o1 = nf.box(ax, 91, 36, 14, 8, t("출력 칸 A", "output A"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    o2 = nf.box(ax, 91, 11, 14, 8, t("출력 칸 B", "output B"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=9.5)
    nf.arrow(ax, (4 + 3 * cell + 0.5, 41 - 1.5 * cell), filt, color=nf.AMBER, lw=2)
    nf.arrow(ax, (4 + 7 * cell + 0.5, 41 - 5.5 * cell), filt, color=nf.BLUE, lw=2)
    nf.arrow(ax, filt, o1, color=nf.AMBER, lw=2)
    nf.arrow(ax, filt, o2, color=nf.BLUE, lw=2)
    nf.note(ax, 60, 35, t("자리마다 3×3 조각만 봅니다", "each output looks at one 3 × 3 patch"), fs=9.5)
    nf.note(ax, 68, 5, t("어디에 있든 같은 가중치로 무늬를 찾습니다", "the same weights look for the pattern anywhere"), fs=9.5)


# ---------------------------------------------------------------- section 3

@nf.figure("padding-border", size=(8, 3.8))
def padding_border(ax, t):
    cell = 4.2
    padded = np.zeros((9, 9), dtype=int)
    padded[1:8, 1:8] = IMAGE
    nf.text(ax, 4 + 4.5 * cell, 45, t("패딩 1: 둘레에 0의 테두리", "padding 1: a border of zeros"), bold=True, fs=10.5)
    nf.grid(ax, 4, 42, [[""] * 9] * 9, cell=cell,
            colors=lambda i, j, v: nf.AMBER_SOFT if (i in (0, 8) or j in (0, 8)) else pixel_color(padded[i, j]))
    frame(ax, 4, 42, cell, 3, 3)
    nf.note(ax, 4 + 4.5 * cell, 2.5, t("주황 칸 = 덧붙인 0", "orange cells = added zeros"), fs=9.5)
    nf.text(ax, 76, 45, t("출력 크기 (입력 7×7, 필터 3×3)", "output size (input 7 × 7, filter 3 × 3)"), bold=True, fs=10)
    for x, side, label, sub, fc, ec in [(56, 7, "7×7", t("입력", "input"), nf.GRAY_SOFT, nf.MUTED),
                                         (74, 5, "5×5", t("패딩 0", "padding 0"), nf.AMBER_SOFT, nf.AMBER),
                                         (91, 7, "7×7", t("패딩 1", "padding 1"), nf.GREEN_SOFT, nf.GREEN)]:
        nf.box(ax, x, 21, side * 2.2, side * 2.2, label, fc=fc, ec=ec, bold=True, fs=10.5)
        nf.text(ax, x, 9, sub, fs=10)
    nf.note(ax, 82.5, 35, t("패딩 1이면 크기가 그대로", "with padding 1 the size stays"), fs=9.5)


@nf.figure("stride-positions", size=(8, 3.3))
def stride_positions(ax, t):
    cell = 5.5
    for x0, stride in [(6, 1), (56, 2)]:
        n = (7 - 3) // stride + 1
        nf.text(ax, x0 + 3.5 * cell, 38.5, t(f"스트라이드 {stride}", f"stride {stride}"), bold=True)
        nf.grid(ax, x0, 35, [list(range(7))], cell=cell, fs=10)
        for k in range(n):
            y = 26.5 - k * 4.6 * (1 if stride == 1 else 1.0)
            nf.box(ax, x0 + (k * stride + 1.5) * cell, y, 3 * cell - 0.6, 3.6, str(k + 1), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9)
        nf.text(ax, x0 + 3.5 * cell, 3.0, t(f"창을 놓는 자리 {n}곳 → 출력 {n}칸", f"{n} window spots → {n} outputs"), fs=10)


# ---------------------------------------------------------------- section 4

def sign_color(v):
    return nf.BLUE_SOFT if v < 0 else (nf.AMBER_SOFT if v > 0 else nf.GRAY_SOFT)


@nf.figure("hand-made-filters", size=(8, 3.5))
def hand_made_filters(ax, t):
    sob = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    filters = [
        (t("세로 경계선", "vertical edge"), sob, t("세로 획에 반응", "reacts to vertical strokes")),
        (t("가로 경계선", "horizontal edge"), np.array(sob).T.tolist(), t("가로 획에 반응", "reacts to horizontal strokes")),
        (t("항등", "identity"), [[0, 0, 0], [0, 1, 0], [0, 0, 0]], t("그림을 그대로 베낌", "copies the picture")),
        (t("흐림", "blur"), [["1/9"] * 3] * 3, t("아홉 칸의 평균", "mean of nine pixels")),
    ]
    for k, (name, vals, what) in enumerate(filters):
        x0 = 4 + 24 * k
        nf.text(ax, x0 + 9.75, 36.5, name, bold=True, fs=10.5)
        blur = name in ("흐림", "blur")
        nf.grid(ax, x0, 33, [[v.replace("-", "−") if isinstance(v, str) else str(v).replace("-", "−") for v in r] for r in vals], cell=6.5, fs=10.5 if not blur else 9,
                colors=(lambda i, j, v: nf.AMBER_SOFT) if blur else (lambda i, j, v, vals=vals: sign_color(vals[i][j])))
        nf.note(ax, x0 + 9.75, 9, what, fs=9)
    nf.note(ax, 50, 3.2, t("파랑 = 음수, 주황 = 양수, 회색 = 0", "blue = negative, orange = positive, grey = 0"), fs=9.5)


@nf.figure("learned-filters", size=(8, 3.4))
def learned_filters(ax, t):
    for k, vals in enumerate(LEARNED):
        x0 = 4 + 24 * k
        nf.text(ax, x0 + 9.75, 35.5, t(f"학습된 필터 {k}", f"learned filter {k}"), bold=True, fs=10)
        nf.grid(ax, x0, 32, [[f"{v:.2f}".replace("-", "−") for v in r] for r in vals], cell=6.5, fs=9,
                colors=lambda i, j, v, vals=vals: mix(nf.AMBER_SOFT if vals[i][j] > 0 else nf.BLUE_SOFT, nf.WHITE, 1) if abs(vals[i][j]) > 0.4 else nf.GRAY_SOFT)
    nf.note(ax, 50, 8, t("처음에는 무작위였던 숫자를 학습이 고친 값입니다. 손으로 만든 필터처럼 깔끔하지 않습니다",
                         "numbers that started random and were adjusted by training; not as tidy as the hand-made filters"), fs=9.5)
    nf.note(ax, 50, 3.2, t("파랑 = −0.4보다 작음, 주황 = 0.4보다 큼", "blue: below −0.4, orange: above 0.4"), fs=9.5)


# ---------------------------------------------------------------- section 5

@nf.figure("im2col-table", size=(8.5, 3.7))
def im2col_table(ax, t):
    cell = 6.0
    nf.text(ax, 14, 42.5, t("그림 (3×3)", "picture (3 × 3)"), bold=True, fs=10.5)
    nf.grid(ax, 5, 38, TINY.tolist(), cell=cell, colors=lambda i, j, v: nf.AMBER_SOFT if i < 2 and j < 2 else None)
    frame(ax, 5, 38, cell, 2, 2)
    patches = [[TINY[i + a, j + b] for a in (0, 1) for b in (0, 1)] for i in (0, 1) for j in (0, 1)]
    nf.text(ax, 47, 42.5, t("표: 조각 하나가 한 줄", "table: one patch per row"), bold=True, fs=10.5)
    c = nf.grid(ax, 34, 38, patches, cell=6.5, cell_h=6.5, colors=lambda i, j, v: nf.AMBER_SOFT if i == 0 else None)
    nf.arrow(ax, (24.5, 29), (33, 31), t("조각을\n한 줄로", "patches\nas rows"), color=nf.AMBER, off=3.8, fs=9)
    nf.text(ax, 63, c[1][0][1] - 3.2, "×", fs=17, bold=True)
    nf.text(ax, 69.2, 42.5, t("필터", "filter"), bold=True, fs=10.5)
    nf.grid(ax, 66, 38, [[1], [0], [0], [2]], cell=6.5, cell_h=6.5, colors=lambda i, j, v: nf.BLUE_SOFT)
    nf.text(ax, 76, c[1][0][1] - 3.2, "=", fs=17, bold=True)
    nf.text(ax, 84, 42.5, t("결과", "result"), bold=True, fs=10.5)
    nf.grid(ax, 79.5, 38, [[8], [11], [17], [20]], cell=9, cell_h=6.5, colors=lambda i, j, v: nf.GREEN_SOFT, bold={(0, 0), (1, 0), (2, 0), (3, 0)})
    nf.note(ax, 50, 5, t("표 한 번 곱하기로 네 자리의 답이 한꺼번에 나옵니다", "one table-times-filter gives all four answers at once"), fs=9.5)


@nf.figure("im2col-speed", size=(8, 3.3), panels=("plot", "canvas"), widths=[1.15, 1])
def im2col_speed(axes, t):
    ax, cv = axes
    ax.barh([1, 0], [139, 1.6], color=[nf.MUTED, nf.GREEN], height=0.55)
    ax.set_yticks([1, 0])
    ax.set_yticklabels([t("반복문", "nested loops"), "im2col"])
    ax.set_xlim(0, 175)
    ax.text(141, 1, "139 ms", va="center", fontsize=10, color=nf.INK)
    ax.text(5, 0, "1.6 ms", va="center", fontsize=10, color=nf.INK)
    nf.style(ax, t("걸린 시간 (밀리초)", "time (milliseconds)"), None, title=t("200장, 필터 4개", "200 pictures, 4 filters"))
    ax.set_title(ax.get_title(), fontsize=10.5, color=nf.INK)
    h = nf.height(cv)
    nf.text(cv, 50, h - 4, t("대가: 메모리", "the price: memory"), bold=True, fs=10.5)
    nf.grid(cv, 9.5, h - 12, [[""] * 9] * 8, cell=9, cell_h=5, fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.text(cv, 50, h - 12 - 40 - 6, t("표: 12800행 × 9열", "table: 12800 rows × 9 columns"), fs=10, bold=True)
    nf.note(cv, 50, h - 12 - 40 - 12, t("한 줄 = 조각 하나", "one row = one patch"), fs=9.5)
    nf.note(cv, 50, h - 12 - 40 - 18, t("각 픽셀이 여러 번 복사됩니다", "every pixel is copied several times"), fs=9.5)
    nf.note(cv, 50, 3, t("시간은 컴퓨터마다 다릅니다", "your timings will differ"), fs=9)


# ---------------------------------------------------------------- section 6

@nf.figure("max-pool", size=(8, 3.6))
def max_pool(ax, t):
    cell = 8.0
    soft = [nf.INDIGO_SOFT, nf.AMBER_SOFT, nf.GREEN_SOFT, nf.BLUE_SOFT]

    def block(i, j):
        return (i // 2) * 2 + j // 2
    nf.text(ax, 8 + 2 * cell, 42, t("특징 지도 (4×4)", "feature map (4 × 4)"), bold=True)
    nf.grid(ax, 8, 38, FMAP.tolist(), cell=cell, colors=lambda i, j, v: soft[block(i, j)],
            bold={(i, j) for i in range(4) for j in range(4) if FMAP[i, j] == FMAP[i // 2 * 2:i // 2 * 2 + 2, j // 2 * 2:j // 2 * 2 + 2].max()})
    for k in (1,):
        ax.plot([8 + 2 * cell] * 2, [38 - 4 * cell, 38], color=nf.INK, lw=1.8, zorder=5)
        ax.plot([8, 8 + 4 * cell], [38 - 2 * cell] * 2, color=nf.INK, lw=1.8, zorder=5)
    nf.arrow(ax, (43, 22), (63, 22), t("블록마다\n가장 큰 값", "the largest\nof each block"), color=nf.INDIGO, off=5, fs=10)
    pooled = FMAP.reshape(2, 2, 2, 2).max(axis=(1, 3))
    nf.text(ax, 76, 42, t("최대 풀링 (2×2)", "max pooling (2 × 2)"), bold=True)
    nf.grid(ax, 68, 30, pooled.tolist(), cell=cell, colors=lambda i, j, v: soft[i * 2 + j], bold={(i, j) for i in range(2) for j in range(2)})
    nf.note(ax, 76, 8, t("가중치 없이 숫자 개수가 4분의 1로", "no weights; a quarter of the numbers"), fs=9.5)
    nf.note(ax, 24, 3.5, t("굵은 글씨 = 블록의 최댓값", "bold = the maximum of the block"), fs=9.5)


# ---------------------------------------------------------------- section 7

def stack(ax, x, y, side, n, fc, ec):
    """n overlapping squares (feature maps), the first one at the back; returns the right end."""
    for k in range(n):
        ax.add_patch(Rectangle((x - side / 2 + 1.0 * k - 0.5 * (n - 1), y - side / 2 + 1.0 * k - 0.5 * (n - 1)), side, side,
                               facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=2 + k))


@nf.figure("cnn-pipeline", size=(8.5, 3.6))
def cnn_pipeline(ax, t):
    xs = [7, 21, 35, 49, 63, 77, 92]
    y = 16
    stack(ax, xs[0], y, 6.4, 1, nf.WHITE, nf.MUTED)
    stack(ax, xs[1], y, 6.4, 4, nf.INDIGO_SOFT, nf.INDIGO)
    stack(ax, xs[2], y, 3.2, 4, nf.AMBER_SOFT, nf.AMBER)
    stack(ax, xs[3], y, 3.2, 5, nf.INDIGO_SOFT, nf.INDIGO)
    stack(ax, xs[4], y, 1.6, 5, nf.AMBER_SOFT, nf.AMBER)
    ax.add_patch(Rectangle((xs[5] - 0.8, y - 6.4), 1.6, 12.8, facecolor=nf.GRAY_SOFT, edgecolor=nf.MUTED, linewidth=1.2, zorder=2))
    ax.add_patch(Rectangle((xs[6] - 0.8, y - 0.5), 1.6, 1.0, facecolor=nf.GREEN_SOFT, edgecolor=nf.GREEN, linewidth=1.2, zorder=2))
    labels = ["(1, 8, 8)", "(16, 8, 8)", "(16, 4, 4)", "(32, 4, 4)", "(32, 2, 2)", t("숫자 128개", "128 numbers"), t("점수 10개", "10 scores")]
    for x, s in zip(xs, labels):
        nf.text(ax, x, 3.8, s, fs=9.5)
    ops = [t("합성곱\n+ ReLU", "Conv\n+ ReLU"), t("최대\n풀링", "max\npool"), t("합성곱\n+ ReLU", "Conv\n+ ReLU"),
           t("최대\n풀링", "max\npool"), t("평탄화", "flatten"), "Linear"]
    fills = [nf.INDIGO_SOFT, nf.AMBER_SOFT, nf.INDIGO_SOFT, nf.AMBER_SOFT, nf.GRAY_SOFT, nf.GREEN_SOFT]
    edges = [nf.INDIGO, nf.AMBER, nf.INDIGO, nf.AMBER, nf.MUTED, nf.GREEN]
    for k, s in enumerate(ops):
        xm = (xs[k] + xs[k + 1]) / 2
        nf.arrow(ax, (xs[k] + 6.2 if k < 5 else xs[k] + 2.5, y), (xs[k + 1] - 6.2 if k < 4 else xs[k + 1] - 2.5, y), color=nf.MUTED, lw=1.4, gap=0)
        nf.box(ax, xm, 29, 11.4, 9, s, fc=fills[k], ec=edges[k], fs=9)
        nf.line(ax, (xm, 24.5), (xm, y + 1.2), color=nf.LINE, lw=1.2, dashed=True)
    nf.note(ax, 50, 40.5, t("그림은 작아지고 채널은 늘어납니다 (괄호 안: 채널, 행, 열)", "the picture shrinks, the channels grow (in brackets: channels, rows, columns)"), fs=9.5)


@nf.figure("param-count", size=(8, 3.2), kind="plot")
def param_count(ax, t):
    parts = [("CNN", [160, 4640, 1290], [t("첫 합성곱", "first conv"), t("둘째 합성곱", "second conv"), t("선형 층", "linear layer")]),
             ("MLP", [64 * 96 + 96, 96 * 10 + 10], [t("첫 층 (64→96)", "layer 1 (64→96)"), t("둘째 층 (96→10)", "layer 2 (96→10)")])]
    colours = [nf.INDIGO, nf.AMBER, nf.GREEN]
    for row, (name, vals, labels) in zip((1, 0), parts):
        left = 0
        for k, v in enumerate(vals):
            ax.barh(row, v, left=left, color=colours[k], height=0.5, edgecolor=nf.WHITE)
            if v > 900:
                ax.text(left + v / 2, row, f"{v:,}", ha="center", va="center", fontsize=9.5,
                        color=nf.WHITE if colours[k] != nf.AMBER else nf.INK)
            left += v
        ax.text(left + 120, row, f"{left:,}", va="center", fontsize=11, fontweight="bold", color=nf.INK)
        ax.text(0, row + 0.37, "  +  ".join(f"{lab} {v:,}" for lab, v in zip(labels, vals)), fontsize=9.5, color=nf.MUTED,
                va="bottom", ha="left")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["CNN", "MLP"])
    ax.set_xlim(0, 8600)
    ax.set_ylim(-0.4, 1.8)
    nf.style(ax, t("가중치(편향 포함) 개수", "number of weights (with biases)"))


# ---------------------------------------------------------------- section 8

@nf.figure("shift-one-pixel", size=(8, 3.6))
def shift_one_pixel(ax, t):
    cell = 3.4
    a = np.zeros((8, 8), dtype=int)
    a[1:7, 3] = 1
    b = np.zeros((8, 8), dtype=int)
    b[1:7, 4] = 1
    diff = a != b
    nf.text(ax, 4 + 4 * cell, 41, t("원래 그림", "original"), bold=True, fs=10.5)
    nf.grid(ax, 4, 37, [[""] * 8] * 8, cell=cell, colors=lambda i, j, v: nf.INDIGO if a[i, j] else nf.WHITE)
    nf.text(ax, 37 + 4 * cell, 41, t("오른쪽으로 한 칸", "moved right by 1"), bold=True, fs=10.5)
    nf.grid(ax, 37, 37, [[""] * 8] * 8, cell=cell, colors=lambda i, j, v: nf.INDIGO if b[i, j] else nf.WHITE)
    nf.text(ax, 70 + 4 * cell, 41, t("달라진 칸", "changed cells"), bold=True, fs=10.5)
    nf.grid(ax, 70, 37, [[""] * 8] * 8, cell=cell, colors=lambda i, j, v: nf.RED_SOFT if diff[i, j] else nf.WHITE)
    nf.note(ax, 70 + 4 * cell, 3.2, t("일반 신경망에는 다른 그림", "different to an ordinary network"), fs=9)
    nf.text(ax, 70 + 4 * cell, 7.0, t(f"64칸 중 {int(diff.sum())}칸", f"{int(diff.sum())} of 64 cells"), fs=10, bold=True, color=nf.RED)
    nf.note(ax, 17.6, 4.2, t("세로 막대 하나", "one vertical bar"), fs=9)
    nf.arrow(ax, (33, 22), (36.2, 22), color=nf.INDIGO, lw=2, gap=0)
    nf.note(ax, 53, 4.2, t("CNN: 같은 필터가\n옆 칸에서도 찾음", "CNN: the same filter\nfinds it next door"), fs=9)


@nf.figure("shift-accuracy", size=(8, 3.5), kind="plot")
def shift_accuracy(ax, t):
    x = np.arange(2)
    w = 0.34
    cnn, mlp = [0.985, 0.667], [0.978, 0.455]
    b1 = ax.bar(x - w / 2, cnn, w, color=nf.INDIGO, label="CNN")
    b2 = ax.bar(x + w / 2, mlp, w, color=nf.AMBER, label="MLP")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.3f}", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([t("제자리 시험 숫자", "digits in place"), t("한 픽셀 옮긴 시험 숫자 (평균)", "digits moved by 1 pixel (mean)")])
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("정확도", "accuracy"))


# ---------------------------------------------------------------- story

@nf.figure("story-slide-shadow", size=(8.5, 3.6))
def story_slide_shadow(ax, t):
    panels = [
        (t("① 점 모양 빛", "1. a dot of light"), "dot", t("거의 반응 없음", "hardly any response"), 0.12, nf.MUTED),
        (t("② 슬라이드 가장자리의 그림자 선", "2. the shadow line of the slide's edge"), "line", t("신호음이 터짐", "the signal bursts out"), 1.0, nf.RED),
        (t("③ 선의 각도가 달라지면", "3. the line at another angle"), "tilt", t("반응이 줄어듦", "the response shrinks"), 0.35, nf.AMBER),
    ]
    for k, (title, kind, resp, level, col) in enumerate(panels):
        cx = 17 + 33 * k
        nf.text(ax, cx, 41.5, title, bold=True, fs=9.5)
        nf.box(ax, cx, 26, 24, 15, "", fc=nf.WHITE, ec=nf.MUTED, lw=1.8)
        if kind == "dot":
            nf.node(ax, cx, 26, r=1.8, fc=nf.INK)
        elif kind == "line":
            ax.plot([cx - 5.5, cx + 5.5], [26 - 8 * 0.0 - 6.4 * 0.0 + 0 - 4.8, 26 + 4.8 + 0], color=nf.INDIGO, lw=5, solid_capstyle="round", zorder=4)
        else:
            ax.plot([cx - 6.8, cx + 6.8], [26 - 0.9, 26 + 0.9], color=nf.INDIGO, lw=5, solid_capstyle="round", zorder=4)
        ax.add_patch(Rectangle((cx - 10, 7), 20 * level, 3.6, facecolor=col, edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((cx - 10, 7), 20, 3.6, fill=False, edgecolor=nf.LINE, linewidth=1.2, zorder=3))
        nf.note(ax, cx, 3.2, resp, fs=9.5)
    nf.note(ax, 50, 17.2, "", fs=9)


nf.run(__file__)
