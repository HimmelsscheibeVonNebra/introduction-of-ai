# Concept pictures for the notes of "AI systems and hardware".
#   python3 content/ai-systems/media/figures.py              draw every picture (Korean and English)
#   python3 content/ai-systems/media/figures.py roofline-machine    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (roofline.out, data_parallel_memory.out,
# edge_quantization.out) or are computed here.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the hypothetical machine of section 2
PEAK, BW = 100.0, 10.0          # GFLOP/s, GB/s
# the weights of section 6
W = np.array([0.31, -0.74, 0.05, 0.90])
SCALE8 = 0.90 / 127
SCALE4 = 0.90 / 7


# ---------------------------------------------------------------- section 0

@nf.figure("estimate-questions", size=(8, 3.4))
def estimate_questions(ax, t):
    m = nf.box(ax, 50, 21, 24, 11, t("모델 + 하드웨어", "model + hardware"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    qs = [(16, 35, t("학습할 수 있나?", "can it be trained?")), (16, 7.5, t("얼마나 걸리나?", "how long does it take?")),
          (84, 35, t("기계가 몇 대 필요한가?", "how many machines?")), (84, 7.5, t("비용이 얼마인가?", "what does it cost?"))]
    for x, y, s in qs:
        b = nf.box(ax, x, y, 28, 8, s, fc=nf.WHITE)
        nf.arrow(ax, m, b, color=nf.MUTED, lw=1.4)
    nf.note(ax, 50, 9, t("숫자 몇 개를 곱하고\n나누면 어림할 수 있습니다", "a few multiplications and\ndivisions give an estimate"))


# ---------------------------------------------------------------- section 1

@nf.figure("cpu-vs-gpu", size=(8, 3.6))
def cpu_vs_gpu(ax, t):
    nf.text(ax, 25, 41, "CPU", bold=True)
    for i in range(2):
        for j in range(2):
            nf.box(ax, 15 + j * 20, 27 - i * 11 + 2, 16, 9, t("코어", "core"), fc=nf.INDIGO_SOFT, fs=10)
    nf.note(ax, 25, 8, t("코어는 적지만 각각\n복잡한 일을 차례로 처리", "few cores, each handling\ncomplex work in turn"))
    nf.text(ax, 75, 41, "GPU", bold=True)
    for i in range(5):
        for j in range(9):
            ax.add_patch(Rectangle((54 + j * 4.7, 33 - i * 4.7 - 3), 3.6, 3.6, facecolor=nf.AMBER, edgecolor="none", zorder=2))
    nf.note(ax, 75, 8, t("단순한 장치가 아주 많고\n같은 동작을 동시에", "very many simple units,\nthe same step at the same time"))


@nf.figure("feeding-the-cores", size=(8, 3.2))
def feeding_the_cores(ax, t):
    mem = nf.cylinder(ax, 12, 21, w=14, h=16, label=t("메모리", "memory"))
    pipe = nf.box(ax, 38, 21, 22, 3, "", fc=nf.BLUE_SOFT, ec=nf.BLUE)
    nf.arrow(ax, (27, 21), (50, 21), color=nf.BLUE, lw=2)
    nf.text(ax, 38, 28, t("메모리 대역폭", "memory bandwidth"), color=nf.BLUE, fs=10)
    nf.text(ax, 38, 14.5, t("1초에 옮기는 바이트 수", "bytes moved per second"), color=nf.MUTED, fs=9.5)
    for i in range(3):
        for j in range(5):
            on = (i + j) % 4 == 0
            ax.add_patch(Rectangle((58 + j * 7.5, 29 - i * 7.5 - 3), 6, 6, facecolor=nf.GREEN if on else nf.GRAY_SOFT,
                                   edgecolor=nf.LINE, zorder=2))
    nf.note(ax, 77, 5, t("초록은 일하는 중, 회색은 데이터를 기다리는 중", "green: working, grey: waiting for data"))


# ---------------------------------------------------------------- section 2

@nf.figure("intensity-by-hand", size=(8.5, 3.9))
def intensity_by_hand(ax, t):
    nf.text(ax, 25, 43.5, t("벡터 덧셈, 길이 3", "vector add, length 3"), bold=True)
    for r, (name, col) in enumerate([("a", nf.BLUE_SOFT), ("b", nf.BLUE_SOFT), ("c", nf.GREEN_SOFT)]):
        nf.grid(ax, 14, 37 - r * 6.5, [[""] * 3], cell=5, cell_h=5, colors=lambda i, j, v, col=col: col)
        nf.text(ax, 11, 34.5 - r * 6.5, ["a", "+ b", "= c"][r], fs=10)
    nf.text(ax, 25, 15.5, t("읽기 6개 + 쓰기 3개 = 9개", "6 reads + 3 writes = 9 numbers"), fs=10)
    nf.text(ax, 25, 10.5, t("9 × 4바이트 = 36바이트", "9 × 4 bytes = 36 bytes"), fs=10)
    nf.box(ax, 25, 4.5, 36, 6, "3 FLOP ÷ 36 = 0.083", fc=nf.RED_SOFT, ec=nf.RED, bold=True, fs=10.5)

    nf.text(ax, 75, 43.5, t("2 × 2 행렬 곱", "2 × 2 matrix multiply"), bold=True)
    for k, (name, x) in enumerate([("A", 58), ("B", 74), ("C", 90)]):
        nf.grid(ax, x - 5, 38, [["", ""], ["", ""]], cell=5, cell_h=5, colors=lambda i, j, v, k=k: nf.GREEN_SOFT if k == 2 else nf.BLUE_SOFT)
        nf.text(ax, x, 26.5, name, fs=10)
    nf.text(ax, 66, 33, "×", fs=14)
    nf.text(ax, 82, 33, "=", fs=14)
    nf.text(ax, 75, 15.5, t("읽기 4 + 4개 + 쓰기 4개 = 12개", "4 + 4 reads + 4 writes = 12 numbers"), fs=10)
    nf.text(ax, 75, 10.5, t("12 × 4바이트 = 48바이트", "12 × 4 bytes = 48 bytes"), fs=10)
    nf.box(ax, 75, 4.5, 36, 6, "16 FLOP ÷ 48 = 0.333", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)


@nf.figure("roofline-machine", size=(7.5, 3.9), kind="plot")
def roofline_machine(ax, t):
    x = np.logspace(-2, 3, 200)
    ax.plot(x, np.minimum(PEAK, x * BW), color=nf.INDIGO, lw=2.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.03, 1000)
    ax.set_ylim(0.3, 300)
    pts = [(0.083, 0.83, nf.RED, t("벡터 덧셈: 0.83", "vector add: 0.83"), (0.2, 0.45)),
           (170.7, 100, nf.GREEN, t("행렬 곱 n = 1,024: 100", "matmul n = 1,024: 100"), (14, 28))]
    for px, py, col, lab, pos in pts:
        ax.plot([px], [py], "o", ms=9, color=col, zorder=4)
        ax.annotate(lab, (px, py), xytext=pos, fontsize=10, color=col, arrowprops=dict(arrowstyle="-", color=col))
    ax.text(0.04, 3.2, t("메모리 제약\n(경사진 부분)", "memory-bound\n(the slope)"), fontsize=10, color=nf.MUTED)
    ax.text(40, 160, t("연산 제약 (평평한 부분)", "compute-bound (the flat part)"), fontsize=10, color=nf.MUTED)
    nf.style(ax, t("산술 강도 (FLOP/바이트)", "arithmetic intensity (FLOP per byte)"),
             t("낼 수 있는 GFLOP/s", "attainable GFLOP/s"))


# ---------------------------------------------------------------- section 3

@nf.figure("bytes-per-number", size=(8, 3.2))
def bytes_per_number(ax, t):
    for i, (name, n, col) in enumerate([("float64", 8, nf.INDIGO), ("float32", 4, nf.BLUE), ("bfloat16", 2, nf.AMBER)]):
        y = 34 - i * 11
        nf.text(ax, 12, y, name, bold=True, fs=10.5)
        for k in range(n):
            ax.add_patch(Rectangle((24 + k * 7.5, y - 3.5), 7, 7, facecolor=col, edgecolor=nf.WHITE, zorder=2))
        nf.text(ax, 24 + n * 7.5 + 6, y, t(f"{n}바이트", f"{n} bytes"), fs=10, ha="left")
    nf.note(ax, 50, 3.5, t("네모 하나가 1바이트입니다", "each square is 1 byte"))


@nf.figure("format-speed", size=(7, 3.5), kind="plot")
def format_speed(ax, t):
    names = ["float64", "float32", "bfloat16"]
    vals = [32.0, 64.8, 1133.3]
    bars = ax.bar(names, vals, color=[nf.INDIGO, nf.BLUE, nf.AMBER], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{v:,.1f}", ha="center", fontsize=10.5)
    ax.set_ylim(0, 1300)
    nf.style(ax, t("수 형식 (n = 1,024 행렬 곱)", "number format (n = 1,024 matmul)"), "GFLOP/s")


# ---------------------------------------------------------------- section 4

@nf.figure("average-of-halves", size=(8.5, 3.9))
def average_of_halves(ax, t):
    one = [nf.box(ax, 12 + i * 11, 33, 9, 8, str(g), fc=nf.WHITE, bold=True) for i, g in enumerate([2, 4, 6, 8])]
    nf.note(ax, 33, 41.5, t("예제 네 개의 기울기", "gradients of four examples"))
    w1 = nf.box(ax, 23, 17, 20, 9, t("워커 1: (2 + 4) ÷ 2 = 3", "worker 1: (2 + 4) ÷ 2 = 3"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    w2 = nf.box(ax, 45, 17, 20, 9, t("워커 2: (6 + 8) ÷ 2 = 7", "worker 2: (6 + 8) ÷ 2 = 7"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    for i in (0, 1):
        nf.arrow(ax, one[i], w1, color=nf.MUTED, lw=1.2)
    for i in (2, 3):
        nf.arrow(ax, one[i], w2, color=nf.MUTED, lw=1.2)
    ar = nf.box(ax, 80, 17, 30, 9, t("all-reduce: (3 + 7) ÷ 2 = 5", "all-reduce: (3 + 7) ÷ 2 = 5"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, w2, ar, color=nf.GREEN, lw=1.8)
    nf.box(ax, 80, 33, 30, 8, t("한 명이 모두: (2+4+6+8) ÷ 4 = 5", "one worker: (2+4+6+8) ÷ 4 = 5"), fc=nf.WHITE, ec=nf.LINE, fs=10)
    nf.text(ax, 80, 26, t("같은 값", "the same value"), color=nf.GREEN, bold=True, fs=10.5)
    nf.note(ax, 50, 4.5, t("나누어 평균을 내도 전체 평균과 같습니다", "averaging in parts gives the full average"))


@nf.figure("four-ways-to-split", size=(8.5, 3.6))
def four_ways(ax, t):
    top = 40
    nf.text(ax, 12.5, top, t("데이터 병렬", "data parallel"), bold=True, fs=10.5)
    for i in range(2):
        nf.box(ax, 12.5, 31 - i * 11, 22, 9, t("모델 복사본\n+ 배치 조각", "model copy\n+ batch piece"), fc=nf.INDIGO_SOFT, fs=9.5)
    nf.note(ax, 12.5, 7, t("배치를 나누고\n기울기를 평균", "split the batch,\naverage the gradients"), fs=9)
    nf.text(ax, 37.5, top, t("텐서 병렬", "tensor parallel"), bold=True, fs=10.5)
    nf.grid(ax, 27.5, 34, [["", ""], ["", ""]], cell=10, cell_h=8,
            colors={(0, 0): nf.INDIGO_SOFT, (1, 0): nf.INDIGO_SOFT, (0, 1): nf.AMBER_SOFT, (1, 1): nf.AMBER_SOFT})
    nf.note(ax, 37.5, 7, t("가중치 행렬을 쪼개고\n층 안에서 부분 결과", "cut one weight matrix;\npartial results per layer"), fs=9)
    nf.text(ax, 62.5, top, t("파이프라인 병렬", "pipeline parallel"), bold=True, fs=10.5)
    a = nf.box(ax, 56.5, 24, 11, 10, t("장치 1\n1~8층", "device 1\nlayers 1-8"), fc=nf.INDIGO_SOFT, fs=9)
    b = nf.box(ax, 69.5, 24, 11, 10, t("장치 2\n9~16층", "device 2\nlayers 9-16"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9)
    nf.arrow(ax, a, b, color=nf.MUTED, gap=0.3)
    nf.note(ax, 62.5, 7, t("층을 나누고\n단계 사이에 활성값", "split the layers;\nactivations between stages"), fs=9)
    nf.text(ax, 87.5, top, t("샤딩 (ZeRO / FSDP)", "sharding (ZeRO / FSDP)"), bold=True, fs=10.5)
    for i, s in enumerate(t(["가중치", "기울기", "옵티마이저 상태"], ["weights", "gradients", "optimizer state"])):
        nf.box(ax, 87.5, 32 - i * 8.5, 22, 6.5, s, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9)
    nf.note(ax, 87.5, 7, t("조각을 나눠 갖고\n쓸 때만 모음", "each holds a piece;\ngather only when used"), fs=9)


# ---------------------------------------------------------------- section 5

@nf.figure("bytes-per-parameter", size=(8, 3.6))
def bytes_per_parameter(ax, t):
    nf.text(ax, 50, 40, t("학습: 파라미터 하나당 16바이트", "training: 16 bytes per parameter"), bold=True)
    parts = [(2, t("bf16 가중치", "bf16 wts"), nf.INDIGO_SOFT), (2, t("bf16 기울기", "bf16 grads"), nf.BLUE_SOFT),
             (4, t("float32 원본", "fp32 master"), nf.AMBER_SOFT), (8, t("Adam 이동 평균 둘", "Adam moments"), nf.GREEN_SOFT)]
    x, u = 8, 5.5
    for n, lab, col in parts:
        nf.box(ax, x + n * u / 2, 31, n * u - 0.6, 8, lab, fc=col, fs=9, square=True)
        nf.text(ax, x + n * u / 2, 24.5, f"{n}", fs=10, color=nf.MUTED)
        x += n * u
    nf.text(ax, 14, 17, t("추론", "inference"), bold=True, fs=10.5)
    nf.box(ax, 8 + u, 9.5, 2 * u - 0.6, 6, "", fc=nf.INDIGO_SOFT, square=True)
    nf.text(ax, 8 + u, 3.5, "bf16: 2", fs=9.5)
    nf.box(ax, 32, 9.5, 0.5 * u, 6, "", fc=nf.AMBER_SOFT, ec=nf.AMBER, square=True)
    nf.text(ax, 32, 3.5, "int4: 0.5", fs=9.5)
    nf.note(ax, 72, 9.5, t("숫자는 바이트, 길이는 같은 눈금\n활성값은 따로 더해집니다", "numbers are bytes, same scale\nactivations come on top"))


@nf.figure("memory-7b", size=(7, 3.6), kind="plot")
def memory_7b(ax, t):
    labs = t(["학습\n(활성값 제외)", "추론\nbf16", "추론\nint4", "KV 캐시\n(배치 8, 4,096토큰)"],
             ["training\n(no activations)", "inference\nbf16", "inference\nint4", "KV cache\n(batch 8, 4,096 tokens)"])
    vals = [112.0, 14.0, 3.5, 17.2]
    bars = ax.bar(range(4), vals, color=[nf.INDIGO, nf.BLUE, nf.BLUE, nf.AMBER], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v} GB", ha="center", fontsize=10.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 128)
    nf.style(ax, None, t("7B 모델의 메모리 (GB)", "memory for a 7B model (GB)"))


# ---------------------------------------------------------------- section 6

@nf.figure("coarse-ruler", size=(8.5, 3.7))
def coarse_ruler(ax, t):
    x0, x1 = 7, 93

    def px(v):
        return x0 + (v + 0.9) / 1.8 * (x1 - x0)
    nf.text(ax, 50, 41, t("같은 가중치 0.31을 두 자로 읽기", "reading the weight 0.31 with two rulers"), bold=True)
    # 8-bit ruler (every step of scale 0.90/127)
    nf.text(ax, 4, 31.5, "8-bit", ha="left", bold=True, fs=10, color=nf.BLUE)
    ax.plot([px(-0.9), px(0.9)], [28, 28], color=nf.BLUE, lw=1.5, zorder=2)
    for k in range(-127, 128):
        ax.plot([px(k * SCALE8)] * 2, [27, 29], color=nf.BLUE, lw=0.5, zorder=2)
    # 4-bit ruler
    nf.text(ax, 4, 16.5, "4-bit", ha="left", bold=True, fs=10)
    ax.plot([px(-0.9), px(0.9)], [13, 13], color=nf.AMBER, lw=1.5, zorder=2)
    for k in range(-7, 8):
        ax.plot([px(k * SCALE4)] * 2, [11, 15], color=nf.AMBER, lw=1.6, zorder=2)
    # the weight and its readings
    ax.plot([px(0.31)] * 2, [10, 31], color=nf.RED, lw=1.4, linestyle="--", zorder=3)
    nf.text(ax, px(0.31) + 2, 35, t("가중치 0.31", "weight 0.31"), color=nf.RED, ha="left", fs=10, bold=True)
    nf.text(ax, px(0.3118) + 1.5, 24.2, "0.3118", color=nf.BLUE, ha="left", fs=10)
    nf.text(ax, px(0.2571) - 1.5, 7.5, "0.2571", ha="right", fs=10)
    nf.note(ax, 50, 2, t("눈금이 촘촘하면 거의 그대로, 듬성하면 크게 반올림됩니다", "fine marks read it almost exactly; coarse marks round a lot"))


@nf.figure("bits-vs-error", size=(7, 3.5), kind="plot")
def bits_vs_error(ax, t):
    labs = ["32", "8", "4", "2"]
    vals = [0.0, 1.1, 21.6, 97.0]
    cols = [nf.GREEN, nf.GREEN, nf.AMBER, nf.RED]
    bars = ax.bar(labs, vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}%", ha="center", fontsize=10.5)
    ax.set_ylim(0, 112)
    nf.style(ax, t("비트 수", "bits per weight"), t("출력의 상대 오차 (%)", "relative error of the output (%)"))


# ---------------------------------------------------------------- section 7

@nf.figure("cost-chain", size=(8.5, 3.4))
def cost_chain(ax, t):
    nf.note(ax, 50, 37, t("가정: 400 TFLOP/s, 활용률 40%, 700 W, 시간당 2달러\n125M 파라미터, 토큰 25억 개",
                          "assumptions: 400 TFLOP/s, 40% utilisation, 700 W, $2 per hour\n125M parameters, 2.5B tokens"))
    s = [nf.box(ax, 12, 21, 20, 14, t("연산량\n6 × N × D", "work\n6 × N × D") + "\n1.875e18 FLOP", fc=nf.INDIGO_SOFT, fs=9.5),
         nf.box(ax, 36, 21, 20, 14, t("실제 속도", "real speed") + "\n1.6e14 FLOP/s", fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=9.5),
         nf.box(ax, 60, 21, 20, 14, t("시간", "time") + "\n11,719 s\n= 3.26 GPU-" + t("시간", "h"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)]
    nf.arrow(ax, s[0], s[1], "÷", fs=12, off=2.5)
    nf.arrow(ax, s[1], s[2], "=", fs=12, off=2.5)
    e = nf.box(ax, 88, 27, 20, 10, "2.3 kWh\n" + t("(× 0.7 kW)", "(× 0.7 kW)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=9.5)
    c = nf.box(ax, 88, 12, 20, 10, t("약 $6.51", "about $6.51") + "\n" + t("(× 시간당 $2)", "(× $2 per hour)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=9.5)
    nf.arrow(ax, s[2], e, color=nf.GREEN)
    nf.arrow(ax, s[2], c, color=nf.GREEN)
    nf.note(ax, 40, 4, t("가속기만 센 값이며, 실제 가격과 전력은 크게 다릅니다", "accelerator only; real prices and power differ a lot"))


@nf.figure("double-both", size=(8, 3.6))
def double_both(ax, t):
    nf.text(ax, 20, 40, "N × D", bold=True)
    nf.box(ax, 20, 22, 10, 10, "1", fc=nf.INDIGO_SOFT, bold=True, square=True)
    nf.text(ax, 20, 11, t("비용 1", "cost 1"), fs=10)
    nf.text(ax, 40, 22, "→", fs=16)
    nf.text(ax, 70, 40, t("2N × 2D (둘 다 두 배)", "2N × 2D (both doubled)"), bold=True)
    for i in range(2):
        for j in range(2):
            nf.box(ax, 62 + j * 10.5, 27 - i * 10.5, 10, 10, "1", fc=nf.INDIGO_SOFT, bold=True, square=True)
    nf.arrow(ax, (54, 11), (54, 33), both=True, color=nf.MUTED, lw=1.2, gap=0)
    nf.text(ax, 51, 22, "2N", fs=10, color=nf.MUTED)
    nf.arrow(ax, (56, 8), (78, 8), both=True, color=nf.MUTED, lw=1.2, gap=0)
    nf.text(ax, 67, 4, "2D", fs=10, color=nf.MUTED)
    nf.text(ax, 91, 22, t("비용\n4배", "cost\n× 4"), fs=11, color=nf.RED, bold=True)


@nf.figure("cost-scale", size=(7, 3.5), kind="plot")
def cost_scale(ax, t):
    labs = t(["125M\n토큰 25억 개", "7B\n토큰 2조 개"], ["125M\n2.5B tokens", "7B\n2T tokens"])
    vals = [6.51, 291666.67]
    bars = ax.bar(range(2), vals, color=[nf.BLUE, nf.AMBER], width=0.5)
    ax.set_yscale("log")
    ax.set_ylim(1, 3e6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.4, f"${v:,.2f}", ha="center", fontsize=10.5)
    ax.set_xticks(range(2))
    ax.set_xticklabels(labs, fontsize=10)
    nf.style(ax, None, t("가정 아래 비용 (달러, 로그 눈금)", "cost under the assumptions ($, log scale)"))


# ---------------------------------------------------------------- the story

@nf.figure("story-serial-share", size=(8, 3.6))
def story_serial_share(ax, t):
    s = 5.0
    nf.text(ax, 50, 41, t("나눌 수 없는 일 5퍼센트일 때 걸리는 시간 (처음 = 100)", "time with 5 percent that cannot be split (start = 100)"), bold=True, fs=10.5)
    rows = [(t("프로세서 1개", "1 processor"), 1), (t("4개", "4 processors"), 4), (t("16개", "16 processors"), 16),
            (t("아주 많이", "very many"), None)]
    k = 0.62
    for i, (lab, p) in enumerate(rows):
        y = 33 - i * 7.5
        par = (100 - s) / p if p else 0.0
        nf.text(ax, 15, y, lab, ha="right", fs=10)
        ax.add_patch(Rectangle((17, y - 3), s * k, 6, facecolor=nf.RED, edgecolor="none", zorder=2))
        if par:
            ax.add_patch(Rectangle((17 + s * k, y - 3), par * k, 6, facecolor=nf.INDIGO, edgecolor="none", zorder=2))
        nf.text(ax, 17 + (s + par) * k + 1.5, y, f"{s + par:.2f}".rstrip("0").rstrip("."), ha="left", fs=10)
    ax.add_patch(Rectangle((60, 2.5), 3, 3, facecolor=nf.RED, edgecolor="none"))
    nf.text(ax, 64, 4, t("나눌 수 없는 일", "cannot be split"), ha="left", fs=10)
    ax.add_patch(Rectangle((8, 2.5), 3, 3, facecolor=nf.INDIGO, edgecolor="none"))
    nf.text(ax, 12, 4, t("나눌 수 있는 일", "can be split"), ha="left", fs=10)
    nf.note(ax, 80, 14, t("100 ÷ 5 = 20배가\n한계", "100 ÷ 5 = 20 times\nis the limit"), color=nf.RED, fs=10)


nf.run(__file__)
