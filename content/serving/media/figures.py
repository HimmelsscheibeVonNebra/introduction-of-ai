# Concept pictures for the notes of "LLM inference and serving".
#   python3 content/serving/media/figures.py              draw every picture (Korean and English)
#   python3 content/serving/media/figures.py softmax-steps   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (sampling.out, kv_cache.out, quantization.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

SCORES = np.array([2.0, 1.0, 0.5])               # sampling.py: robot, lab, map after "the"
WORDS = ["robot", "lab", "map"]


def softmax(z, temperature=1.0):
    e = np.exp(np.asarray(z) / temperature)
    return e / e.sum()


# ---------------------------------------------------------------- section 0

@nf.figure("restaurant-kitchen", size=(8, 3.6))
def restaurant_kitchen(ax, t):
    book = nf.doc(ax, 9, 30, w=9, h=11, lines=4, color=nf.INDIGO)
    nf.text(ax, 9, 19.5, t("요리책", "cookbook"), bold=True, fs=10.5)
    nf.note(ax, 9, 15.5, t("= 학습된 모델", "= the trained model"))
    nf.text(ax, 9, 41, t("학습", "Training"), bold=True, fs=10.5, color=nf.INDIGO)
    kitchen = nf.box(ax, 42, 30, 24, 14, t("주방\n(GPU)", "kitchen\n(GPU)"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    store = nf.cylinder(ax, 42, 9.5, w=15, h=12, color=nf.BLUE, fc=nf.BLUE_SOFT, label=t("창고", "pantry"), fs=10)
    nf.note(ax, 56, 9.5, t("= 메모리", "= memory"), ha="left")
    nf.arrow(ax, book, kitchen, t("그대로 사용", "used as it is"), color=nf.INDIGO, off=2.6)
    nf.arrow(ax, kitchen, store, both=True, color=nf.BLUE)
    people = [nf.person(ax, x, 22, s=7, color=nf.GREEN) for x in (80, 88, 96)]
    nf.text(ax, 88, 17.5, t("손님 여럿 = 사용자", "many guests = users"), fs=10)
    nf.text(ax, 88, 41, t("서빙", "Serving"), bold=True, fs=10.5, color=nf.GREEN)
    nf.arrow(ax, (74, 33), (55, 33), t("주문(질문)", "orders (questions)"), color=nf.GREEN, off=2.6)
    nf.arrow(ax, (55, 27), (74, 27), t("요리(답)", "dishes (answers)"), color=nf.RED, off=-2.6)
    nf.note(ax, 66, 5, t("주방이 막히고 창고가 모자라면\n요리가 늦게 나옵니다", "a clogged kitchen or a small pantry\nmeans slow dishes"),
            fs=9.5, ha="left")


# ---------------------------------------------------------------- section 1

@nf.figure("softmax-steps", size=(8, 3.5))
def softmax_steps(ax, t):
    e = np.exp(SCORES)
    p = e / e.sum()
    nf.text(ax, 12, 38, t("점수", "score"), bold=True, fs=10.5)
    nf.text(ax, 40, 38, t("e의 점수 제곱", "e to the power of score"), bold=True, fs=10.5)
    nf.text(ax, 82, 38, t("확률", "probability"), bold=True, fs=10.5)
    ys = [29, 19, 9]
    for w, y, s, ee, pp in zip(WORDS, ys, SCORES, e, p):
        nf.text(ax, 2.5, y, w, ha="left", fs=10.5, bold=True)
        a = nf.box(ax, 16, y, 9, 7, f"{s:.1f}", fc=nf.WHITE, ec=nf.INDIGO)
        b = nf.box(ax, 40, y, 11, 7, f"{ee:.2f}", fc=nf.WHITE, ec=nf.INDIGO)
        nf.arrow(ax, a, b, color=nf.MUTED)
        width = pp * 24
        ax.add_patch(Rectangle((62, y - 3.5), width, 7, facecolor=nf.GREEN_SOFT, edgecolor=nf.GREEN, linewidth=1.4, zorder=2))
        nf.text(ax, 62 + width + 1.2, y, f"{ee:.2f} ÷ {e.sum():.2f} = {pp:.2f}", ha="left", fs=9.5)
        nf.arrow(ax, b, (61, y), color=nf.MUTED, gap=0.8)
    nf.text(ax, 40, 2.2, t(f"합 = {e.sum():.2f}", f"sum = {e.sum():.2f}"), bold=True, fs=10.5, color="#b26a00")
    nf.note(ax, 80, 2.2, t("확률을 모두 더하면 1.00", "the probabilities add up to 1.00"))


@nf.figure("temperature-bars", size=(8, 3.4), kind="plot")
def temperature_bars(ax, t):
    temps = [0.5, 1.0, 2.0]
    colours = [nf.RED, nf.INDIGO, nf.BLUE]
    width = 0.26
    for k, (T, c) in enumerate(zip(temps, colours)):
        p = softmax(SCORES, T)
        xs = np.arange(3) + (k - 1) * width
        ax.bar(xs, p, width=width * 0.92, color=c, label=f"T = {T}")
        for x, v in zip(xs, p):
            ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9.5, color=nf.INK)
    ax.set_xticks(range(3), WORDS)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, t("다음 단어 후보", "candidate next word"), t("확률", "probability"))
    ax.text(0.5, 0.97, t("낮은 온도: 1등이 뾰족하게 커집니다. 높은 온도: 모두 비슷해집니다",
                         "low temperature: the leader grows; high temperature: all look alike"),
            transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=nf.MUTED)

COUNTS = {"robot": 5, "lab": 3, "map": 3, "route": 2, "student": 2, "library": 2, "question": 1, "report": 1, "book": 1}


@nf.figure("cut-the-tail", size=(9, 3.9))
def cut_the_tail(ax, t):
    # top-k on the word counts after "the" (sampling.out)
    nf.text(ax, 25, 41.5, t("top-k (k = 3): 위 세 개만", "top-k (k = 3): top three"), bold=True, fs=10.5)
    unit = 3.0
    for i, (w, c) in enumerate(COUNTS.items()):
        y = 36 - i * 3.6
        keep = i < 3
        nf.text(ax, 13.5, y, w, ha="right", fs=9.5)
        ax.add_patch(Rectangle((15, y - 1.4), c * unit, 2.8, facecolor=nf.GREEN if keep else nf.GRAY_SOFT,
                               edgecolor=nf.GREEN if keep else nf.LINE, linewidth=1.2, zorder=2))
        nf.text(ax, 15 + c * unit + 1.2, y, str(c), ha="left", fs=9.5, color=nf.MUTED)
    ax.plot([2, 47], [36 - 2 * 3.6 - 1.8] * 2, color=nf.RED, lw=1.6, ls="--", zorder=3)
    nf.text(ax, 38, 36 - 5.5 * 3.6, t("긴 꼬리: 잘라 냄", "long tail: cut off"), fs=9.5, color=nf.RED)
    nf.note(ax, 25, 2.5, t("\"the\" 뒤에 나온 횟수", "times each word followed \"the\""))
    # top-p on the three-word example
    nf.text(ax, 74, 41.5, t("top-p: 합이 p에 닿을 때까지", "top-p: until sum reaches p"), bold=True, fs=10.5)
    p = softmax(SCORES)
    x0, w = 54, 40
    start = 0.0
    for word, v, keep in zip(WORDS, p, (True, True, False)):
        ax.add_patch(Rectangle((x0 + start * w, 26), v * w, 8, facecolor=nf.GREEN if keep else nf.GRAY_SOFT,
                               edgecolor=nf.GREEN if keep else nf.LINE, linewidth=1.3, zorder=2))
        nf.text(ax, x0 + (start + v / 2) * w - (1.8 if word == "lab" else 0), 30, f"{word}\n{v:.2f}", fs=9, color=nf.INK)
        start += v
    nf.arrow(ax, (x0, 22), (x0 + w, 22), head=True, color=nf.MUTED, lw=1.2)
    nf.note(ax, x0 + w / 2, 19, t("확률을 높은 순서로 쌓습니다", "stack probabilities from the highest"))
    xp = x0 + 0.8 * w
    ax.plot([xp, xp], [24.5, 36.5], color=nf.RED, lw=1.8, zorder=4)
    nf.text(ax, xp, 38.5, "p = 0.8", fs=10, color=nf.RED, bold=True)
    nf.text(ax, x0 + 0.43 * w, 12.5, t("0.63 + 0.23 = 0.86 \u2265 0.8\n여기까지 남기고 나머지는 자릅니다",
                                       "0.63 + 0.23 = 0.86 \u2265 0.8\nkeep these, cut the rest"), fs=9.5)
    nf.note(ax, 74, 2.5, t("T = 1의 세 후보 예 (p = 0.8은 예시 값)", "three candidates at T = 1 (p = 0.8 is an example)"))


@nf.figure("rules-diversity", size=(8, 3.4), kind="plot")
def rules_diversity(ax, t):
    rows = [(t("탐욕", "greedy"), 0.20, 1, nf.RED), ("T = 0.7", 0.80, 20, nf.INDIGO), ("T = 1.5", 0.95, 20, nf.AMBER),
            ("top-k, k = 3", 0.69, 20, nf.GREEN), ("top-p, p = 0.9", 0.80, 20, nf.GREEN)]
    ys = np.arange(len(rows))[::-1]
    remarks = ["  " + t("반복", "repeats"), "", "  " + t("말이 안 됨", "makes no sense"), "", ""]
    for y, (name, v, texts, c), remark in zip(ys, rows, remarks):
        ax.barh(y, v, height=0.6, color=c)
        ax.text(v + 0.02, y, f"{v:.2f}  ({texts}/20){remark}", va="center", fontsize=9.5)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 1.6)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    nf.style(ax, t("서로 다른 단어 쌍의 비율 (괄호: 20개 중 서로 다른 글)", "share of distinct word pairs (brackets: different texts out of 20)"))


# ---------------------------------------------------------------- section 2

@nf.figure("prefill-decode", size=(8, 3.9))
def prefill_decode(ax, t):
    nf.text(ax, 2, 45.5, t("1  prefill: 프롬프트를 한꺼번에 읽기", "1  prefill: read the whole prompt at once"), ha="left", bold=True, fs=10.5)
    toks = [nf.box(ax, 8 + 9 * i, 40, 7, 6, str(i + 1), fc=nf.WHITE, fs=10) for i in range(4)]
    for b in toks:
        ax.plot([b.x, b.x], [37, 32], color=nf.MUTED, lw=1.1, zorder=1)
    ax.plot([8, 35], [32, 32], color=nf.MUTED, lw=1.1, zorder=1)
    model = nf.box(ax, 58, 32, 24, 9, t("모델 (한 번에)", "model (one pass)"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.arrow(ax, (35, 32), model, color=nf.MUTED, gap=0.8)
    first = nf.box(ax, 90, 32, 15, 8, t("첫 토큰", "first\ntoken"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.arrow(ax, model, first, color=nf.GREEN)
    nf.note(ax, 50, 24.5, t("TTFT: 요청에서 첫 토큰까지 (prefill이 지배)", "TTFT: from the request to the first token (prefill dominates)"))
    nf.text(ax, 2, 19, t("2  decode: 답을 한 토큰씩 쓰기", "2  decode: write the answer one token at a time"), ha="left", bold=True, fs=10.5)
    seq = [nf.box(ax, 12 + 25 * i, 10, 15, 8, s, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=i == 0)
           for i, s in enumerate(t(["첫 토큰", "토큰 2", "토큰 3", "토큰 4"], ["first token", "token 2", "token 3", "token 4"]))]
    for a, b in zip(seq, seq[1:]):
        nf.arrow(ax, a, b, color=nf.INDIGO, lw=1.8)
    nf.note(ax, 25, 2.5, t("토큰 사이 지연시간: decode가 정함", "inter-token latency: set by decode"), fs=9.5)
    nf.note(ax, 75, 2.5, t("토큰마다 가중치 전체를 메모리에서 읽음", "every token reads all the weights from memory"), fs=9.5)


@nf.figure("memory-read-speed", size=(8, 3.4))
def memory_read_speed(ax, t):
    nf.text(ax, 2, 39, t("가정: 메모리에서 초당 100 GB를 읽는다", "Assumption: memory reads 100 GB per second"), ha="left", bold=True, fs=10.5)
    unit = 4.0
    for y, gb, name, secs, rate in [(26, 14, t("16비트", "16-bit"), 0.14, 7), (10, 3.5, t("4비트", "4-bit"), 0.035, 28)]:
        nf.text(ax, 2, y + 6.8, name, ha="left", bold=True, fs=10)
        nf.box(ax, 3 + gb * unit / 2, y, gb * unit, 8, f"{gb:g} GB", fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
        nf.text(ax, 64, y, f"{gb:g} ÷ 100 = {secs:g}{t('초', ' s')}", ha="left", fs=10.5)
        nf.text(ax, 64, y - 4.2, t(f"초당 약 {rate}개 토큰", f"about {rate} tokens a second"), ha="left", fs=10.5, bold=True, color=nf.GREEN)
    nf.note(ax, 78, 39, t("바이트가 줄면 속도가 빨라집니다", "fewer bytes, faster tokens"))


# ---------------------------------------------------------------- section 3

@nf.figure("cache-count", size=(8, 3.6))
def cache_count(ax, t):
    cell, gap = 3.6, 1.0

    def squares(x, y, n, colour, edge):
        for i in range(n):
            ax.add_patch(Rectangle((x + i * (cell + gap), y - cell / 2), cell, cell, facecolor=colour, edgecolor=edge,
                                   linewidth=1.2, zorder=2))

    labels = t(["프롬프트 읽기", "새 토큰 1", "새 토큰 2", "새 토큰 3"], ["read the prompt", "new token 1", "new token 2", "new token 3"])
    ys = [31, 23.5, 16, 8.5]
    nf.text(ax, 25, 41, t("캐시 없이", "Without a cache"), bold=True, fs=10.5, color=nf.RED)
    nf.text(ax, 78, 41, t("캐시가 있을 때", "With a cache"), bold=True, fs=10.5, color=nf.GREEN)
    for y, lab in zip(ys, labels):
        nf.text(ax, 2, y, lab, ha="left", fs=9.5)
    nf.text(ax, 20, ys[0], "—", fs=10, color=nf.MUTED)
    for y, n in zip(ys[1:], (4, 5, 6)):
        squares(19, y, n, nf.AMBER_SOFT, nf.AMBER)
        nf.text(ax, 19 + n * (cell + gap) + 0.5, y, str(n), ha="left", fs=10, bold=True)
    for y, lab in zip(ys, labels):
        nf.text(ax, 55, y, lab, ha="left", fs=9.5)
    squares(72, ys[0], 4, nf.INDIGO_SOFT, nf.INDIGO)
    nf.text(ax, 72 + 4 * (cell + gap) + 0.5, ys[0], "4", ha="left", fs=10, bold=True)
    for y in ys[1:]:
        squares(72, y, 1, nf.GREEN_SOFT, nf.GREEN)
        nf.text(ax, 72 + (cell + gap) + 0.5, y, "1", ha="left", fs=10, bold=True)
    nf.text(ax, 25, 2.2, t("합계 4 + 5 + 6 = 15", "total 4 + 5 + 6 = 15"), bold=True, fs=10.5)
    nf.text(ax, 78, 2.2, t("합계 4 + 1 + 1 + 1 = 7", "total 4 + 1 + 1 + 1 = 7"), bold=True, fs=10.5)
    nf.note(ax, 50, 36.5, t("한 칸 = 처리하는 위치 하나", "one square = one position to process"))


@nf.figure("cache-formula", size=(8, 3.3))
def cache_formula(ax, t):
    vals = ["2", "32", "4,000", "4,096", "2"]
    names = t(["키와 값\n두 가지", "층 수", "토큰 수", "너비", "숫자 하나의\n바이트 수"],
              ["keys and\nvalues", "layers", "tokens", "width", "bytes per\nnumber"])
    xs = [10, 29, 48, 69, 90]
    boxes = []
    for x, v, n in zip(xs, vals, names):
        boxes.append(nf.box(ax, x, 28, 13, 8, v, fc=nf.WHITE, bold=True, fs=11))
        nf.note(ax, x, 18.5, n, fs=9.5)
    for a, b in zip(xs, xs[1:]):
        nf.text(ax, (a + b) / 2 + 0.2, 28, "×", fs=14, color=nf.MUTED)
    res = nf.box(ax, 50, 6, 66, 8, t("= 2,097,152,000 바이트 ≈ 2.1 GB (시퀀스 하나, 4,000토큰)",
                                     "= 2,097,152,000 bytes ≈ 2.1 GB (one sequence, 4,000 tokens)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    nf.note(ax, 50, 36.5, t("32층, 너비 4,096, 16비트(숫자당 2바이트)인 예시 모델", "the example model: 32 layers, width 4,096, 16-bit (2 bytes per number)"))


@nf.figure("cache-growth", size=(7.5, 3.4), kind="plot")
def cache_growth(ax, t):
    ctx = ["4,000", "32,000", "128,000"]
    gb = [2.1, 16.8, 67.1]
    ax.bar(range(3), gb, width=0.55, color=nf.BLUE)
    for i, v in enumerate(gb):
        ax.text(i, v + 1.5, f"{v} GB", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(3), ctx)
    ax.set_ylim(0, 78)
    nf.style(ax, t("문맥 길이 (토큰)", "context length (tokens)"), t("시퀀스 하나의 KV 캐시 (GB)", "KV cache of one sequence (GB)"))
    ax.text(0.02, 0.95, t("사용자마다 따로 필요합니다", "needed separately for every user"), transform=ax.transAxes, va="top",
            fontsize=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- section 4

@nf.figure("quantize-steps", size=(8, 3.7))
def quantize_steps(ax, t):
    caps = t(["원래 가중치", "스케일로 나눔", "반올림 (저장)", "되돌린 값"], ["original weight", "divide by scale", "round (stored)", "restored"])
    xs = [12, 37, 62, 87]
    for x, c in zip(xs, caps):
        nf.note(ax, x, 43, c, fs=9.5)
    rows = [(33, ["−0.32", "−3.2", "−3", "−0.3"], t("오차 −0.02", "error −0.02")),
            (14, ["0.06", "0.6", "1", "0.1"], t("오차 −0.04 (가장 큼)", "error −0.04 (the largest)"))]
    arrow_labels = ["÷ 0.1", t("반올림", "round"), "× 0.1"]
    for y, vals, err in rows:
        bs = []
        for k, (x, v) in enumerate(zip(xs, vals)):
            stored = k == 2
            bs.append(nf.box(ax, x, y, 14, 8, v, fc=nf.GREEN_SOFT if stored else nf.WHITE, ec=nf.GREEN if stored else nf.INDIGO,
                             bold=stored, fs=11))
        for k, (a, b) in enumerate(zip(bs, bs[1:])):
            nf.arrow(ax, a, b, arrow_labels[k], color=nf.MUTED, off=2.4, fs=9.5, tc=nf.INK)
        nf.text(ax, 87, y - 6.2, err, fs=9.5, color=nf.RED)
    nf.note(ax, 30, 3, t("스케일 = 0.70 ÷ 7 = 0.1 (가장 큰 가중치를 7로 나눈 값)", "scale = 0.70 ÷ 7 = 0.1 (the largest weight divided by 7)"))


@nf.figure("weight-memory", size=(7.5, 3.3), kind="plot")
def weight_memory(ax, t):
    names = ["float32\n32" + t("비트", "-bit"), "bfloat16\n16" + t("비트", "-bit"), "int8\n8" + t("비트", "-bit"), "int4\n4" + t("비트", "-bit")]
    params = 7e9
    gb = [params * b / 8 / 1e9 for b in (32, 16, 8, 4)]
    ax.bar(range(4), gb, width=0.55, color=nf.BLUE)
    for i, v in enumerate(gb):
        ax.text(i, v + 0.8, f"{v:.1f} GB", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(4), names)
    ax.set_ylim(0, 33)
    nf.style(ax, t("저장 방식", "how the weights are stored"), t("70억 개 가중치의 메모리 (GB)", "memory of 7 billion weights (GB)"))
    ax.text(0.98, 0.95, t("매개변수 수 × 비트 수 ÷ 8", "parameters × bits ÷ 8"), transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=nf.MUTED)


@nf.figure("scale-unit", size=(9, 3.8), panels=("canvas", "plot"), widths=(1, 1.25))
def scale_unit(axes, t):
    ax, bx = axes
    H = nf.height(ax)
    big = {(1, 3): nf.RED_SOFT}
    nf.text(ax, 50, H - 5, t("행렬 단위: 스케일 하나", "per-tensor: one scale"), bold=True, fs=10)
    top = H - 12
    nf.grid(ax, 20, top, [[""] * 5 for _ in range(4)], cell=11, cell_h=6.5, colors=big)
    nf.text(ax, 20 + 3.5 * 11, top - 1.5 * 6.5, t("이상치", "outlier"), fs=9, color=nf.RED)
    nf.note(ax, 50, top - 4 * 6.5 - 4.5, t("이상치 하나가 모든 값의 눈금을 정합니다", "one outlier sets the scale for everything"), fs=9)
    y2 = top - 4 * 6.5 - 21
    nf.text(ax, 50, y2 + 7, t("채널 단위: 행마다 스케일", "per-channel: a scale per row"), bold=True, fs=10)
    c = nf.grid(ax, 20, y2, [[""] * 5 for _ in range(4)], cell=11, cell_h=6.5, colors=big)
    for i in range(4):
        nf.text(ax, 20 + 5 * 11 + 3, c[i][0][1], f"s{i + 1}", fs=9.5, color=nf.INDIGO, bold=True)
    nf.note(ax, 50, y2 - 4 * 6.5 - 4.5, t("이상치는 자기 행만 망가뜨립니다", "an outlier only spoils its own row"), fs=9)
    bits = ["int8", "int4", "int2"]
    per_tensor = [0.129, 0.858, 0.954]
    per_channel = [0.026, 0.352, 0.766]
    w = 0.36
    xs = np.arange(3)
    bx.bar(xs - w / 2, per_tensor, w * 0.92, color=nf.RED, label=t("행렬 단위", "per-tensor"))
    bx.bar(xs + w / 2, per_channel, w * 0.92, color=nf.GREEN, label=t("채널 단위", "per-channel"))
    for x, v in zip(xs - w / 2, per_tensor):
        bx.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    for x, v in zip(xs + w / 2, per_channel):
        bx.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    bx.set_xticks(xs, bits)
    bx.set_ylim(0, 1.12)
    bx.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2)
    nf.style(bx, t("저장하는 비트 수", "bits used"), t("가중치의 상대 오차", "relative error of the weights"))


@nf.figure("accuracy-vs-bits", size=(7.5, 3.3), kind="plot")
def accuracy_vs_bits(ax, t):
    names = ["float32", "int8", "int4", "int3", "int2"]
    acc = [0.972, 0.972, 0.970, 0.969, 0.717]
    cols = [nf.INDIGO, nf.GREEN, nf.GREEN, nf.GREEN, nf.RED]
    ax.bar(range(5), acc, width=0.55, color=cols)
    for i, v in enumerate(acc):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(5), names)
    ax.set_ylim(0, 1.12)
    nf.style(ax, t("가중치를 저장하는 방식 (채널 단위)", "how the weights are stored (per-channel)"), t("시험 정확도", "test accuracy"))
    ax.text(4, 0.3, t("2비트에서\n무너집니다", "collapses\nat 2 bits"), ha="center", va="center", fontsize=9.5, color=nf.WHITE,
            fontweight="bold")


# ---------------------------------------------------------------- section 5

@nf.figure("batching-gain", size=(8, 3.4))
def batching_gain(ax, t):
    nf.text(ax, 2, 39, t("가중치를 한 번 읽는 시간은 같습니다 (가정: 0.14초)", "Reading the weights once takes the same time (assumed: 0.14 s)"),
            ha="left", bold=True, fs=10)
    for y, n, rate in [(25, 1, "1 ÷ 0.14 ≈ 7"), (9, 8, "8 ÷ 0.14 ≈ 57")]:
        nf.text(ax, 2, y, t(f"사용자 {n}명", f"{n} user" + ("s" if n > 1 else "")), ha="left", fs=10, bold=True)
        wb = nf.box(ax, 29, y, 20, 10, t("가중치 읽기\n0.14초", "read the weights\n0.14 s"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
        for i in range(n):
            ax.add_patch(Rectangle((46 + i * 3.8, y - 1.6), 3.0, 3.2, facecolor=nf.GREEN, edgecolor="none", zorder=2))
        nf.arrow(ax, (39.5, y), (45, y), color=nf.MUTED, lw=1.3, gap=0)
        nf.text(ax, 78, y + 2.4, rate, ha="left", fs=10)
        nf.text(ax, 78, y - 2.6, t("토큰/초", "tokens a second"), ha="left", fs=10, bold=True, color=nf.GREEN)
    nf.note(ax, 55, 17.2, t("초록 칸 = 한 단계에 만들어 낸 토큰 하나", "green square = one token made in this step"), fs=9)


@nf.figure("continuous-batching", size=(8, 3.8))
def continuous_batching(ax, t):
    u, hgt = 6.0, 6.0
    ys = [30, 22.5, 15]

    def block(x0, y, start, length, label, fc, ec, dashed=False):
        nf.box(ax, x0 + (start + length / 2) * u, y, length * u - 0.8, hgt, label, fc=fc, ec=ec, dashed=dashed, fs=10, bold=True)

    for x0, title, mode in [(6, t("배치가 끝나길 기다림", "wait for the whole batch"), "static"),
                            (57, t("빈자리에 새 요청을 바로", "refill free slots at once"), "continuous")]:
        nf.text(ax, x0 + 18, 41, title, bold=True, fs=10.5)
        block(x0, ys[0], 0, 6, "A", nf.BLUE_SOFT, nf.BLUE)
        block(x0, ys[1], 0, 3, "B", nf.BLUE_SOFT, nf.BLUE)
        block(x0, ys[2], 0, 4, "C", nf.BLUE_SOFT, nf.BLUE)
        if mode == "static":
            block(x0, ys[1], 3, 3, t("놀음", "idle"), nf.GRAY_SOFT, nf.LINE, dashed=True)
            block(x0, ys[2], 4, 2, t("놀음", "idle"), nf.GRAY_SOFT, nf.LINE, dashed=True)
        else:
            block(x0, ys[1], 3, 3, "D", nf.AMBER_SOFT, nf.AMBER)
            block(x0, ys[2], 4, 2, "E", nf.AMBER_SOFT, nf.AMBER)
        nf.arrow(ax, (x0, 8), (x0 + 6 * u, 8), t("시간 (단계)", "time (steps)"), color=nf.MUTED, lw=1.2, off=-2.4, fs=9, gap=0)
    nf.note(ax, 50, 2, t("A–E는 요청 하나하나, 한 칸은 한 단계입니다", "A–E are single requests, one square is one step"))


@nf.figure("goodput-bars", size=(7.5, 3.4), kind="plot")
def goodput_bars(ax, t):
    servers = ["A", "B"]
    through = np.array([1000, 700])
    share = np.array([0.4, 0.9])
    good = through * share
    ax.bar(range(2), through, width=0.5, color=nf.INDIGO_SOFT, edgecolor=nf.INDIGO, label=t("처리량", "throughput"))
    ax.bar(range(2), good, width=0.5, color=nf.GREEN, label=t("굿풋", "goodput"))
    for i in range(2):
        ax.text(i, through[i] + 25, f"{through[i]:,}", ha="center", fontsize=10.5)
        ax.text(i, good[i] / 2, f"{through[i]:,} × {share[i]:g}\n= {good[i]:.0f}", ha="center", va="center", fontsize=10,
                color=nf.WHITE, fontweight="bold")
    ax.set_xticks(range(2), [t(f"서버 {s}\n목표를 지킨 요청 {int(sh * 100)}%", f"server {s}\n{int(sh * 100)}% of requests met the target")
                             for s, sh in zip(servers, share)])
    ax.set_ylim(0, 1200)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("초당 토큰 수", "tokens per second"))


# ---------------------------------------------------------------- story

@nf.figure("story-exchange-dilemma", size=(8, 4.5))
def story_exchange_dilemma(ax, t):
    H = nf.height(ax)
    xs = [13, 38, 63, 88]
    years = ["1908", "1909", "1917 · 1920", t("오늘날", "today")]
    descs = t(["코펜하겐 전화회사에서\n일하기 시작", "논문: 무작위로 걸려 오는\n통화 횟수는 푸아송 분포", "논문: 끊기는 비율과\n기다리는 시간의 공식", "통화량의 단위\n\"얼랑\"에 이름이 남음"],
              ["starts work at the\nCopenhagen telephone\ncompany", "paper: random call\narrivals follow a\nPoisson distribution", "papers: formulas for the\nshare of dropped calls\nand the waiting time", "his name lives on in\nthe unit of telephone\ntraffic, the erlang"])
    y = H - 12
    ax.plot([xs[0], xs[-1]], [y, y], color=nf.LINE, lw=2.5, zorder=1)
    for x, yr, d in zip(xs, years, descs):
        nf.node(ax, x, y, r=1.8, fc=nf.GREEN if yr == years[-1] else nf.INDIGO)
        nf.text(ax, x, y + 5.5, yr, bold=True, fs=10.5)
        nf.text(ax, x, y - 8, d, fs=9.5)
    # the exchange's problem: too few or too many lines
    base = 26
    ax.plot([2, 98], [base + 4, base + 4], color=nf.LINE, lw=1, ls="--")
    nf.text(ax, 25, base - 0.5, t("회선이 너무 적으면", "too few lines"), bold=True, fs=10.5, color=nf.RED)
    nf.text(ax, 75, base - 0.5, t("회선이 너무 많으면", "too many lines"), bold=True, fs=10.5, color="#b26a00")
    for x in (19, 31):
        nf.box(ax, x, base - 8, 8, 5, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    for x in (8, 15, 22, 29, 36):
        nf.person(ax, x, base - 20, s=6, color=nf.INDIGO)
    nf.note(ax, 42, base - 17, t("기다리는 사람들", "people waiting"), ha="left")
    for i in range(6):
        busy = i < 2
        nf.box(ax, 57 + 7.5 * i, base - 8, 6, 5, "", fc=nf.AMBER_SOFT if busy else nf.GRAY_SOFT, ec=nf.AMBER if busy else nf.LINE, dashed=not busy)
    nf.note(ax, 75, base - 16, t("노는 비싼 회선", "idle, expensive lines"))


nf.run(__file__)
