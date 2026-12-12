# Concept pictures for the notes of "Attention".
#   python3 content/attention/media/figures.py              draw every picture (Korean and English)
#   python3 content/attention/media/figures.py bun-mix      draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (attention_by_hand.out, attention_numpy.out) or are computed here.
# Colours: query = INDIGO, key = BLUE, value = GREEN, attention weight / thing in focus = AMBER, warning = RED.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the shop example of attention_by_hand.py
KEYS = ["apple", "bread", "milk"]
FEATURES = np.array([[0.0, 1.0], [1.0, 0.2], [0.0, 0.3]])     # [baked, sweet]
PRICES = np.array([3.0, 5.0, 2.0])
QUERY = np.array([1.0, 0.6])                                   # "bun"
SCORES = FEATURES @ QUERY                                      # 0.60, 1.12, 0.18
EXPS = np.exp(SCORES)
WEIGHTS = EXPS / EXPS.sum()                                    # 0.299, 0.504, 0.197


def softmax(v):
    e = np.exp(np.asarray(v, dtype=float))
    return e / e.sum()


def bar(ax, x, y, w, h, color, ec="none"):
    """A horizontal bar whose left end is x and whose middle is y."""
    ax.add_patch(Rectangle((x, y - h / 2), w, h, facecolor=color, edgecolor=ec, linewidth=1, zorder=2))


def vbar(ax, x, y, w, h, color):
    """A vertical bar standing on y, centred on x."""
    if h > 0:
        ax.add_patch(Rectangle((x - w / 2, y), w, h, facecolor=color, edgecolor="none", zorder=2))


# ---------------------------------------------------------------- section 0

@nf.figure("look-back", size=(8, 2.9))
def look_back(ax, t):
    q = nf.box(ax, 15, 21, 24, 11, t("질문:\n누가 먹이를 줬나?", "Question:\nwho fed the cat?"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    nf.text(ax, 63, 30.5, t("긴 글", "a long text"), bold=True)
    widths = [28, 25, 30, 23, 27, 20]
    focus = 2
    for i, w in enumerate(widths):
        y = 25 - i * 3.8
        hot = i == focus
        bar(ax, 46, y, w, 2.3, nf.AMBER if hot else nf.LINE)
    target = (46, 25 - focus * 3.8)
    nf.arrow(ax, q, (44.2, target[1]), color=nf.AMBER, lw=2.4)
    for i in (0, 1, 3, 4, 5):
        nf.arrow(ax, q, (44.2, 25 - i * 3.8), color=nf.LINE, lw=0.9, head=False, dashed=True)
    nf.note(ax, 15, 6, t("필요한 곳을 다시 읽습니다", "look back at the part that matters"))
    nf.note(ax, 63, 2.8, t("진한 줄: 큰 가중치, 나머지: 작은 가중치", "dark line: big weight, the rest: small weights"))
    nf.text(ax, 90, 18, t("어텐션 = 필요한 곳에\n큰 가중치", "attention =\nbig weight where\nit is needed"), fs=10.5, color="#b26a00", bold=True)


# ---------------------------------------------------------------- section 1

@nf.figure("bottleneck", size=(8.5, 3.9))
def bottleneck(ax, t):
    nf.text(ax, 12, 40, t("입력 글", "input text"), bold=True, fs=10.5)
    nf.text(ax, 54, 40, t("크기가 정해진 벡터", "fixed-size vector"), bold=True, fs=10.5)
    nf.text(ax, 90, 40, t("출력 글", "output text"), bold=True, fs=10.5)
    for y, n, label in [(30, 3, t("세 단어", "3 words")), (11, 20, t("오십 단어", "50 words"))]:
        w, gap = (3.2, 1.0) if n == 3 else (0.8, 0.25)
        for k in range(n):
            ax.add_patch(Rectangle((3 + k * (w + gap), y - 2.2), w, 4.4, facecolor=nf.WHITE, edgecolor=nf.INDIGO,
                                   linewidth=1.1, zorder=2))
        end = 3 + n * (w + gap)
        nf.note(ax, (3 + end) / 2, y - 7, label)
        enc = nf.box(ax, 34, y, 10, 7, t("인코더", "encoder"), fs=9.5)
        vec = nf.box(ax, 54, y, 12, 9, t("숫자 100개", "100 numbers"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
        dec = nf.box(ax, 73, y, 10, 7, t("디코더", "decoder"), fs=9.5)
        nf.arrow(ax, enc, vec, color=nf.MUTED)
        nf.arrow(ax, vec, dec, color=nf.MUTED)
        nf.arrow(ax, (end + 1.5, y), enc, color=nf.MUTED, gap=0.3)
        nf.arrow(ax, dec, (83, y), color=nf.MUTED)
        nf.text(ax, 91, y, "···", fs=14, color=nf.MUTED)
    nf.text(ax, 54, 21, t("같은 크기", "same size"), fs=10, color=nf.RED, bold=True)
    nf.arrow(ax, (54, 23), (54, 25.2), color=nf.RED, lw=1.2, head=False, gap=0)
    nf.arrow(ax, (54, 19), (54, 16.2), color=nf.RED, lw=1.2, head=False, gap=0)
    nf.note(ax, 50, 2.2, t("긴 글일수록 한 벡터에 담기 어려워 앞부분이 빠져나갑니다", "the longer the text, the more of its beginning is lost"))


@nf.figure("translate-weights", size=(8, 3.2))
def translate_weights(ax, t):
    src = t(["나는", "고양이를", "좋아해"], ["I", "cat(s)", "like"])
    pct = [10, 80, 10]
    xs = [20, 50, 80]
    nf.note(ax, 50, 33.5, t("원문 (한국어)", "source sentence, glossed"))
    s = [nf.box(ax, x, 27, 20, 7, w, fc=nf.AMBER_SOFT if p == 80 else nf.WHITE, ec=nf.AMBER if p == 80 else nf.INDIGO,
                bold=p == 80) for x, w, p in zip(xs, src, pct)]
    tgt = nf.box(ax, 50, 6, 16, 8, "cats", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=12)
    for sh, p in zip(s, pct):
        nf.arrow(ax, sh, tgt, f"{p}%", color=nf.AMBER if p == 80 else nf.LINE, lw=0.8 + p / 12,
                 tc=nf.INK, fs=10.5, off=3.3 if sh.x != 50 else 3.0, gap=0.8)
    nf.note(ax, 82, 6, t("디코더가 \"cats\"를\n쓸 차례", "the decoder is about\nto write \"cats\""), ha="center")
    nf.note(ax, 18, 6, t("가중치 값은 설명을 위해\n지어낸 값", "weights are made up\nfor illustration"))


# ---------------------------------------------------------------- section 2

@nf.figure("hard-lookup", size=(8, 3.4))
def hard_lookup(ax, t):
    nf.text(ax, 20, 32.5, t("가격표 (딕셔너리)", "price list (dictionary)"), bold=True, fs=10.5)
    nf.grid(ax, 6, 27, [["apple", "3.0"], ["bread", "5.0"], ["milk", "2.0"]], cell=14, cell_h=6.5, fs=10.5,
            colors={(1, 0): nf.AMBER_SOFT, (1, 1): nf.AMBER_SOFT},
            cols=[t("키", "key"), t("값", "value")])
    q1 = nf.box(ax, 52, 21.5, 14, 7, '"bread"', fc=nf.WHITE, ec=nf.INDIGO)
    r1 = nf.box(ax, 86, 21.5, 20, 7, "5.0", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, q1, r1, t("정확히 일치", "exact match"), color=nf.GREEN, off=2.6)
    q2 = nf.box(ax, 52, 8, 14, 7, '"bun"', fc=nf.WHITE, ec=nf.INDIGO)
    r2 = nf.box(ax, 86, 8, 20, 7, "False", fc=nf.RED_SOFT, ec=nf.RED, bold=True)
    nf.arrow(ax, q2, r2, t("같은 키가 없음", "no such key"), color=nf.RED, off=2.6)
    nf.note(ax, 69, 30, t("딱딱한 조회: 맞거나 아예 없거나", "hard lookup: a match, or nothing"))


@nf.figure("feature-map", size=(7, 3.8), kind="plot")
def feature_map(ax, t):
    pts = {"apple": (0.0, 1.0), "bread": (1.0, 0.2), "milk": (0.0, 0.3)}
    for k, (x, y) in pts.items():
        ax.scatter([x], [y], s=110, color=nf.BLUE, zorder=3)
        ax.annotate(k, (x, y), xytext=(10, 6) if k != "milk" else (10, -14), textcoords="offset points", fontsize=11, color=nf.INK)
    ax.scatter([1.0], [0.6], s=150, color=nf.AMBER, zorder=4, marker="D")
    ax.annotate(t('질의 "bun"', 'query "bun"'), (1.0, 0.6), xytext=(-12, 14), textcoords="offset points", fontsize=11,
                color="#b26a00", ha="right", fontweight="bold")
    ax.set_xlim(-0.2, 1.3)
    ax.set_ylim(-0.1, 1.2)
    nf.style(ax, t("구웠나? (특징 1)", "baked? (feature 1)"), t("달콤한가? (특징 2)", "sweet? (feature 2)"))


@nf.figure("bun-softmax", size=(8.5, 3.5))
def bun_softmax(ax, t):
    heads = [(10, t("키", "key")), (28, t("점수", "score")), (47, "exp(" + t("점수", "score") + ")"), (84, t("가중치 = exp ÷ 합계", "weight = exp ÷ sum"))]
    for x, s in heads:
        nf.text(ax, x, 36, s, bold=True, fs=10)
    for i, k in enumerate(KEYS):
        y = 28 - i * 9
        hot = i == 1
        nf.box(ax, 10, y, 13, 6, k, fc=nf.BLUE_SOFT, ec=nf.BLUE, bold=hot)
        nf.text(ax, 28, y, f"{SCORES[i]:.2f}", bold=hot)
        nf.text(ax, 47, y, f"{EXPS[i]:.3f}", bold=hot)
        nf.arrow(ax, (33, y), (41, y), color=nf.MUTED, gap=0)
        nf.arrow(ax, (53, y), (60, y), color=nf.MUTED, gap=0)
        bar(ax, 62, y, 40 * WEIGHTS[i], 5, nf.AMBER if hot else nf.AMBER_SOFT, ec=nf.AMBER)
        nf.text(ax, 62 + 40 * WEIGHTS[i] + 1.5, y, f"{WEIGHTS[i]:.3f}", ha="left", bold=hot, fs=10.5)
    nf.note(ax, 50, 3.6, t(f"exp 합계 {EXPS.sum():.3f} → 가중치 세 개를 더하면 1", f"exp total {EXPS.sum():.3f} → the three weights add up to 1"))


@nf.figure("bun-mix", size=(8.5, 3.3))
def bun_mix(ax, t):
    nf.text(ax, 12, 32, t("가중치", "weight"), bold=True, fs=10)
    nf.text(ax, 40, 32, t("값 (가격)", "value (price)"), bold=True, fs=10)
    nf.text(ax, 66, 32, t("섞인 몫", "share"), bold=True, fs=10)
    shares = np.round(WEIGHTS, 3) * PRICES
    for i, k in enumerate(KEYS):
        y = 25 - i * 8
        hot = i == 1
        nf.box(ax, 12, y, 14, 5.6, f"{k}  {WEIGHTS[i]:.3f}", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10, bold=hot)
        nf.text(ax, 26, y, "×", fs=13, color=nf.MUTED)
        nf.box(ax, 40, y, 10, 5.6, f"{PRICES[i]:.1f}", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=hot)
        nf.text(ax, 51.5, y, "=", fs=13, color=nf.MUTED)
        nf.text(ax, 66, y, f"{shares[i]:.3f}", bold=hot)
        nf.arrow(ax, (72, y), (84, 17), color=nf.MUTED, lw=1, gap=0)
    nf.text(ax, 66, 1.8, "0.897 + 2.520 + 0.394", fs=10, color=nf.MUTED)
    nf.box(ax, 91, 17, 14, 9, f"{shares.sum():.2f}", fc=nf.GREEN, ec=nf.GREEN, tc=nf.WHITE, bold=True, fs=14)
    nf.note(ax, 91, 9.5, t("bun의 값", "price of a bun"))
    nf.note(ax, 26, 1.8, t("값을 가중치만큼 섞습니다", "mix the values by weight"))


# ---------------------------------------------------------------- section 3

WORDS = ["Mina", "fed", "the", "cat", "because", "it", "was", "hungry"]
IT_ROW = [0.02, 0.02, 0.02, 0.89, 0.02, 0.02, 0.02, 0.02]                      # the row of "it" in attention_by_hand.out
FEATS = lambda t: t(["사람", "동물", "행동", "대명사", "꾸미는 말", "작은 단어"],
                    ["person", "animal", "action", "pronoun", "modifier", "small word"])


@nf.figure("qkv-roles", size=(8, 3.6))
def qkv_roles(ax, t):
    w = nf.box(ax, 11, 22, 14, 10, "it", fc=nf.WHITE, ec=nf.INK, bold=True, fs=13)
    nf.note(ax, 11, 13.5, t("문장 속 단어 하나", "one word of the sentence"))
    rows = [(35, nf.INDIGO_SOFT, nf.INDIGO, t("질의 Q", "query Q"), t("\"나는 동물을 찾는다\"", "\"I am looking for an animal\""), "× W_q"),
            (22, nf.BLUE_SOFT, nf.BLUE, t("키 K", "key K"), t("\"나는 대명사다\"", "\"I am a pronoun\""), t("그대로", "as is")),
            (9, nf.GREEN_SOFT, nf.GREEN, t("값 V", "value V"), t("\"내가 넘겨줄 내용\"", "\"what I hand over\""), t("그대로", "as is"))]
    for y, fc, ec, name, what, op in rows:
        b = nf.box(ax, 66, y, 56, 9, "", fc=fc, ec=ec)
        nf.text(ax, 46, y, name, bold=True, fs=11, ha="left")
        nf.text(ax, 61, y, what, fs=10.5, ha="left")
        nf.arrow(ax, w, (37.5, y), op, color=nf.MUTED, tc=nf.INK, fs=10, off=2.2, gap=0.8)
    nf.note(ax, 66, 1.6, t("질문표 · 명찰 · 알려 줄 내용", "question card · name tag · content to share"))


@nf.figure("who-looks-for", size=(7.5, 3.4))
def who_looks_for(ax, t):
    left = t(["대명사", "사람", "행동", "꾸미는 말", "작은 단어"], ["pronoun", "person", "action", "modifier", "small word"])
    right = t(["동물", "행동", "사람", "대명사", "찾는 게 없음"], ["animal", "action", "person", "pronoun", "nothing in particular"])
    nf.text(ax, 20, 42, t("이런 단어는", "this kind of word"), bold=True, fs=10.5)
    nf.text(ax, 80, 42, t("이런 단어를 찾습니다", "looks for"), bold=True, fs=10.5)
    for i, (a, b) in enumerate(zip(left, right)):
        y = 35 - i * 6.6
        l = nf.box(ax, 20, y, 24, 5.4, a, fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
        r = nf.box(ax, 80, y, 30, 5.4, b, fc=nf.GRAY_SOFT if i == 4 else nf.BLUE_SOFT, ec=nf.LINE if i == 4 else nf.BLUE)
        nf.arrow(ax, l, r, color=nf.LINE if i == 4 else nf.INDIGO, dashed=i == 4, lw=1.8)
    nf.note(ax, 50, 2.2, t("손으로 쓴 W_q의 규칙입니다. 실제 모델에서는 학습이 정합니다", "the hand-written rules of W_q; in a real model, training decides them"))


@nf.figure("it-row", size=(8, 3.3))
def it_row(ax, t):
    nf.text(ax, 50, 38.3, t("질문하는 단어 \"it\"가 각 단어에 보내는 주목(가중치)", "how much \"it\" attends to each word (weight)"), bold=True, fs=10.5)
    for i, (wd, v) in enumerate(zip(WORDS, IT_ROW)):
        x = 7 + i * 12.3
        hot = wd == "cat"
        vbar(ax, x, 8, 8, max(v, 0.012) * 23 / 0.89, nf.AMBER if hot else nf.GRAY_SOFT)
        nf.text(ax, x, 8 + max(v, 0.012) * 23 / 0.89 + 2.2, f"{v:.2f}", bold=hot, fs=10.5, color=nf.INK if hot else nf.MUTED)
        nf.text(ax, x, 4, wd, bold=hot or wd == "it", fs=10.5, color="#b26a00" if hot else nf.INK)
    nf.note(ax, 80, 28, t("합계 = 1\n(0.89 + 0.02 × 7)", "total = 1\n(0.89 + 0.02 × 7)"), ha="center")


@nf.figure("it-before-after", size=(8, 3.6))
def it_before_after(ax, t):
    before = [0, 0, 0, 1, 0, 0]
    after = [0.02, 0.89, 0.03, 0.02, 0.02, 0.03]
    cell = 12.5
    x0 = 20
    nf.text(ax, 8.5, 31, t("어텐션 전", "before"), bold=True, fs=10.5)
    nf.grid(ax, x0, 34.5, [[f"{v:g}" for v in before]], cell=cell, cell_h=7, cols=FEATS(t), fs=11,
            colors=lambda i, j, v: nf.INDIGO_SOFT if before[j] else None, bold={(0, 3)})
    nf.text(ax, 8.5, 12.5, t("어텐션 후", "after"), bold=True, fs=10.5)
    nf.grid(ax, x0, 16, [[f"{v:.2f}" for v in after]], cell=cell, cell_h=7, fs=11,
            colors=lambda i, j, v: nf.AMBER if after[j] > 0.5 else None, bold={(0, 1)})
    nf.arrow(ax, (x0 + 1.5 * cell, 27), (x0 + 1.5 * cell, 20.5), color=nf.AMBER, lw=2, gap=0)
    nf.text(ax, x0 + 1.5 * cell + 3, 23.7, t("cat의 정보가 섞여 들어옴", "information of cat mixed in"), fs=10, ha="left")
    nf.note(ax, 57, 3.5, t("\"it\"의 벡터: 이제 \"동물\" 칸이 가장 큽니다", "the vector of \"it\": now the \"animal\" cell is the largest"))


# ---------------------------------------------------------------- section 4

@nf.figure("softmax-scale", size=(8, 3.4))
def softmax_scale(ax, t):
    for x0, scale in [(8, 1), (58, 10)]:
        sc = [int(v) * scale for v in (1, 2, 3)]
        w = softmax(sc)
        nf.text(ax, x0 + 15, 38, t(f"점수 {list(sc)}", f"scores {list(sc)}"), bold=True, fs=10.5)
        for i, v in enumerate(w):
            x = x0 + 5 + i * 10
            vbar(ax, x, 8, 7, max(v, 0.01) * 24, nf.AMBER if v > 0.5 else nf.AMBER_SOFT)
            nf.text(ax, x, 8 + max(v, 0.01) * 24 + 2.2, f"{round(v, 3):g}", fs=10.5, bold=v > 0.5)
            nf.text(ax, x, 4, str(sc[i]), fs=10, color=nf.MUTED)
    nf.arrow(ax, (45, 24), (54, 24), t("점수 ×10", "scores ×10"), color=nf.RED, lw=2, tc=nf.RED, fs=10.5, off=3, gap=0)


@nf.figure("dk-spread", size=(7.5, 3.8), kind="plot")
def dk_spread(ax, t):
    dks = ["4", "64", "1024"]
    before = [2.0, 8.3, 30.8]
    after = [1.00, 1.03, 0.96]
    x = np.arange(3)
    b1 = ax.bar(x - 0.19, before, 0.36, color=nf.RED, label=t("그대로", "raw"), zorder=3)
    b2 = ax.bar(x + 0.19, after, 0.36, color=nf.GREEN, label=t("√d_k로 나눈 뒤", "divided by √d_k"), zorder=3)
    for bars, vals, fmt in [(b1, before, "{:.1f}"), (b2, after, "{:.2f}")]:
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.6, fmt.format(v), ha="center", fontsize=10, color=nf.INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"d_k = {d}" for d in dks])
    ax.set_ylim(0, 36)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    nf.style(ax, None, t("점수의 퍼짐 (표준편차)", "spread of the scores (std. dev.)"))


@nf.figure("formula-flow", size=(9, 3.0))
def formula_flow(ax, t):
    spec = [(12, nf.INDIGO_SOFT, nf.INDIGO, "Q @ K.T", t("점수표", "score table"), "(7 × 7)"),
            (37, nf.AMBER_SOFT, nf.AMBER, "÷ √d_k", t("크기 맞추기", "rescale"), "(7 × 7)"),
            (62, nf.AMBER_SOFT, nf.AMBER, "softmax", t("행마다 합이 1", "each row sums to 1"), "(7 × 7)"),
            (87, nf.GREEN_SOFT, nf.GREEN, "× V", t("값을 섞기", "mix the values"), "(7 × 8)")]
    prev = None
    for x, fc, ec, a, b, c in spec:
        box = nf.box(ax, x, 16, 21, 17, "", fc=fc, ec=ec)
        nf.text(ax, x, 21.5, a, bold=True, fs=12)
        nf.text(ax, x, 15.5, b, fs=10)
        nf.text(ax, x, 10, c, fs=10, color=nf.MUTED)
        if prev:
            nf.arrow(ax, prev, box, color=nf.MUTED, lw=1.8, gap=0.4)
        prev = box
    nf.note(ax, 50, 2.5, "Attention(Q, K, V) = softmax( Q @ K.T / √d_k ) @ V", fs=10.5)
    nf.note(ax, 50, 31, t("토큰 7개, 질의·키·값은 각각 (7 × 8)인 예제 attention_numpy.py", "attention_numpy.py: 7 tokens, query, key and value are each (7 × 8)"), fs=10)


@nf.figure("cost-grid", size=(8, 3.5))
def cost_grid(ax, t):
    for x0, n in [(6, 3), (50, 6)]:
        cell = 5.0
        nf.grid(ax, x0, 38, [[""] * n for _ in range(n)], cell=cell, fc=nf.AMBER_SOFT, ec=nf.AMBER,
                cols=[f"{i + 1}" for i in range(n)], rows=[f"{i + 1}" for i in range(n)], fs=9)
        nf.text(ax, x0 + n * cell / 2, 3.5, t(f"토큰 {n}개 → 점수 {n * n}칸", f"{n} tokens → {n * n} scores"),
                bold=True, fs=10.5)
    nf.arrow(ax, (27, 23), (45, 23), t("글 길이 ×2", "text length ×2"), color=nf.RED, lw=2, tc=nf.RED, fs=10.5, off=3, gap=0)
    nf.text(ax, 36, 16.5, t("점수표 ×4", "score table ×4"), color=nf.RED, bold=True, fs=10.5)
    nf.note(ax, 86, 23, "T × T", fs=12)


# ---------------------------------------------------------------- section 5

@nf.figure("multihead-split", size=(8.5, 3.9))
def multihead_split(ax, t):
    tok = nf.box(ax, 11, 19, 16, 11, t("토큰 하나\n숫자 16개", "one token\n16 numbers"), fc=nf.WHITE, ec=nf.INK, fs=10.5)
    heads = []
    for i in range(4):
        y = 35 - i * 9
        h = nf.box(ax, 41, y, 22, 6.4, t(f"헤드 {i}: 숫자 4개", f"head {i}: 4 numbers"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
        heads.append(h)
        nf.arrow(ax, tok, h, color=nf.MUTED, lw=1.2, gap=0.5)
    cat = nf.box(ax, 70, 19, 17, 11, t("이어 붙이기\n7 × 16", "concatenate\n7 × 16"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10.5)
    for h in heads:
        nf.arrow(ax, h, cat, color=nf.MUTED, lw=1.2, gap=0.5)
    out = nf.box(ax, 91, 19, 14, 11, t("W_O로\n섞기\n7 × 16", "mix with\nW_O\n7 × 16"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, cat, out, color=nf.MUTED, lw=1.8)
    nf.note(ax, 50, 2, t("헤드마다 7 × 4, 모두 (4, 7, 4) → 이어 붙여 (7, 16)", "7 × 4 per head, all together (4, 7, 4) → merged (7, 16)"), fs=10)


@nf.figure("ball-heads", size=(8.5, 3.8))
def ball_heads(ax, t):
    data = [[("picked", 0.45), ("the", 0.37)], [("up", 0.22), ("the", 0.20)],
            [("red", 0.70), ("picked", 0.14)], [("red", 0.44), ("picked", 0.24)]]
    nf.text(ax, 50, 42, t("\"ball\"이 헤드마다 가장 크게 주목하는 두 단어", "the two words \"ball\" attends to most, per head"),
            bold=True, fs=10.5)
    for i, items in enumerate(data):
        x0 = 3 + i * 24.5
        nf.text(ax, x0, 34, t(f"헤드 {i}", f"head {i}"), bold=True, fs=10.5, color=nf.BLUE, ha="left")
        for k, (wd, v) in enumerate(items):
            y = 27 - k * 11
            nf.text(ax, x0, y + 3.6, f"{wd}  {v:.2f}", ha="left", fs=10.5, bold=k == 0)
            bar(ax, x0, y - 0.8, v * 30, 3.2, nf.AMBER if k == 0 else nf.AMBER_SOFT, ec=nf.AMBER)
    nf.note(ax, 50, 2.8, t("학습하지 않은 무작위 헤드라서, 이 패턴에 뜻은 없습니다", "untrained random heads, so this pattern means nothing"), fs=10)


# ---------------------------------------------------------------- story (Cherry, 1953)

@nf.figure("story-ears", size=(8, 3.9))
def story_ears(ax, t):
    nf.person(ax, 50, 31, s=11)
    a = nf.box(ax, 15, 38, 24, 8, t("한쪽 귀: 글 1", "one ear: text 1"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    b = nf.box(ax, 85, 38, 24, 8, t("다른 쪽 귀: 글 2", "other ear: text 2"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10.5)
    nf.arrow(ax, a, (44, 38), color=nf.GREEN, lw=2.2, gap=0.5)
    nf.arrow(ax, b, (56, 38), color=nf.MUTED, lw=1.2, dashed=True, gap=0.5)
    nf.note(ax, 15, 31.5, t("이 글만 따라 말함", "repeated aloud"))
    nf.note(ax, 85, 31.5, t("무시함", "ignored"))
    nf.text(ax, 50, 22.5, t("무시한 쪽의 소리가 바뀌면 알아챘을까?", "did they notice a change on the ignored side?"), bold=True, fs=10.5)
    items = [(t("남자 → 여자 목소리", "man's → woman's voice"), True), (t("목소리 → 삑 소리", "voice → beep"), True),
             (t("영어 → 독일어", "English → German"), False)]
    for k, (label, yes) in enumerate(items):
        x = 17 + k * 33
        nf.box(ax, x, 10.5, 29, 9, label, fc=nf.GREEN_SOFT if yes else nf.RED_SOFT, ec=nf.GREEN if yes else nf.RED, fs=10)
        nf.text(ax, x, 3.2, t("알아챘다", "noticed") if yes else t("알아채지 못했다", "not noticed"),
                bold=True, fs=10.5, color=nf.GREEN if yes else nf.RED)


nf.run(__file__)
