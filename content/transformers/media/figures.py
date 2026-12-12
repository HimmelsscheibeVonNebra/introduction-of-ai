# Concept pictures for the notes of "Transformers and a tiny GPT".
#   python3 content/transformers/media/figures.py                 draw every picture (Korean and English)
#   python3 content/transformers/media/figures.py causal-mask     draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (positions_and_block.out, tiny_gpt.out) or are computed here.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# Colours with a fixed meaning in this chapter: attention = BLUE, MLP = GREEN, position information = AMBER,
# layer normalisation = grey, wrong / blocked = RED.
ATTN, ATTN_SOFT = nf.BLUE, nf.BLUE_SOFT
GRAYBOX = dict(fc=nf.GRAY_SOFT, ec=nf.MUTED)


def _sinusoid(pos, d=8):
    """The position vectors of section 1: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(...)."""
    pe = np.zeros(d)
    for i in range(d // 2):
        angle = pos / 10000 ** (2 * i / d)
        pe[2 * i], pe[2 * i + 1] = np.sin(angle), np.cos(angle)
    return pe


# ---------------------------------------------------------------- section 0

@nf.figure("stacked-blocks", size=(8, 5.0))
def stacked_blocks(ax, t):
    cx = 34
    embed = nf.box(ax, cx, 6, 38, 7, t("임베딩 계층 (글자 → 숫자)", "embedding layer (token → numbers)"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    blocks = []
    for y, label in [(17, t("트랜스포머 블록", "transformer block")), (27, t("트랜스포머 블록", "transformer block")),
                     (40, t("트랜스포머 블록", "transformer block"))]:
        blocks.append(nf.box(ax, cx, y, 38, 7.5, label, fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10.5, bold=True))
    nf.text(ax, cx, 33.2, "· · ·", fs=12, color=nf.MUTED, bold=True)
    top = nf.box(ax, cx, 51, 38, 7, t("선형 계층 (모든 토큰에 점수)", "linear layer (a score for every token)"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    nf.arrow(ax, embed, blocks[0], color=nf.MUTED)
    nf.arrow(ax, blocks[0], blocks[1], color=nf.MUTED)
    nf.arrow(ax, blocks[2], top, color=nf.MUTED)
    nf.text(ax, cx - 26.5, 28, t("같은\n블록을\n쌓음", "the\nsame\nblock,\nstacked"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 80, 58, t("이 구조 위에 만들어진 것", "built on this design"), bold=True, fs=10.5)
    items = t(["GPT", "Claude", "Gemini", "현대 기계 번역", "이미지 생성기", "단백질 구조 예측"],
              ["GPT", "Claude", "Gemini", "modern translation", "image generators", "protein-structure prediction"])
    for k, s in enumerate(items):
        nf.box(ax, 80, 50 - k * 8.4, 34, 6.2, s, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)


# ---------------------------------------------------------------- section 1

@nf.figure("bag-of-cards", size=(8, 3.6))
def bag_of_cards(ax, t):
    cols = [(14, "dog bites man", ["dog", "bites", "man"], 31), (14, "man bites dog", ["man", "bites", "dog"], 11)]
    res = {31: "[-0.014, 0.047,\n-0.13, -0.182]", 11: "[-0.014, 0.047,\n-0.13, -0.182]"}
    att = nf.box(ax, 58, 21, 14, 30, t("어텐션", "attention"), fc=ATTN_SOFT, ec=ATTN, bold=True)
    nf.text(ax, 20, 42.5, t("두 문장 (카드 세 장은 같음)", "two sentences (the same three cards)"), bold=True, fs=10)
    nf.text(ax, 58, 42.5, t("순서를 모릅니다", "no sense of order"), bold=True, fs=10)
    nf.text(ax, 86, 42.5, t("\"dog\"의 결과 (앞 4칸)", "result for \"dog\" (first 4)"), bold=True, fs=10)
    for x0, name, words, y in cols:
        last = None
        nf.text(ax, x0 - 5, y + 6.2, name, ha="left", fs=9.5, color=nf.MUTED)
        for k, w in enumerate(words):
            is_dog = w == "dog"
            last = nf.box(ax, x0 + k * 13, y, 11, 7, w, fc=nf.AMBER_SOFT if is_dog else nf.WHITE,
                          ec=nf.AMBER if is_dog else nf.INDIGO, bold=is_dog, fs=10.5)
        nf.arrow(ax, last, (51, y - (y - 21) * 0.35), color=nf.MUTED)
        out = nf.box(ax, 86, y, 22, 11, res[y], fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
        nf.arrow(ax, (65.4, y - (y - 21) * 0.35), out, color=nf.MUTED)
    nf.text(ax, 86, 22.6, "identical? True", fs=10.5, bold=True, color=nf.RED)
    nf.text(ax, 86, 19, t("(같은 숫자)", "(the same numbers)"), fs=9.5, color=nf.RED)


@nf.figure("position-waves", size=(7, 3.6), kind="plot")
def position_waves(ax, t):
    pos = np.arange(0, 41)
    for col, colour, ls, label in [(0, nf.INDIGO, "-", t("칸 0 (가장 빠름)", "column 0 (fastest)")),
                                   (2, nf.AMBER, "-", t("칸 2", "column 2")),
                                   (4, nf.GREEN, "--", t("칸 4 (더 느림)", "column 4 (slower)"))]:
        i = col // 2
        ax.plot(pos, np.sin(pos / 10000 ** (2 * i / 8)), color=colour, lw=2, linestyle=ls, label=label, marker="o", ms=3)
    ax.plot([0, 1, 2], [_sinusoid(p)[0] for p in (0, 1, 2)], "o", ms=9, mfc="none", mec=nf.RED, mew=1.8,
            label=t("자리 0, 1, 2 (표의 칸 0: 0.00, 0.84, 0.91)", "positions 0, 1, 2 (table, column 0: 0.00, 0.84, 0.91)"))
    ax.set_ylim(-1.15, 1.9)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    nf.style(ax, t("자리 번호 pos", "position number pos"), t("sin 값", "sin value"))


@nf.figure("add-position", size=(8, 3.6))
def add_position(ax, t):
    nf.text(ax, 25, 43, t("단어 벡터 + 위치 벡터", "word vector + position vector"), bold=True, fs=10)
    nf.text(ax, 57, 43, t("어텐션", "attention"), bold=True, fs=10)
    nf.text(ax, 84, 43, t("\"dog\"의 결과 (앞 4칸)", "result for \"dog\" (first 4)"), bold=True, fs=10)
    rows = [(0, 29, "dog bites man", [-0.461, -1.783, 0.189, -0.094]), (2, 11, "man bites dog", [-0.124, -1.417, 0.055, -0.227])]
    for pos, y, sentence, result in rows:
        nf.text(ax, 3, y + 8.6, t(f"{sentence}: dog는 {pos}번 자리", f"{sentence}: dog is at position {pos}"), ha="left", fs=9.5, color=nf.MUTED)
        dog = nf.box(ax, 9, y, 12, 6, "dog", fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE, bold=True, fs=10)
        nf.text(ax, 17.5, y, "+", fs=14, bold=True)
        pe = [f"{v:.2f}" for v in _sinusoid(pos)[:4]]
        nf.grid(ax, 20, y + 3, [pe], cell=6, cell_h=6, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
        nf.text(ax, 32, y - 5, t(f"{pos}번 자리의 위치 벡터", f"position {pos} vector"), fs=9, color="#b26a00")
        nf.arrow(ax, (45, y), (51, y), color=nf.MUTED)
        nf.box(ax, 57, y, 10, 6, "", fc=ATTN_SOFT, ec=ATTN)
        nf.arrow(ax, (63, y), (70, y), color=nf.MUTED)
        nf.grid(ax, 71, y + 3, [[str(v).replace("-", "−") for v in result]], cell=7, cell_h=6, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
        _ = dog
    nf.text(ax, 85, 20, "identical? False", fs=10.5, bold=True, color=nf.GREEN)
    nf.text(ax, 85, 16.6, t("(이제 다릅니다)", "(now different)"), fs=9.5, color=nf.GREEN)


# ---------------------------------------------------------------- section 2

@nf.figure("block-flow", size=(8.5, 4.0))
def block_flow(ax, t):
    y = 26
    x_in = nf.node(ax, 4.5, y, "x", r=3, fc=nf.INDIGO, fs=10)
    ln1 = nf.box(ax, 16, y, 12, 8, t("층\n정규화", "layer\nnorm"), fs=9.5, **GRAYBOX)
    att = nf.box(ax, 31, y, 14, 8, t("어텐션", "attention"), fc=ATTN_SOFT, ec=ATTN, bold=True, fs=10)
    plus1 = nf.node(ax, 44, y, "+", r=2.8, fc=nf.AMBER, tc=nf.INK, fs=12)
    ln2 = nf.box(ax, 56, y, 12, 8, t("층\n정규화", "layer\nnorm"), fs=9.5, **GRAYBOX)
    mlp = nf.box(ax, 71, y, 12, 8, "MLP", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10)
    plus2 = nf.node(ax, 83, y, "+", r=2.8, fc=nf.AMBER, tc=nf.INK, fs=12)
    out = nf.node(ax, 94, y, "x", r=3, fc=nf.INDIGO, fs=10)
    for a, b in [(x_in, ln1), (ln1, att), (att, plus1), (plus1, ln2), (ln2, mlp), (mlp, plus2), (plus2, out)]:
        nf.arrow(ax, a, b, color=nf.MUTED, gap=0.4)
    # the shortcuts (residual connections)
    for x0, x1 in [(9.5, 44), (49.5, 83)]:
        ax.plot([x0, x0, x1], [y, y + 10, y + 10], color=nf.AMBER, lw=2, zorder=1)
        nf.arrow(ax, (x1, y + 10), (x1, y + 3.7), color=nf.AMBER, lw=2, gap=0)
    nf.text(ax, 27, y + 14, t("잔차 연결: 입력이 지름길로 그대로 흘러가 더해집니다", "residual connection: the input takes a shortcut and is added back"),
            fs=9.5, color="#b26a00")
    nf.text(ax, 66, y + 14, t("잔차 연결", "residual connection"), fs=9.5, color="#b26a00")
    # the two lines of code
    for xc, n, code, what in [(27, 1, "x = x + MultiHeadAttention(LayerNorm(x))", t("토큰끼리 정보를 주고받는다", "tokens exchange information")),
                              (70, 2, "x = x + MLP(LayerNorm(x))", t("각 토큰을 따로 처리한다", "each token is processed on its own"))]:
        nf.badge(ax, xc - 19 if n == 1 else xc - 11, 11.5, n)
        nf.text(ax, xc + (1 if n == 1 else 3), 11.5, code, fs=9, color=nf.INK, ha="center")
        nf.note(ax, xc + (1 if n == 1 else 3), 5, what, fs=9.5)


@nf.figure("layer-norm-example", size=(8, 2.7))
def layer_norm_example(ax, t):
    steps = [(3, [2, 4, 6], t("토큰의 숫자", "the token's numbers")),
             (39, [-2, 0, 2], t("평균을 뺀 차이", "difference from the mean")),
             (76, [-1.22, 0.0, 1.22], t("정규화한 결과", "normalised result"))]
    cells = []
    for x0, vals, title in steps:
        nf.text(ax, x0 + 10.5, 31.5, title, bold=True, fs=10)
        txt = [("−" + str(abs(v)) if v < 0 else str(v)).replace(".0", "") if True else str(v) for v in vals]
        txt = [(f"{v:g}").replace("-", "−") for v in vals]
        cells.append(nf.grid(ax, x0, 26, [txt], cell=7, cell_h=7, fc=nf.WHITE, fs=11,
                             colors=(lambda i, j, v: nf.GREEN_SOFT) if x0 == 76 else None))
    nf.arrow(ax, (25, 22.5), (38, 22.5), color=nf.INDIGO, lw=2)
    nf.text(ax, 31.5, 27.5, t("평균 4를 뺀다", "subtract the mean 4"), fs=9.5, color=nf.INDIGO)
    nf.arrow(ax, (61, 22.5), (75, 22.5), color=nf.INDIGO, lw=2)
    nf.text(ax, 68, 27.5, t("1.63으로 나눈다", "divide by 1.63"), fs=9.5, color=nf.INDIGO)
    nf.note(ax, 13.5, 13, t("평균 = (2 + 4 + 6) ÷ 3 = 4", "mean = (2 + 4 + 6) ÷ 3 = 4"), fs=9.5)
    nf.note(ax, 50, 13, t("퍼짐 = √((4 + 0 + 4) ÷ 3) = √(8/3)", "spread = √((4 + 0 + 4) ÷ 3) = √(8/3)"), fs=9.5)
    nf.text(ax, 50, 8, "≈ 1.63", fs=10.5, color=nf.INDIGO)
    nf.text(ax, 86.5, 13, t("평균 0, 퍼짐 1", "mean 0, spread 1"), fs=10, bold=True, color=nf.GREEN)


@nf.figure("residual-add", size=(8, 3.5))
def residual_add(ax, t):
    data = [(t("입력 (dog)", "input (dog)"), ["0.35", "1.82", "0.33", "−0.3"], 38),
            (t("어텐션 결과", "attention result"), ["−0.78", "−1.1", "0.61", "−0.72"], 25),
            (t("합 (잔차 연결)", "sum (residual)"), ["−0.43", "0.72", "0.94", "−1.02"], 12)]
    for k, (label, vals, top) in enumerate(data):
        fill = {0: None, 1: None, 2: nf.GREEN_SOFT}[k]
        c = nf.grid(ax, 27, top, [vals], cell=9, cell_h=8, fs=11,
                    colors=lambda i, j, v, f=fill: nf.AMBER_SOFT if j == 0 else f)
        nf.text(ax, 25, top - 4, label, ha="right", fs=10)
    nf.text(ax, 45, 29, "+", fs=16, bold=True)
    nf.text(ax, 45, 16, "=", fs=16, bold=True)
    nf.box(ax, 82, 24, 28, 15, t("칸마다 더합니다\n0.35 + (−0.78) = −0.43", "add cell by cell\n0.35 + (−0.78) = −0.43"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.note(ax, 82, 10, t("입력을 지우지 않고\n그 위에 덧붙입니다", "the input is not erased;\nnew information is added on top"), fs=9.5)


@nf.figure("mlp-shapes", size=(8.5, 3.8))
def mlp_shapes(ax, t):
    w_cell, h_cell = 1.4, 4
    nf.text(ax, 8.6, 40, t("어텐션 + 잔차 뒤", "after attention\n+ residual"), bold=True, fs=9.5)
    g1 = nf.grid(ax, 3, 36, [[""] * 8] * 3, cell=w_cell, cell_h=h_cell, fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    nf.text(ax, 8.6, 21.5, "(3, 8)", fs=10.5, bold=True)
    nf.text(ax, 50, 40, t("MLP 안쪽 (넓힌 상태)", "inside the MLP (widened)"), bold=True, fs=9.5)
    nf.grid(ax, 28, 36, [[""] * 32] * 3, cell=w_cell, cell_h=h_cell, fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.text(ax, 50.4, 21.5, "(3, 32)", fs=10.5, bold=True)
    nf.text(ax, 91.4, 40, t("블록 출력", "block output"), bold=True, fs=9.5)
    nf.grid(ax, 86, 36, [[""] * 8] * 3, cell=w_cell, cell_h=h_cell, fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    nf.text(ax, 91.2, 21.5, "(3, 8)", fs=10.5, bold=True)
    nf.arrow(ax, (15, 30), (27, 30), color=nf.INDIGO, lw=2)
    nf.text(ax, 21, 33.8, t("넓히기", "widen"), fs=9.5, color=nf.INDIGO)
    nf.text(ax, 21, 26.2, "8 → 32", fs=9.5, color=nf.INDIGO)
    nf.arrow(ax, (73.5, 30), (85, 30), color=nf.INDIGO, lw=2)
    nf.text(ax, 79.5, 33.8, t("좁히기", "narrow"), fs=9.5, color=nf.INDIGO)
    nf.text(ax, 79.5, 26.2, "32 → 8", fs=9.5, color=nf.INDIGO)
    nf.box(ax, 50.4, 12.5, 40, 6, "ReLU: (−3, 2, −0.5, 4) → (0, 2, 0, 4)", fc=nf.WHITE, ec=nf.GREEN, fs=10)
    qkv, mlp = 3 * 8 * 8, 2 * 8 * 32
    nf.note(ax, 50, 3.5, t(f"이 블록의 가중치: 질의·키·값 8 × 8 세 개 = {qkv}, MLP 8 × 32 와 32 × 8 = {mlp}, 모두 {qkv + mlp}개",
                           f"weights in this block: query, key, value 8 × 8 three times = {qkv}, MLP 8 × 32 and 32 × 8 = {mlp}, {qkv + mlp} in all"),
            fs=9.5)
    _ = g1


# ---------------------------------------------------------------- section 3

@nf.figure("causal-mask", size=(8.5, 3.7))
def causal_mask(ax, t):
    names = ["dog", "bites", "man"]
    free = np.array([[0.46, 0.34, 0.20], [0.30, 0.30, 0.40], [0.67, 0.12, 0.21]])
    masked = np.array([[1.0, 0, 0], [0.5, 0.5, 0], [0.67, 0.12, 0.21]])
    fmt = lambda m: [[("0" if v == 0 else f"{v:.2f}") for v in row] for row in m]          # noqa: E731
    nf.text(ax, 27, 41, t("마스크 없음", "no mask"), bold=True, fs=11)
    nf.grid(ax, 12, 36, fmt(free), cell=10, cell_h=7, rows=names, cols=names, fs=11,
            colors=lambda i, j, v: nf.RED_SOFT if j > i else None)
    nf.text(ax, 79, 41, t("마스크 있음", "with the mask"), bold=True, fs=11)
    nf.grid(ax, 64, 36, fmt(masked), cell=10, cell_h=7, rows=names, cols=names, fs=11,
            colors=lambda i, j, v: nf.GRAY_SOFT if j > i else (nf.AMBER_SOFT if i < 2 else None))
    nf.arrow(ax, (44, 25.5), (53, 25.5), t("미래를 −∞로", "future → −∞"), color=nf.INDIGO, lw=2, off=3)
    nf.note(ax, 27, 10.5, t("붉은 칸 = 앞으로 올 토큰(미래)", "red cells = tokens that come later (the future)"), fs=9.5)
    nf.note(ax, 79, 10.5, t("회색 칸의 가중치는 0, 각 행의 합은 여전히 1", "grey cells get weight 0; every row still sums to 1"), fs=9.5)
    nf.note(ax, 50, 3.5, t("행 = 질문하는 토큰, 열 = 그 토큰이 볼 수 있는 대상", "row = the token asking, column = the token it looks at"), fs=9.5)


@nf.figure("parallel-training", size=(8, 4.7))
def parallel_training(ax, t):
    chars = list("25+99=124")
    nf.text(ax, 38, 57, t("한 문장, 여덟 개의 문제를 동시에", "one sentence, eight problems at the same time"), bold=True, fs=10.5)
    for k in range(8):
        y = 50 - k * 5.4
        nf.text(ax, 4, y, t(f"{k + 1}번 자리", f"position {k + 1}"), fs=9, color=nf.MUTED, ha="left")
        for j, ch in enumerate(chars):
            seen = j <= k
            nf.box(ax, 20 + j * 6.4, y, 5.8, 4.4, ch if seen else "", fc=nf.INDIGO_SOFT if seen else nf.GRAY_SOFT,
                   ec=nf.INDIGO if seen else nf.LINE, fs=9.5, lw=1.1)
        nf.arrow(ax, (20 + 9 * 6.4 - 1.5, y), (82.5, y), color=nf.MUTED, lw=1.2, gap=0)
        nf.box(ax, 91, y, 14, 4.4, t(f"다음: {chars[k + 1]}", f"next: {chars[k + 1]}"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5, lw=1.1)
    nf.note(ax, 50, 3.5, t("파랑 칸은 그 자리가 볼 수 있는 토큰, 회색 칸은 가려진 미래", "blue cells: what that position may see; grey cells: the hidden future"), fs=9.5)


@nf.figure("three-families", size=(9, 4.4))
def three_families(ax, t):
    def tri(x0, y0, n, cell, causal):
        nf.grid(ax, x0, y0, [[""] * n for _ in range(n)], cell=cell,
                colors=lambda i, j, v: nf.INDIGO_SOFT if (j <= i or not causal) else nf.GRAY_SOFT)

    for xc, title, use in [
            (17, t("인코더 전용\n(BERT)", "encoder only\n(BERT)"), t("이해와 임베딩", "understanding, embeddings")),
            (50, t("인코더–디코더\n(원래 트랜스포머, T5)", "encoder–decoder\n(original transformer, T5)"), t("번역", "translation")),
            (83, t("디코더 전용\n(GPT와 거의 모든 챗 모델)", "decoder only\n(GPT and nearly all chat models)"),
             t("다음 토큰 예측으로\n학습해 글을 생성", "trained to predict the next\ntoken, then writes text"))]:
        nf.text(ax, xc, 45, title, bold=True, fs=10)
        nf.note(ax, xc, 4.5, use, fs=9.5)
    tri(8, 37, 5, 3.6, False)
    nf.text(ax, 17, 14.5, t("마스크 없음\n모두가 서로 봄", "no mask\nevery position sees all"), fs=9.5, color=nf.INK)
    tri(35, 35, 4, 3.6, False)
    nf.text(ax, 42.2, 18.3, t("인코더", "encoder"), fs=9.5, color=nf.MUTED)
    tri(54, 35, 4, 3.6, True)
    nf.text(ax, 61.2, 18.3, t("디코더", "decoder"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 50, 14.5, t("디코더에만 마스크", "mask only in the decoder"), fs=9.5, color=nf.INK)
    tri(74, 37, 5, 3.6, True)
    nf.text(ax, 83, 14.5, t("인과 마스크", "causal mask"), fs=9.5, color=nf.INK)


# ---------------------------------------------------------------- section 4

@nf.figure("token-ids", size=(8.5, 3.3))
def token_ids(ax, t):
    vocab = list("0123456789+=")
    nf.text(ax, 50, 37, t("어휘: 글자 12개가 전부, 각각 0~11번 ID", "vocabulary: just 12 characters, each with an ID from 0 to 11"), bold=True, fs=10)
    for k, ch in enumerate(vocab):
        x = 9 + k * 7.4
        nf.box(ax, x, 31, 6.4, 5.5, ch, fc=nf.WHITE, ec=nf.INDIGO, fs=11, bold=True)
        nf.box(ax, x, 25, 6.4, 5.5, str(k), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10)
    nf.text(ax, 2.5, 17.5, t("예: 25+99=124 (글자 → ID)", "example: 25+99=124 (character → ID)"), ha="left", bold=True, fs=10)
    example = list("25+99=124")
    ids = [vocab.index(ch) for ch in example]
    for k, (ch, i) in enumerate(zip(example, ids)):
        x = 9 + k * 9.3
        nf.box(ax, x, 12.5, 7.4, 5.5, ch, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=11, bold=True)
        nf.box(ax, x, 6.5, 7.4, 5.5, str(i), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=10)


@nf.figure("data-split-loss", size=(8.5, 3.6))
def data_split_loss(ax, t):
    nf.text(ax, 2.5, 41.5, t("가능한 두 자리 덧셈 문제 10,000개", "all 10,000 possible two-digit addition problems"), ha="left", bold=True, fs=10)
    total, train = 10000, 9000
    width = 93
    nf.box(ax, 3.5 + width * train / total / 2, 35, width * train / total, 6.5, t("학습에 씀: 9,000개", "used for training: 9,000"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10.5)
    held = nf.box(ax, 3.5 + width * train / total + width * (total - train) / total / 2, 35, width * (total - train) / total, 6.5, "1,000", fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10, bold=True)
    nf.text(ax, 76, 25.5, t("떼어 둔 문제: 학습 중에 한 번도 보여 주지 않음", "held out: never shown during training"), fs=9.5, color="#b26a00")
    nf.arrow(ax, (92, 28.6), held.B, color=nf.AMBER, gap=0.6)
    nf.text(ax, 2.5, 20, t("모든 문제는 9글자: 37+48=085", "every problem is 9 characters: 37+48=085"), ha="left", bold=True, fs=10)
    chars = list("37+48=085")
    xs = [11 + k * 7.8 for k in range(9)]
    for k, ch in enumerate(chars):
        in_answer = k >= 6
        nf.box(ax, xs[k], 12.5, 6.8, 6, ch, fc=nf.GREEN_SOFT if in_answer else nf.WHITE,
               ec=nf.GREEN if in_answer else nf.INDIGO, bold=in_answer, fs=11)
    ax.plot([xs[0] - 3.4, xs[5] + 3.4], [8, 8], color=nf.MUTED, lw=1.2)
    nf.text(ax, (xs[0] + xs[5]) / 2, 5, t("문제 (입력)", "the problem (input)"), fs=9.5, color=nf.MUTED)
    ax.plot([xs[6] - 3.4, xs[8] + 3.4], [8, 8], color=nf.GREEN, lw=1.8)
    nf.text(ax, xs[7], 5, t("답 세 자리", "the three answer digits"), fs=9.5, color=nf.GREEN, bold=True)
    box = nf.box(ax, 91, 12.5, 15, 9, t("손실은\n여기서만", "loss is\ncounted\nhere only"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, (xs[8] + 3.8, 12.5), box.L, color=nf.GREEN, gap=0.4)


@nf.figure("greedy-decoding", size=(8.5, 3.6))
def greedy_decoding(ax, t):
    nf.text(ax, 50, 41.5, t("가장 그럴듯한 다음 글자를 골라 이어 붙이기, 세 번", "pick the most likely next character and append it, three times"), bold=True, fs=10)
    prompts = ["37+48=", "37+48=0", "37+48=08"]
    answers = ["0", "8", "5"]
    for k, (p, a) in enumerate(zip(prompts, answers)):
        y = 31 - k * 11
        nf.badge(ax, 4.5, y, k + 1)
        src = nf.box(ax, 24, y, 26, 7, p, fc=nf.WHITE, ec=nf.INDIGO, fs=11.5, bold=True)
        mdl = nf.box(ax, 52, y, 15, 7, t("작은 GPT", "tiny GPT"), fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE, bold=True, fs=10)
        res = nf.box(ax, 73, y, 9, 7, a, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=12, bold=True)
        nf.arrow(ax, src, mdl, color=nf.MUTED)
        nf.arrow(ax, mdl, res, color=nf.MUTED)
    nf.arrow(ax, (79.5, 9), (83.5, 9), color=nf.GREEN, lw=2, gap=0)
    nf.text(ax, 92, 9, "37+48=085", fs=11, bold=True, color=nf.GREEN)


@nf.figure("unseen-sums", size=(8, 3.3))
def unseen_sums(ax, t):
    rows = ["97 + 70 = 167", "36 + 31 = 067", "70 + 59 = 129", " 4 + 21 = 025",
            "98 + 78 = 176", "72 + 13 = 085", "78 + 47 = 125", "93 + 53 = 146"]
    ok = []
    for s in rows:                                     # check every line with the real sum, so "ok" is computed
        left, right = s.split("=")
        a, b = left.split("+")
        ok.append(int(a) + int(b) == int(right))
    nf.text(ax, 36, 37.5, t("처음 보는 덧셈 8개를 물어봄", "eight additions the model had never seen"), bold=True, fs=10)
    for half in range(2):
        x0 = 3 + half * 36
        data = [[rows[half * 4 + i].strip(), "ok" if ok[half * 4 + i] else "X"] for i in range(4)]
        nf.grid(ax, x0, 32, data, cell=17, cell_h=6, fs=10.5,
                colors=lambda i, j, v: nf.GREEN_SOFT if v == "ok" else None)
    nf.note(ax, 36, 5.5, t("(앞의 0은 답을 세 자리로 맞춘 것입니다)", "(a leading 0 pads the answer to three digits)"), fs=9)
    nf.node(ax, 86, 18, "1.000", r=10, fc=nf.GREEN, fs=13)
    nf.note(ax, 86, 33, t("떼어 둔 1,000문제\n전체의 정확도", "accuracy on all 1,000\nheld-out problems"), fs=9.5, color=nf.INK)


# ---------------------------------------------------------------- the story box

@nf.figure("story-before-after", size=(8.5, 4.2))
def story_before_after(ax, t):
    ax.plot([50, 50], [9, 42], color=nf.LINE, lw=1.2)
    words = t(["단어 1", "단어 2", "단어 3", "단어 4"], ["word 1", "word 2", "word 3", "word 4"])
    for x0, title, sub, rnn in [(3, t("그때까지", "until then"), t("순환 신경망 + 어텐션", "recurrent network + attention"), True),
                                (53, t("이 논문", "this paper"), t("어텐션만", "attention only"), False)]:
        nf.text(ax, x0 + 22, 45, title, bold=True, fs=10.5)
        att = nf.box(ax, x0 + 22, 36, 30, 6.5, t("어텐션", "attention"), fc=ATTN_SOFT, ec=ATTN, bold=True, fs=10)
        ws = [nf.box(ax, x0 + 5.5 + k * 11.5, 21, 10, 6.5, w, fc=nf.WHITE, ec=nf.INDIGO, fs=9.5) for k, w in enumerate(words)]
        for w in ws:
            nf.line(ax, att, w, color=nf.MUTED, lw=1.1, gap=0.3)
        if rnn:
            for a, b in zip(ws, ws[1:]):
                nf.arrow(ax, a, b, color=nf.INDIGO, lw=2, gap=0.2)
            nf.text(ax, x0 + 22, 13.5, t("순환 신경망: 단어를 순서대로 하나씩 읽음", "recurrent network: reads one word after another"), fs=9.5, color=nf.INDIGO)
        else:
            nf.text(ax, x0 + 22, 13.5, t("순환 신경망을 아예 뺌", "the recurrent network is removed"), fs=9.5, color=nf.INDIGO)
    nf.text(ax, 50, 4, t("논문의 결과: 영어→독일어 BLEU 28점 남짓, 영어→프랑스어는 GPU 8개로 사흘 반", "the paper's results: BLEU just over 28 (English→German); English→French on 8 GPUs in 3.5 days"), fs=9, color=nf.MUTED)


nf.run(__file__)
