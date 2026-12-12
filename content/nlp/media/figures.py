# Concept pictures for the notes of "Natural language processing basics".
#   python3 content/nlp/media/figures.py              draw every picture (Korean and English)
#   python3 content/nlp/media/figures.py three-cuts   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (bpe_tokenizer.out, tfidf_search.out, word_vectors.out)
# or are computed here.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

SENTENCE = "the learner is learning to relearn"
DOCS = ["the robot cleans the floor", "the robot learns to walk", "the cat sleeps on the floor"]
VOCAB = ["cat", "cleans", "floor", "learns", "on", "robot", "sleeps", "the", "to", "walk"]
COUNTS = np.array([[sum(w == v for w in d.split()) for v in VOCAB] for d in DOCS])
N_DOCS = 3


def chips(ax, x, y, items, h=5.2, pad=2.2, per=2.0, gap=0.8, fs=10, fcs=None, ecs=None):
    """A row of small boxes starting at x (left edge), centred on y; returns the shapes."""
    out, cx = [], x
    for i, s in enumerate(items):
        w = max(per * len(s) + pad, 5.0)
        out.append(nf.box(ax, cx + w / 2, y, w, h, s, fs=fs, fc=(fcs or {}).get(i, nf.WHITE),
                          ec=(ecs or {}).get(i, nf.INDIGO)))
        cx += w + gap
    return out


# ---------------------------------------------------------------- section 0

@nf.figure("text-to-numbers", size=(8.5, 2.9))
def text_to_numbers(ax, t):
    names = [t("글", "Text"), t("토큰", "Tokens"), t("토큰 ID", "Token IDs"), t("벡터", "Vectors"),
             t("언어 모델", "Language\nmodel")]
    notes = [t("the robot\ncleans the floor", "the robot\ncleans the floor"),
             t("조각으로 자른다", "cut into pieces"), t("조각마다 정수 번호", "an integer for each piece"),
             t("번호마다 숫자 목록", "a list of numbers each"), t("숫자만 읽는다", "reads only numbers")]
    fcs = [nf.WHITE, nf.INDIGO_SOFT, nf.INDIGO_SOFT, nf.AMBER_SOFT, nf.GREEN_SOFT]
    b = [nf.box(ax, 10 + 20 * i, 20, 16, 12, s, fc=fcs[i], fs=10.5, bold=True) for i, s in enumerate(names)]
    for i in range(4):
        nf.arrow(ax, b[i], b[i + 1], lw=1.8)
    for i, s in enumerate(notes):
        nf.note(ax, 10 + 20 * i, 8, s, fs=9.5)
    nf.note(ax, 50, 31.5, t("컴퓨터 안에는 숫자만 있으므로, 글은 이 순서로 숫자가 됩니다",
                            "A computer holds only numbers, so text becomes numbers in this order"))


# ---------------------------------------------------------------- section 1

@nf.figure("three-cuts", size=(8.5, 3.6))
def three_cuts(ax, t):
    chars = list(SENTENCE.replace(" ", "_") + "_")[:-1]          # 34 characters, spaces shown as _
    cell, x0 = 2.7, 4.0
    words = SENTENCE.split()
    nf.text(ax, 4, 41, t("단어로 자르면 6개", "Cut into words: 6 pieces"), bold=True, ha="left")
    i = 0
    for w in words:
        n = len(w)
        nf.box(ax, x0 + (i + n / 2) * cell, 34, n * cell - 0.3, 5, w, fs=9.5, fc=nf.INDIGO_SOFT)
        i += n + 1
    nf.text(ax, 4, 26, t("글자로 자르면 34개: 다섯 배 넘게 길다", "Cut into characters: 34 pieces, over 5x longer"), bold=True, ha="left")
    nf.grid(ax, x0, 23, [chars], cell=cell, cell_h=5, fs=9, fc=nf.WHITE)
    nf.text(ax, 4, 12.5, t("그 중간(서브워드): learning을 이렇게", "In between (subwords): learning like this"),
            bold=True, ha="left")
    start = 15
    parts = ["learn", "i", "n", "g", "_"]
    cx = start
    for p in parts:
        n = len(p)
        nf.box(ax, x0 + (cx + n / 2) * cell, 5.5, n * cell - 0.3, 5, p, fs=9.5,
               fc=nf.AMBER_SOFT if n > 1 else nf.WHITE, ec=nf.AMBER if n > 1 else nf.INDIGO)
        cx += n
    nf.note(ax, 4, 5.5, t("(띄어쓰기는 _)", "(a space is\nshown as _)"), ha="left")


@nf.figure("utf8-bytes", size=(8, 3.6))
def utf8_bytes(ax, t):
    rows = [("AI", t("2글자", "2 characters"), 2, [1, 1]),
            (t("인공지능", "4-syllable Korean word"), t("4글자", "4 characters"), 12, [3, 3, 3, 3]),
            (t("로봇 이모지", "robot emoji"), t("1글자", "1 character"), 4, [4])]
    nf.text(ax, 4, 40.5, t("글자", "Text"), bold=True, ha="left", fs=10)
    nf.text(ax, 30, 40.5, t("바이트 (칸 하나 = 바이트 1개, 같은 색 = 한 글자)", "Bytes (one cell = 1 byte, same colour = one character)"),
            bold=True, ha="left", fs=10)
    for r, (label, nchar, nbytes, groups) in enumerate(rows):
        y = 31 - r * 9.5
        nf.text(ax, 4, y + 1.2, label, ha="left", bold=True, fs=11)
        nf.note(ax, 4, y - 2.6, nchar, ha="left", fs=9)
        k = 0
        for g, size in enumerate(groups):
            for _ in range(size):
                ax.add_patch(Rectangle((30 + k * 4.4, y - 2.5), 4.0, 5, facecolor=nf.INDIGO_SOFT if g % 2 == 0 else nf.AMBER_SOFT,
                                       edgecolor=nf.LINE, zorder=2))
                k += 1
        nf.text(ax, 30 + nbytes * 4.4 + 1.5, y, t(f"{nbytes}바이트", f"{nbytes} bytes"), ha="left",
                color=nf.RED if nbytes > nchar.__len__() * 0 + len(groups) else nf.INK, fs=10.5, bold=True)
    nf.note(ax, 50, 2.5, t("영어 글자는 1바이트, 한글 한 글자는 3바이트", "an English letter takes 1 byte, a Korean syllable takes 3"))


@nf.figure("bpe-merge-steps", size=(8.5, 3.3))
def bpe_merge_steps(ax, t):
    stages = [["l o w _", "l o w e r _", "l o w e s t _"], ["lo w _", "lo w e r _", "lo w e s t _"],
              ["low _", "low e r _", "low e s t _"]]
    rows = [[stages[s][r] for s in range(3)] for r in range(3)]
    heads = [t("처음: 글자 하나하나", "Start: single characters"),
             t("1단계: l + o → lo\n(3번 나옴)", "Step 1: l + o → lo\n(seen 3 times)"),
             t("2단계: lo + w → low\n(3번 나옴)", "Step 2: lo + w → low\n(seen 3 times)")]
    x0, cell = 19, 26
    nf.grid(ax, x0, 32.5, rows, cell=cell, cell_h=7, fs=11,
            rows=["low", "lower", "lowest"], colors=lambda i, j, v: nf.AMBER_SOFT if j == 2 else None)
    for j, h in enumerate(heads):
        nf.text(ax, x0 + (j + 0.5) * cell, 36.5, h, fs=9.5, color=nf.MUTED)
    nf.note(ax, 50, 7, t("가장 자주 이웃한 쌍을 합칠 때마다 덩어리가 커집니다. 이제 세 단어 모두 low로 시작합니다.",
                            "Each merge of the most common neighbouring pair grows a chunk. Now all three words start with low."))


@nf.figure("bpe-unseen", size=(8.5, 3.3))
def bpe_unseen(ax, t):
    data = [("learning", ["learn", "i", "n", "g", "_"]), ("newest", ["new", "est_"]),
            ("tokenizers", ["tokeniz", "er", "s_"]), ("robot", ["r", "o", "b", "o", "t_"])]
    nf.text(ax, 4, 36, t("단어", "Word"), bold=True, ha="left", fs=10)
    nf.text(ax, 30, 36, t("배운 병합으로 자른 토큰", "Tokens after the learned merges"), bold=True, ha="left", fs=10)
    for r, (w, toks) in enumerate(data):
        y = 28 - r * 8
        nf.text(ax, 4, y, w, ha="left", bold=True, fs=11)
        nf.text(ax, 24, y, "→", color=nf.MUTED)
        fcs = {i: nf.AMBER_SOFT for i, s in enumerate(toks) if len(s) > 2}
        ecs = {i: nf.AMBER for i in fcs}
        chips(ax, 30, y, toks, fcs=fcs, ecs=ecs)
    nf.note(ax, 80, 20, t("노란 칸: 자주 본\n큰 덩어리", "amber: a big chunk\nseen often"), fs=9.5)
    nf.note(ax, 80, 5, t("robot은 글자로 돌아가도\n'모름'은 되지 않습니다", "robot falls back to letters\nbut is never 'unknown'"), fs=9.5)


# ---------------------------------------------------------------- section 2

@nf.figure("bag-of-words", size=(8.5, 4.0))
def bag_of_words(ax, t):
    x0, cell = 14, 8.2
    nf.grid(ax, x0, 40, COUNTS.tolist(), cell=cell, cell_h=6.5, fs=11, cols=VOCAB,
            rows=[t("문서 0", "doc 0"), t("문서 1", "doc 1"), t("문서 2", "doc 2")],
            colors=lambda i, j, v: nf.AMBER_SOFT if VOCAB[j] == "the" else (nf.INDIGO_SOFT if v else None),
            bold={(i, 7) for i in range(3)})
    for i, d in enumerate(DOCS):
        nf.text(ax, x0, 17.5 - i * 4.5, f"{t('문서', 'doc')} {i}:  {d}", ha="left", fs=10, color=nf.MUTED)
    nf.note(ax, 50, 3, t("한 줄이 문서 하나의 10차원 벡터입니다. 단어 순서는 버립니다.",
                         "Each row is one document's 10-dimensional vector. Word order is thrown away."))


@nf.figure("idf-bars", size=(7, 3.4), kind="plot")
def idf_bars(ax, t):
    df = {v: sum(v in d.split() for d in DOCS) for v in VOCAB}
    order = sorted(VOCAB, key=lambda v: (-df[v], v))
    vals = [float(np.log(N_DOCS / df[v])) for v in order]
    cols = [nf.RED if df[v] == 3 else (nf.AMBER if df[v] == 2 else nf.GREEN) for v in order]
    ax.bar(range(len(order)), vals, color=cols, width=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=9, color=nf.INK)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_ylim(0, 1.35)
    nf.style(ax, None, t("IDF = log(3 ÷ 문서 수)", "IDF = log(3 ÷ number of documents)"))
    ax.text(0, 0.5, t("the: 세 문서 모두\n→ 0", "the: in all 3\n→ 0"), ha="center", fontsize=9.5, color=nf.RED)
    ax.text(1.5, 0.75, t("두 문서", "in 2"), ha="center", fontsize=9.5, color=nf.AMBER)
    ax.text(6, 1.25, t("한 문서에만 있으면 가장 큰 값", "in only 1 document: the largest"), ha="center", fontsize=9.5,
            color=nf.GREEN)


@nf.figure("tfidf-scores", size=(7, 3.4), kind="plot")
def tfidf_scores(ax, t):
    bow = [0.802, 0.632, 0.500]
    tfidf = [0.327, 0.208, 0.000]
    x = np.arange(3)
    ax.bar(x - 0.2, bow, 0.38, color=nf.BLUE, label=t("단어 개수", "word counts"))
    ax.bar(x + 0.2, tfidf, 0.38, color=nf.AMBER, label="TF-IDF")
    for i in range(3):
        ax.text(i - 0.2, bow[i] + 0.02, f"{bow[i]:.3f}", ha="center", fontsize=9.5)
        ax.text(i + 0.2, tfidf[i] + 0.02, f"{tfidf[i]:.3f}", ha="center", fontsize=9.5,
                color=nf.RED if i == 2 else nf.INK, fontweight="bold" if i == 2 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t('문서', 'doc')} {i}\n{d}" for i, d in enumerate(DOCS)], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("'the robot' 검색 점수", "score for the query 'the robot'"))


# ---------------------------------------------------------------- section 3

@nf.figure("window-pairs", size=(8.5, 3.8))
def window_pairs(ax, t):
    words = ["the", "cat", "sleeps", "on", "the", "floor"]
    xs = [9, 26, 44, 62, 77, 92]
    b = [nf.box(ax, x, 34, 12 if len(w) > 3 else 10, 6, w, fs=11, fc=nf.AMBER_SOFT if w == "the" else nf.WHITE,
                ec=nf.AMBER if w == "the" else nf.INDIGO) for x, w in zip(xs, words)]
    for i in range(5):
        nf.arrow(ax, b[i], b[i + 1], both=True, lw=1.4, color=nf.INDIGO, gap=0.4)
    nf.note(ax, 50, 42, t("창 크기 1: 바로 옆 칸만 이웃. 이웃 쌍 5개", "Window size 1: only the next word counts. 5 neighbour pairs"))
    cols = ["the", "cat", "sleeps", "on", "floor"]
    nf.text(ax, 4, 19.5, t("\"the\" 행:", "Row \"the\":"), ha="left", bold=True)
    nf.grid(ax, 30, 23, [[0, 1, 0, 1, 1]], cell=10, cell_h=7, cols=cols, fs=12,
            colors=lambda i, j, v: nf.AMBER_SOFT if v else None, bold={(0, 1), (0, 3), (0, 4)})
    nf.note(ax, 50, 8, t("the 옆에는 cat, on, floor가 왔습니다. 이 행이 곧 the의 벡터입니다.",
                          "cat, on and floor appeared next to the. This row is the vector for the."))


@nf.figure("pmi-idea", size=(8.5, 3.2))
def pmi_idea(ax, t):
    chance = 0.01 * 0.05
    actual = 0.002
    scale = 48 / actual
    nf.text(ax, 4, 34, "(rabbit, hungry)", ha="left", bold=True)
    for y, label, val, fc, ec in [(24, t("우연히 기대되는 비율\n0.01 × 0.05", "expected by chance\n0.01 × 0.05"), chance, nf.GRAY_SOFT, nf.MUTED),
                                  (12, t("실제로 함께 나온 비율", "actual rate together"), actual, nf.GREEN_SOFT, nf.GREEN)]:
        nf.text(ax, 4, y, label, ha="left", fs=10)
        ax.add_patch(Rectangle((33, y - 3.5), val * scale, 7, facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=2))
        nf.text(ax, 33 + val * scale + 1.5, y, f"{val:g}", ha="left", fs=11, bold=True)
    nf.text(ax, 80, 20, t("실제 ÷ 우연\n= 4배", "actual ÷ chance\n= 4 times"), fs=11, bold=True, color=nf.GREEN)
    nf.arrow(ax, (75, 20), (66, 15.8), color=nf.GREEN, lw=1.2, gap=0)
    nf.note(ax, 50, 2.5, t("4배면 PMI는 양수(log 4). 우연의 4분의 1이면 음수이고, PPMI는 그것을 0으로 바꿉니다.",
                           "4 times gives a positive PMI (log 4). A quarter of chance is negative, and PPMI turns it into 0."))


@nf.figure("count-vs-ppmi", size=(8, 3.6))
def count_vs_ppmi(ax, t):
    left = ["the", "ate", "near", "chased"]
    right = ["my", "hungry", "near", "chased"]
    nf.text(ax, 20, 41, t("날 것의 횟수", "Raw counts"), bold=True)
    nf.text(ax, 80, 41, "PPMI", bold=True)
    for i in range(4):
        y = 33 - i * 7
        nf.text(ax, 4, y, str(i + 1), color=nf.MUTED, fs=10)
        nf.box(ax, 20, y, 22, 5.5, left[i], fc=nf.RED_SOFT if left[i] == "the" else nf.WHITE,
               ec=nf.RED if left[i] == "the" else nf.INDIGO)
        new = right[i] in ("my", "hungry")
        nf.box(ax, 80, y, 22, 5.5, right[i], fc=nf.GREEN_SOFT if new else nf.WHITE, ec=nf.GREEN if new else nf.INDIGO)
    nf.arrow(ax, (33, 22), (67, 22), color=nf.MUTED, lw=1.8)
    nf.note(ax, 50, 27, t("흔한 단어 걸러 내기", "filter out common words"), fs=9.5)
    nf.note(ax, 50, 3.5, t("rabbit의 이웃 상위 4개: the가 사라지고, rabbit 문장에 특징적인 my, hungry가 올라옵니다",
                         "rabbit's top 4 neighbours: the drops out, and my and hungry rise"))


@nf.figure("svd-shrink", size=(8, 3.5))
def svd_shrink(ax, t):
    rng = np.random.default_rng(3)
    nz = set(rng.choice(42, 7, replace=False).tolist())
    nf.text(ax, 50, 41, t("PPMI 표의 한 행: 42칸, 대부분 0", "One row of the PPMI table: 42 cells, mostly 0"), bold=True)
    cw = 2.1
    x0 = 50 - 21 * cw
    for j in range(42):
        ax.add_patch(Rectangle((x0 + j * cw, 31), cw, 5, facecolor=nf.AMBER_SOFT if j in nz else nf.WHITE,
                               edgecolor=nf.LINE, linewidth=0.8, zorder=2))
    nf.arrow(ax, (50, 29.5), (50, 19.5), t("SVD: 핵심만 남김", "SVD: keep the essence"), lw=2, color=nf.INDIGO, off=-14, gap=0)
    nf.text(ax, 50, 15.5, t("압축한 벡터: 10칸, 칸마다 의미 있는 숫자", "Compressed vector: 10 cells, each a meaningful number"),
            bold=True)
    shades = [nf.INDIGO_SOFT, nf.BLUE_SOFT, nf.AMBER_SOFT, nf.GREEN_SOFT, nf.GRAY_SOFT]
    for j in range(10):
        ax.add_patch(Rectangle((50 - 5 * 4.2 + j * 4.2, 5), 4.2, 5, facecolor=shades[j % 5], edgecolor=nf.LINE, zorder=2))


@nf.figure("groups-emerge", size=(8.5, 3.7))
def groups_emerge(ax, t):
    groups = [(t("동물", "animals"), ["cat", "dog", "horse", "rabbit", "tiger"], nf.AMBER_SOFT, nf.AMBER),
              (t("음식", "foods"), ["rice", "bread", "noodles", "apple", "soup"], nf.GREEN_SOFT, nf.GREEN),
              (t("도시", "cities"), ["seoul", "busan", "paris", "tokyo", "london"], nf.BLUE_SOFT, nf.BLUE)]
    for g, (name, words, fc, ec) in enumerate(groups):
        x = 17 + g * 33
        nf.box(ax, x, 24, 29, 30, "", fc=fc, ec=ec, dashed=True)
        nf.text(ax, x, 35.5, name, bold=True, fs=11)
        for i, w in enumerate(words):
            nf.text(ax, x, 30 - i * 4.4, w, fs=10.5)
    nf.note(ax, 50, 2.5, t("'이건 동물이다' 같은 정보는 주지 않았습니다. 같은 자리에 오는 단어끼리 가까워졌을 뿐입니다.",
                           "Nobody said 'this is an animal'. Words that fill the same slot simply ended up close."))


# ---------------------------------------------------------------- section 4

@nf.figure("embedding-lookup", size=(8.5, 3.6))
def embedding_lookup(ax, t):
    rng = np.random.default_rng(5)
    words = ["cat", "dog", "rabbit", "…", "london"]
    cell, ch, x0, y0 = 4.2, 5.2, 13, 34
    vals = [[""] * 10 for _ in words]
    shades = [nf.INDIGO_SOFT, nf.BLUE_SOFT, nf.GRAY_SOFT, nf.WHITE]
    cmap = {(i, j): shades[int(rng.integers(0, 4))] for i in range(5) for j in range(10)}
    for j in range(10):
        cmap[(2, j)] = nf.AMBER_SOFT
    nf.grid(ax, x0, y0, vals, cell=cell, cell_h=ch, colors=cmap, rows=words, fs=10.5)
    nf.text(ax, x0 + 5 * cell, y0 + 4, t("W_in: 단어 42개 × 칸 10개의 조회 표", "W_in: a lookup table, 42 words × 10 cells"),
            bold=True, fs=10.5)
    yr = y0 - 2.5 * ch
    sc = 2.9
    nf.grid(ax, 66, yr + ch / 2, [[""] * 10], cell=sc, cell_h=ch, colors={(0, j): nf.AMBER_SOFT for j in range(10)})
    nf.arrow(ax, (x0 + 10 * cell + 1, yr), (65, yr), color=nf.AMBER, lw=2, gap=0)
    nf.note(ax, 80.5, yr - 7, t("단어 번호로\n행을 꺼냄", "take the row\nby word number"), fs=9)
    nf.text(ax, 66 + 5 * sc, yr + 6, t("rabbit의 벡터", "vector of rabbit"), bold=True, fs=10.5)
    nf.note(ax, 50, 2.5, t("이 행이 곧 단어의 벡터입니다. 처음에는 작은 무작위 숫자입니다.", "The row is the word's vector. At the start it holds small random numbers."))


@nf.figure("skipgram-pairs", size=(8.5, 4.4))
def skipgram_pairs(ax, t):
    centre = nf.box(ax, 11, 26, 16, 8, "rabbit", fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    targets = [("hungry", True), ("london", False), ("rice", False), ("busan", False), ("soup", False), ("tokyo", False)]
    for i, (w, real) in enumerate(targets):
        y = 46 - i * 7.5
        b = nf.box(ax, 46, y, 18, 5.6, w, fc=nf.GREEN_SOFT if real else nf.RED_SOFT, ec=nf.GREEN if real else nf.RED)
        nf.arrow(ax, (19.8, 26), (b.L[0] - 0.8, b.L[1]), color=nf.GREEN if real else nf.RED, lw=1.6 if real else 1.1, dashed=not real)
        nf.text(ax, 60, y, t("진짜 이웃 → 정답 1: 끌어당김", "real neighbour → answer 1: pull together") if real
                else t("가짜 → 정답 0: 밀어냄", "fake → answer 0: push apart"), ha="left", fs=10,
                color=nf.GREEN if real else nf.RED, bold=real)
    nf.note(ax, 11, 14, t("말뭉치에서\n꺼낸 단어", "a word taken\nfrom the corpus"))
    nf.note(ax, 50, 2, t("진짜 쌍 1개 + 무작위로 뽑은 가짜 쌍 5개 = 이진 분류 6개", "1 real pair + 5 randomly drawn fake pairs = 6 yes/no questions"))


@nf.figure("loss-epochs", size=(6.5, 3.2), kind="plot")
def loss_epochs(ax, t):
    loss = [1.810, 1.694, 1.730]
    ax.plot([1, 2, 3], loss, marker="o", lw=2.2, color=nf.INDIGO, ms=7)
    for e, v in zip([1, 2, 3], loss):
        ax.text(e, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_xticks([1, 2, 3])
    ax.set_ylim(1.62, 1.88)
    ax.set_xlim(0.6, 3.8)
    ax.annotate(t("조금 올라간 것은\n가짜 쌍이 매번 달라서\n생기는 흔들림", "a small rise: fake pairs\nare drawn differently\neach time"),
                xy=(3, 1.730), xytext=(3.2, 1.66), ha="center", fontsize=9.5, color=nf.MUTED,
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    nf.style(ax, t("에폭", "epoch"), t("쌍당 평균 오차(loss)", "average loss per pair"))


@nf.figure("apple-neighbours", size=(7.5, 3.4), kind="plot")
def apple_neighbours(ax, t):
    words = ["bread", "soup", "rice", "noodles"]
    vals = [0.99, 0.98, 0.85, 0.84]
    cols = [nf.AMBER, nf.AMBER, nf.BLUE, nf.BLUE]
    ax.barh(range(4), vals, color=cols, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10)
    ax.set_yticks(range(4))
    ax.set_yticklabels(words)
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=nf.AMBER, label=t("동물이 apple과\n함께 먹는 음식", "foods animals\neat with apple")),
                       Patch(color=nf.BLUE, label=t("그 밖의 음식", "other foods"))],
              frameon=False, loc="lower right", fontsize=9.5)
    nf.style(ax, t("apple과의 코사인 유사도", "cosine similarity to apple"), None)


# ---------------------------------------------------------------- section 5

@nf.figure("static-vs-contextual", size=(8.5, 3.7))
def static_vs_contextual(ax, t):
    river = t("강둑:\nthe river bank", "river:\nthe river bank")
    money = t("은행:\nthe bank account", "money:\nthe bank account")
    nf.text(ax, 25, 38, t("정적 벡터 (word2vec)", "Static vector (word2vec)"), bold=True)
    nf.text(ax, 75, 38, t("문맥적 벡터", "Contextual vector"), bold=True)
    for x, s_ in [(13, river), (37, money), (63, river), (87, money)]:
        nf.box(ax, x, 27, 22, 9, s_, fc=nf.WHITE, ec=nf.LINE, fs=9.5)
    nf.box(ax, 25, 10, 24, 8, t("bank의 벡터 하나", "one vector for bank"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, (13, 22), (21, 14.5), color=nf.MUTED, lw=1.4, gap=0)
    nf.arrow(ax, (37, 22), (29, 14.5), color=nf.MUTED, lw=1.4, gap=0)
    nf.box(ax, 63, 10, 20, 8, t("벡터 ①", "vector 1"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.box(ax, 87, 10, 20, 8, t("벡터 ②", "vector 2"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, (63, 22), (63, 14.5), color=nf.MUTED, lw=1.4, gap=0)
    nf.arrow(ax, (87, 22), (87, 14.5), color=nf.MUTED, lw=1.4, gap=0)
    nf.note(ax, 25, 2.5, t("두 뜻이 한 벡터에 뒤섞입니다", "both meanings blur into one vector"), color=nf.RED)
    nf.note(ax, 75, 2.5, t("문장에 따라 달라집니다", "changes with the sentence"), color=nf.GREEN)
    ax.plot([50, 50], [2, 41], color=nf.LINE, lw=1.2, dashes=(4, 3))


# ---------------------------------------------------------------- story

@nf.figure("story-dictionary-swap", size=(8.5, 3.8))
def story_dictionary_swap(ax, t):
    nf.text(ax, 50, 42.5, t("1954년 시연: 사전을 찾아 바꾸기", "The 1954 demo: look words up and swap them"), bold=True)
    d1 = nf.doc(ax, 12, 28, label=t("러시아어 문장\n60여 개", "Russian sentences\nabout 60"))
    d = nf.cylinder(ax, 50, 28, w=18, h=16)
    nf.text(ax, 50, 29.5, t("낱말·어미 약 250개\n+ 규칙 6개", "about 250 words\n+ 6 rules"), fs=10)
    d3 = nf.doc(ax, 88, 28, label=t("영어 문장", "English sentences"), color=nf.GREEN)
    nf.arrow(ax, (19, 28), (40, 28), color=nf.INDIGO, lw=1.8, gap=0)
    nf.arrow(ax, (60, 28), (81, 28), color=nf.GREEN, lw=1.8, gap=0)
    nf.note(ax, 50, 12.5, t("문장 구조는 분석하지 않고 주로 사전을 찾아 바꿈. 시연 문장은 신중하게 고른 것", "Sentence structure was not analysed; mostly dictionary look-up. The sentences were chosen carefully"))
    nf.text(ax, 50, 4.5, t("고른 문장에서는 통했지만, 실제 글의 다양함은 사전에 담기지 않았습니다", "It worked on chosen sentences; the variety of real text did not fit in the dictionary"),
            fs=10, color=nf.RED)


nf.run(__file__)
