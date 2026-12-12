# Concept pictures for the notes of "RAG and retrieval".
#   python3 content/rag/media/figures.py              draw every picture (Korean and English)
#   python3 content/rag/media/figures.py open-book    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (retrieval_pipeline.out, grounded_answers.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

N_CHUNKS = 43                                   # retrieval_pipeline.out: 25 documents -> 43 chunks
IDF = [("xor", 1), ("attention", 4), ("model", 5)]
SYSTEMS = [("BM25", 0.33, 0.42, 0.44), ("dense", 0.25, 0.42, 0.39), ("hybrid", 0.33, 0.42, 0.43),
           ("hybrid + rerank", 0.33, 0.50, 0.45), ("expanded + hybrid", 0.92, 1.00, 0.96)]


def idf(df):
    return math.log(1 + (N_CHUNKS - df + 0.5) / (df + 0.5))


def rrf(r1, r2):
    return 1 / (60 + r1) + 1 / (60 + r2)


# ---------------------------------------------------------------- section 0

@nf.figure("open-book", size=(8, 3.9))
def open_book(ax, t):
    nf.text(ax, 24, 41, t("외워서 보는 시험", "Closed-book exam"), bold=True)
    nf.person(ax, 8, 18, s=11, color=nf.INDIGO, label=t("언어 모델", "language model"))
    nf.bubble(ax, 33, 24, 31, 25, "", tail="left")
    nf.text(ax, 33, 31.5, t("학습 때 읽은 것만 떠올려 답함", "answers only from training"), fs=9.5)
    for k, s in enumerate(t(["기준 날짜 이후는 모름", "우리 문서는 못 읽음", "출처를 대지 못함"],
                            ["nothing after its cutoff", "never read our documents", "cannot name a source"])):
        nf.text(ax, 19.5, 25 - k * 4.2, "• " + s, fs=9, color=nf.RED, ha="left")
    ax.plot([50, 50], [4, 44], color=nf.LINE, lw=1.4, ls="--")
    nf.text(ax, 76, 41, t("오픈북 시험 (RAG)", "Open-book exam (RAG)"), bold=True)
    store = nf.cylinder(ax, 59, 26, w=12, h=15, label=t("문서\n모음", "documents"))
    d1 = nf.doc(ax, 80, 27, w=8, h=10, color=nf.AMBER)
    d2 = nf.doc(ax, 90, 27, w=8, h=10, color=nf.AMBER)
    nf.arrow(ax, store, d1, t("찾기", "retrieve"), off=6.5, color=nf.AMBER, tc=nf.INK, lw=2)
    nf.text(ax, 82, 17, t("관련 구절을 옆에 펴 놓음", "relevant passages open beside it"), fs=9.5, color=nf.MUTED)
    r = nf.robot(ax, 66, 8, s=7)
    nf.text(ax, 73, 7, t("→ 보면서 답하고 출처를 댐", "→ answers from them,\n    names the source"), fs=9.5, ha="left",
            color=nf.GREEN, bold=True)


@nf.figure("answer-cap", size=(8, 2.9))
def answer_cap(ax, t):
    for x0, ok in ((2, True), (52, False)):
        title = t("알맞은 구절을 찾은 경우", "the right passage is found") if ok else t("엉뚱한 구절을 찾은 경우",
                                                                                         "a wrong passage is found")
        nf.text(ax, x0 + 23, 31, title, bold=True, fs=10.5)
        q = nf.box(ax, x0 + 6, 17, 10, 8, t("질문", "question"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
        p = nf.box(ax, x0 + 24, 17, 12, 8, t("찾은 구절", "passage"), fc=nf.GREEN_SOFT if ok else nf.RED_SOFT,
                   ec=nf.GREEN if ok else nf.RED, fs=9.5)
        a = nf.box(ax, x0 + 42, 17, 10, 8, t("답", "answer"), fc=nf.GREEN_SOFT if ok else nf.RED_SOFT,
                   ec=nf.GREEN if ok else nf.RED, fs=9.5, bold=True)
        nf.arrow(ax, q, p, lw=1.4)
        nf.arrow(ax, p, a, lw=1.4)
        nf.note(ax, x0 + 23, 6, t("좋은 근거로 답함", "answers from good evidence") if ok else
                t("아무리 잘 읽어도 답이 틀림", "however well it reads, the answer is off"))


# ---------------------------------------------------------------- section 1

@nf.figure("two-phases", size=(8.5, 3.9))
def two_phases(ax, t):
    nf.text(ax, 5, 40, t("미리", "Beforehand"), bold=True, ha="left", color=nf.INDIGO)
    steps = t(["문서", "정리", "청크로\n나누기", "임베딩/\n색인", "저장"], ["documents", "clean", "chunk", "embed /\nindex", "store"])
    prev = None
    for k, s in enumerate(steps):
        b = nf.box(ax, 10 + k * 20, 31, 15, 9, s, fs=9.5, fc=nf.INDIGO_SOFT)
        if prev:
            nf.arrow(ax, prev, b, lw=1.4)
        prev = b
    nf.text(ax, 5, 18, t("질문 때", "At question time"), bold=True, ha="left", color=nf.AMBER)
    steps = t(["질문", "다시 쓰기\n(선택)", "상위 k개\n검색", "재순위화", "구절을 넣은\n프롬프트", "답+인용", "검사"],
              ["question", "rewrite\n(optional)", "retrieve\ntop k", "rerank", "prompt with\npassages", "answer\n+ citation", "check"])
    prev = None
    for k, s in enumerate(steps):
        fc = nf.GREEN_SOFT if k >= 5 else nf.AMBER_SOFT
        b = nf.box(ax, 7 + k * 14.4, 7.5, 12, 9.5, s, fs=9, fc=fc, ec=nf.GREEN if k >= 5 else nf.AMBER)
        if prev:
            nf.arrow(ax, prev, b, lw=1.3, gap=0.4)
        prev = b


@nf.figure("top-k-cut", size=(8, 3.8))
def top_k_cut(ax, t):
    nf.text(ax, 20, 39, t("검색 결과 순위", "ranked search results"), bold=True)
    for r in range(1, 13):
        y = 35 - r * 2.55
        hit = r == 11
        nf.box(ax, 20, y, 22, 2.2, t(f"{r}등", f"rank {r}") + (t("  ← 정답 구절", "  ← the answer") if hit else ""),
               fc=nf.GREEN_SOFT if hit else (nf.INDIGO_SOFT if r <= 10 else nf.GRAY_SOFT),
               ec=nf.GREEN if hit else (nf.INDIGO if r <= 10 else nf.LINE), fs=8.5, lw=1)
    ax.plot([4, 36], [35 - 10.5 * 2.55, 35 - 10.5 * 2.55], color=nf.RED, lw=2, ls="--", zorder=4)
    nf.text(ax, 40, 35 - 10.5 * 2.55, t("k = 10에서 자름", "cut at k = 10"), color=nf.RED, bold=True, fs=10.5, ha="left")
    nf.box(ax, 66, 31, 40, 9, t("프롬프트에 들어가는 것:\n1등부터 10등까지", "goes into the prompt:\nranks 1 to 10"),
           fc=nf.INDIGO_SOFT, fs=9.5)
    nf.box(ax, 66, 19, 40, 7, t("정답이 11등이면 모델은 보지 못함", "at rank 11 the model never sees it"),
           fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)


# ---------------------------------------------------------------- section 2

WORDS = [f"w{i}" for i in range(1, 11)]


@nf.figure("overlap-windows", size=(8.5, 3.6))
def overlap_windows(ax, t):
    nf.text(ax, 50, 40.5, t("단어 10개, 창 크기 5, 겹침 2 → 창이 5 − 2 = 3단어씩 움직임", "10 words, window 5, overlap 2 → the window moves 5 − 2 = 3 words"), bold=True,
            fs=10.5)
    cw, x0 = 7.6, 6
    for i, w in enumerate(WORDS):
        shared = i in (3, 4, 6, 7)
        nf.box(ax, x0 + cw / 2 + i * cw, 29, cw - 0.8, 6, w, fc=nf.RED_SOFT if shared else nf.WHITE,
               ec=nf.RED if shared else nf.LINE, fs=9.5)
    for k, (s, e, col, soft) in enumerate([(0, 5, nf.INDIGO, nf.INDIGO_SOFT), (3, 8, nf.AMBER, nf.AMBER_SOFT),
                                          (6, 10, nf.GREEN, nf.GREEN_SOFT)]):
        y = 19 - k * 6.5
        ax.add_patch(Rectangle((x0 + s * cw, y - 2.4), (e - s) * cw - 0.8, 4.8, facecolor=soft, edgecolor=col, lw=1.5,
                               zorder=2))
        nf.text(ax, x0 + (s + e) * cw / 2 - 0.4, y, t(f"청크 {k + 1}", f"chunk {k + 1}"), fs=9.5, bold=True)
    nf.note(ax, 50, 2, t("빨간 칸 = 이웃한 두 청크가 함께 가진 겹침 (w4 w5, w7 w8)",
                         "red cells = overlap shared by neighbouring chunks (w4 w5, w7 w8)"), color=nf.RED)


@nf.figure("chunk-size", size=(8, 3.8))
def chunk_size(ax, t):
    cols = [(t("너무 작게", "too small"), 6, nf.RED), (t("알맞게", "about right"), 3, nf.GREEN),
            (t("너무 크게", "too large"), 1, nf.RED)]
    sizes = [(6, 7), (3, 14), (1, 40)]
    lines_txt = [t("문장이 뜻을 잃음", "a sentence loses its meaning"), t("완결된 진술을 담음", "holds a complete statement"),
                 t("한 쪽에 여러 주제가 섞임", "several topics mixed in one chunk")]
    for k, (title, _, col) in enumerate(cols):
        x0 = 4 + k * 33
        nf.text(ax, x0 + 14, 40, title, bold=True, color=col)
        n_chunks = [6, 3, 1][k]
        h = 26 / n_chunks
        for c in range(n_chunks):
            ax.add_patch(Rectangle((x0 + 5, 9 + c * h), 18, h - 0.8, facecolor=nf.WHITE, edgecolor=col, lw=1.4, zorder=2))
            for l in range(max(1, int(h / 3.6))):
                yy = 9 + c * h + h / 2 - 0.4 + (l - (max(1, int(h / 3.6)) - 1) / 2) * 3.3
                ax.plot([x0 + 7, x0 + 21], [yy, yy], color=nf.LINE, lw=1.6, zorder=3)
        nf.note(ax, x0 + 14, 4, lines_txt[k], fs=9)


@nf.figure("embedding-space", size=(8, 3.8))
def embedding_space(ax, t):
    nf.box(ax, 28, 21, 54, 38, "", fc="none", ec=nf.LINE, lw=1.2)
    pts = {"a": (11, 30, nf.BLUE), "b": (19, 35, nf.BLUE), "c": (15, 22, nf.BLUE),
           "d": (38, 12, nf.INDIGO), "e": (46, 17, nf.INDIGO), "f": (42, 24, nf.INDIGO),
           "q": (23, 28, nf.AMBER)}
    ax.add_patch(Circle((15, 29), 10, facecolor=nf.BLUE_SOFT, edgecolor="none", zorder=1))
    ax.add_patch(Circle((42, 18), 10, facecolor=nf.INDIGO_SOFT, edgecolor="none", zorder=1))
    for k, (x, y, c) in pts.items():
        if k != "q":
            nf.node(ax, x, y, r=1.7, fc=c)
    q = nf.node(ax, 26.5, 30, "", r=2.2, fc=nf.AMBER)
    for k in "abc":
        nf.line(ax, q, (pts[k][0], pts[k][1]), color=nf.AMBER, lw=1.4, dashed=True, gap=0)
    nf.text(ax, 26.5, 35.5, t("질문", "question"), fs=9.5, bold=True, color="#b26a00")
    nf.text(ax, 14, 41.5, t("뜻 A의 청크들", "chunks about meaning A"), fs=9, color=nf.BLUE)
    nf.text(ax, 42, 6.5, t("뜻 B의 청크들", "chunks about meaning B"), fs=9, color=nf.INDIGO)
    nf.text(ax, 77, 36, t("임베딩 = 글을 숫자 벡터로", "embedding = text as a vector"), bold=True, fs=10)
    nf.text(ax, 77, 28, t("뜻이 비슷하면\n벡터가 가깝습니다", "similar meaning →\nclose vectors"), fs=10)
    nf.text(ax, 77, 17, t("질문과 가장 가까운\n청크를 가져옵니다", "fetch the chunks nearest\nto the question"), fs=10,
            color=nf.GREEN, bold=True)
    nf.note(ax, 77, 6, t("평면 위의 점으로 단순화한 그림", "simplified to points on a plane"), fs=9)



# ---------------------------------------------------------------- section 3

@nf.figure("idf-bars", size=(7, 3.2), kind="plot")
def idf_bars(ax, t):
    vals = [idf(df) for _, df in IDF]
    cols = [nf.AMBER, nf.INDIGO, nf.BLUE]
    ax.barh(range(3), vals, color=cols, height=0.55)
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"{w}  (df = {df})" for w, df in IDF], fontsize=10.5)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 4.2)
    nf.style(ax, t("idf (단어가 드물수록 큼)", "idf (bigger for rarer words)"), None)
    ax.set_title(t(f"청크 {N_CHUNKS}개 중 그 단어가 든 청크 수 df", f"df = number of the {N_CHUNKS} chunks containing the word"),
                 fontsize=10, color=nf.MUTED)


@nf.figure("keyword-vs-dense", size=(8.5, 3.0))
def keyword_vs_dense(ax, t):
    nf.text(ax, 25, 32, t("키워드 검색", "Keyword search"), bold=True, color=nf.INDIGO)
    nf.text(ax, 75, 32, t("밀집 검색", "Dense search"), bold=True, color=nf.INDIGO)
    ax.plot([50, 50], [2, 35], color=nf.LINE, lw=1.4, ls="--")
    q = t("돈줄이 말랐다", "money dried up")
    c = t("자금이 끊겼다", "funding was cut")
    # keyword: words must match
    a = nf.box(ax, 11, 21, 18, 7, q, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    b = nf.box(ax, 39, 21, 18, 7, c, fc=nf.WHITE, fs=10)
    nf.arrow(ax, a, b, color=nf.RED, dashed=True, lw=1.8)
    nf.text(ax, 25, 26.5, "×", fs=16, color=nf.RED, bold=True)
    nf.note(ax, 25, 10, t("같은 낱말이 하나도 없어서\n찾지 못합니다", "no word in common,\nso it is not found"), fs=9.5)
    # dense: vectors close
    a2 = nf.box(ax, 61, 21, 18, 7, q, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    b2 = nf.box(ax, 89, 21, 18, 7, c, fc=nf.WHITE, fs=10)
    nf.arrow(ax, a2, b2, color=nf.GREEN, lw=1.8, both=True)
    nf.text(ax, 75, 26.5, t("뜻이 가까움", "close in meaning"), fs=9.5, color=nf.GREEN, bold=True)
    nf.note(ax, 75, 10, t("임베딩 모델이 둘이 같은 뜻이라고\n배웠다면 찾습니다", "found, if the embedding model has\nlearned that they mean the same"), fs=9.5)


@nf.figure("rrf-hand", size=(8.5, 3.8))
def rrf_hand(ax, t):
    L1, L2 = ["a", "b", "c"], ["b", "c", "a"]
    nf.text(ax, 13, 43, t("첫 목록", "first list"), bold=True, fs=10)
    nf.text(ax, 37, 43, t("둘째 목록", "second list"), bold=True, fs=10)
    colors = {"a": nf.INDIGO_SOFT, "b": nf.AMBER_SOFT, "c": nf.GREEN_SOFT}
    ecs = {"a": nf.INDIGO, "b": nf.AMBER, "c": nf.GREEN}
    pos1, pos2 = {}, {}
    for r, k in enumerate(L1):
        pos1[k] = nf.box(ax, 13, 35 - r * 9, 14, 6.5, f"{r + 1}. {k}", fc=colors[k], ec=ecs[k], fs=10)
    for r, k in enumerate(L2):
        pos2[k] = nf.box(ax, 37, 35 - r * 9, 14, 6.5, f"{r + 1}. {k}", fc=colors[k], ec=ecs[k], fs=10)
    nf.text(ax, 72, 43, t("RRF 점수 = Σ 1 / (60 + 순위)", "RRF score = Σ 1 / (60 + rank)"), bold=True, fs=10)
    r1 = {k: i + 1 for i, k in enumerate(L1)}
    r2 = {k: i + 1 for i, k in enumerate(L2)}
    scores = {k: rrf(r1[k], r2[k]) for k in L1}
    order = sorted(scores, key=scores.get, reverse=True)
    for i, k in enumerate(["a", "b", "c"]):
        y = 35 - i * 9
        nf.text(ax, 72, y, f"{k}:  1/{60 + r1[k]} + 1/{60 + r2[k]} = {scores[k]:.4f}", fs=10, bold=k == order[0])
    ax.plot([57, 57], [14, 40], color=nf.LINE, lw=1.4, ls="--")
    nf.box(ax, 72, 7, 34, 7, t("합친 순위: ", "fused order: ") + ", ".join(order), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    nf.note(ax, 25, 7, t("순위만 씁니다 (점수의 척도는 무시)", "uses only ranks, not scores"), fs=9.5)


@nf.figure("rerank-funnel", size=(8, 3.6))
def rerank_funnel(ax, t):
    ax.add_patch(Polygon([(4, 34), (46, 34), (36, 8), (14, 8)], closed=True, facecolor=nf.INDIGO_SOFT, edgecolor=nf.INDIGO,
                         lw=1.5, zorder=1))
    nf.text(ax, 25, 29, t("문서 모음 전체", "the whole collection"), fs=10)
    nf.text(ax, 24, 20, t("빠른 검색(BM25, 밀집, RRF)이\n후보를 추립니다", "fast search (BM25, dense, RRF)\nnarrows it to candidates"), fs=9.5)
    c = nf.box(ax, 56, 22, 18, 22, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.text(ax, 56, 36.5, t("상위 10~50개", "top 10 to 50"), bold=True, fs=10)
    for k in range(5):
        nf.box(ax, 56, 28 - k * 4.2, 13, 3, "", fc=nf.WHITE, ec=nf.AMBER, lw=1)
    nf.arrow(ax, (41, 22), c, lw=1.8)
    m = nf.box(ax, 82, 22, 22, 14, t("더 느리고 꼼꼼한\n모델이 다시 채점", "a slower, more careful\nmodel re-scores"), fc=nf.GREEN_SOFT, ec=nf.GREEN,
               fs=9.5)
    nf.arrow(ax, c, m, lw=1.8)
    nf.note(ax, 82, 9.5, t("순서가 바뀝니다", "the order changes"), fs=9.5)


@nf.figure("mrr-hand", size=(8, 3.5))
def mrr_hand(ax, t):
    ranks = [1, 2, 4]
    nf.text(ax, 9, 31, t("질문", "question"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 30, 31, t("정답 구절의 순위", "rank of the right passage"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 56, 31, "1 / " + t("순위", "rank"), fs=9.5, color=nf.MUTED)
    for i, r in enumerate(ranks):
        y = 24 - i * 7.5
        nf.text(ax, 9, y, f"{i + 1}", fs=10.5)
        for j in range(1, 6):
            nf.box(ax, 20 + j * 3.6, y, 3.2, 4.4, "", fc=nf.GREEN_SOFT if j == r else nf.WHITE,
                   ec=nf.GREEN if j == r else nf.LINE, lw=1.3)
        nf.text(ax, 20 + r * 3.6, y, str(r), fs=9, bold=True)
        nf.text(ax, 56, y, f"1/{r} = {1 / r:.2f}", fs=10.5)
    nf.box(ax, 85, 16.5, 24, 15, t("MRR =\n(1 + 1/2 + 1/4) ÷ 3\n= 0.58", "MRR =\n(1 + 1/2 + 1/4) ÷ 3\n= 0.58"), fc=nf.GREEN_SOFT,
           ec=nf.GREEN, fs=10, bold=True)
    nf.arrow(ax, (66, 16.5), (72, 16.5), lw=1.6)
    nf.note(ax, 50, 3, t("1등이면 1, 2등이면 1/2, 4등이면 1/4. 평균이 1.0이면 늘 1등입니다",
                         "rank 1 gives 1, rank 2 gives 1/2, rank 4 gives 1/4; an average of 1.0 means always first"), fs=9.5)


@nf.figure("system-bars", size=(8, 3.8), kind="plot")
def system_bars(ax, t):
    names = t(["BM25", "밀집(LSA)", "하이브리드", "하이브리드\n+ 재순위화", "질의 확장\n+ 하이브리드"],
              ["BM25", "dense", "hybrid", "hybrid\n+ rerank", "expanded\n+ hybrid"])
    mrr = [s[3] for s in SYSTEMS]
    cols = [nf.INDIGO] * 4 + [nf.AMBER]
    ax.bar(range(5), mrr, color=cols, width=0.6)
    for i, v in enumerate(mrr):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10.5, fontweight="bold")
    ax.set_xticks(range(5))
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, 1.15)
    nf.style(ax, None, "MRR")
    ax.annotate(t("유의어 사전을 질문을 보며\n만든 누수 때문에 낙관적", "optimistic: the synonym list was\nmade while looking at the questions"), xy=(3.68, 0.8),
                xytext=(1.9, 0.8), fontsize=9.5, color=nf.MUTED, ha="center", arrowprops=dict(arrowstyle="->", color=nf.MUTED))


# ---------------------------------------------------------------- section 4

@nf.figure("multi-hop", size=(8.5, 3.9))
def multi_hop(ax, t):
    nf.text(ax, 50, 43, t("“다트머스 워크숍에 참석한 연구자 중 나중에 퍼셉트론을 비판한 사람은?”",
                          "“Which researcher at the Dartmouth workshop later criticised the perceptron?”"), fs=10, bold=True)
    c1 = nf.box(ax, 20, 23, 28, 10, t("청크 1\n워크숍 참석자 이야기", "chunk 1\nwho attended the workshop"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=9.5)
    c2 = nf.box(ax, 20, 8, 28, 10, t("청크 2\n퍼셉트론 비판 이야기", "chunk 2\nwho criticised the perceptron"), fc=nf.GRAY_SOFT, ec=nf.LINE, fs=9.5)
    nf.note(ax, 20, 33.5, t("청크 하나에는 두 사실이 함께 없습니다", "no single chunk holds both facts"), fs=9.5, color=nf.RED)
    ax.plot([40, 40], [3, 38], color=nf.LINE, lw=1.4, ls="--")
    w = nf.node(ax, 52, 24, "", r=5.5, fc=nf.AMBER)
    nf.text(ax, 52, 24, t("다트머스\n워크숍", "Dartmouth\nworkshop"), fs=8.5, bold=True)
    p = nf.node(ax, 72, 24, "", r=5.5, fc=nf.INDIGO)
    nf.text(ax, 72, 24, t("연구자", "researcher"), fs=8.5, bold=True, color=nf.WHITE)
    s = nf.node(ax, 92, 24, "", r=5.5, fc=nf.GREEN)
    nf.text(ax, 92, 24, t("퍼셉트론", "perceptron"), fs=8.5, bold=True, color=nf.WHITE)
    nf.arrow(ax, p, w, t("참석", "attended"), off=3.2, color=nf.INDIGO, tc=nf.INK, fs=9)
    nf.arrow(ax, p, s, t("비판", "criticised"), off=3.2, color=nf.INDIGO, tc=nf.INK, fs=9)
    nf.note(ax, 72, 10, t("한 점에서 선을 따라 걸으면\n두 사실이 이어집니다", "walking along the lines\njoins the two facts"), fs=9.5, color=nf.GREEN)


@nf.figure("graph-retrieval-steps", size=(8.5, 2.7))
def graph_retrieval_steps(ax, t):
    steps = t([("문서에서\n지식 그래프\n만들기", nf.INDIGO_SOFT, nf.INDIGO), ("관련 개체\n찾기", nf.AMBER_SOFT, nf.AMBER),
               ("선을 따라\n이어진 사실로\n가기", nf.AMBER_SOFT, nf.AMBER), ("부분 그래프를\n문맥으로\n모델에게", nf.GREEN_SOFT, nf.GREEN)],
              [("build a\nknowledge graph\nfrom documents", nf.INDIGO_SOFT, nf.INDIGO), ("find the\nrelevant\nentities", nf.AMBER_SOFT, nf.AMBER),
               ("follow edges\nto connected\nfacts", nf.AMBER_SOFT, nf.AMBER), ("give the subgraph\nto the model\nas context", nf.GREEN_SOFT, nf.GREEN)])
    prev = None
    for k, (s, fc, ec) in enumerate(steps):
        b = nf.box(ax, 13 + k * 25, 14, 21, 14, s, fc=fc, ec=ec, fs=9.5)
        nf.badge(ax, 4.5 + k * 25, 23.5, k + 1, r=2.2, fs=9)
        if prev:
            nf.arrow(ax, prev, b, lw=1.5, gap=0.4)
        prev = b
    nf.note(ax, 50, 3, t("만드는 단계는 비용이 크고 실수하기 쉽습니다", "the building step is expensive and error-prone"), fs=9.5)


# ---------------------------------------------------------------- section 5

@nf.figure("similar-vs-supports", size=(8, 3.4))
def similar_vs_supports(ax, t):
    q = nf.box(ax, 14, 22, 20, 10, t("질문에서 나온\n주장", "a claim from\nthe question"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    s = nf.box(ax, 70, 34, 34, 9, t("비슷한 구절 (단어가 겹침)", "similar passage (shared words)"), fc=nf.INDIGO_SOFT, fs=9.5)
    g = nf.box(ax, 70, 10, 34, 9, t("뒷받침하는 구절", "supporting passage"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, q, s, t("검색이 가져옴", "retrieval brings it"), off=3.8, tc=nf.INK, fs=9)
    nf.arrow(ax, q, g, t("근거", "evidence"), color=nf.GREEN, off=3.8, tc=nf.GREEN, fs=9.5)
    nf.text(ax, 70, 25.5, "≠", fs=22, bold=True, color=nf.RED)
    nf.note(ax, 70, 3.2, t("올바른 대상, 올바른 시점, 모순 없음", "right subject, right time, no contradiction"), fs=9.5, color=nf.GREEN)


@nf.figure("three-checks", size=(8.5, 3.2))
def three_checks(ax, t):
    items = t([("① 인용한 구절이\n실제로 검색되었다", "예: P6을 인용했지만 P5만 검색됨"),
               ("② 인용문이 구절에\n글자 그대로 있다", "예: 인용문이 P4에 없음"),
               ("③ 답의 숫자와 이름이\n인용문에도 있다", "예: 답 2014, 인용문 2012")],
              [("1. the cited passage\nwas retrieved", "e.g. cites P6, only P5 retrieved"),
               ("2. the quote is in the\npassage word for word", "e.g. the quote is not in P4"),
               ("3. every number and name\nis in the quote", "e.g. answer 2014, quote 2012")])
    prev = None
    for k, (s, ex) in enumerate(items):
        b = nf.box(ax, 15 + k * 33, 24, 28, 14, s, fc=nf.INDIGO_SOFT, fs=9.5)
        nf.note(ax, 15 + k * 33, 11.5, ex, fs=9, color=nf.RED)
        if prev:
            nf.arrow(ax, prev, b, lw=1.5, gap=0.4)
        prev = b
    r = nf.box(ax, 50, 3.0, 36, 4.4, t("세 가지를 모두 만족해야 통과", "all three must hold to pass"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5, bold=True)


@nf.figure("check-results", size=(8.5, 4.6))
def check_results(ax, t):
    rows = [(t("다트머스", "Dartmouth"), t("통과", "accept"), "P1"), ("XOR", t("통과", "accept"), "P2"),
            ("AlexNet", t("거부", "reject"), t("틀린 연도", "wrong year")),
            (t("트랜스포머", "Transformer"), t("거부", "reject"), t("지어낸 인용", "made-up quote")),
            ("Deep Blue", t("거부", "reject"), t("엉뚱한 구절", "wrong passage")),
            ("AlphaGo 2016", t("통과", "accept"), "P6"),
            (t("AlphaGo 탐색", "AlphaGo search"), t("통과 (거짓!)", "accept (but false!)"), "P5"),
            (t("역전파", "backpropagation"), t("보류", "abstain"), t("관련 구절 없음", "no passage"))]
    nf.text(ax, 12, 53, t("질문", "question"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 41, 53, t("검사 결과", "verdict"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 72, 53, t("이유 / 인용", "reason / cited"), fs=9.5, color=nf.MUTED)
    for i, (q, v, why) in enumerate(rows):
        y = 47.5 - i * 5.6
        good = i in (0, 1, 5)
        fc, ec = (nf.GREEN_SOFT, nf.GREEN) if good else (nf.AMBER_SOFT, nf.AMBER) if i == 7 else (nf.RED_SOFT, nf.RED)
        nf.text(ax, 4, y, q, ha="left", fs=9.5)
        nf.box(ax, 41, y, 24, 4.4, v, fc=fc, ec=ec, fs=9.5, bold=i == 6, lw=1.3)
        nf.text(ax, 58, y, why, ha="left", fs=9.5, color=nf.MUTED)
    nf.note(ax, 50, 1.5, t("8개 중 4개 통과. 그중 하나는 거짓입니다", "4 of 8 pass, and one of those is false"), fs=9.5)


@nf.figure("false-pass", size=(8.5, 4.0))
def false_pass(ax, t):
    nf.box(ax, 50, 41, 70, 6, t("“AlphaGo는 학습이 아니라 탐색에 의존했나?” → “탐색에 의존했다” [P5]",
                                "“Did AlphaGo rely on search rather than learning?” → “search rather than learning” [P5]"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    p5 = nf.box(ax, 25, 22, 38, 17, "", fc=nf.WHITE, ec=nf.RED)
    nf.text(ax, 25, 28, "P5", bold=True, color=nf.RED)
    nf.text(ax, 25, 20.5, t("Deep Blue에 대한 구절\n“using search rather than learning”", "a passage about Deep Blue\n“using search rather than learning”"), fs=9)
    p6 = nf.box(ax, 75, 22, 38, 17, "", fc=nf.WHITE, ec=nf.GREEN)
    nf.text(ax, 75, 28, "P6", bold=True, color=nf.GREEN)
    nf.text(ax, 75, 20.5, t("AlphaGo는 신경망을\n탐색과 함께 썼다", "AlphaGo used neural networks\ntogether with search"), fs=9)
    nf.text(ax, 25, 11.5, t("검색되었고 정확히 인용됨 → 검사 통과", "retrieved and quoted exactly → passes the check"), fs=9.5, color=nf.RED)
    nf.text(ax, 75, 11.5, t("그러나 이 주장은 거짓입니다", "yet the claim is false"), fs=9.5, color=nf.GREEN, bold=True)
    nf.text(ax, 50, 3.5, t("문자열 검사로는 지지 여부를 알 수 없습니다", "a string check cannot tell whether a passage supports the claim"), fs=9.5, color=nf.MUTED)


# ---------------------------------------------------------------- story box

@nf.figure("story-index-vs-trail", size=(8.5, 3.9))
def story_index_vs_trail(ax, t):
    nf.text(ax, 21, 43, t("알파벳이나 분류표", "Alphabet or class table"), bold=True, color=nf.MUTED)
    nf.text(ax, 72, 43, t("연결로 찾기 (메멕스)", "Finding by links (the memex)"), bold=True, color=nf.INDIGO)
    ax.plot([45, 45], [3, 46], color=nf.LINE, lw=1.4, ls="--")
    # left: a fixed list, one place per document
    for k, s in enumerate(["A", "B", "C", "D", "E"]):
        nf.box(ax, 21, 35 - k * 6, 20, 4.6, s, fc=nf.GRAY_SOFT, ec=nf.LINE, fs=9.5)
    nf.arrow(ax, (3, 35), (3, 11), lw=1.6, color=nf.MUTED, gap=0)
    nf.note(ax, 21, 5.5, t("정해진 자리에서 위에서 아래로 찾습니다", "look down a fixed list, one place per item"), fs=9)
    # right: documents joined into a trail
    pts = [(54, 33), (66, 24), (78, 33), (90, 24)]
    docs = [nf.doc(ax, x, y, w=7, h=9, color=nf.INDIGO) for x, y in pts]
    for a, b in zip(docs, docs[1:]):
        nf.arrow(ax, a, b, color=nf.AMBER, lw=2.4, gap=0.5)
    nf.text(ax, 72, 40.5, t("이름 붙인 길(트레일)", "a named trail"), fs=9.5, color="#b26a00", bold=True)
    nf.text(ax, 72, 13, t("다시 따라가거나 친구에게 복사해 줄 수 있음", "can be followed again or copied to a friend"), fs=9.5)
    nf.note(ax, 72, 5.5, t("부시의 설명을 바탕으로 한 스케치", "a sketch based on Bush's description"), fs=9)


nf.run(__file__)
