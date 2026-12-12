# Concept pictures for the notes of "Copyright, Regulation and the Future".
#   python3 content/ai-law/media/figures.py              draw every picture (Korean and English)
#   python3 content/ai-law/media/figures.py ngram-hand   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (memorization_check.out, risk_tiers.out) or are computed here.
import datetime as dt
import pathlib
import sys

import numpy as np
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

GREY = "#b8bcc8"
EU = nf.BLUE          # the EU is blue in every picture, Korea indigo
KR = nf.INDIGO

# memorization_check.out
OVERLAP = {  # candidate: (1-gram, 2-gram, 4-gram, 8-gram, longest run)
    "copied": (96, 92, 83, 68, 20),
    "paraphrased": (45, 7, 0, 0, 2),
    "unrelated": (53, 6, 0, 0, 2),
}
CONTEXTS = [(1, 60, 1, 0), (2, 93, 6, 25), (3, 99, 23, 100)]   # k, contexts, longest copied run, 4-gram overlap %
SONG_WORDS = 26


# ---------------------------------------------------------------- section 0

@nf.figure("cooking-student", size=(8, 2.9))
def cooking_student(ax, t):
    cols = [(17, t("읽고 배웠다면", "Learned by reading"), t("배운 것은 괜찮을까?", "is that fine?")),
            (50, t("그대로 옮겨 적었다면", "Copied word for word"), t("문장을 그대로 옮겼다면?", "what if the sentences are copied?")),
            (83, t("불법으로 구했다면", "Got the books illegally"), t("불법으로 구해 읽었다면?", "what if they were obtained illegally?"))]
    for x, title, question in cols:
        nf.text(ax, x, 32.5, title, bold=True)
        nf.note(ax, x, 3.6, question, fs=10)
    # 1. books -> student
    nf.doc(ax, 8, 20, w=7, h=9, lines=3)
    nf.doc(ax, 14, 20, w=7, h=9, lines=3)
    nf.person(ax, 27, 14, s=11)
    nf.arrow(ax, (18.5, 20), (23.5, 20), lw=1.8, color=nf.INDIGO)
    nf.note(ax, 18, 10, t("요리책 수만 권", "thousands of cookbooks"), fs=9)
    # 2. a copy
    a = nf.doc(ax, 41, 20, w=8, h=10, lines=3)
    b = nf.doc(ax, 59, 20, w=8, h=10, lines=3, color=nf.AMBER)
    nf.arrow(ax, a, b, t("복사", "copy"), lw=1.8, color=nf.AMBER, off=3.8)
    nf.note(ax, 50, 10, t("원본 → 똑같은 문장", "original → identical sentences"), fs=9)
    # 3. a book got illegally
    nf.doc(ax, 76, 20, w=8, h=10, lines=3, color=nf.RED)
    nf.arrow(ax, (81, 20), (87, 20), lw=1.8, color=nf.RED)
    nf.person(ax, 92, 14, s=11)
    nf.note(ax, 84, 10, t("불법 복제본", "a pirated copy"), fs=9, color=nf.RED)


# ---------------------------------------------------------------- the story box: how long the rights last

@nf.figure("story-lifecycle", size=(8.5, 3.0))
def story_lifecycle(ax, t):
    x0, k = 24, 1.6                                   # years -> units

    def bar(y, a, b, s, fc, ec, dashed=False):
        return nf.box(ax, x0 + k * (a + b) / 2, y, k * (b - a), 6.5, s, fc=fc, ec=ec, dashed=dashed, fs=10)

    nf.text(ax, 2, 31, t("1710년 영국의 앤 여왕법", "Statute of Anne, Britain, 1710"), bold=True, ha="left")
    nf.text(ax, 2, 21, t("새 책", "A new book"), bold=True, ha="left")
    bar(21, 0, 14, t("저자 14년", "author: 14 years"), nf.AMBER_SOFT, nf.AMBER)
    bar(21, 14, 28, t("살아 있으면 14년 더", "if alive: 14 more"), nf.AMBER_SOFT, nf.AMBER, dashed=True)
    nf.box(ax, x0 + k * 28 + 12, 21, 21, 6.5, t("누구나 씀", "free for all"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.text(ax, 2, 11, t("이미 나온 책", "Book already\nin print"), bold=True, ha="left", fs=10)
    bar(11, 0, 21, t("21년", "21 years"), nf.AMBER_SOFT, nf.AMBER)
    nf.box(ax, x0 + k * 21 + 12, 11, 21, 6.5, t("누구나 씀", "free for all"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    for y_ in (0, 14, 21, 28):
        nf.note(ax, x0 + k * y_, 4.5, str(y_), fs=9)
    nf.note(ax, 2, 4.5, t("출판 뒤 햇수", "years after publication"), fs=9, ha="left")


# ---------------------------------------------------------------- section 1

@nf.figure("read-vs-copy", size=(8, 3.1))
def read_vs_copy(ax, t):
    nf.arrow(ax, (14, 17), (86, 17), both=True, color=nf.MUTED, lw=2)
    nf.box(ax, 15, 29, 24, 8, t("책을 읽고 배우기", "reading and learning"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.box(ax, 85, 29, 24, 8, t("책을 복사해서 팔기", "copying and selling"), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.arrow(ax, (15, 24.5), (15, 18.5), lw=1.4, color=nf.GREEN, gap=0)
    nf.arrow(ax, (85, 24.5), (85, 18.5), lw=1.4, color=nf.RED, gap=0)
    ax.plot([50, 50], [8, 25], color=nf.RED, lw=2, linestyle="--", zorder=1)
    nf.text(ax, 50, 28.5, t("저작권이 긋는 선", "the line copyright draws"), bold=True, color=nf.RED, fs=10.5)
    nf.box(ax, 50, 9.5, 34, 7, t("AI: 선이 어디인지 정해지는 중", "AI: where is the line? still being settled"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)


@nf.figure("three-questions", size=(8.5, 3.3))
def three_questions(ax, t):
    nf.cylinder(ax, 11, 25, w=13, h=13, label=t("저작물", "works"))
    nf.robot(ax, 46, 25, s=11, label=t("모델", "model"))
    nf.doc(ax, 82, 25, w=10, h=12, lines=3, color=nf.AMBER)
    nf.text(ax, 82, 14.5, t("출력", "output"), fs=9.5)
    nf.arrow(ax, (19, 25), (39.5, 25), t("복사해서 학습", "copied to train"), lw=1.8, color=nf.INDIGO, off=3)
    nf.arrow(ax, (52, 25), (75, 25), t("글을 내놓음", "writes text"), lw=1.8, color=nf.INDIGO, off=3)
    nf.badge(ax, 29.5, 33, 1, r=2.4)
    nf.badge(ax, 63.5, 33, 2, r=2.4)
    nf.badge(ax, 82, 33.5, 3, r=2.4)
    qs = [(2, 1, t("학습 자체가\n적법한가?", "Is the training\nitself lawful?")),
          (35, 2, t("출력이 저작물과 닮았다면\n침해인가?", "If the output resembles a work,\nis it infringement?")),
          (68, 3, t("AI가 만든 결과물을\n저작물로 보호할 수 있나?", "Can what the AI made be\nprotected by copyright?"))]
    for x, n, q in qs:
        nf.badge(ax, x + 2.6, 5, n, r=2.4, fs=10.5)
        nf.text(ax, x + 6.5, 5, q, ha="left", fs=9.5)


# ---------------------------------------------------------------- section 2

@nf.figure("ngram-hand", size=(8.5, 4.2))
def ngram_hand(ax, t):
    orig = "the old mill by the river".split()
    out = "the old mill by the sea".split()
    x0, pitch = 11, 9.4
    nf.text(ax, 2, 41, t("원본", "original"), ha="left", fs=10, bold=True)
    nf.text(ax, 2, 31, t("출력", "output"), ha="left", fs=10, bold=True)
    for i, w in enumerate(orig):
        nf.box(ax, x0 + i * pitch + 5, 41, 8.6, 5.5, w, fc=nf.WHITE, ec=nf.INDIGO, fs=10)
    for i, w in enumerate(out):
        bad = i == 5
        nf.box(ax, x0 + i * pitch + 5, 31, 8.6, 5.5, w, fc=nf.RED_SOFT if bad else nf.GREEN_SOFT,
               ec=nf.RED if bad else nf.GREEN, fs=10)
    # the longest common run
    ax.plot([x0 + 0.4, x0 + 5 * pitch - 0.8], [36.2, 36.2], color=nf.AMBER, lw=3, solid_capstyle="round")
    nf.text(ax, x0 + 2.5 * pitch, 45.7, t("가장 긴 공통 구간 = 5단어", "longest run = 5 words"), fs=9.5, color="#b26a00", bold=True)
    # the four 3-grams, each as a bar under the words it covers
    for j in range(4):
        gram = " ".join(out[j:j + 3])
        ok = j < 3
        y = 22 - j * 5.6
        nf.box(ax, x0 + j * pitch + 1.5 * pitch + 0.2, y, 3 * pitch - 1.0, 4.4, gram, fc=nf.GREEN_SOFT if ok else nf.RED_SOFT,
               ec=nf.GREEN if ok else nf.RED, fs=9.5)
        nf.text(ax, 69, y, t("있음", "found") if ok else t("없음", "not found"), fs=9.5, ha="left",
                color=nf.GREEN if ok else nf.RED, bold=True)
    nf.box(ax, 91, 18, 15, 14, t("3 ÷ 4\n= 0.75\n= 75%", "3 ÷ 4\n= 0.75\n= 75%"), fc=nf.WHITE, ec=nf.AMBER, fs=11, bold=True)
    nf.note(ax, 91, 8.5, t("n-그램 겹침", "3-gram overlap"), fs=9)


@nf.figure("overlap-bars", size=(8, 3.8), kind="plot")
def overlap_bars(ax, t):
    ns = [1, 2, 4, 8]
    names = [("copied", t("베낌 (단어 하나만 바꿈)", "copied (1 word changed)"), nf.RED),
             ("paraphrased", t("바꿔 쓰기", "paraphrased"), nf.BLUE),
             ("unrelated", t("무관한 글", "unrelated"), GREY)]
    w = 0.26
    for k, (key, label, colour) in enumerate(names):
        vals = OVERLAP[key][:4]
        xs = np.arange(4) + (k - 1) * w
        bars = ax.bar(xs, vals, w * 0.92, color=colour, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v}%", ha="center", va="bottom", fontsize=9, color=nf.INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels([t(f"{n}-그램", f"{n}-gram") for n in ns])
    ax.set_ylim(0, 135)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=3, columnspacing=1.2, handlelength=1.2)
    nf.style(ax, t("덩어리 크기 n (연속한 단어 수)", "chunk size n (consecutive words)"), t("겹침 (%)", "overlap (%)"))
    ax.text(-0.45, 108, t("1-그램: 무관한 글도 53% (흔한 단어 때문)", "1-gram: even an unrelated text reaches 53% (common words)"),
            fontsize=9.5, color=nf.MUTED, ha="left", va="bottom")


@nf.figure("memorise-context", size=(8, 3.8), kind="plot")
def memorise_context(ax, t):
    ks = [c[0] for c in CONTEXTS]
    runs = [c[2] for c in CONTEXTS]
    ax.bar(ks, runs, 0.55, color=nf.AMBER)
    for k, nctx, run, ov in CONTEXTS:
        ax.text(k, run + 0.8, t(f"{run}단어", f"{run} word" + ("" if run == 1 else "s")), ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.text(k, max(run, 3) + 4, t(f"4-그램 겹침 {ov}%", f"4-gram overlap {ov}%"), ha="center", va="bottom", fontsize=9, color=nf.MUTED)
    ax.axhline(SONG_WORDS, color=nf.RED, lw=1.4, linestyle="--")
    ax.text(0.55, SONG_WORDS + 0.6, t("노래 전체 = 26단어", "the whole song = 26 words"), fontsize=9.5, color=nf.RED, va="bottom")
    ax.set_xticks(ks)
    ax.set_xticklabels([t(f"{k}단어\n(외운 문맥 {n}개)", f"{k} word{'s' if k > 1 else ''}\n({n} contexts)") for k, n, _, _ in CONTEXTS])
    ax.set_ylim(0, 33)
    ax.set_xlim(0.4, 3.6)
    nf.style(ax, t("모델이 보는 문맥 길이 k", "context length k the model looks at"),
             t("노래에서 그대로 베낀 가장 긴 구간 (단어)", "longest run copied from the song (words)"))


# ---------------------------------------------------------------- section 3

@nf.figure("eu-opt-out", size=(8, 3.6))
def eu_opt_out(ax, t):
    a = nf.box(ax, 15, 22, 24, 11, t("웹의 글을\n학습에 쓰고 싶다", "Want to train\non web text"), fc=nf.WHITE, ec=nf.INDIGO, fs=10)
    q = nf.box(ax, 50, 22, 28, 15, t("저작권자가 기계가 읽을 수\n있는 방식으로 거부했나?\n(옵트아웃)", "Did the owner object in a\nmachine-readable way?\n(opt-out)"),
               fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    yes = nf.box(ax, 86, 34, 25, 9, t("이 예외로는 안 됨", "not covered by the exception"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    no = nf.box(ax, 86, 10, 25, 9, t("텍스트·데이터 마이닝 허용", "text and data mining allowed"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, a, q, lw=1.8)
    nf.arrow(ax, q, yes, t("예", "yes"), color=nf.RED, lw=1.8, off=2.2, tc=nf.RED)
    nf.arrow(ax, q, no, t("아니오", "no"), color=nf.GREEN, lw=1.8, off=-2.8, tc=nf.GREEN)
    nf.note(ax, 50, 3.5, t("유럽연합: 저작권 지침 2019/790 제4조", "European Union: copyright directive 2019/790, Article 4"))
    nf.text(ax, 50, 42, "EU", bold=True, color=EU)


@nf.figure("two-sides", size=(8.5, 3.4))
def two_sides(ax, t):
    left = nf.box(ax, 19, 24, 34, 26, t("개발자와 많은 연구자\n\n작품에서 통계적 규칙을\n배우는 것은 사람이\n책을 읽는 것과 같다.\n모든 것에 허락을 받는\n것은 불가능하다.",
                                        "Developers and many researchers\n\nLearning statistical patterns is\nlike a person reading books.\nAsking permission for\neverything is impossible."),
                  fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    right = nf.box(ax, 81, 24, 34, 26, t("작가, 예술가, 출판사\n\n동의도 대가도 없이\n자기 작품이 자신과\n경쟁하는 제품을\n만드는 데 쓰인다.",
                                         "Authors, artists, publishers\n\nTheir work is used without\nconsent or payment to build\nproducts that compete\nwith them."),
                   fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    mid = nf.box(ax, 50, 24, 20, 26, t("시도되는 길\n\n라이선스 계약\n옵트아웃 등록부\n보상 제도", "Ways being tried\n\nlicence deals\nopt-out registries\ncompensation schemes"),
                 fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, left, mid, lw=1.8, color=nf.MUTED)
    nf.arrow(ax, right, mid, lw=1.8, color=nf.MUTED)
    nf.note(ax, 50, 4.2, t("양쪽 주장에 모두 일리가 있어, 두 논리를 모두 설명해 볼 수 있어야 합니다",
                         "both sides have a point, so be able to explain both lines of reasoning"), fs=10)


# ---------------------------------------------------------------- section 4

@nf.figure("risk-pyramid", size=(8.5, 4.4))
def risk_pyramid(ax, t):
    tiers = [(nf.RED_SOFT, nf.RED, t("수용할 수 없는 위험", "Unacceptable risk"),
              t("사회적 점수 매기기, 직장·학교 감정 인식", "social scoring, emotion recognition at work or school"),
              t("금지 (2025-02-02부터)", "banned (from 2025-02-02)")),
             (nf.AMBER_SOFT, nf.AMBER, t("고위험", "High risk"),
              t("채용, 교육, 신용, 법 집행 ...", "hiring, education, credit, law enforcement ..."),
              t("위험 관리, 문서화, 사람의 감독 ...", "risk management, records, human oversight ...")),
             (nf.BLUE_SOFT, nf.BLUE, t("투명성 위험", "Transparency risk"),
              t("챗봇, 딥페이크, AI 콘텐츠", "chatbots, deepfakes, AI content"),
              t("AI임을 알리고 합성 콘텐츠 표시", "say it is AI, mark synthetic content")),
             (nf.GREEN_SOFT, nf.GREEN, t("최소 위험", "Minimal risk"),
              t("스팸 필터, 게임 AI", "spam filters, game AI"),
              t("추가 의무 없음", "no extra duties"))]
    top, rowh, apex = 46.6, 10.8, 4.0
    hw = lambda y: apex + (top - y) * (22 - apex) / (4 * rowh)          # noqa: E731
    for i, (fc, ec, name, ex, duty) in enumerate(tiers):
        y1, y0 = top - i * rowh, top - (i + 1) * rowh + 0.8
        ax.add_patch(Polygon([(24 - hw(y1), y1), (24 + hw(y1), y1), (24 + hw(y0), y0), (24 - hw(y0), y0)], closed=True,
                             facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=2))
        nf.badge(ax, 24, (y1 + y0) / 2, i + 1, r=2.3, fc=ec, tc=nf.WHITE)
        nf.text(ax, 50, y1 - 2.8, name, bold=True, ha="left", fs=10.5, color=nf.INK)
        nf.text(ax, 50, y1 - 6.1, ex, ha="left", fs=9, color=nf.MUTED)
        nf.text(ax, 50, y1 - 8.7, t("의무: ", "duty: ") + duty, ha="left", fs=9)
    nf.text(ax, 4, 49.8, t("위험이 클수록 의무가 큽니다", "more risk, more duties"), ha="left", fs=9.5, color=nf.MUTED)


def _d(s):
    return dt.date.fromisoformat(s)


@nf.figure("omnibus-shift", size=(8.5, 3.7))
def omnibus_shift(ax, t):
    d0, d1 = _d("2026-07-01"), _d("2028-10-01")
    xa, xb = 32, 96
    X = lambda s: xa + (xb - xa) * ((_d(s) - d0).days / (d1 - d0).days)        # noqa: E731
    rows = [(t("고위험: 부속서 III 분야\n(채용, 교육, 신용 ...)", "High risk: Annex III areas\n(hiring, education, credit ...)"),
             "2026-08-02", "2027-12-02", 33),
            (t("고위험: 부속서 I 제품\n(안전 부품)", "High risk: Annex I products\n(safety components)"),
             "2027-08-02", "2028-08-02", 22),
            (t("제50조 2항\n(AI 콘텐츠 표시)", "Article 50(2)\n(marking AI content)"),
             "2026-08-02", "2026-12-02", 11)]
    for y in (0,):
        pass
    for year in ("2027-01-01", "2028-01-01"):
        ax.plot([X(year)] * 2, [3.5, 40], color=nf.LINE, lw=1, zorder=0)
        nf.note(ax, X(year), 1.8, year[:4], fs=9.5)
    ax.plot([X("2026-12-11")] * 2, [3.5, 40], color=nf.RED, lw=1.4, linestyle="--", zorder=1)
    nf.text(ax, X("2026-12-11"), 42.2, t("기준일 2026-12-11", "as of 2026-12-11"), fs=9.5, color=nf.RED, bold=True)
    for label, a, b, y in rows:
        nf.text(ax, 2, y, label, ha="left", fs=9.5, bold=True)
        nf.node(ax, X(a), y, r=1.2, fc=GREY)
        nf.arrow(ax, (X(a) + 1.8, y), (X(b) - 1.0, y), lw=2.2, color=nf.AMBER, gap=0)
        nf.node(ax, X(b), y, r=1.2, fc=nf.AMBER)
        nf.text(ax, X(a), y - 4.8, f"{t('원래', 'was')} {a}", fs=9, color=nf.MUTED, bg=nf.PAPER, ha="left" if a != "2027-08-02" else "center")
        nf.text(ax, X(b), y + 4.2, f"{b}", fs=9, bold=True, bg=nf.PAPER, ha="center" if b != "2028-08-02" else "right")


# ---------------------------------------------------------------- section 5

@nf.figure("korea-timeline", size=(8, 3.1))
def korea_timeline(ax, t):
    stops = [(12, "2024-12-26", t("국회 통과", "passed by the\nNational Assembly")),
             (37, "2025-01-21", t("공포", "promulgated")),
             (62, "2026-01-22", t("시행", "takes effect"))]
    ax.plot([6, 94], [22, 22], color=nf.MUTED, lw=2, zorder=1)
    for x, d, label in stops:
        nf.node(ax, x, 22, r=2.3, fc=KR if x != 62 else nf.GREEN)
        nf.text(ax, x, 29.5, d, bold=True, fs=10.5)
        nf.text(ax, x, 15.2, label, fs=9.5)
    nf.box(ax, 84, 22, 24, 11, t("유예 기간\n적어도 1년", "grace period\nat least 1 year"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10, dashed=True)
    nf.arrow(ax, (64.6, 22), (71.5, 22), lw=2, color=nf.MUTED, gap=0)
    nf.note(ax, 84, 11.5, t("과태료를 원칙적으로\n부과하지 않음", "fines in principle\nnot imposed"), fs=9)
    nf.note(ax, 50, 3.5, t("과태료는 최대 3천만 원. 간격은 실제 날짜 비율이 아닙니다", "fines up to 30 million won. Spacing is not to scale"), fs=9.5)


@nf.figure("agent-thresholds", size=(8.5, 3.6))
def agent_thresholds(ax, t):
    nf.text(ax, 30, 40.2, t("국내에 사무소가 없는 해외 사업자", "A foreign provider with no office in Korea"), bold=True, fs=10.5)
    conds = [t("전년도 총매출\n1조 원 초과", "previous-year total revenue\nover 1 trillion won"),
             t("전년도 AI 서비스 매출\n100억 원 초과", "previous-year AI service revenue\nover 10 billion won"),
             t("직전 연도 말 3개월\n일평균 국내 이용자 100만 명 초과", "average daily Korean users\nover 1 million in the last 3 months of the year")]
    res = nf.box(ax, 83, 19, 28, 13, t("국내 대리인을\n두어야 함", "must appoint a\ndomestic agent"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=11, bold=True)
    for i, c in enumerate(conds):
        y = 30 - i * 11
        b = nf.box(ax, 30, y, 50, 8, c, fc=nf.WHITE, ec=nf.INDIGO, fs=10)
        nf.arrow(ax, b, res, lw=1.6, color=nf.MUTED)
        if i:
            nf.text(ax, 30, y + 5.5, t("또는", "or"), fs=9.5, color=nf.MUTED, bold=True)
    nf.note(ax, 83, 8.5, t("셋 중 하나만 넘어도 됩니다", "any one of the three is enough"), fs=9.5)


# ---------------------------------------------------------------- section 6

@nf.figure("classifier-questions", size=(9, 4.6))
def classifier_questions(ax, t):
    qs = [(t("금지된 관행인가?", "A banned practice?"), t("금지", "banned"), nf.RED, t("직원의 감정을 읽는 AI", "reading employees' emotions")),
          (t("고위험 분야인가?", "A high-risk area?"), t("고위험", "high risk"), nf.AMBER, t("채용, 신용 평가, 시험 채점", "hiring, credit scoring, grading")),
          (t("제품 안전 부품인가?", "A product safety part?"), t("고위험 (제품)", "high risk (product)"), nf.AMBER, t("의료 영상 판독기", "medical image reader")),
          (t("사람과 대화하는가?", "Talks with people?"), t("투명성", "transparency"), nf.BLUE, t("고객 응대 챗봇", "customer-service chatbot")),
          (t("콘텐츠를 만드는가?", "Creates content?"), t("투명성", "transparency"), nf.BLUE, t("AI 이미지 생성기", "AI image generator"))]
    top, pitch = 45, 8.3
    prev = None
    soft = {nf.RED: nf.RED_SOFT, nf.AMBER: nf.AMBER_SOFT, nf.BLUE: nf.BLUE_SOFT}
    for i, (q, res, col, ex) in enumerate(qs):
        y = top - i * pitch
        b = nf.box(ax, 16, y, 26, 6, q, fc=nf.WHITE, ec=nf.INDIGO, fs=10)
        nf.badge(ax, 1.9 + 1, y, i + 1, r=1.9, fs=9.5)
        if prev:
            nf.arrow(ax, prev, b, lw=1.5, color=nf.MUTED, gap=0.2)
            nf.text(ax, 20.5, (y + 4 + 3 + 0.0) if False else y + pitch / 2, t("아니오", "no"), fs=9, color=nf.MUTED, ha="left")
        r = nf.box(ax, 55, y, 24, 6, res, fc=soft[col], ec=col, fs=10, bold=True)
        nf.arrow(ax, b, r, t("예", "yes"), lw=1.5, color=col, off=2.0, tc=col)
        nf.text(ax, 69.5, y, ex, ha="left", fs=9.5, color=nf.MUTED)
        prev = b
    y = top - 5 * pitch
    last = nf.box(ax, 55, y, 24, 6, t("최소", "minimal"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    nf.arrow(ax, prev, last, t("아니오", "no"), lw=1.5, color=nf.GREEN, off=2.0, tc=nf.GREEN)
    nf.text(ax, 69.5, y, t("스팸 필터, 게임 속 상대 AI", "spam filter, game opponent"), ha="left", fs=9.5, color=nf.MUTED)
    nf.note(ax, 16, y, t("가장 심각한 등급부터 묻습니다", "ask from the most serious tier down"), fs=9.5)


@nf.figure("days-count", size=(8, 3.3))
def days_count(ax, t):
    xa, xb, xc = 10, 72, 90                           # not to scale: 9 days would be a speck
    ax.plot([xa, xc], [18, 18], color=nf.MUTED, lw=2.2, zorder=1)
    for x, col in ((xa, nf.RED), (xb, nf.GREEN), (xc, nf.MUTED)):
        nf.node(ax, x, 18, r=1.5, fc=col)
    nf.text(ax, xa, 12, t("2026-12-11\n기준일", "2026-12-11\nstart date"), fs=9.5, bold=True, color=nf.RED)
    nf.text(ax, xb, 12, "2027-12-02", fs=9.5, bold=True, color=nf.GREEN)
    nf.text(ax, xc, 12, "2027-12-11", fs=9.5, color=nf.MUTED)
    nf.arrow(ax, (xa, 32), (xc, 32), both=True, lw=1.6, color=nf.MUTED, gap=0)
    nf.text(ax, 50, 35.5, t("365일 (기준일부터 1년 뒤 같은 날까지)", "365 days (from the start date to the same date a year later)"), fs=10)
    nf.arrow(ax, (xb, 24), (xc, 24), both=True, lw=1.4, color=nf.RED, gap=0)
    nf.text(ax, (xb + xc) / 2, 27.3, t("9일", "9 days"), fs=9.5, color=nf.RED, bold=True)
    nf.box(ax, 40, 3.8, 52, 6, t("365 − 9 = 356일 (고위험, 부속서 III)", "365 − 9 = 356 days (high risk, Annex III)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.note(ax, 86, 3.8, t("간격은 비례하지 않음", "not to scale"), fs=9)


# ---------------------------------------------------------------- section 7

@nf.figure("augment-vs-automate", size=(8.5, 3.8))
def augment_vs_automate(ax, t):
    nf.text(ax, 50, 42.3, t("한 직업은 여러 과제의 묶음입니다", "A job is a bundle of tasks"), bold=True, fs=10.5)
    nf.text(ax, 2, 33, t("원래", "before"), ha="left", bold=True, fs=10)
    nf.text(ax, 2, 20, t("증강", "augmentation"), ha="left", bold=True, fs=10)
    nf.text(ax, 2, 7, t("자동화", "automation"), ha="left", bold=True, fs=10)
    xs = [34, 48, 62, 76]
    for x in xs:
        nf.box(ax, x, 33, 11, 7, t("과제", "task"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10)
    for i, x in enumerate(xs):
        if i < 2:
            nf.box(ax, x, 20, 11, 7, "AI", fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10, bold=True)
        else:
            nf.box(ax, x, 20, 11, 7, t("사람", "person"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
        nf.box(ax, x, 7, 11, 7, "AI", fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10, bold=True)
    nf.note(ax, 91, 20, t("사람은 더\n가치 있는\n일을", "people do\nmore valuable\nwork"), fs=9.5)
    nf.note(ax, 91, 7, t("그 일을 하던\n사람이 필요\n없어짐", "the person who\ndid it is no\nlonger needed"), fs=9.5)


@nf.figure("education-shift", size=(8.5, 2.9))
def education_shift(ax, t):
    nf.text(ax, 2, 28, t("규칙", "Rules"), bold=True, ha="left")
    a = nf.box(ax, 30, 28, 22, 8, t("AI를 금지", "ban AI"), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    b = nf.box(ax, 72, 28, 40, 8, t("언제 어떻게 쓸 수 있는지 규칙을 만듦", "write rules for when and how it may be used"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, a, b, t("옮겨 가는 중", "shifting"), lw=2, color=nf.MUTED, off=3.2)
    nf.text(ax, 2, 9, t("평가", "Assessment"), bold=True, ha="left")
    nf.text(ax, 46, 17.5, t("이해를 확인하는 방식으로", "toward checking understanding"), fs=10, color=nf.MUTED)
    for x, s_ in [(26, t("구술 시험", "oral exams")), (46, t("수업 중 과제", "in-class tasks")), (68, t("작업 과정 기록", "records of the process"))]:
        nf.box(ax, x, 9, 19 if x != 68 else 22, 8, s_, fc=nf.WHITE, ec=nf.INDIGO, fs=10)
    nf.box(ax, 90.5, 9, 15, 8, t("AI 활용 능력도 가르침", "teach AI skills too"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)


# ---------------------------------------------------------------- section 8

@nf.figure("rules-along-pipeline", size=(9, 4.4))
def rules_along_pipeline(ax, t):
    stages = [(17, t("데이터 모으기", "Collect data")), (53, t("모델 만들고 검사", "Build and test")), (85, t("내놓고 쓰기", "Release and use"))]
    boxes = [nf.box(ax, x, 41, 26, 8, s, fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=11, bold=True) for x, s in stages]
    nf.arrow(ax, boxes[0], boxes[1], lw=2, color=nf.INDIGO)
    nf.arrow(ax, boxes[1], boxes[2], lw=2, color=nf.INDIGO)
    rules = {0: [(1, t("해를 입을 사람, 빠진 사람은?", "who may be harmed or missing?")),
                 (3, t("개인정보는 꼭 필요한 만큼만", "personal data: only what is needed")),
                 (4, t("출처와 조건을 기록", "record sources and terms"))],
             1: [(2, t("집단별로, 여러 잣대로 재기", "measure by group, several ways")),
                 (3, t("모델이 외웠는지 검사", "check whether it memorised"))],
             2: [(5, t("적용되는 법과\n날짜 확인", "check which laws\napply, and from when"))]}
    for i, items in rules.items():
        x = stages[i][0]
        for j, (n, s) in enumerate(items):
            y = 30 - j * 7.2
            nf.badge(ax, x - 14, y, n, r=2.2, fs=10)
            nf.text(ax, x - 10.5, y, s, ha="left", fs=9)
    bar = nf.box(ax, 50, 6, 94, 7, "", fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.badge(ax, 8, 6, 6, r=2.2, fc=nf.AMBER)
    nf.text(ax, 12.5, 6, t("영향을 받는 사람들을 처음부터 끝까지 함께 참여시키기", "involve the affected people from start to finish"), ha="left", fs=10)


nf.run(__file__)
