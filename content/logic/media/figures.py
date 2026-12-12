# Concept pictures for the notes of "Knowledge representation and logical reasoning".
#   python3 content/logic/media/figures.py              draw every picture (Korean and English)
#   python3 content/logic/media/figures.py whale-syllogism    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (truth_tables_by_hand.out, model_checking.out,
# expert_system.out) or are computed here.
import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# the Wumpus corner of model_checking.py: P = pit, B = breeze; the three models that survive (from model_checking.out)
SYMBOLS = ["P12", "P22", "P21", "P31", "B11", "B21"]
MODELS = [(False, True, False, True, False, True),
          (False, True, False, False, False, True),
          (False, False, False, True, False, True)]


def tf(v):
    return "T" if v else "F"


# ---------------------------------------------------------------- section 0

@nf.figure("whale-syllogism", size=(8, 3.3))
def whale_syllogism(ax, t):
    p1 = nf.box(ax, 27, 28, 46, 8.5, t("모든 포유류는 새끼에게 젖을 먹인다", "All mammals feed their young with milk"),
                fs=10.5, fc=nf.BLUE_SOFT, ec=nf.BLUE)
    p2 = nf.box(ax, 27, 14.5, 46, 8.5, t("고래는 포유류이다", "A whale is a mammal"), fs=10.5,
                fc=nf.BLUE_SOFT, ec=nf.BLUE)
    c = nf.box(ax, 76, 21, 40, 12, t("그러므로 고래는\n새끼에게 젖을 먹인다", "Therefore a whale feeds\nits young with milk"),
               fs=10.5, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, p1, c, color=nf.GREEN, lw=2)
    nf.arrow(ax, p2, c, color=nf.GREEN, lw=2)
    nf.note(ax, 27, 38.5, t("이미 아는 것 (전제)", "what we already know (premises)"))
    nf.note(ax, 76, 38.5, t("반드시 따라 나오는 것", "what must follow"))
    nf.note(ax, 50, 4, t("전제가 참이면 결론은 틀릴 수 없고, \"이 두 문장에서 나왔다\"는 이유가 붙습니다.",
                         "If the premises are true the conclusion cannot be wrong, and it comes with its reason."))


# ---------------------------------------------------------------- section 1

@nf.figure("tell-ask-loop", size=(8, 3.4))
def tell_ask_loop(ax, t):
    pc = nf.box(ax, 13, 25, 20, 10, t("지각", "percept"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    kb = nf.box(ax, 50, 25, 26, 16, t("지식 베이스\n사실 · 규칙", "knowledge base\nfacts · rules"), fc=nf.INDIGO_SOFT,
                bold=True)
    ac = nf.box(ax, 87, 25, 20, 10, t("행동", "action"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, pc, kb, "TELL", color=nf.INDIGO, lw=2)
    nf.arrow(ax, kb, ac, "ASK", color=nf.INDIGO, lw=2)
    nf.note(ax, 80, 35.5, t("\"지금 무엇을 해야 하지?\"", "\"what should I do now?\""))
    nf.arrow(ax, ac.B, (50, 16.5), "TELL", color=nf.MUTED, rad=-0.3, dashed=True, off=-2.4)
    nf.note(ax, 50, 3.5, t("지각을 넣고, 물어보고, 한 행동도 다시 넣습니다.  개념을 보여 주는 스케치입니다.",
                           "Tell it the percept, ask, then tell it the action too.  A sketch of the idea."))


@nf.figure("recipe-vs-knowledge", size=(8, 3.8))
def recipe_vs_knowledge(ax, t):
    nf.text(ax, 25, 43, t("순서를 외운다 (절차적)", "memorise the order (procedural)"), bold=True)
    steps = t(["양파 썰기", "볶기", "…"], ["chop onion", "fry", "…"])
    prev = None
    for k, s in enumerate(steps):
        b = nf.box(ax, 25, 33 - k * 9.5, 22, 7, s, fs=10, fc=nf.GRAY_SOFT, ec=nf.MUTED)
        if prev:
            nf.arrow(ax, prev, b, lw=1.3, color=nf.MUTED)
        prev = b
    nf.text(ax, 75, 43, t("지식을 갖고 판단한다 (선언적)", "hold knowledge and decide (declarative)"), bold=True)
    kb = nf.box(ax, 75, 31, 30, 12, t("재료가 있다\n요리 원리를 안다", "these are the ingredients\nthe principles of cooking"),
                fs=10, fc=nf.INDIGO_SOFT)
    act = nf.box(ax, 75, 15, 30, 7, t("그때그때 판단", "decide each time"), fs=10, fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, kb, act, color=nf.INDIGO)
    nf.line(ax, (50, 4), (50, 44), color=nf.LINE, lw=1, dashed=True)
    nf.note(ax, 25, 3.5, t("바뀌면: 순서를 새로 외움", "when things change: learn a new order"), color=nf.RED)
    nf.note(ax, 75, 3.5, t("바뀌면: 지식만 고침", "when things change: fix the knowledge"), color=nf.GREEN)


# ---------------------------------------------------------------- section 2

@nf.figure("implication-promise", size=(8.5, 3.7))
def implication_promise(ax, t):
    nf.text(ax, 50, 41, t("약속: \"비가 오면(P) 길이 젖는다(Q)\"", "\"if it rains (P) the road gets wet (Q)\""),
            bold=True)
    cases = [
        (True, True, t("비가 왔고\n길이 젖었다", "it rained,\nthe road is wet")),
        (True, False, t("비가 왔는데\n길이 안 젖었다", "it rained,\nthe road is dry")),
        (False, True, t("비가 안 왔고\n길이 젖었다", "no rain,\nthe road is wet")),
        (False, False, t("비가 안 왔고\n길이 안 젖었다", "no rain,\nthe road is dry")),
    ]
    for k, (p, q, s) in enumerate(cases):
        x = 13 + k * 24.7
        ok = (not p) or q
        nf.box(ax, x, 21.5, 22, 28, "", fc=nf.GREEN_SOFT if ok else nf.RED_SOFT, ec=nf.GREEN if ok else nf.RED)
        nf.badge(ax, x - 8.5, 31.5, k + 1, r=2.2)
        nf.text(ax, x, 29.5, f"P = {tf(p)}   Q = {tf(q)}", fs=10, bold=True)
        nf.text(ax, x, 22.5, s, fs=10)
        nf.text(ax, x, 15, t("약속 지켜짐", "promise kept") if ok else t("약속 깨짐", "promise broken"), fs=10.5,
                color=nf.GREEN if ok else nf.RED, bold=True)
        nf.text(ax, x, 10.5, f"P ⇒ Q = {tf(ok)}", fs=10.5, bold=True, color=nf.GREEN if ok else nf.RED)
    nf.note(ax, 50, 2.6, t("3, 4번은 비가 오지 않아 약속이 시험받지 않았으므로 참입니다.",
                             "In 3 and 4 it did not rain, so the promise was never tested: true."))


@nf.figure("entailment-models", size=(8, 3.8))
def entailment_models(ax, t):
    rows = list(itertools.product([True, False], repeat=2))
    vals = []
    for p, q in rows:
        imp = (not p) or q
        vals.append([tf(p), tf(q), tf(p), tf(imp), tf(p and imp)])
    colors = {}
    for i, (p, q) in enumerate(rows):
        kb = p and ((not p) or q)
        colors[(i, 4)] = nf.GREEN_SOFT if kb else nf.RED_SOFT
        if kb:
            for j in range(4):
                colors[(i, j)] = nf.AMBER_SOFT
    nf.text(ax, 30, 45.5, t("네 개의 모델 (가능한 세계)", "the four models (possible worlds)"), bold=True)
    nf.grid(ax, 4, 40, vals, cell=9, cell_h=6.8, fs=10.5, colors=colors, bold={(0, j) for j in range(5)},
            cols=["P", "Q", "P", "P ⇒ Q", t("KB", "KB")])
    nf.note(ax, 26, 8.5, t("KB = \"P\" 그리고 \"P ⇒ Q\"", "KB = \"P\" and \"P ⇒ Q\""))
    a = nf.box(ax, 70, 33, 40, 11, t("KB가 참인 모델은\n(T, T) 하나뿐", "the KB is true in\nonly one model: (T, T)"),
               fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    b = nf.box(ax, 70, 18, 40, 9, t("그 모델에서 Q는 T", "in that model Q is T"), fc=nf.WHITE, ec=nf.MUTED, fs=10.5)
    c = nf.box(ax, 70, 6.5, 40, 7.5, t("KB가 Q를 함의", "KB ⊨ Q"), fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=11.5)
    nf.arrow(ax, a, b, color=nf.INK)
    nf.arrow(ax, b, c, color=nf.INK)


@nf.figure("wumpus-cave", size=(8, 3.9))
def wumpus_cave(ax, t):
    cw, ch = 15, 14
    x0 = 3

    def cell(col, row, label, status, fc, ec):
        x, y = x0 + (col + 0.5) * cw, 8 + (row + 0.5) * ch
        return nf.box(ax, x, y, cw - 0.8, ch - 0.8, f"[{label}]\n{status}", fc=fc, ec=ec, fs=9.5, square=True)

    c12 = cell(0, 1, "1,2", t("구덩이 없음", "no pit"), nf.GREEN_SOFT, nf.GREEN)
    c22 = cell(1, 1, "2,2", "?", nf.AMBER_SOFT, nf.AMBER)
    c11 = cell(0, 0, "1,1", t("바람 없음\n(안전)", "no breeze\n(safe)"), nf.BLUE_SOFT, nf.GREEN)
    c21 = cell(1, 0, "2,1", t("바람 있음\n(안전)", "breeze\n(safe)"), nf.BLUE_SOFT, nf.GREEN)
    c31 = cell(2, 0, "3,1", "?", nf.AMBER_SOFT, nf.AMBER)
    nf.text(ax, 25, 40, t("동굴의 한구석", "a corner of the cave"), bold=True)
    nf.note(ax, 25, 3.5, t("초록 테두리는 안전, ? 는 아직 모름", "green border: safe, ?: not known yet"))
    steps = [
        (32, t("[1,1]에 바람이 없다\n→ [1,2]와 [2,1]에는 구덩이가 없다", "no breeze in [1,1]\n→ no pit in [1,2] or [2,1]")),
        (20, t("[2,1]에 바람이 있다\n→ 이웃 중 어딘가에 구덩이가 있다", "breeze in [2,1]\n→ a pit in one of its neighbours")),
        (8, t("[1,1]은 이미 안전하므로\n→ [2,2] 또는 [3,1]에 구덩이", "[1,1] is already safe\n→ a pit in [2,2] or [3,1]")),
    ]
    for k, (y, s) in enumerate(steps):
        nf.badge(ax, 56, y + 2.5, k + 1)
        nf.text(ax, 60, y + 2.5, s, ha="left", fs=10)


@nf.figure("wumpus-models", size=(8, 3.6))
def wumpus_models(ax, t):
    nf.text(ax, 50, 41, t("64개 모델 중 KB가 참인 3개", "3 of the 64 models are left"), bold=True)
    vals = [[tf(v) for v in m] for m in MODELS]
    colors = {}
    for i in range(3):
        for j in range(6):
            if j in (0, 2):
                colors[(i, j)] = nf.GREEN_SOFT
            elif j in (1, 3):
                colors[(i, j)] = nf.AMBER_SOFT
    x0, cell = 21, 10
    nf.grid(ax, x0, 36, vals, cell=cell, cell_h=6.5, fs=10.5, colors=colors, cols=SYMBOLS,
            rows=[t("모델 1", "model 1"), t("모델 2", "model 2"), t("모델 3", "model 3")])
    for j, s in ((0, t("항상 F\n→ 안전", "always F\n→ safe")), (2, t("항상 F\n→ 안전", "always F\n→ safe"))):
        nf.text(ax, x0 + (j + 0.5) * cell, 12.5, s, fs=9.5, color=nf.GREEN, bold=True)
    nf.text(ax, x0 + 2 * cell, 3, "", fs=9)
    nf.text(ax, x0 + 2.5 * cell + 20, 12.5, t("P22 또는 P31 중 적어도 하나는 T\n그러나 어느 쪽인지는 모름",
                                              "at least one of P22, P31 is T\nbut which one is not known"),
            fs=9.5, color=nf.INK, bold=True)
    nf.note(ax, 50, 3, t("B11 = F, B21 = T 는 관찰한 값입니다.", "B11 = F and B21 = T are the observations."))


@nf.figure("model-count-growth", size=(7.5, 3.4), kind="plot")
def model_count_growth(ax, t):
    n = np.arange(1, 31)
    ax.plot(n, 2.0 ** n, color=nf.INDIGO, lw=2.2)
    ax.set_yscale("log")
    for k, col in ((6, nf.AMBER), (30, nf.RED)):
        ax.scatter([k], [2.0 ** k], color=col, s=55, zorder=5)
    ax.annotate(t("기호 6개 → 64개", "6 symbols → 64"), (6, 64), xytext=(8, 3), fontsize=10, color=nf.INK,
                arrowprops=dict(arrowstyle="-", color=nf.MUTED))
    ax.annotate(t("기호 30개 → 10억 개 넘음", "30 symbols → over a billion"), (30, 2.0 ** 30), xytext=(10.5, 3e8),
                fontsize=10, color=nf.INK, arrowprops=dict(arrowstyle="-", color=nf.MUTED))
    nf.style(ax, t("기호의 수 n", "number of symbols n"), t("확인할 모델 수 2^n (로그 눈금)", "models to check, 2^n (log scale)"))


# ---------------------------------------------------------------- section 3

@nf.figure("one-sentence-for-all", size=(8, 3.6))
def one_sentence_for_all(ax, t):
    nf.text(ax, 23, 42, t("명제 논리: 한 명에 한 문장", "propositional: one sentence each"), bold=True)
    items = t(["학생1 ⇒ 제출1", "학생2 ⇒ 제출2", "학생3 ⇒ 제출3", "…", "학생1000 ⇒ 제출1000"],
              ["student1 ⇒ submits1", "student2 ⇒ submits2", "student3 ⇒ submits3", "…",
               "student1000 ⇒ submits1000"])
    for k, s in enumerate(items):
        if s == "…":
            nf.text(ax, 23, 36 - k * 6.4, s, fs=11, color=nf.MUTED)
        else:
            nf.box(ax, 23, 36 - k * 6.4, 36, 5, s, fs=9.5, fc=nf.GRAY_SOFT, ec=nf.MUTED)
    nf.text(ax, 77, 42, t("1차 논리: 한 문장", "first-order: one sentence"), bold=True)
    one = nf.box(ax, 77, 25, 36, 14, t("∀x  학생(x) ⇒ 제출(x)", "∀x  Student(x) ⇒ Submits(x)"), fs=11, fc=nf.GREEN_SOFT,
                 ec=nf.GREEN, bold=True)
    nf.arrow(ax, (43, 20), one, color=nf.INDIGO, lw=2)
    nf.note(ax, 77, 12, t("\"모든(∀) x에 대해\"가\n천 문장을 대신합니다", "\"for all (∀) x\" stands in\nfor a thousand sentences"))


@nf.figure("unification", size=(8, 3.4))
def unification(ax, t):
    rule = nf.box(ax, 22, 33, 36, 9, t("∀x  학생(x) ⇒ …(x)", "∀x  Student(x) ⇒ …(x)"), fs=10.5, fc=nf.INDIGO_SOFT)
    fact = nf.box(ax, 22, 13, 36, 9, t("학생(미나)", "Student(Mina)"), fs=10.5, fc=nf.BLUE_SOFT, ec=nf.BLUE)
    sub = nf.box(ax, 55, 23, 20, 10, t("x = 미나", "x = Mina"), fs=11, fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    res = nf.box(ax, 89, 23, 18, 10, t("…(미나)", "…(Mina)"), fs=11, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, rule, sub, color=nf.INK)
    nf.arrow(ax, fact, sub, color=nf.INK)
    nf.arrow(ax, sub, res, t("대입", "substitute"), color=nf.GREEN, lw=2)
    nf.note(ax, 50, 3.5, t("두 식이 같아지도록 변수에 대상을 넣는 것이 단일화입니다.  개념을 보여 주는 스케치입니다.",
                           "Unification: put an object in the variable so the two expressions match.  A sketch of the idea."))


# ---------------------------------------------------------------- section 4

@nf.figure("forward-chain", size=(8.5, 4.4))
def forward_chain(ax, t):
    facts = ["has_hair", "has_pointed_teeth", "has_claws", "tawny", "black_stripes"]
    ys = [44, 35, 26, 17, 8]
    f = {k: nf.box(ax, 11, y, 20, 6.2, k, fs=9, fc=nf.BLUE_SOFT, ec=nf.BLUE) for k, y in zip(facts, ys)}
    mammal = nf.box(ax, 45, 44, 16, 6.5, "mammal", fs=10, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    carn = nf.box(ax, 67, 31, 18, 6.5, "carnivore", fs=10, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    tiger = nf.box(ax, 89, 14, 15, 6.5, "tiger", fs=10, fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True)
    nf.arrow(ax, f["has_hair"], mammal, color=nf.MUTED)
    nf.arrow(ax, f["has_pointed_teeth"], carn, color=nf.MUTED)
    nf.arrow(ax, f["has_claws"], carn, color=nf.MUTED)
    nf.arrow(ax, mammal, carn, color=nf.MUTED)
    nf.arrow(ax, carn, tiger, color=nf.MUTED)
    nf.arrow(ax, f["tawny"], tiger, color=nf.MUTED)
    nf.arrow(ax, f["black_stripes"], tiger, color=nf.MUTED)
    nf.badge(ax, 45, 37.5, 1)
    nf.badge(ax, 67, 24.5, 2)
    nf.badge(ax, 89, 7.2, 3)
    nf.note(ax, 70, 46.5, t("1 → 2 → 3 순서로 규칙이 발동", "rules fire in the order 1 → 2 → 3"))
    nf.note(ax, 11, 2, t("아는 사실", "known facts"), color=nf.BLUE)
    nf.note(ax, 66, 2, t("새로 알아낸 사실 (초록)", "new facts (green)"), color=nf.GREEN)


@nf.figure("backward-chain", size=(8.5, 4.7))
def backward_chain(ax, t):
    ok, bad = (nf.GREEN_SOFT, nf.GREEN), (nf.RED_SOFT, nf.RED)
    root = nf.box(ax, 40, 50.5, 28, 6.5, t("치타인가? cheetah", "is it a cheetah?"), fs=10, fc=nf.AMBER_SOFT, ec=nf.AMBER,
                  bold=True)
    carn = nf.box(ax, 22, 41, 24, 6.2, "carnivore", fs=10, fc=ok[0], ec=ok[1])
    spots = nf.box(ax, 72, 41, 26, 6.2, "dark_spots", fs=10, fc=bad[0], ec=bad[1])
    ra = nf.box(ax, 8, 27, 15, 9, "eats_meat\n& mammal", fs=9, fc=bad[0], ec=bad[1])
    rb = nf.box(ax, 36, 27, 28, 9, "has_claws & has_pointed_teeth\n& mammal", fs=9, fc=ok[0], ec=ok[1])
    h = nf.box(ax, 36, 12.5, 18, 6.2, "has_hair", fs=9.5, fc=ok[0], ec=ok[1])
    for a, b in ((root, carn), (root, spots), (carn, ra), (carn, rb)):
        nf.arrow(ax, a, b, color=nf.MUTED, lw=1.3)
    nf.arrow(ax, rb, h, t("mammal ← 규칙", "mammal ← rule"), color=nf.MUTED, lw=1.3, off=-9)
    nf.text(ax, 8, 19.5, t("증명 불가", "cannot prove"), fs=9, color=nf.RED)
    nf.text(ax, 72, 34, t("사실도 아니고 결론으로\n하는 규칙도 없음", "not a fact, and no rule\nhas it as a conclusion"),
            fs=9.5, color=nf.RED)
    nf.text(ax, 72, 17, t("답: False", "answer: False"), fs=12, bold=True, color=nf.RED)
    nf.note(ax, 72, 9.5, t("한 조건이라도 증명하지 못하면\n그 규칙은 실패", "if one condition cannot be proved\nthe rule fails"))
    nf.note(ax, 11, 8, t("초록: 증명됨\n빨강: 증명 불가", "green: proved\nred: not provable"))


# ---------------------------------------------------------------- section 5

@nf.figure("expert-system-pipeline", size=(8.5, 3.6))
def expert_system_pipeline(ax, t):
    nf.person(ax, 8, 16, s=11, color=nf.BLUE, label=t("전문가", "expert"))
    nf.person(ax, 30, 16, s=11, color=nf.INDIGO, label=t("지식 공학자", "knowledge engineer"))
    nf.arrow(ax, (13.5, 22), (24.5, 22), t("인터뷰", "interview"), color=nf.MUTED, off=2.4)
    nf.doc(ax, 51, 19, w=12, h=14, lines=4, color=nf.INDIGO)
    nf.text(ax, 51, 9, t("규칙 수백~수천 개", "hundreds to thousands\nof rules"), fs=9.5)
    nf.arrow(ax, (37, 22), (44, 22), color=nf.MUTED)
    eng = nf.box(ax, 78, 23, 20, 12, t("추론 엔진", "inference\nengine"), fc=nf.INDIGO_SOFT, bold=True, fs=10.5)
    out = nf.box(ax, 78, 7, 20, 6.5, t("진단 · 판단", "diagnosis, decision"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, (58, 22), eng, color=nf.MUTED)
    nf.arrow(ax, eng, out, color=nf.GREEN, lw=1.8)
    nf.note(ax, 50, 36, t("전문가의 노하우를 \"만약 ~이면 ~이다\" 규칙으로 옮깁니다.  개념을 보여 주는 스케치입니다.",
                          "Expert know-how becomes \"if … then …\" rules.  A sketch of the idea."))


@nf.figure("brittle-rules", size=(8.5, 3.6))
def brittle_rules(ax, t):
    titles = [t("규칙에 있는 경우", "a case the rules cover"),
              t("규칙에 없는 동물", "an animal with no rule"),
              t("빠진 관찰", "a missing observation")]
    inputs = ["has_hair, has_claws,\n… black_stripes", t("돌고래", "dolphin"), t("… 검은 반점 없음", "… dark_spots missing")]
    results = [("tiger", True), (t("답을 못 함", "no answer"), False), (t("증명 못 함 (False)", "cannot prove (False)"), False)]
    for k in range(3):
        x = 17 + k * 33
        nf.text(ax, x, 41, titles[k], bold=True, fs=10.5)
        i = nf.box(ax, x, 31, 28, 9, inputs[k], fs=9.5, fc=nf.BLUE_SOFT, ec=nf.BLUE)
        r = nf.box(ax, x, 17, 28, 7, t("규칙들", "the rules"), fs=10, fc=nf.INDIGO_SOFT)
        good = results[k][1]
        o = nf.box(ax, x, 5.5, 28, 7, results[k][0], fs=10, fc=nf.GREEN_SOFT if good else nf.RED_SOFT,
                   ec=nf.GREEN if good else nf.RED, bold=True)
        nf.arrow(ax, i, r, color=nf.MUTED)
        nf.arrow(ax, r, o, color=nf.GREEN if good else nf.RED, lw=1.8)


@nf.figure("ontology-ladder", size=(8, 3.4))
def ontology_ladder(ax, t):
    nf.box(ax, 25, 19, 44, 28, "", fc=nf.BLUE_SOFT, ec=nf.BLUE, lw=1.2)
    nf.box(ax, 25, 17, 32, 19, "", fc=nf.INDIGO_SOFT, ec=nf.INDIGO, lw=1.2)
    nf.box(ax, 25, 15, 18, 9, t("개", "dog"), fc=nf.AMBER_SOFT, ec=nf.AMBER, bold=True)
    nf.text(ax, 25, 24, t("포유류", "mammal"), bold=True, fs=10.5)
    nf.text(ax, 25, 30, t("동물", "animal"), bold=True, fs=10.5)
    nf.text(ax, 25, 38.5, t("개 ⊂ 포유류 ⊂ 동물", "dog ⊂ mammal ⊂ animal"), fs=10.5)
    a1 = nf.box(ax, 62, 30, 14, 7, "A", fs=10)
    b1 = nf.box(ax, 90, 30, 14, 7, "B", fs=10)
    nf.arrow(ax, a1, b1, "partOf", color=nf.INDIGO)
    a2 = nf.box(ax, 62, 12, 14, 7, "A", fs=10)
    b2 = nf.box(ax, 90, 12, 14, 7, "B", fs=10)
    nf.arrow(ax, a2, b2, "locatedIn", color=nf.INDIGO)
    nf.note(ax, 76, 40, t("관계의 종류", "kinds of relation"))
    nf.note(ax, 76, 3, t("개념을 보여 주는 스케치입니다.", "A sketch of the idea."))


# ---------------------------------------------------------------- the story box

@nf.figure("story-boole-to-shannon", size=(8, 3.5))
def story_boole_to_shannon(ax, t):
    nf.line(ax, (6, 33), (94, 33), color=nf.INK, lw=2, head=False)
    for x, y in ((14, "1854"), (86, "1937")):
        nf.node(ax, x, 33, "", r=1.8, fc=nf.AMBER)
        nf.text(ax, x, 38, y, bold=True, fs=12)
    nf.arrow(ax, (20, 29), (80, 29), t("83년", "83 years"), color=nf.MUTED, lw=1.3, off=-2.4)
    nf.box(ax, 24, 14, 40, 14, t("불 《사고의 법칙》\n그리고 · 또는 · 아니다로 하는\n추론도 규칙으로 계산", "Boole, The Laws of Thought\nreasoning with and, or, not\ncan be calculated by rules"),
           fs=9.5, fc=nf.BLUE_SOFT, ec=nf.BLUE)
    nf.box(ax, 76, 14, 40, 14, t("섀넌의 석사 논문\n스위치(계전기) 회로도\n불의 논리와 같은 규칙", "Shannon's master's thesis\nswitch (relay) circuits follow\nthe same rules as Boole's logic"),
           fs=9.5, fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.note(ax, 50, 4, t("직렬 = AND,  병렬 = OR", "in a row = AND,  side by side = OR"), color=nf.INK)


nf.run(__file__)
