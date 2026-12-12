# Concept pictures for the notes of "What is AI?".
#   python3 content/what-is-ai/media/figures.py              draw every picture (Korean and English)
#   python3 content/what-is-ai/media/figures.py four-views   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (eliza.out, perceptron_1958.out) or are computed here.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# The four inputs and the three rules of perceptron_1958.py
INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]
RULES = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}


def mistakes_per_round(answers, rounds=20, step=0.1):
    """Rosenblatt's rule exactly as in perceptron_1958.py; returns the number of mistakes in every round."""
    w1 = w2 = b = 0.0
    out = []
    for _ in range(rounds):
        wrong = 0
        for (x1, x2), answer in zip(INPUTS, answers):
            error = answer - (1 if w1 * x1 + w2 * x2 + b > 0 else 0)
            if error:
                w1, w2, b = w1 + step * error * x1, w2 + step * error * x2, b + step * error
                wrong += 1
        out.append(wrong)
        if wrong == 0:
            break
    return out


# ---------------------------------------------------------------- section 0

@nf.figure("two-mistakes", size=(8, 3.6))
def two_mistakes(ax, t):
    a = nf.box(ax, 24, 36, 38, 8, t("평범한 프로그램 + \"AI\" 이름표", "an ordinary program + an \"AI\" label"), fs=10.5)
    b = nf.box(ax, 24, 20, 38, 8, t("\"이건 대단한 것이다\"", "\"this must be amazing\""), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.arrow(ax, a, b, color=nf.RED)
    c = nf.box(ax, 76, 36, 38, 8, t("정말 놀라운 기술", "a really remarkable technology"), fs=10.5)
    d = nf.box(ax, 76, 20, 38, 8, t("\"그냥 컴퓨터 계산이야\"", "\"just computer arithmetic\""), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    nf.arrow(ax, c, d, color=nf.RED)
    nf.note(ax, 24, 11.5, t("실수 1: 과대평가", "mistake 1: overrating"), color=nf.RED)
    nf.note(ax, 76, 11.5, t("실수 2: 과소평가", "mistake 2: underrating"), color=nf.RED)
    nf.box(ax, 50, 3.5, 84, 5.5, t("AI가 무슨 뜻인지 알면 주장을 차분히 따져 볼 수 있습니다",
                                   "knowing what \"AI\" means lets you weigh a claim calmly"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)


# ---------------------------------------------------------------- section 1

@nf.figure("four-views", size=(8, 4.2))
def four_views(ax, t):
    nf.note(ax, 9, 49, t("보는 것 ↓\n성공 기준 →", "we look at ↓\nsuccess means →"), fs=9.5)
    for x, s in [(37, t("인간처럼", "like humans")), (75, t("합리적으로", "rationally"))]:
        nf.text(ax, x, 49, s, bold=True)
    for y, s in [(35, t("생각하기", "thinking")), (15, t("행동하기", "acting"))]:
        nf.text(ax, 9, y, s, bold=True)
    cells = {(37, 35): t("인지 모델링", "cognitive modelling"), (75, 35): t("사고의 법칙", "laws of thought"),
             (37, 15): t("튜링 테스트", "Turing test"), (75, 15): t("합리적 에이전트", "rational agent")}
    for (x, y), s in cells.items():
        focus = (x, y) == (75, 15)
        b = nf.box(ax, x, y, 34, 15, s, fc=nf.AMBER_SOFT if focus else nf.INDIGO_SOFT,
                   ec=nf.AMBER if focus else nf.INDIGO, bold=focus)
    nf.text(ax, 75, 5.5, t("길 찾기 앱은 여기: 이 과목의 관점", "the route app is here: this course's view"),
            fs=9.5, color="#b26a00")


@nf.figure("route-app", size=(8, 3.4))
def route_app(ax, t):
    s = nf.node(ax, 7, 19, t("출발", "start"), r=5, fs=9)
    e = nf.node(ax, 57, 19, t("도착", "goal"), r=5, fs=9, fc=nf.GREEN)
    for k, y in enumerate((32, 19, 6)):
        m = nf.node(ax, 32, y, t(f"길 {k + 1}", f"route {k + 1}"), r=4.6, fs=9, fc=nf.GREEN if k == 0 else nf.MUTED)
        good = k == 0
        nf.arrow(ax, s, m, color=nf.GREEN if good else nf.MUTED, lw=3 if good else 1.5)
        nf.arrow(ax, m, e, color=nf.GREEN if good else nf.MUTED, lw=3 if good else 1.5)
    nf.note(ax, 32, 40.2, t("가장 빨리 도착하는 길을 계산", "calculate the fastest route"), color=nf.GREEN)
    nf.box(ax, 84, 31, 28, 11, t("사람이 길을 찾는 방식을 흉내 내기", "imitating how a person finds a way"),
           fc=nf.RED_SOFT, ec=nf.RED, dashed=True, fs=10)
    nf.text(ax, 84, 22, t("하지 않습니다", "not done"), fs=10, color=nf.RED, bold=True)
    nf.box(ax, 84, 11, 28, 11, t("가장 좋은 결과를 노려 행동하기", "acting for the best result"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)


# ---------------------------------------------------------------- section 2

@nf.figure("turing-test", size=(8, 3.6))
def turing_test(ax, t):
    nf.person(ax, 10, 17, s=11, color=nf.INDIGO, label=t("심판", "judge"))
    nf.box(ax, 74, 30, 30, 16, fc=nf.GRAY_SOFT, ec=nf.LINE, dashed=True)
    nf.box(ax, 74, 10, 30, 16, fc=nf.GRAY_SOFT, ec=nf.LINE, dashed=True)
    nf.person(ax, 68, 24, s=9, color=nf.MUTED)
    nf.robot(ax, 68, 10, s=9, color=nf.MUTED)
    nf.text(ax, 83, 30, "?", fs=18, bold=True, color=nf.MUTED)
    nf.text(ax, 83, 10, "?", fs=18, bold=True, color=nf.MUTED)
    nf.note(ax, 74, 42, t("숨어 있는 둘: 사람과 기계", "hidden: a person, a machine"))
    u = nf.bubble(ax, 38, 28, 20, 8, t("글로 말 걸기", "type a message"), tail=None, fs=9.5)
    l = nf.bubble(ax, 38, 12, 20, 8, t("글로 말 걸기", "type a message"), tail=None, fs=9.5)
    nf.arrow(ax, (18, 22), (26, 27), color=nf.INDIGO)
    nf.arrow(ax, (18, 19), (26, 13), color=nf.INDIGO)
    nf.arrow(ax, (49, 28), (57, 29), color=nf.INDIGO)
    nf.arrow(ax, (49, 12), (57, 11), color=nf.INDIGO)
    nf.box(ax, 29, 3.5, 46, 5.5, t("기계가 확실히 가려지지 않으면 통과", "the machine passes if the judge cannot tell"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)


@nf.figure("eliza-steps", size=(8.5, 4.4))
def eliza_steps(ax, t):
    rows = [(t("소문자로 바꾸고 끝의 마침표를 뗀다", "lower-case it, drop the final period"),
             "i am worried about my ai exam"),
            (t("\"i am \"으로 시작하므로 규칙이 맞다. 나머지를 떼어 낸다", "starts with \"i am \": rule matches, cut the rest"),
             "worried about my ai exam"),
            (t("단어마다 바꾼다 (my → your)", "swap words (my → your)"), "worried about your ai exam"),
            (t("대답 후보를 고른다 (첫 줄이므로 첫째)", "pick a reply (first line: first option)"),
             "How long have you been {}?"),
            (t("{} 자리에 3단계의 글을 끼운다", "put the step 3 text into {}"),
             "How long have you been worried about your ai exam?")]
    for k, (what, result) in enumerate(rows):
        y = 44 - k * 9.5
        last = k == len(rows) - 1
        nf.badge(ax, 3.8, y, k + 1, fc=nf.AMBER)
        a = nf.box(ax, 27, y, 40, 8, what, fs=9.5)
        b = nf.box(ax, 75, y, 46, 8, result, fs=9.5, fc=nf.GREEN_SOFT if last else nf.WHITE, ec=nf.GREEN if last else nf.LINE)
        nf.arrow(ax, a, b, color=nf.MUTED)


@nf.figure("eliza-rules", size=(8, 3.9))
def eliza_rules(ax, t):
    s = nf.box(ax, 10, 22.5, 15, 14, t("들어온\n문장", "the\nsentence"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    conds = [(36, t("\"i need \" \"i am \" \"i feel \"로 시작하나?", "starts with \"i need \" \"i am \" \"i feel \"?")),
             (22.5, t("\"mother\"나 \"because\"가 들어 있나?", "contains \"mother\" or \"because\"?")),
             (9, t("아무 규칙도 맞지 않나?", "no rule matched?"))]
    replies = [t("나머지를 대답에\n다시 쓴다", "write the rest\nback in the reply"), t("정해진 대답을 한다", "give a fixed reply"),
               t("아무 말이나 한다\n(Please go on.)", "say anything\n(Please go on.)")]
    for (y, c), r in zip(conds, replies):
        cb = nf.box(ax, 43, y, 36, 10, c, fs=9.5)
        rb = nf.box(ax, 84, y, 24, 10, r, fs=9.5, fc=nf.GREEN_SOFT, ec=nf.GREEN)
        nf.arrow(ax, s, cb, color=nf.MUTED)
        nf.arrow(ax, cb, rb, t("그렇다", "yes"), color=nf.GREEN, off=1.8, fs=9)
    nf.note(ax, 50, 46, t("위에서부터 차례로 맞는지 봅니다. 뜻은 보지 않고 글자 모양만 봅니다", "checked from the top down; only the letters are compared, never the meaning"))


@nf.figure("chinese-room", size=(8, 3.6))
def chinese_room(ax, t):
    nf.person(ax, 8, 15, s=10, color=nf.MUTED, label=t("방 밖의 사람", "person outside"))
    nf.box(ax, 58, 22, 50, 32, fc=nf.GRAY_SOFT, ec=nf.LINE)
    nf.text(ax, 58, 36, t("방", "the room"), bold=True, color=nf.MUTED)
    nf.person(ax, 49, 12, s=11, color=nf.INDIGO)
    nf.doc(ax, 68, 21, w=9, h=11, color=nf.AMBER, label=None)
    nf.text(ax, 68, 12, t("규칙서", "rule book"), fs=9.5)
    q = nf.doc(ax, 20, 27, w=7, h=8.5, color=nf.INDIGO)
    nf.note(ax, 20, 33, t("중국어 질문", "a question in Chinese"), fs=9)
    a = nf.doc(ax, 20, 12, w=7, h=8.5, color=nf.GREEN)
    nf.note(ax, 20, 5.5, t("완벽한 답", "a perfect answer"), fs=9)
    nf.arrow(ax, (25, 28), (31, 28), color=nf.INDIGO)
    nf.arrow(ax, (31, 11), (25, 11), color=nf.GREEN)
    nf.text(ax, 89, 30, t("밖에서는\n아는 것처럼 보임", "from outside it\nlooks like it knows"), fs=9.5, color=nf.RED)
    nf.text(ax, 89, 12, t("방 안의 사람은\n한 글자도\n이해 못 함", "the person inside\nunderstands\nnot one symbol"), fs=9.5, color=nf.INDIGO)


# ---------------------------------------------------------------- section 3

@nf.figure("boom-cycle", size=(8, 3.8))
def boom_cycle(ax, t):
    a = nf.box(ax, 22, 36, 34, 14, t("새 아이디어가 나온다", "a new idea appears"), fs=10.5)
    b = nf.box(ax, 70, 36, 40, 14, t("붐: 모두 \"곧 해결된다\"고\n기대하고 돈이 몰린다", "boom: everyone expects\nquick success, money flows in"),
               fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    c = nf.box(ax, 70, 12, 40, 14, t("한계가 드러난다", "limits show up"), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5)
    d = nf.box(ax, 22, 12, 34, 14, t("겨울: 실망하고\n연구비가 마른다", "winter: disappointment,\nfunding dries up"),
               fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    nf.arrow(ax, a, b, color=nf.MUTED, lw=2)
    nf.arrow(ax, b, c, color=nf.MUTED, lw=2)
    nf.arrow(ax, c, d, color=nf.MUTED, lw=2)
    nf.arrow(ax, d, a, t("누군가 새 길을 연다", "someone opens a new path"), color=nf.MUTED, lw=2, off=-9)


@nf.figure("ideas-return", size=(8.5, 2.8))
def ideas_return(ax, t):
    ax.plot([6, 94], [20, 20], color=nf.LINE, lw=3, zorder=1)
    events = [(12, "1958", t("로젠블랫의\n퍼셉트론", "Rosenblatt's\nperceptron"), nf.INDIGO),
              (37, "1969", t("책 Perceptrons:\n단층은 XOR 불가", "the book Perceptrons:\nXOR out of reach"), nf.RED),
              (63, "1986", t("역전파가\n널리 알려짐", "backpropagation\nbecomes known"), nf.INDIGO),
              (88, "2012", t("AlexNet:\n딥러닝 붐", "AlexNet:\ndeep-learning boom"), nf.GREEN)]
    for x, year, label, col in events:
        nf.node(ax, x, 20, "", r=1.8, fc=col)
        nf.text(ax, x, 26.5, year, bold=True, color=col)
        nf.text(ax, x, 11.5, label, fs=10)
    nf.note(ax, 50, 2.8, t("밀려났던 신경망이 지금은 주류가 되었습니다. 한 번 실패한 아이디어가 영원히 틀린 것은 아닙니다",
                           "neural networks, pushed aside in 1969, are mainstream now: a failed idea is not wrong forever"))


@nf.figure("story-dartmouth-plan", size=(8, 3.4))
def story_dartmouth_plan(ax, t):
    for x, s in zip((7, 16, 25, 34), t(["매카시", "민스키", "로체스터", "섀넌"], ["McCarthy", "Minsky", "Rochester", "Shannon"])):
        nf.person(ax, x, 19, s=8, color=nf.INDIGO)
        nf.text(ax, x, 14.5, s, fs=8.8)
    nf.doc(ax, 48, 23, w=7, h=8.5, color=nf.AMBER, lines=2)
    nf.text(ax, 28, 36, t("1955년 8월", "August 1955"), bold=True)
    nf.note(ax, 28, 7, t("네 사람이 쓴 연구 계획서", "a research plan by four people"))
    nf.arrow(ax, (54, 23), (63, 23), color=nf.MUTED, lw=2)
    nf.text(ax, 83, 36, t("1956년 여름", "summer 1956"), bold=True)
    nf.box(ax, 83, 24, 30, 14, t("미국 다트머스 대학\n약 두 달 함께 연구", "Dartmouth College, USA\nabout two months of joint work"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    nf.note(ax, 83, 10, t("계획서에 처음으로\n\"artificial intelligence\"라는\n말이 나옵니다", "the plan is where the words\n\"artificial intelligence\"\nfirst appear"), fs=9.5)


# ---------------------------------------------------------------- section 4

@nf.figure("perceptron-neuron", size=(8, 3.8))
def perceptron_neuron(ax, t):
    x1 = nf.node(ax, 8, 36, "x1", r=4.2, fc=nf.BLUE)
    x2 = nf.node(ax, 8, 20, "x2", r=4.2, fc=nf.BLUE)
    s = nf.box(ax, 40, 28, 26, 11, t("합계 = w1·x1 + w2·x2 + b", "total = w1·x1 + w2·x2 + b"), fs=10.5, fc=nf.WHITE)
    nf.arrow(ax, x1, s, "× w1", tc=nf.INDIGO, off=2.2)
    nf.arrow(ax, x2, s, "× w2", tc=nf.INDIGO, off=-2.4)
    bb = nf.node(ax, 40, 11, "b", r=3.8, fc=nf.AMBER, tc=nf.INK)
    nf.arrow(ax, bb, s, t("+ 편향", "+ bias"), tc=nf.INK, off=3.6)
    d = nf.box(ax, 74, 28, 22, 11, t("합계 > 0 ?", "total > 0 ?"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    nf.arrow(ax, s, d)
    o = nf.node(ax, 94, 28, "1/0", r=4.2, fc=nf.GREEN, fs=10)
    nf.arrow(ax, d, o)
    nf.note(ax, 70, 11, t("예: AND를 배운 뒤 w1 = 0.2, w2 = 0.1, b = −0.2\n입력 (1, 1): 0.2×1 + 0.1×1 − 0.2 = 0.1 → 답 1",
                          "e.g. after learning AND: w1 = 0.2, w2 = 0.1, b = −0.2\ninput (1, 1): 0.2×1 + 0.1×1 − 0.2 = 0.1 → answer 1"), fs=9.5)


@nf.figure("perceptron-update", size=(8, 3.6))
def perceptron_update(ax, t):
    a = nf.box(ax, 16, 35, 26, 13, t("고치기 전\nw1 = 0.0  w2 = 0.0  b = 0.0", "before\nw1 = 0.0  w2 = 0.0  b = 0.0"), fs=9.5)
    b = nf.box(ax, 84, 35, 26, 13, t("고친 뒤\nw1 = 0.1  w2 = 0.1  b = 0.1", "after\nw1 = 0.1  w2 = 0.1  b = 0.1"),
               fs=9.5, fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, a, b, t("입력 (1, 1): 정답 1\n퍼셉트론의 답 0\n→ 오차 = +1", "input (1, 1): right 1\nperceptron says 0\n→ error = +1"),
             color=nf.RED, tc=nf.RED, off=6.5, fs=9.5, lw=2)
    nf.box(ax, 50, 12, 62, 18, "", fc=nf.WHITE, ec=nf.LINE)
    for k, s in enumerate(["w1 ← 0.0 + 0.1 × (+1) × 1 = 0.1", "w2 ← 0.0 + 0.1 × (+1) × 1 = 0.1", "b  ← 0.0 + 0.1 × (+1)     = 0.1"]):
        nf.text(ax, 50, 17.5 - k * 5.3, s, fs=10.5)


@nf.figure("perceptron-rounds", size=(7, 3.6), kind="plot")
def perceptron_rounds(ax, t):
    colours = {"AND": nf.INDIGO, "OR": nf.BLUE, "XOR": nf.RED}
    for k, (name, answers) in enumerate(RULES.items()):
        m = mistakes_per_round(answers)
        xs = list(range(1, len(m) + 1))
        ax.plot(xs, np.array(m) + (k - 1) * 0.06, marker="o", ms=4, lw=2, color=colours[name], label=name)
        if name != "XOR":
            ax.text(len(m) + 0.4 if name == "AND" else 6.4, 0.0 if name == "AND" else 0.75, t(f"{name}: {len(m)}라운드에 오답 0", f"{name}: no mistakes in round {len(m)}"),
                    fontsize=9.5, color=colours[name], ha="left", va="center")
    ax.legend(frameon=False, loc="upper right", fontsize=10, ncol=3)
    ax.set_ylim(-0.3, max(map(max, [mistakes_per_round(a) for a in RULES.values()])) + 0.9)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([0, 1, 2, 3, 4])
    nf.style(ax, t("라운드", "round"), t("한 라운드의 오답 수 (네 입력 중)", "mistakes in a round (out of 4 inputs)"))
    ax.text(14, 3.0, t("XOR: 20라운드가 지나도\n계속 틀림", "XOR: still wrong\nafter 20 rounds"), color=nf.RED, fontsize=9.5, ha="center")


# ---------------------------------------------------------------- section 5

@nf.figure("narrow-vs-general", size=(8, 3.4))
def narrow_vs_general(ax, t):
    nf.text(ax, 25, 38, t("좁은 AI: 하나에 하나", "narrow AI: one tool, one job"), bold=True)
    for y, who, what in [(28, t("스팸 필터", "spam filter"), t("스팸 걸러 내기", "sorting out spam")),
                         (18, t("바둑 프로그램", "Go program"), t("바둑", "playing Go")),
                         (8, t("계산기", "calculator"), t("계산", "arithmetic"))]:
        a = nf.box(ax, 11, y, 18, 7, who, fs=9.5)
        b = nf.box(ax, 38, y, 18, 7, what, fs=9.5, fc=nf.WHITE)
        nf.arrow(ax, a, b)
    nf.text(ax, 76, 38, t("사람: 한 사람이 여럿", "a person: one, many jobs"), bold=True)
    p = nf.person(ax, 62, 14, s=12, color=nf.INDIGO)
    for y, what in [(28, t("요리", "cooking")), (18, t("길 찾기", "finding the way")), (8, t("농담", "joking"))]:
        b = nf.box(ax, 88, y, 18, 7, what, fs=9.5, fc=nf.WHITE)
        nf.arrow(ax, p, b)


@nf.figure("strong-weak", size=(7.5, 3.4))
def strong_weak(ax, t):
    nf.text(ax, 24, 38, t("강한 AI", "strong AI"), bold=True)
    nf.text(ax, 76, 38, t("약한 AI", "weak AI"), bold=True)
    nf.robot(ax, 14, 18, s=11, color=nf.INDIGO)
    nf.bubble(ax, 35, 27, 24, 11, t("정말로 마음이 있다", "really has a mind"), fs=9.5, tail="left")
    nf.robot(ax, 66, 18, s=11, color=nf.MUTED)
    nf.bubble(ax, 87, 27, 24, 11, t("마음이 있는 것처럼 흉내만 낸다", "only imitates having a mind"), fs=9, tail="left")
    nf.box(ax, 50, 4.5, 90, 7, t("이 과목의 질문은 공학적입니다: 에이전트가 잘 행동하는가?", "this course asks the engineering question: does the agent act well?"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)


# ---------------------------------------------------------------- section 6

@nf.figure("course-map", size=(8.5, 4.2))
def course_map(ax, t):
    parts = [(13, 41, t("시작하기", "Getting started"), t("에이전트, 도구, 수학", "agents, tools, maths")),
             (38, 41, t("고전 AI", "Classical AI"), t("탐색, 추론, 계획", "search, reasoning, planning")),
             (63, 41, t("머신러닝", "Machine learning"), t("데이터에서 학습", "learning from data")),
             (88, 41, t("딥러닝", "Deep learning"), t("신경망", "neural networks")),
             (88, 14, t("생성형 AI와 LLM", "Generative AI, LLMs"), t("언어 모델", "language models")),
             (63, 14, t("실세계 AI", "Real-world AI"), t("보상, 로봇, 하드웨어", "reward, robots, hardware")),
             (38, 14, t("책임 있는 AI", "Responsible AI"), t("평가, 설명, 관리", "evaluate, explain, govern"))]
    boxes = []
    for k, (x, y, title, sub) in enumerate(parts):
        b = nf.box(ax, x, y, 22, 15, "", fc=nf.INDIGO_SOFT)
        nf.text(ax, x, y + 3.2, title, fs=10, bold=True)
        nf.text(ax, x, y - 3.8, sub, fs=8.8, color=nf.MUTED)
        nf.badge(ax, x - 9.5, y + 5.5, k + 1, r=2.2, fs=9)
        boxes.append(b)
    for a, b in zip(boxes, boxes[1:]):
        nf.arrow(ax, a, b, color=nf.MUTED, lw=1.8)
    nf.robot(ax, 10, 14, s=9, color=nf.AMBER)
    nf.text(ax, 10, 4, t("에이전트", "agent"), fs=9.5, bold=True)
    nf.text(ax, 50, 27.5, t("길 전체를 꿰는 생각: 에이전트가 살피고, 결정하고, 행동한다", "the idea running through the whole path: an agent looks, decides, acts"),
            fs=9.5, color="#b26a00")


nf.run(__file__)
