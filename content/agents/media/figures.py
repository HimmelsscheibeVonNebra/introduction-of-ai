# Concept pictures for the notes of "Intelligent agents".
#   python3 content/agents/media/figures.py                 draw every picture (Korean and English)
#   python3 content/agents/media/figures.py thermostat      draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (vacuum_world.out, agent_comparison.out) or are computed here.
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

# average scores printed by agent_comparison.py (best possible: 40)
SCORES = {
    "random": [32.3, 22.3, 11.6],
    "reflex": [39.2, 20.2, 21.4],
    "model-based": [39.2, 38.2, 27.4],
}


# ---------------------------------------------------------------- section 0

@nf.figure("see-decide-do", size=(8, 3.8))
def see_decide_do(ax, t):
    systems = t(["로봇 청소기", "스팸 필터", "내비게이션", "챗봇"], ["Robot vacuum", "Spam filter", "Navigation app", "Chatbot"])
    for s, y in zip(systems, (37, 28, 19, 10)):
        nf.box(ax, 15, y, 25, 7, s, fc=nf.WHITE, ec=nf.MUTED, fs=10.5)
    nf.line(ax, (29.5, 10), (29.5, 37), color=nf.MUTED, lw=1.4)
    nf.text(ax, 15, 45, t("겉모습은 제각각", "Look nothing alike"), bold=True, fs=10.5)
    steps = t(["주변을 살핀다", "무엇을 할지 정한다", "실제로 한다"], ["looks around", "decides what to do", "does it"])
    cols = (nf.INDIGO_SOFT, nf.AMBER_SOFT, nf.GREEN_SOFT)
    edges = (nf.INDIGO, nf.AMBER, nf.GREEN)
    b = [nf.box(ax, x, 34, 20, 9, s, fc=c, ec=e, fs=10.5) for x, s, c, e in zip((43, 65.5, 88), steps, cols, edges)]
    nf.arrow(ax, b[0], b[1])
    nf.arrow(ax, b[1], b[2])
    nf.arrow(ax, (30.5, 23.5), (34, 31), color=nf.MUTED, lw=1.4)
    nf.text(ax, 65.5, 45, t("모두 같은 일을 합니다", "All do the same thing"), bold=True, fs=10.5)
    nf.text(ax, 65.5, 21, t("새 AI를 만나면 묻는 세 가지", "Three questions to ask of any new AI"), fs=10, color=nf.MUTED)
    qs = t(["무엇을\n보는가?", "무엇을 할 수\n있는가?", "잘했다는 것을\n어떻게 아는가?"],
           ["What does it\nsee?", "What can it\ndo?", "How do we know\nit did well?"])
    for x, q in zip((43, 65.5, 88), qs):
        nf.box(ax, x, 10, 20, 11, q, fc=nf.WHITE, ec=nf.AMBER, fs=10.5)


# ---------------------------------------------------------------- section 1

@nf.figure("thermostat", size=(8, 3.3))
def thermostat(ax, t):
    room = nf.cloud(ax, 13, 22, w=22, h=14, s=t("방", "Room"), fs=12)
    sensor = nf.box(ax, 38, 22, 20, 12, t("온도계\n\"방 온도 17도\"", "Thermometer\n\"room: 17 degrees\""),
                    fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10.5)
    judge = nf.box(ax, 62, 22, 20, 12, t("너무 추우면\n켠다", "if too cold,\nturn on"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    heater = nf.box(ax, 86, 22, 20, 12, t("난방\n켜기", "Heating\non"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.arrow(ax, room, sensor)
    nf.arrow(ax, sensor, judge)
    nf.arrow(ax, judge, heater)
    for x, s in ((38, t("지각 (센서)", "percept (sensor)")), (62, t("판단", "decision")), (86, t("행동 (액추에이터)", "action (actuator)"))):
        nf.note(ax, x, 31.5, s, fs=10)
    nf.arrow(ax, (86, 15.5), (13, 14), t("방이 데워지면, 바뀐 방을 다시 지각합니다", "the room warms up, and the changed room is sensed again"),
             color=nf.RED, rad=-0.18, off=-3.2, pos=0.5, gap=0)


@nf.figure("table-vs-rule", size=(8, 3.7))
def table_vs_rule(ax, t):
    nf.text(ax, 24, 41.5, t("에이전트 함수: 큰 표", "Agent function: a big table"), bold=True, fs=10.5)
    rows = [t(["지각", "행동"], ["percept", "action"]),
            t(["(A칸, 더러움)", "빨아들이기"], ["(A, dirty)", "suck"]),
            t(["(A칸, 깨끗함)", "오른쪽으로 가기"], ["(A, clean)", "move right"]),
            t(["(B칸, 더러움)", "빨아들이기"], ["(B, dirty)", "suck"]),
            t(["(B칸, 깨끗함)", "왼쪽으로 가기"], ["(B, clean)", "move left"]),
            ["…", "…"]]
    nf.grid(ax, 3, 38, rows, cell=21, cell_h=5.4, fs=10, bold={(0, 0), (0, 1)},
            colors=lambda i, j, v: nf.GRAY_SOFT if i == 0 else None)
    nf.note(ax, 24, 3.2, t("현실에서는 표가 끝없이 길어집니다", "in the real world the table never ends"))
    nf.text(ax, 78, 41.5, t("에이전트 프로그램: 짧은 규칙", "Agent program: a short rule"), bold=True, fs=10.5)
    rule = nf.box(ax, 78, 22, 36, 17, t("더러우면 빨아들인다\n아니면 다른 칸으로 간다", "if dirty: suck\notherwise: go to the other square"),
                  fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    nf.arrow(ax, (46, 22), rule, t("같은 대응을\n만들어 냄", "produces the\nsame pairs"), color=nf.GREEN, lw=2, off=4.2, gap=1.2)
    nf.note(ax, 78, 8, t("무엇을 해야 하는가 (함수) ↔ 어떻게 만드는가 (프로그램)",
                         "what to do (function) vs. how to build it (program)"), fs=9)


# ---------------------------------------------------------------- section 2

@nf.figure("umbrella-tree", size=(8, 4.4))
def umbrella_tree(ax, t):
    for x, s in ((14, t("선택", "choice")), (50, t("무슨 일이 일어나나", "what happens")), (86, t("기대 점수", "expected score"))):
        nf.note(ax, x, 53.2, s, fs=10)
    opts = [(t("우산을\n챙긴다", "Take the\numbrella"), 40.5, [(46, t("비 30%: −1", "rain 30%: −1")), (35, t("맑음 70%: −1", "dry 70%: −1"))],
             "−1", nf.GREEN_SOFT, nf.GREEN),
            (t("안\n챙긴다", "Leave it\nat home"), 15.5, [(21, t("비 30%: −10", "rain 30%: −10")), (10, t("맑음 70%: 0", "dry 70%: 0"))],
             "−3", nf.RED_SOFT, nf.RED)]
    for label, y, outs, score, fc, ec in opts:
        o = nf.box(ax, 14, y, 22, 12, label, fc=nf.WHITE, ec=nf.INDIGO, fs=10.5, bold=True)
        res = nf.box(ax, 86, y, 24, 12, score, fc=fc, ec=ec, fs=16, bold=True)
        for oy, s in outs:
            ob = nf.box(ax, 50, oy, 26, 8, s, fc=nf.WHITE, ec=nf.MUTED, fs=10)
            nf.arrow(ax, o, ob, color=nf.MUTED, lw=1.3)
            nf.arrow(ax, ob, res, color=nf.MUTED, lw=1.3)
    nf.note(ax, 86, 31, t("−1이 더 높다 → 우산을 챙긴다", "−1 is higher → take the umbrella"), fs=9.5)
    nf.note(ax, 86, 4, t("30% × (−10) + 70% × 0 = −3", "30% × (−10) + 70% × 0 = −3"), fs=9)


@nf.figure("measure-trap", size=(8, 3.6))
def measure_trap(ax, t):
    nf.text(ax, 25, 40, t("나쁜 척도: 빨아들인 먼지의 양", "Bad measure: amount of dust sucked up"), bold=True, color=nf.RED, fs=10.5)
    a = nf.box(ax, 11, 27, 19, 8, t("먼지를 쏟는다", "spills dust"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    b = nf.box(ax, 39, 27, 19, 8, t("다시 빨아들인다", "sucks it up again"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    c = nf.box(ax, 25, 9, 20, 8, t("점수가 오른다", "score goes up"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, a, b)
    nf.arrow(ax, b, c, rad=-0.1)
    nf.arrow(ax, c, a, rad=-0.1)
    nf.line(ax, (50, 3), (50, 43), color=nf.LINE, dashed=True, lw=1.2)
    nf.text(ax, 76, 40, t("더 좋은 척도: 바닥이 깨끗한 시간", "Better measure: time the floor is clean"), bold=True, color=nf.GREEN, fs=10.5)
    d = nf.box(ax, 76, 27, 28, 8, t("바닥이 깨끗한 시간", "time the floor is clean"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    e = nf.box(ax, 76, 9, 20, 8, t("점수", "score"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.arrow(ax, d, e, t("원하는 결과를 그대로 잰다", "measures the result we want"), color=nf.GREEN, lw=2, off=13)


# ---------------------------------------------------------------- section 3

@nf.figure("peas-vacuum", size=(8.5, 4.2))
def peas_vacuum(ax, t):
    robot = nf.robot(ax, 50, 26, s=12, label=t("로봇 청소기", "Robot vacuum"), fs=10)
    spec = [("P", t("성능 척도", "Performance"), t("깨끗한 바닥, 적은 에너지,\n충돌 없음", "clean floor, little energy,\nno collisions"), 21, 38, nf.AMBER_SOFT, nf.AMBER),
            ("E", t("환경", "Environment"), t("방, 가구, 사람,\n반려동물", "room, furniture, people,\npets"), 79, 38, nf.BLUE_SOFT, nf.BLUE),
            ("A", t("액추에이터", "Actuators"), t("바퀴, 솔, 흡입", "wheels, brush, suction"), 21, 12, nf.GREEN_SOFT, nf.GREEN),
            ("S", t("센서", "Sensors"), t("충돌·낭떠러지·먼지 센서,\n카메라", "bump, cliff and dirt sensors,\ncamera"), 79, 12, nf.INDIGO_SOFT, nf.INDIGO)]
    for letter, head, body, x, y, fc, ec in spec:
        b = nf.box(ax, x, y, 38, 19, "", fc=fc, ec=ec)
        nf.text(ax, x, y + 5.2, f"{letter}  {head}", bold=True, fs=11)
        nf.text(ax, x, y - 2.5, body, fs=10)
        nf.line(ax, robot, b, color=nf.MUTED, lw=1.2, gap=0)


@nf.figure("spam-all", size=(8, 3.4))
def spam_all(ax, t):
    for i, (x, y) in enumerate([(8, 33), (16, 33), (24, 33), (8, 22), (16, 22), (24, 22)]):
        nf.doc(ax, x, y, w=6, h=8, lines=2, color=nf.RED if i % 2 == 0 else nf.INDIGO)
    nf.note(ax, 16, 12.5, t("빨강 = 스팸, 파랑 = 정상 메일", "red = spam, blue = normal mail"), fs=9.5)
    agent = nf.box(ax, 50, 27.5, 22, 14, t("모든 메일을\n스팸으로 분류", "marks every\nmail as spam"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5)
    nf.arrow(ax, (30, 27.5), agent)
    folder = nf.box(ax, 84, 27.5, 24, 25, "", fc=nf.GRAY_SOFT, ec=nf.MUTED)
    nf.text(ax, 84, 37, t("스팸함", "spam folder"), bold=True, fs=10)
    for i, (x, y) in enumerate([(77, 29), (84, 29), (91, 29), (77, 19.5), (84, 19.5), (91, 19.5)]):
        nf.doc(ax, x, y, w=5.4, h=7, lines=2, color=nf.RED if i % 2 == 0 else nf.INDIGO)
    nf.arrow(ax, agent, folder)
    nf.text(ax, 27, 5, t("스팸을 많이 잡는다: 만점", "\"catches lots of spam\": top score"), color=nf.GREEN, fs=10, bold=True)
    nf.text(ax, 75, 5, t("정상 메일도 모두 잃는다", "but every normal mail is lost too"), color=nf.RED, fs=10, bold=True)

# ---------------------------------------------------------------- section 4

@nf.figure("two-environments", size=(8.5, 4.4))
def two_environments(ax, t):
    nf.text(ax, 24, 50, t("틱택토", "Tic-tac-toe"), bold=True, fs=11)
    board = [["X", "O", ""], ["", "X", ""], ["O", "", ""]]
    nf.grid(ax, 14.5, 46, board, cell=6.5, fs=12, bold={(i, j) for i in range(3) for j in range(3)})
    nf.text(ax, 75, 50, t("붐비는 시장에서 친구 찾기", "Finding a friend in a busy market"), bold=True, fs=11)
    nf.box(ax, 60, 45, 14, 6.5, t("가판대", "stall"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=9.5)
    nf.box(ax, 86, 45, 14, 6.5, t("가판대", "stall"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=9.5)
    nf.text(ax, 86, 38.5, t("? 친구", "? friend"), fs=10, bold=True, color=nf.RED)
    nf.person(ax, 54, 26, s=6.5, color=nf.AMBER)
    nf.text(ax, 54, 23.6, t("나", "me"), fs=9.5)
    for x, dx in ((68, -6), (80, 7)):
        nf.person(ax, x, 26, s=6.5, color=nf.INDIGO)
        nf.arrow(ax, (x, 34), (x + dx, 34), color=nf.MUTED, lw=1.3, gap=0)
    lefts = t(["판이 다 보인다 (완전 관측)", "상대는 한 명", "말이 저절로 움직이지 않는다 (정적)"],
              ["the whole board is visible", "one opponent", "pieces do not move on their own"])
    rights = t(["사람이 가려 보인다 (부분 관측)", "모두가 움직인다", "계속 변한다 (동적)"],
               ["people are hidden from view", "everyone is moving", "keeps changing"])
    for k, (a, b) in enumerate(zip(lefts, rights)):
        nf.text(ax, 24, 16 - k * 5.5, a, fs=10, color=nf.GREEN, bold=True)
        nf.text(ax, 75, 16 - k * 5.5, b, fs=10, color=nf.RED, bold=True)
    nf.line(ax, (50, 3), (50, 53), color=nf.LINE, dashed=True, lw=1.2)


@nf.figure("seven-questions", size=(8.5, 4.6))
def seven_questions(ax, t):
    rows = [t(["성질", "쉬운 쪽", "어려운 쪽"], ["property", "easy side", "hard side"]),
            t(["관측 가능성", "완전 관측", "부분 관측"], ["observability", "fully observable", "partially observable"]),
            t(["에이전트 수", "단일 에이전트", "다중 에이전트"], ["agents", "single agent", "multi-agent"]),
            t(["결과", "결정적", "확률적"], ["outcome", "deterministic", "stochastic"]),
            t(["에피소드", "에피소드형", "순차형"], ["episodes", "episodic", "sequential"]),
            t(["변화", "정적", "동적"], ["change", "static", "dynamic"]),
            t(["상태와 시간", "이산", "연속"], ["states and time", "discrete", "continuous"]),
            t(["규칙", "알려짐", "모름"], ["rules", "known", "unknown"])]

    def colour(i, j, v):
        if i == 0:
            return nf.GRAY_SOFT
        if i == 1 and j == 2:
            return nf.AMBER_SOFT
        if j == 1 and i != 1:
            return nf.AMBER_SOFT
        if j == 2 and i in (3, 5):
            return nf.BLUE_SOFT
        return None
    nf.grid(ax, 5, 52, rows, cell=30, cell_h=4.9, fs=10.5, colors=colour, bold={(0, 0), (0, 1), (0, 2)})
    nf.box(ax, 15, 6.5, 6, 3.4, "", fc=nf.AMBER_SOFT, ec=nf.LINE, lw=1)
    nf.text(ax, 20, 6.5, t("진공청소기 세계가 있는 쪽", "where the vacuum world sits"), fs=9.5, ha="left")
    nf.box(ax, 58, 6.5, 6, 3.4, "", fc=nf.BLUE_SOFT, ec=nf.LINE, lw=1)
    nf.text(ax, 63, 6.5, t("6절 ③에서 섞이는 쪽", "mixed in by setting 3 of section 6"), fs=9.5, ha="left")
    nf.text(ax, 50, 1.6, t("실제 세계는 모든 줄에서 어려운 쪽입니다", "The real world is on the hard side in every row"), fs=9.5, color=nf.RED, bold=True)


# ---------------------------------------------------------------- section 5

START = ("Dirty", "Dirty", "A")
# the six steps printed in vacuum_world.out: (action, A, B, position)
REFLEX = [("Suck", "Clean", "Dirty", "A"), ("Right", "Clean", "Dirty", "B"), ("Suck", "Clean", "Clean", "B"),
          ("Left", "Clean", "Clean", "A"), ("Right", "Clean", "Clean", "B"), ("Left", "Clean", "Clean", "A")]
MODEL = REFLEX[:3] + [("NoOp", "Clean", "Clean", "B")] * 3


def mini_world(ax, x, y, a, b, pos, cell=6.4, ec=nf.LINE):
    """Two squares A and B centred on (x, y); dirt as three dots, the vacuum as an amber circle."""
    for k, (name, state) in enumerate((("A", a), ("B", b))):
        cx = x + (k - 0.5) * cell
        nf.box(ax, cx, y, cell, cell, "", fc=nf.WHITE, ec=ec, lw=1.2, square=True)
        nf.text(ax, cx - cell / 2 + 1.0, y + cell / 2 - 1.0, name, fs=9, color=nf.MUTED)
        if state == "Dirty":
            for dx in (-1.6, 0, 1.6):
                ax.plot([cx + dx], [y - 1.9], marker="o", ms=3.4, color=nf.MUTED, zorder=3)
        if pos == name:
            nf.node(ax, cx, y + 0.7, r=1.5, fc=nf.AMBER, ec=nf.INK, lw=1)


@nf.figure("vacuum-trace", size=(8.5, 3.9))
def vacuum_trace(ax, t):
    xs = [8 + 14 * k for k in range(7)]
    heads = [t("시작", "start")] + [str(k) for k in range(1, 7)]
    for x, h in zip(xs, heads):
        nf.text(ax, x, 43.5, h, fs=10, bold=True, color=nf.MUTED)
    rows = [(t("반사형: 일이 끝난 뒤에도 계속 오간다", "Reflex: keeps going back and forth after the job is done"), REFLEX, 32, nf.RED),
            (t("모델 기반: 끝난 줄 알고 쉰다", "Model-based: knows it is finished and rests"), MODEL, 13, nf.GREEN)]
    for title, steps, y, colour in rows:
        nf.text(ax, 2, y + 7.2, title, fs=10.5, bold=True, color=colour, ha="left")
        mini_world(ax, xs[0], y, "Dirty", "Dirty", "A")
        for k, (act, a, b, pos) in enumerate(steps):
            late = k >= 3
            mini_world(ax, xs[k + 1], y, a, b, pos, ec=colour if late else nf.LINE)
            nf.text(ax, xs[k + 1], y - 5.6, act, fs=10, bold=late, color=colour if late else nf.INK)
    nf.note(ax, 50, 1.8, t("주황 원 = 청소기, 점 = 먼지. 각 그림은 아래에 적힌 행동을 한 뒤의 모습입니다",
                          "orange circle = vacuum, dots = dirt. Each picture shows the world after the action written below it"), fs=9)


@nf.figure("model-based-flow", size=(8.5, 3.9))
def model_based_flow(ax, t):
    xs = (12, 37, 63, 88)
    names = t(["① 새 지각", "② 상태 갱신", "③ 규칙 찾기", "④ 행동"], ["1 new percept", "2 update the state", "3 find the rule", "4 action"])
    codes = ["percept", "update_state", "match(state, rules)", "action"]
    cols = [(nf.INDIGO_SOFT, nf.INDIGO), (nf.AMBER_SOFT, nf.AMBER), (nf.WHITE, nf.MUTED), (nf.GREEN_SOFT, nf.GREEN)]
    b = []
    for x, n, c, (fc, ec) in zip(xs, names, codes, cols):
        box = nf.box(ax, x, 34, 22, 12, "", fc=fc, ec=ec)
        nf.text(ax, x, 36.8, n, fs=10.5, bold=True)
        nf.text(ax, x, 31.2, c, fs=9.5, color=nf.MUTED)
        b.append(box)
    for i in range(3):
        nf.arrow(ax, b[i], b[i + 1])
    mem = [(15, "state", t("기억해 둔 상태", "remembered state")), (38, "last_action", t("마지막 행동", "last action")),
           (61, "model", t("세계가 움직이는 방식", "how the world works"))]
    for x, code, label in mem:
        m = nf.box(ax, x, 11, 20, 11, "", fc=nf.WHITE, ec=nf.AMBER)
        nf.text(ax, x, 13.5, code, fs=10, bold=True)
        nf.text(ax, x, 8.6, label, fs=9.5, color=nf.MUTED)
        nf.arrow(ax, m, b[1], color=nf.AMBER, lw=1.5, both=(code == "state"))
    nf.note(ax, 87, 11, t("단순 반사 에이전트와의 차이는\n②번 한 줄입니다", "The only difference from a simple\nreflex agent is step 2"), fs=9.5)


@nf.figure("route-utility", size=(8, 4.2))
def route_utility(ax, t):
    for x, s in ((12, t("길", "route")), (45, t("걸리는 시간", "travel time")), (83, t("기대 시간", "expected time"))):
        nf.note(ax, x, 50, s, fs=10)
    r1 = nf.box(ax, 12, 39, 16, 8, t("길 1", "Route 1"), fc=nf.WHITE, ec=nf.INDIGO, bold=True, fs=10.5)
    r2 = nf.box(ax, 12, 10, 16, 8, t("길 2", "Route 2"), fc=nf.WHITE, ec=nf.INDIGO, bold=True, fs=10.5)
    o1 = nf.box(ax, 45, 44.5, 26, 7.5, t("20분 (확률 80%)", "20 min (80%)"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    o2 = nf.box(ax, 45, 33.5, 26, 7.5, t("40분 (확률 20%, 막힘)", "40 min (20%, jam)"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    o3 = nf.box(ax, 45, 10, 26, 7.5, t("언제나 25분", "always 25 min"), fc=nf.WHITE, ec=nf.MUTED, fs=10)
    e1 = nf.box(ax, 83, 39, 30, 12, "", fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.text(ax, 83, 42, t("기대 시간 24분", "expected 24 min"), bold=True, fs=11)
    nf.text(ax, 83, 36.3, "80% × 20 + 20% × 40", fs=9.5, color=nf.MUTED)
    e2 = nf.box(ax, 83, 10, 30, 12, t("기대 시간 25분", "expected 25 min"), fc=nf.WHITE, ec=nf.MUTED, fs=11, bold=True)
    for o in (o1, o2):
        nf.arrow(ax, r1, o, color=nf.MUTED, lw=1.3)
        nf.arrow(ax, o, e1, color=nf.MUTED, lw=1.3)
    nf.arrow(ax, r2, o3, color=nf.MUTED, lw=1.3)
    nf.arrow(ax, o3, e2, color=nf.MUTED, lw=1.3)
    nf.text(ax, 50, 23, t("목표만 보면 둘 다 \"도착\"이라 구별할 수 없지만, 효용은 정도를 말해 줍니다 → 길 1이 조금 낫습니다",
                          "A goal alone sees both as \"arrive\"; utility tells how good → route 1 is slightly better"), fs=9.5, color=nf.INDIGO, bold=True)


@nf.figure("learning-agent", size=(8.5, 4.3))
def learning_agent(ax, t):
    pg = nf.box(ax, 15, 41, 26, 12, t("문제 생성기\n(안 풀어 본 유형 풀기)", "problem generator\n(try unseen types)"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    pe = nf.box(ax, 50, 41, 26, 12, t("수행 요소\n(시험을 보는 나)", "performance element\n(me taking the exam)"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    le = nf.box(ax, 15, 13, 26, 12, t("학습 요소\n(틀린 문제 복습)", "learning element\n(review wrong answers)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    cr = nf.box(ax, 50, 13, 26, 12, t("비평가\n(채점 결과)", "critic\n(the grading)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10)
    env = nf.cloud(ax, 89, 27, w=20, h=24, s=t("환경", "world"), fs=11)
    nf.arrow(ax, pg, pe, t("탐험 제안", "suggests"), color=nf.BLUE, off=2.6)
    nf.arrow(ax, cr, le, t("피드백", "feedback"), color=nf.INDIGO, off=2.6)
    nf.arrow(ax, le, pe, t("수행 요소를 고침", "improves it"), color=nf.GREEN, off=-3.2, pos=0.45)
    nf.arrow(ax, (80, 38), (64, 44), t("지각", "percept"), color=nf.INK, gap=0, off=2.4)
    nf.arrow(ax, (64, 38), (80, 32), t("행동", "action"), color=nf.INK, gap=0, off=-2.4)
    nf.arrow(ax, env, cr, color=nf.MUTED, lw=1.3, gap=1.2)

# ---------------------------------------------------------------- section 6

AGENT_COLOURS = {"random": nf.MUTED, "reflex": nf.INDIGO, "model-based": nf.AMBER}


@nf.figure("score-bars", size=(8, 3.9), kind="plot")
def score_bars(ax, t):
    groups = t(["① 먼지 안 생김\n이동 공짜", "② 먼지 안 생김\n이동 비용 1", "③ 먼지 10% 재생\n이동 비용 1"],
               ["1: no regrowth\nmoves free", "2: no regrowth\nmoves cost 1", "3: 10% regrowth\nmoves cost 1"])
    w = 0.26
    for k, (name, vals) in enumerate(SCORES.items()):
        xs = np.arange(3) + (k - 1) * w
        ax.bar(xs, vals, width=w * 0.92, color=AGENT_COLOURS[name], label=name, zorder=3)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color=nf.INK)
    ax.axhline(40, color=nf.GREEN, linestyle="--", linewidth=1.4, zorder=2)
    ax.text(2.55, 40.8, t("최고점 40", "best possible: 40"), ha="right", va="bottom", fontsize=9.5, color=nf.GREEN)
    ax.set_xticks(range(3))
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylim(0, 48)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=10, bbox_to_anchor=(0, 1.02))
    nf.style(ax, None, t("평균 점수", "average score"))


@nf.figure("hand-prediction", size=(8, 3.5))
def hand_prediction(ax, t):
    nf.text(ax, 50, 40, t("두 칸이 이미 깨끗한 세계, 이동 비용 1, 20단계", "Both squares already clean, moves cost 1, 20 steps"),
            bold=True, fs=10.5)
    rows = [(t("반사형", "Reflex"), t("매 단계 이동: 2 − 1", "moves every step: 2 − 1"), "+1", 27, nf.INDIGO, nf.INDIGO_SOFT,
             t("합해 약 20점", "about 20 in total")),
            (t("모델 기반", "Model-based"), t("쉬므로: 2", "rests: 2"), "+2", 10, nf.AMBER, nf.AMBER_SOFT,
             t("합해 약 40점", "about 40 in total"))]
    for name, why, per, y, ec, fc, total in rows:
        nf.text(ax, 2, y + 2.2, name, bold=True, fs=10.5, ha="left")
        nf.note(ax, 2, y - 2.6, why, fs=9.5, ha="left")
        for k in range(4):
            nf.box(ax, 35 + k * 9.5, y, 8, 8, per, fc=fc, ec=ec, fs=11, bold=True)
        nf.text(ax, 76, y, "…", fs=14, color=nf.MUTED)
        nf.box(ax, 89, y, 20, 9, total, fc=nf.GREEN_SOFT if per == "+2" else nf.WHITE, ec=nf.GREEN if per == "+2" else nf.MUTED,
               bold=True, fs=10.5)
    nf.note(ax, 50, 1.8, t("한 칸 = 한 단계의 점수", "each box is the score of one step"), fs=9)


@nf.figure("stale-model", size=(8, 3.9))
def stale_model(ax, t):
    nf.text(ax, 18, 44, t("믿음 (내부 모형)", "What it believes (internal model)"), bold=True, fs=10.5)
    nf.text(ax, 72, 44, t("실제 세계", "The real world"), bold=True, fs=10.5)
    mini_world(ax, 18, 33, "Clean", "Clean", "B", cell=10)
    nf.note(ax, 18, 24.8, t("\"A는 깨끗하다\"", "\"A is clean\""), fs=10)
    mini_world(ax, 72, 33, "Dirty", "Clean", "B", cell=10)
    nf.note(ax, 72, 24.8, t("A에 먼지가 다시 생김", "dirt has grown back in A"), fs=10, color=nf.RED)
    nf.arrow(ax, (29, 33), (60, 33), t("단계마다 10% 확률로\n다시 더러워짐", "each step: 10% chance\nof getting dirty again"),
             color=nf.RED, off=4.5, gap=0, fs=9.5)
    nf.text(ax, 18, 17.5, t("(B, Clean) → NoOp (쉼)", "(B, Clean) → NoOp (rest)"), fs=10.5, bold=True)
    nf.text(ax, 72, 17.5, t("믿음이 낡은 정보가 됨", "the belief is now out of date"), fs=10.5, bold=True, color=nf.RED)
    nf.box(ax, 50, 6, 88, 8, t("model-based 점수: 먼지가 안 생기면 38.2 → 10% 재생이면 27.4", "model-based score: 38.2 without regrowth → 27.4 with 10% regrowth"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10.5, bold=True)


# ---------------------------------------------------------------- section 7

@nf.figure("agent-map", size=(8.5, 5.2))
def agent_map(ax, t):
    nf.box(ax, 38.5, 31, 74, 56, "", fc="none", ec=nf.MUTED, dashed=True)
    nf.text(ax, 15, 56, t("에이전트", "Agent"), bold=True, fs=11)
    nf.box(ax, 15, 30, 24, 40, "", fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    nf.text(ax, 15, 38, t("몸\n센서와\n액추에이터", "Body\nsensors and\nactuators"), fs=10.5, bold=True)
    nf.text(ax, 15, 19, t("로봇: 위치 추정과\n지도", "Robots:\nLocalization\nand Mapping"), fs=9.5, color=nf.MUTED)
    items = [(t("목표 기반: 앞날을 그려 본다", "Goal-based: pictures the future"), t("탐색 I · 자동 계획", "Search I · Automated Planning"), nf.AMBER_SOFT, nf.AMBER),
             (t("효용 기반: 득실을 저울질한다", "Utility-based: weighs the options"), t("확률적 추론 · 강화학습 기초", "Probabilistic reasoning · RL basics"), nf.AMBER_SOFT, nf.AMBER),
             (t("학습 에이전트: 경험으로 나아진다", "Learning agent: improves by experience"), t("머신러닝 개요와 데이터 … 파인튜닝과 정렬", "Machine Learning and Data … Alignment"), nf.GREEN_SOFT, nf.GREEN),
             (t("도구를 쓰는 LLM 에이전트", "LLM agents that use tools"), t("LLM 에이전트 · 멀티 에이전트", "LLM Agents · Multi-Agent Systems"), nf.BLUE_SOFT, nf.BLUE)]
    for (head, body, fc, ec), y in zip(items, (51, 38, 25, 12)):
        nf.box(ax, 52, y, 40, 11, "", fc=fc, ec=ec)
        nf.text(ax, 52, y + 2.4, head, fs=10, bold=True)
        nf.text(ax, 52, y - 2.4, body, fs=9, color=nf.MUTED)
    env = nf.cloud(ax, 91.5, 31, w=15, h=24, s=t("환경", "World"), fs=11)
    nf.arrow(ax, (84, 38), (77.5, 38), t("지각", "percept"), color=nf.INK, gap=0, off=2.4, fs=9)
    nf.arrow(ax, (77.5, 24), (84, 24), t("행동", "action"), color=nf.INK, gap=0, off=-2.4, fs=9)
    nf.arrow(ax, (27.5, 30), (31.5, 30), color=nf.MUTED, lw=1.4, gap=0, both=True)


# ---------------------------------------------------------------- the story box (Grey Walter's tortoise)

@nf.figure("story-tortoise-rules", size=(8.5, 4.2))
def story_tortoise_rules(ax, t):
    nf.text(ax, 13, 47.5, t("센서", "Sensors"), bold=True, fs=10.5)
    nf.text(ax, 52, 47.5, t("단순한 반응 규칙 (계획·지도 없음)", "Simple reactions (no plan, no map)"), bold=True, fs=10.5)
    nf.text(ax, 88, 47.5, t("행동", "Action"), bold=True, fs=10.5)
    light = nf.box(ax, 13, 34, 22, 11, t("광센서\n(목 위에서 빙글빙글)", "light sensor\n(spins on its neck)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=9.5)
    touch = nf.box(ax, 13, 19, 22, 9, t("접촉 센서\n(껍데기 안)", "touch sensor\n(inside the shell)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=9.5)
    nf.box(ax, 13, 6.5, 22, 8, t("뇌: 진공관 2개\n(뉴런 2개에 해당)", "brain: two vacuum tubes\n(like two neurons)"), fc=nf.WHITE, ec=nf.MUTED, fs=9, dashed=True)
    rules = t(["빛이 보이면 → 그쪽으로 다가간다", "어두우면 → 정처 없이 돌아다닌다",
               "부딪히면 → 뒤로 물러나 방향을 바꾼다", "배터리가 떨어지면 → 충전기가 있는 집으로"],
              ["light seen → approach it", "dark → wander about", "bump → back up and turn",
               "battery low → go home to the charger"])
    r = [nf.box(ax, 52, y, 40, 7.5, s, fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10) for s, y in zip(rules, (39, 29, 19, 9))]
    wheels = nf.box(ax, 88, 24, 18, 16, t("바퀴로\n움직인다", "moves on\nits wheels"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5)
    nf.arrow(ax, light, r[0], color=nf.MUTED, lw=1.4)
    nf.arrow(ax, light, r[1], color=nf.MUTED, lw=1.4)
    nf.arrow(ax, touch, r[2], color=nf.MUTED, lw=1.4)
    for y in (39, 29, 19, 9):
        nf.arrow(ax, (72.8, y), (78.2, 24 + (y - 24) * 0.35), color=nf.MUTED, lw=1.4, gap=0)


nf.run(__file__)
