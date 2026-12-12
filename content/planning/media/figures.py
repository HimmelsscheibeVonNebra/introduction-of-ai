# Concept pictures for the notes of "Automatic planning".
#   python3 content/planning/media/figures.py              draw every picture (Korean and English)
#   python3 content/planning/media/figures.py unstack-effect    draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (strips_by_hand.out, strips_blocks.out, replanning.out)
# or are computed here (the number of ground actions for n blocks).
import pathlib
import sys

from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

BLOCK_FC = {"A": nf.INDIGO_SOFT, "B": nf.BLUE_SOFT, "C": nf.GRAY_SOFT}
BLOCK_EC = {"A": nf.INDIGO, "B": nf.BLUE, "C": nf.MUTED}

START = ["clear(B)", "clear(C)", "on(C,A)", "ontable(A)", "ontable(B)"]
AFTER_UNSTACK = ["clear(A)", "clear(B)", "clear(C)", "ontable(A)", "ontable(B)", "ontable(C)"]

# the maps printed by replanning.py (# wall, R robot, G goal, D door, X closed door, * planned path)
MAP_FIRST = ["#############", "#R****#*****#", "#.###*#*###*#", "#.#..*D*..#*#",
             "#.#.#####.#*#", "#.........#G#", "#############"]
MAP_SECOND = ["#############", "#.....#*****#", "#.###.#*###*#", "#.#**RX***#*#",
              "#.#*#####*#*#", "#..*******#G#", "#############"]


def scene(ax, cx, y0, stacks, s=5.5, slot=7.0, width=3):
    """Blocks on a table. stacks: {slot: [bottom, ..., top]}; the table line is centred on cx at height y0."""
    ax.plot([cx - width * slot / 2, cx + width * slot / 2], [y0, y0], color=nf.MUTED, lw=1.8, zorder=1,
            solid_capstyle="round")
    for k, pile in stacks.items():
        x = cx + (k - (width - 1) / 2) * slot
        for level, name in enumerate(pile):
            nf.box(ax, x, y0 + s * (level + 0.5) + 0.1, s - 0.5, s - 0.5, name, fc=BLOCK_FC[name], ec=BLOCK_EC[name],
                   fs=10, bold=True)


# ---------------------------------------------------------------- section 0

@nf.figure("order-matters", size=(8, 3.0))
def order_matters(ax, t):
    steps = t(["재료 손질", "볶기", "담기"], ["prepare", "stir-fry", "plate"])
    rows = [(27, steps, nf.GREEN, nf.GREEN_SOFT, t("맞는 순서: 요리가 됩니다", "right order: a dish")),
            (9.5, steps[::-1], nf.RED, nf.RED_SOFT, t("틀린 순서: 결과도 틀립니다", "wrong order: a mess"))]
    for y, seq, ec, fc, label in rows:
        prev = None
        for k, s in enumerate(seq):
            b = nf.box(ax, 11 + k * 22, y, 17, 8, s, fc=fc, ec=ec)
            nf.badge(ax, 3 + k * 22 + 0.5, y + 4.5, k + 1, fc=nf.AMBER)
            if prev:
                nf.arrow(ax, prev, b, color=ec)
            prev = b
        nf.text(ax, 82, y, label, fs=10.5, color=ec, bold=True)
    nf.note(ax, 50, 1.5, t("같은 행동이라도 순서를 바꾸면 목표에 닿지 못합니다", "the same actions in another order miss the goal"))


# ---------------------------------------------------------------- section 1

@nf.figure("blocks-start-goal", size=(8, 3.5))
def blocks_start_goal(ax, t):
    nf.text(ax, 24, 41, t("시작 상태", "Start state"), bold=True)
    scene(ax, 24, 21, {0: ["A", "C"], 1: ["B"]}, slot=8)
    nf.text(ax, 24, 13.5, "{on(C,A), ontable(A), ontable(B),\nclear(C), clear(B)}", fs=9.5, color=nf.INK)
    nf.note(ax, 24, 4.5, t("참인 사실을 나열한 것이 상태", "a state is the list of true facts"))
    nf.text(ax, 76, 41, t("목표", "Goal"), bold=True)
    scene(ax, 76, 21, {1: ["C", "B", "A"]}, slot=8)
    nf.text(ax, 76, 13.5, "{on(A,B), on(B,C)}", fs=10, color=nf.INK)
    nf.note(ax, 76, 4.5, t("A가 B 위에, B가 C 위에", "A on B, and B on C"))
    nf.arrow(ax, (42, 25), (58, 25), color=nf.AMBER, lw=2.4)
    nf.text(ax, 50, 30, t("행동의 순서?", "which actions?"), fs=10, color=nf.AMBER, bold=True)


@nf.figure("unstack-effect", size=(8, 4.3))
def unstack_effect(ax, t):
    top = 51.5
    nf.text(ax, 17, top, t("행동 전 (시작 상태)", "Before (start state)"), bold=True, fs=10.5)
    nf.text(ax, 83, top, t("행동 후", "After"), bold=True, fs=10.5)
    for i, f in enumerate(sorted(START)):
        bad = f == "on(C,A)"
        nf.box(ax, 17, 44 - i * 6.3, 26, 5.2, f, fc=nf.RED_SOFT if bad else nf.WHITE, ec=nf.RED if bad else nf.LINE,
               fs=10)
    for i, f in enumerate(["clear(B)", "clear(C)", "ontable(A)", "ontable(B)", "clear(A)", "ontable(C)"]):
        new = f in ("ontable(C)", "clear(A)")
        nf.box(ax, 83, 44 - i * 6.3, 26, 5.2, f, fc=nf.GREEN_SOFT if new else nf.WHITE, ec=nf.GREEN if new else nf.LINE,
               fs=10)
    nf.text(ax, 50, 47, "unstack(C,A)", bold=True, color=nf.INDIGO, fs=11)
    nf.box(ax, 50, 31.4, 28, 11, t("삭제 목록 빼기\n− on(C,A)", "take away the delete list\n− on(C,A)"), fc=nf.RED_SOFT,
           ec=nf.RED, fs=9.5)
    nf.box(ax, 50, 15.6, 28, 12, t("추가 목록 더하기\n+ ontable(C), clear(A)", "add the add list\n+ ontable(C), clear(A)"),
           fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, (30.5, 31.4), (36, 31.4), color=nf.RED, gap=0)
    nf.arrow(ax, (64, 17.5), (69.5, 18.8), color=nf.GREEN, gap=0)
    nf.arrow(ax, (64, 13.7), (69.5, 12.5), color=nf.GREEN, gap=0)
    nf.note(ax, 50, 6.5, t("나머지 사실은 그대로 남습니다", "the other facts stay as they are"))
    nf.note(ax, 50, 2.5, t("새 상태 = (상태 − 삭제 목록) ∪ 추가 목록", "new state = (state − delete list) ∪ add list"))


@nf.figure("plan-three-steps", size=(8.5, 3.6))
def plan_three_steps(ax, t):
    states = [{0: ["A", "C"], 1: ["B"]},
              {0: ["A"], 1: ["B"], 2: ["C"]},
              {0: ["A"], 2: ["C", "B"]},
              {2: ["C", "B", "A"]}]
    acts = ["unstack(C,A)", "stack(B,C)", "stack(A,B)"]
    xs = [12, 37, 62, 87]
    for k, (x, st) in enumerate(zip(xs, states)):
        scene(ax, x, 8, st, s=5.2, slot=7)
        nf.text(ax, x, 3, t("시작" if k == 0 else f"{k}단계 후", "start" if k == 0 else f"after step {k}"), fs=9.5,
                color=nf.MUTED)
    for k, a in enumerate(acts):
        mid = (xs[k] + xs[k + 1]) / 2
        nf.arrow(ax, (xs[k] + 3, 28), (xs[k + 1] - 3, 28), color=nf.INDIGO, lw=2, gap=0)
        nf.text(ax, mid + 3, 32.5, a, fs=10, color=nf.INDIGO, bold=True)
        nf.badge(ax, mid - 8, 32.5, k + 1, r=2.4)
    nf.text(ax, 87, 36.5, t("목표 달성", "goal reached"), fs=10.5, color=nf.GREEN, bold=True)


@nf.figure("domain-and-problem", size=(8.5, 3.4))
def domain_and_problem(ax, t):
    p1 = nf.box(ax, 12, 27.5, 20, 9, t("문제 파일\n블록 3개", "problem file\n3 blocks"), fc=nf.WHITE, fs=9.5)
    p2 = nf.box(ax, 12, 6.5, 20, 9, t("문제 파일\n블록 300개", "problem file\n300 blocks"), fc=nf.WHITE, fs=9.5)
    d = nf.box(ax, 40, 17, 22, 14, t("도메인 파일\n(행동 규칙)\nstack, unstack, move", "domain file\n(action rules)\nstack, unstack, move"),
               fs=9.5)
    pl1 = nf.box(ax, 68, 27.5, 16, 8, t("계획기", "planner"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    pl2 = nf.box(ax, 68, 6.5, 16, 8, t("계획기", "planner"), fc=nf.AMBER_SOFT, ec=nf.AMBER)
    r1 = nf.box(ax, 90, 27.5, 14, 8, t("계획", "plan"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    r2 = nf.box(ax, 90, 6.5, 14, 8, t("계획", "plan"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    nf.arrow(ax, p1, pl1)
    nf.arrow(ax, p2, pl2)
    nf.arrow(ax, d, pl1, color=nf.INDIGO)
    nf.arrow(ax, d, pl2, color=nf.INDIGO)
    nf.arrow(ax, pl1, r1, color=nf.GREEN)
    nf.arrow(ax, pl2, r2, color=nf.GREEN)
    nf.note(ax, 50, 33.5, t("같은 도메인 파일을 블록 3개에도 300개에도 씁니다", "one domain file serves 3 blocks or 300"))


# ---------------------------------------------------------------- section 2

@nf.figure("sussman-anomaly", size=(8.5, 4.4))
def sussman_anomaly(ax, t):
    nf.text(ax, 16, 41, t("시작 상태", "start state"), bold=True, fs=10.5)
    scene(ax, 16, 22, {0: ["A", "C"], 1: ["B"]}, s=5.5, slot=7)
    nf.text(ax, 16, 14, t("목표: A는 B 위,\nB는 C 위", "goal: A on B,\nB on C"), fs=9.5, color=nf.MUTED)
    # first goal on(A,B) first
    scene(ax, 55, 33, {0: ["B", "A"], 1: ["C"]}, s=5.5, slot=7, width=2)
    nf.text(ax, 70, 41, t("A를 B 위에 먼저", "A on B first"), fs=10, color=nf.INDIGO, bold=True, ha="left")
    nf.text(ax, 70, 34.5, t("B 위에 A가 있어서 B를 C 위로\n옮기려면 되돌려야 함", "A sits on B, so moving B onto\nC means undoing it"),
            fs=9, color=nf.RED, ha="left")
    # second goal on(B,C) first
    scene(ax, 55, 6.5, {0: ["A", "C", "B"]}, s=5.5, slot=7, width=1)
    nf.text(ax, 70, 18, t("B를 C 위에 먼저", "B on C first"), fs=10, color=nf.INDIGO, bold=True, ha="left")
    nf.text(ax, 70, 11.5, t("A가 B와 C 밑에 깔림", "A is buried under C and B"), fs=9, color=nf.RED, ha="left")
    nf.arrow(ax, (30, 31), (44, 36), color=nf.MUTED, gap=0)
    nf.arrow(ax, (30, 21), (44, 14), color=nf.MUTED, gap=0)
    nf.note(ax, 50, 1.2, t("목표를 하나씩 끝내려 하면 막힙니다. 두 목표를 엇갈려 처리해야 합니다", "finishing one goal at a time gets stuck; the goals must be interleaved"))


@nf.figure("action-growth", size=(8.5, 3.8), panels=("canvas", "plot"), widths=[1, 1])
def action_growth(axes, t):
    ax, pl = axes
    h = nf.height(ax)
    top = h - 8
    cols = [t("블록", "blocks"), "stack", "unstack", "move", t("합계", "total")]
    nf.text(ax, 50, h - 3, t("구체적 행동의 수", "ground actions"), bold=True, fs=10.5)
    rows = []
    for n in (3, 4):
        pair = n * (n - 1)
        rows.append([n, pair, pair, pair * (n - 2), 2 * pair + pair * (n - 2)])
    c = nf.grid(ax, 6, top - 5, rows, cell=17.5, cell_h=8, cols=cols, fs=11,
                colors=lambda i, j, v: nf.AMBER_SOFT if j == 4 else None, bold={(0, 4), (1, 4)})
    nf.note(ax, 50, top - 32, t("stack, unstack: 순서 있는 쌍 n × (n−1)\nmove: 순서 있는 세 개 n × (n−1) × (n−2)",
                                "stack, unstack: ordered pairs n × (n−1)\nmove: ordered triples n × (n−1) × (n−2)"))
    ns = list(range(2, 8))
    total = [2 * n * (n - 1) + n * (n - 1) * (n - 2) for n in ns]
    pl.bar(ns, total, color=[nf.AMBER if n in (3, 4) else nf.INDIGO_SOFT for n in ns], edgecolor=nf.INDIGO)
    for n, v in zip(ns, total):
        pl.text(n, v + 6, str(v), ha="center", fontsize=9.5, color=nf.INK)
    pl.set_ylim(0, max(total) * 1.15)
    nf.style(pl, t("블록 수", "number of blocks"), t("구체적 행동의 수", "ground actions"), grid=False)


@nf.figure("forward-backward", size=(8.5, 3.3))
def forward_backward(ax, t):
    nf.text(ax, 12, 35, t("전방 계획", "Forward planning"), bold=True, fs=10.5)
    f = [nf.box(ax, x, 26, 17, 8, s, fc=fc, ec=ec, fs=9.5) for x, s, fc, ec in zip(
        [12, 37, 62, 87], t(["시작 상태", "적용 가능한\n행동", "새 상태", "목표"], ["start state", "applicable\nactions", "new state", "goal"]),
        [nf.WHITE, nf.INDIGO_SOFT, nf.WHITE, nf.GREEN_SOFT], [nf.INDIGO, nf.INDIGO, nf.INDIGO, nf.GREEN])]
    for a, b in zip(f, f[1:]):
        nf.arrow(ax, a, b, color=nf.INDIGO)
    nf.text(ax, 12, 17, t("후방 계획", "Backward planning"), bold=True, fs=10.5)
    b = [nf.box(ax, x, 8, 17, 8, s, fc=fc, ec=ec, fs=9.5) for x, s, fc, ec in zip(
        [87, 62, 37, 12], t(["목표", "목표를 이루는\n행동", "그 행동의\n전제 조건", "시작 상태"],
                            ["goal", "an action that\nachieves it", "its\npreconditions", "start state"]),
        [nf.GREEN_SOFT, nf.AMBER_SOFT, nf.WHITE, nf.WHITE], [nf.GREEN, nf.AMBER, nf.AMBER, nf.INDIGO])]
    for a, c in zip(b, b[1:]):
        nf.arrow(ax, a, c, color=nf.AMBER)
    nf.note(ax, 50, 0.8, t("전방은 앞으로 펼치고, 후방은 목표에서 거꾸로 따라갑니다", "forward spreads out from the start; backward traces back from the goal"))


# ---------------------------------------------------------------- section 3

@nf.figure("htn-decomposition", size=(8.5, 4.8))
def htn_decomposition(ax, t):
    root = nf.box(ax, 50, 51, 24, 7, t("부산으로 출장", "business trip to Busan"), fc=nf.INDIGO, ec=nf.INDIGO, tc=nf.WHITE,
                  bold=True, fs=10.5)
    kids = [nf.box(ax, x, 37, w, 7, s, fs=10) for x, w, s in zip(
        [20, 52, 82], [22, 22, 22], t(["부산으로 이동", "숙소 체크인", "회의 참석"], ["travel to Busan", "check in", "attend meeting"]))]
    for k in kids:
        nf.arrow(ax, root, k, color=nf.MUTED, lw=1.4)
    nf.text(ax, 5, 28.5, t("방법 1", "method 1"), fs=9.5, color=nf.INDIGO, bold=True, ha="left")
    steps = [nf.box(ax, x, 22, 18, 7, s, fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5) for x, s in zip(
        [14, 36, 58], t(["역으로 가기", "KTX 타기", "택시 타기"], ["go to the station", "take the KTX", "take a taxi"]))]
    for a, b in zip(steps, steps[1:]):
        nf.arrow(ax, a, b, color=nf.GREEN)
    nf.text(ax, 80, 28.5, t("방법 2", "method 2"), fs=9.5, color=nf.INDIGO, bold=True, ha="left")
    drive = nf.box(ax, 88, 22, 16, 7, t("운전", "drive"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, (20, 33.3), (14, 25.8), color=nf.INDIGO, gap=0, dashed=True, lw=1.4)
    nf.arrow(ax, (26, 33.3), (84, 25.6), color=nf.INDIGO, gap=0, dashed=True, lw=1.4, rad=-0.1)
    nf.note(ax, 50, 12, t("초록 상자: 더 쪼갤 필요 없는 기본 행동의 예", "green boxes: examples of basic actions that need no splitting"))
    nf.note(ax, 50, 6, t("상황에 맞는 방법을 골라 끼웁니다", "the planner picks the method that fits"))


# ---------------------------------------------------------------- section 4

@nf.figure("plan-monitor-replan", size=(8, 3.5))
def plan_monitor_replan(ax, t):
    plan = nf.box(ax, 13, 34, 18, 9, t("계획 세우기", "make a plan"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    check = nf.box(ax, 44, 34, 24, 11, t("감시: 전제 조건이\n아직 맞나?", "monitor: do the\npreconditions still hold?"), fc=nf.AMBER_SOFT,
                   ec=nf.AMBER, fs=10)
    act = nf.box(ax, 88, 34, 16, 9, t("행동", "act"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    redo = nf.box(ax, 44, 10, 30, 11, t("재계획: 모형을 고치고\n현재 상태에서 다시", "replan: fix the model,\nplan again from here"),
                  fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, plan, check, color=nf.INDIGO)
    nf.arrow(ax, check, act, t("맞음", "yes"), color=nf.GREEN, off=2.4)
    nf.arrow(ax, act, (56, 29), t("다음 행동 전에 다시 확인", "check again before the next act"), color=nf.MUTED, rad=-0.35, off=-2.2, fs=9,
             gap=0.8)
    nf.arrow(ax, check, redo, t("틀림", "no"), color=nf.RED, off=3.2)
    nf.arrow(ax, redo, plan, t("새 계획", "new plan"), color=nf.RED, rad=-0.2, off=-5)


@nf.figure("replan-floor", size=(8.5, 3.9))
def replan_floor(ax, t):
    cell = 3.5
    def draw(x0, rows):
        def col(i, j, v):
            ch = rows[i][j]
            return {"#": nf.MUTED, "*": nf.AMBER_SOFT, "R": nf.INDIGO, "G": nf.GREEN, "D": nf.BLUE_SOFT,
                    "X": nf.RED}.get(ch)
        vals = [[ch if ch in "RGDX" else "" for ch in r] for r in rows]
        nf.grid(ax, x0, 37, vals, cell=cell, colors=col, fs=9.5, bold={(i, j) for i, r in enumerate(rows) for j, ch in enumerate(r) if ch in "RGDX"})
    draw(2, MAP_FIRST)
    draw(52.5, MAP_SECOND)
    nf.text(ax, 25, 42, t("시간 0: 문을 지나는 18걸음 계획", "t=0: an 18-step plan through the door"), bold=True, fs=10)
    nf.text(ax, 75, 42, t("시간 6: 문이 닫혀 24걸음 새 계획", "t=6: door closed, a 24-step new plan"), bold=True, fs=10)
    nf.arrow(ax, (48.2, 25), (51.8, 25), color=nf.RED, gap=0)
    leg = [(nf.MUTED, "", t("벽", "wall")), (nf.INDIGO, "R", t("로봇", "robot")), (nf.GREEN, "G", t("목표", "goal")),
           (nf.BLUE_SOFT, "D", t("문", "door")), (nf.RED, "X", t("닫힌 문", "closed door")), (nf.AMBER_SOFT, "", t("계획한 길", "planned path"))]
    for k, (c, ch, lab) in enumerate(leg):
        x = 6 + k * 16
        ax.add_patch(Rectangle((x, 3.2), 3, 3, facecolor=c, edgecolor=nf.LINE, zorder=2))
        nf.text(ax, x + 3.8, 4.7, lab, fs=9, ha="left", color=nf.MUTED)


# ---------------------------------------------------------------- section 5

@nf.figure("llm-proposes-planner-checks", size=(8.5, 3.4))
def llm_proposes(ax, t):
    req = nf.box(ax, 11, 24, 18, 9, t("자연어 요청", "plain-language\nrequest"), fc=nf.WHITE, fs=9.5)
    llm = nf.box(ax, 36, 24, 20, 11, t("LLM\n계획이나 PDDL을 제안", "LLM\nproposes a plan or PDDL"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=9.5)
    ver = nf.box(ax, 63, 24, 22, 11, t("계획기·검증기\n단계마다 전제 조건 확인", "planner / validator\nchecks every step"),
                 fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    ok = nf.box(ax, 90, 31, 16, 8, t("실행", "run it"), fc=nf.GREEN_SOFT, ec=nf.GREEN)
    no = nf.box(ax, 90, 14, 16, 8, t("실행하지 않음", "do not run"), fc=nf.RED_SOFT, ec=nf.RED, fs=9.5)
    nf.arrow(ax, req, llm)
    nf.arrow(ax, llm, ver)
    nf.arrow(ax, ver, ok, t("타당", "valid"), color=nf.GREEN, off=2.2)
    nf.arrow(ax, ver, no, t("전제 조건 위반", "violation"), color=nf.RED, off=-2.2)
    nf.note(ax, 36, 10, t("아는 것이 많지만\n가끔 그럴듯한 거짓", "knows a lot, but is\nsometimes plausibly wrong"))
    nf.note(ax, 63, 10, t("규칙에 비춰\n타당성을 보장", "guarantees validity\nagainst the rules"))


# ---------------------------------------------------------------- the story

@nf.figure("story-numbers", size=(8, 3.5))
def story_numbers(ax, t):
    nf.text(ax, 50, 40.5, t("딥 스페이스 1호 리모트 에이전트: 날짜와 숫자", "Deep Space 1 Remote Agent: dates and numbers"), bold=True, fs=10.5)
    ax.plot([6, 94], [31, 31], color=nf.MUTED, lw=1.6, zorder=1)
    for x, d, lab, col in [(12, t("1998년 10월", "Oct 1998"), t("발사", "launch"), nf.INDIGO),
                           (50, t("1999년 5월 17일", "17 May 1999"), t("실험 시작", "experiment starts"), nf.INDIGO),
                           (88, t("1999년 5월 21일", "21 May 1999"), t("6시간 다시 운전", "6 hours in control again"), nf.GREEN)]:
        nf.node(ax, x, 31, r=1.6, fc=col)
        nf.text(ax, x, 36, d, fs=9.5, bold=True)
        nf.text(ax, x, 26, lab, fs=9.5, color=col)
    nf.note(ax, 50, 21, t("눈금은 비례하지 않습니다", "not drawn to scale"), fs=9)
    # 70 percent bar
    nf.text(ax, 27, 16.5, t("계획이 멈춘 곳", "where the plan stopped"), fs=10, bold=True)
    ax.add_patch(Rectangle((6, 8), 42, 4.5, facecolor=nf.GRAY_SOFT, edgecolor=nf.LINE, zorder=2))
    ax.add_patch(Rectangle((6, 8), 42 * 0.7, 4.5, facecolor=nf.AMBER, edgecolor=nf.LINE, zorder=3))
    nf.text(ax, 6 + 42 * 0.35, 10.25, t("목표의 약 70%", "about 70% of the goal"), fs=9.5)
    nf.note(ax, 27, 3.5, t("이온 엔진을 켰지만 끄지 못함", "ion engine turned on, not off"))
    # 3000 runs
    nf.text(ax, 75, 16.5, t("지상에서 약 3,000번 돌려 볼 때", "in about 3,000 runs on the ground"), fs=10, bold=True)
    nf.text(ax, 75, 9.5, t("오류가 나타난 횟수: 0", "times the error showed up: 0"), fs=11, color=nf.RED, bold=True)
    nf.note(ax, 75, 3.5, t("프로그램 두 부분의 타이밍 오류", "a timing error between two parts"))


nf.run(__file__)
