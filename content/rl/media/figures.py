# Concept pictures for the notes of "Reinforcement learning basics".
#   python3 content/rl/media/figures.py              draw every picture (Korean and English)
#   python3 content/rl/media/figures.py agent-loop   draw one
# Each function draws one picture; t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (bandit.out, gridworld_dp.out, td_cliff.out) or are computed here.
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

GAMMA = 0.9
# gridworld_dp.out: the values after sweeps 1, 2, 3 (rows 0..2, columns 0..3); "+1", "-1" and the wall are fixed squares
SWEEPS = {
    1: [[0, 0, 1.0, "+1"], [0, "#", 0.9, "-1"], [0, 0, 0.81, 0.729]],
    2: [[0, 0.9, 1.0, "+1"], [0, "#", 0.9, "-1"], [0, 0.729, 0.81, 0.729]],
    3: [[0.81, 0.9, 1.0, "+1"], [0.729, "#", 0.9, "-1"], [0.656, 0.729, 0.81, 0.729]],
}
FINAL = SWEEPS[3]
ARROWS = [[">", ">", ">", ""], ["^", "", "^", ""], ["^", ">", "^", "<"]]      # the best actions printed by gridworld_dp.py
CLIFF_SARSA = ["....********", ".****......*", "**.........*", "SCCCCCCCCCCG"]        # td_cliff.out
CLIFF_Q = ["............", "............", "************", "SCCCCCCCCCCG"]


def _green(v):
    """Fill colour of a value square: the larger the value, the greener."""
    k = max(0.0, min(1.0, float(v)))
    a, b = (255, 255, 255), (150, 215, 180)
    return "#" + "".join(f"{round(x + (y - x) * k):02x}" for x, y in zip(a, b))


def _cell_text(v):
    if isinstance(v, str):
        return v.replace("-", "−")
    return "0" if v == 0 else f"{v:.3f}"


# ---------------------------------------------------------------- section 0

@nf.figure("teacher-or-result", size=(8.5, 3.7))
def teacher_or_result(ax, t):
    nf.text(ax, 22, 41, t("지도 학습: 수마다 정답이 있습니다", "Supervised: every move has an answer"), bold=True, fs=10.5)
    nf.text(ax, 75, 41, t("강화학습: 결과만 있습니다", "Reinforcement: only a result"), bold=True, fs=10.5)
    for k in range(4):
        x = 6 + k * 10
        nf.box(ax, x, 27, 8.6, 8, t(f"{k + 1}수", f"move {k + 1}"), fc=nf.WHITE, fs=10)
        nf.text(ax, x, 17.5, "✓", color=nf.GREEN, bold=True, fs=14)
        nf.text(ax, x, 11.5, t("정답", "answer"), fs=9.5, color=nf.GREEN)
    prev = None
    for k in range(4):
        x = 56 + k * 9.6
        b = nf.box(ax, x, 27, 8.6, 8, t(f"{k + 1}수", f"move {k + 1}"), fc=nf.WHITE, fs=10)
        nf.text(ax, x, 17.5, "?", color=nf.MUTED, bold=True, fs=14)
        if prev:
            nf.arrow(ax, prev, b, lw=1.2, color=nf.MUTED, gap=0.3)
        prev = b
    end = nf.box(ax, 94, 27, 9, 8, t("결과", "result"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10, bold=True)
    nf.arrow(ax, prev, end, lw=1.2, color=nf.MUTED, gap=0.3)
    nf.text(ax, 94, 17, t("이김/짐", "win/lose"), fs=9.5, color=nf.GREEN)
    nf.note(ax, 22, 3.5, t("문제와 정답 짝으로 배웁니다", "learns from question-and-answer pairs"))
    nf.note(ax, 75, 3.5, t("끝난 뒤에야 어느 수가 좋았는지 짐작합니다", "only afterwards guesses which moves were good"))


# ---------------------------------------------------------------- section 1

@nf.figure("agent-loop", size=(8.5, 3.6))
def agent_loop(ax, t):
    nf.box(ax, 20, 22, 30, 22, t("에이전트 (강아지)\n\n정책으로 행동을 고름", "Agent (the puppy)\n\npicks an action\nwith its policy"),
           fc=nf.INDIGO_SOFT, fs=11, bold=True)
    nf.box(ax, 80, 22, 30, 22, t("환경\n(간식이 오가는 세계)", "Environment\n(the world that\ngives treats)"),
           fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=11, bold=True)
    nf.arrow(ax, (35.5, 27), (64.5, 27), t("1. 행동: 앉기", "1. action: sit"), color=nf.INDIGO, lw=2, off=2.4, tc=nf.INK, gap=0)
    nf.arrow(ax, (64.5, 20), (35.5, 20), t("2. 보상: 간식 +1", "2. reward: treat +1"), color=nf.GREEN, lw=2, off=2.4, tc=nf.INK, gap=0)
    nf.arrow(ax, (64.5, 13), (35.5, 13), t("2. 다음 상태", "2. next state"), color=nf.BLUE, lw=2, off=2.4, tc=nf.INK, gap=0)
    nf.note(ax, 50, 3.5, t("보상과 다음 상태를 받고, 다시 행동합니다", "gets a reward and a new state, then acts again"))


@nf.figure("discount-steps", size=(7.5, 3.5), kind="plot")
def discount_steps(ax, t):
    steps = np.arange(1, 6)
    factor = GAMMA ** (steps - 1)
    bars = ax.bar(steps, factor, color=[nf.BLUE_SOFT] * 4 + [nf.GREEN], edgecolor=nf.BLUE, linewidth=1.2, width=0.62)
    for s, f in zip(steps, factor):
        ax.text(s, f + 0.03, f"{f:.4g}", ha="center", va="bottom", fontsize=10.5, color=nf.INK)
    ax.set_xticks(steps)
    ax.set_xticklabels([t(f"{s}걸음", f"step {s}") for s in steps])
    ax.set_ylim(0, 1.32)
    ax.text(3.7, 1.04, t("보상 +1은 여기서 받음\n+1 × 0.6561 = 0.6561", "the +1 reward arrives here\n+1 × 0.6561 = 0.6561"),
            ha="center", va="bottom", fontsize=10, color=nf.INK)
    ax.annotate("", xy=(4.95, 0.82), xytext=(4.5, 1.08), arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    nf.style(ax, None, t("곱하는 γ의 거듭제곱 (γ = 0.9)", "power of γ it is multiplied by (γ = 0.9)"))


# ---------------------------------------------------------------- section 2

@nf.figure("bandit-arms", size=(8.5, 4.0))
def bandit_arms(ax, t):
    info = [(0, 1.0, 4, 1.11), (1, 2.0, 0, 0.00), (2, 1.5, 6, 1.32)]
    for k, (arm, true, pulls, est) in zip((17, 50, 83), info):
        bad = pulls == 0
        nf.box(ax, k, 29, 26, 8, t(f"{arm}번 팔", f"arm {arm}"), fc=nf.AMBER_SOFT if bad else nf.INDIGO_SOFT,
               ec=nf.AMBER if bad else nf.INDIGO, bold=True)
        nf.text(ax, k, 20.5, t(f"당긴 횟수: {pulls}", f"pulls: {pulls}"), color=nf.RED if bad else nf.INK, bold=bad)
        nf.text(ax, k, 13.5, t(f"추정 평균: {est:.2f}", f"estimate: {est:.2f}"))
        nf.note(ax, k, 6.5, t(f"숨은 진짜 평균: {true:.1f}", f"hidden true mean: {true:.1f}"))
    nf.text(ax, 50, 41.5, t("10번 당긴 뒤 (bandit.py의 첫 부분)", "after 10 pulls (the first part of bandit.py)"),
            bold=True, fs=10.5)
    nf.note(ax, 50, 1.6, t("가장 좋은 1번 팔은 한 번도 당겨 보지 못했습니다", "the best arm, arm 1, was never tried"),
            color=nf.RED)


@nf.figure("running-average", size=(7.5, 3.6), kind="plot")
def running_average(ax, t):
    rewards = np.array([1.82, 1.36, 0.52])
    est = np.cumsum(rewards) / np.arange(1, 4)                      # 1.82, 1.59, 1.23 as in the notes
    n = np.arange(1, 4)
    ax.plot(n, est, marker="o", ms=7, lw=2.2, color=nf.INDIGO, label=t("추정 Q (평균)", "estimate Q (the mean)"))
    ax.scatter(n, rewards, s=60, color=nf.AMBER, zorder=3, label=t("받은 보상 r", "reward r received"))
    for x, r, q in zip(n, rewards, est):
        ax.text(x + 0.06, r - 0.1, f"{r:.2f}", color="#b26a00", fontsize=10.5, va="top")
        ax.text(x + 0.06, q + 0.08, f"{q:.2f}", color=nf.INDIGO, fontsize=10.5, va="bottom")
    ax.annotate("1.82 + (1.36 − 1.82) / 2 = 1.59", xy=(2, 1.59), xytext=(0.8, 0.3), fontsize=10, color=nf.INK,
                arrowprops=dict(arrowstyle="->", color=nf.MUTED))
    ax.set_xticks(n)
    ax.set_xticklabels([t(f"{k}번째", f"pull {k}") for k in n])
    ax.set_xlim(0.7, 3.5)
    ax.set_ylim(0, 2.3)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    nf.style(ax, None, t("값", "value"))


@nf.figure("strategy-bars", size=(7.5, 3.3), kind="plot")
def strategy_bars(ax, t):
    names = [t("그리디 (ε = 0)", "greedy (ε = 0)"), "ε = 0.01", "ε = 0.1", "UCB, c = 2"]
    vals = [1.030, 1.298, 1.374, 1.483]
    cols = [nf.RED, nf.AMBER, nf.GREEN, nf.INDIGO]
    y = np.arange(4)[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v - 0.03, yy, f"{v:.3f}", ha="right", va="center", color=nf.WHITE, fontsize=10.5, fontweight="bold")
    ax.axvline(1.536, color=nf.MUTED, ls="--", lw=1.5)
    ax.text(1.528, 3.62, t("최고 1.536", "best possible 1.536"), ha="right", va="bottom", fontsize=10, color=nf.MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0.8, 1.62)
    ax.set_ylim(-0.5, 4.05)
    nf.style(ax, t("한 번 당길 때 평균 보상 (마지막 100번)", "average reward per pull (last 100 pulls)"), None)


# ---------------------------------------------------------------- section 3

@nf.figure("grid-world", size=(8.5, 3.5))
def grid_world(ax, t):
    cell = 9
    vals = [["", "", "", t("사과", "apple")], ["", "", "", t("폭탄", "bomb")], ["S", "", "", ""]]
    vals[1][1] = t("벽", "wall")
    colors = {(0, 3): nf.GREEN_SOFT, (1, 3): nf.RED_SOFT, (1, 1): nf.GRAY_SOFT, (2, 0): nf.INDIGO_SOFT}
    nf.grid(ax, 12, 31, vals, cell=cell, colors=colors, fs=10, bold={(2, 0)}, rows=["0", "1", "2"],
            cols=["0", "1", "2", "3"])
    nf.text(ax, 12 + 2 * cell, 33.5 + 3.3, t("열", "column"), fs=9.5, color=nf.MUTED)
    nf.text(ax, 4, 31 - 1.5 * cell, t("행", "row"), fs=9.5, color=nf.MUTED)
    items = [(t("사과: +1, 끝", "apple: +1, ends"), nf.GREEN_SOFT, nf.GREEN),
             (t("폭탄: −1, 끝", "bomb: −1, ends"), nf.RED_SOFT, nf.RED),
             (t("벽: 지나갈 수 없음", "wall: cannot enter"), nf.GRAY_SOFT, nf.LINE),
             (t("S: 출발 (2,0)", "S: start (2,0)"), nf.INDIGO_SOFT, nf.INDIGO)]
    for k, (s, fc, ec) in enumerate(items):
        yy = 36 - k * 7
        ax.add_patch(Rectangle((62, yy - 2.2), 4.5, 4.4, facecolor=fc, edgecolor=ec, linewidth=1.3))
        nf.text(ax, 69, yy, s, ha="left", fs=10.5)
    nf.text(ax, 62, 7.5, t("다른 모든 걸음의 보상은 0, γ = 0.9", "every other step: reward 0, γ = 0.9"), ha="left",
            fs=10.5, color=nf.MUTED)


@nf.figure("bellman-choices", size=(8.5, 4.4))
def bellman_choices(ax, t):
    cell = 8.5
    x0, y0 = 6, 37
    vals = [["", "", "1.0", "+1"], ["", t("벽", "wall"), "?", "−1"], ["", "", "0.81", ""]]
    colors = {(0, 3): nf.GREEN_SOFT, (1, 3): nf.RED_SOFT, (1, 1): nf.GRAY_SOFT, (1, 2): nf.AMBER_SOFT,
              (0, 2): nf.GREEN_SOFT}
    c = nf.grid(ax, x0, y0, vals, cell=cell, colors=colors, fs=10.5, bold={(1, 2)})
    here = c[1][2]
    for (di, dj), col in {(-1, 0): nf.GREEN, (0, 1): nf.RED, (1, 0): nf.MUTED}.items():
        tgt = c[1 + di][2 + dj]
        a = (here[0] + dj * 2.4, here[1] - di * 2.4)
        b = (tgt[0] - dj * 2.9, tgt[1] + di * 2.9)
        nf.arrow(ax, a, b, color=col, lw=2.2, gap=0)
    nf.arrow(ax, (here[0] - 2.4, here[1]), (here[0] - 6.2, here[1]), color=nf.MUTED, lw=1.6, gap=0)
    nf.note(ax, 22, 5.8, t("(1,2)에서 네 행동을 모두 따져 봅니다", "from (1,2), try all four actions"))
    rows = [(t("위", "up"), "0 + 0.9 × 1.0 = 0.9", nf.GREEN_SOFT, nf.GREEN, True),
            (t("오른쪽", "right"), "−1 + 0.9 × 0 = −1.0", nf.RED_SOFT, nf.RED, False),
            (t("아래", "down"), "0 + 0.9 × 0.81 = 0.729", nf.WHITE, nf.LINE, False),
            (t("왼쪽 (벽)", "left (wall)"), t("0.9 × (이 칸의 가치)", "0.9 × (this square's value)"), nf.WHITE, nf.LINE, False)]
    for k, (name, calc, fc, ec, best) in enumerate(rows):
        yy = 40 - k * 9.5
        nf.box(ax, 58, yy, 14, 7, name, fc=fc, ec=ec, fs=10.5, bold=best)
        nf.box(ax, 82, yy, 30, 7, calc, fc=fc, ec=ec, fs=10.5, bold=best)
    nf.text(ax, 70, 4.2, t("가장 큰 값 0.9 → (1,2)의 가치 = 0.9, 최선은 위", "largest is 0.9 → V(1,2) = 0.9, best action: up"),
            color=nf.GREEN, bold=True, fs=10.5)


# ---------------------------------------------------------------- section 4

@nf.figure("value-sweeps", size=(9, 3.3))
def value_sweeps(ax, t):
    cell = 7.6
    for n, x0 in zip((1, 2, 3), (2, 35, 68)):
        nf.text(ax, x0 + 2 * cell, 33.5, t(f"{n}번 훑은 뒤", f"after sweep {n}"), bold=True, fs=10.5)
        data = SWEEPS[n]
        nf.grid(ax, x0, 30, [[_cell_text(v) if v != "#" else t("벽", "wall") for v in row] for row in data],
                cell=cell, cell_h=7, fs=9,
                colors=lambda i, j, v, d=data: nf.GRAY_SOFT if d[i][j] == "#" else
                (nf.GREEN_SOFT if d[i][j] == "+1" else nf.RED_SOFT if d[i][j] == "-1" else
                 _green(d[i][j]) if not isinstance(d[i][j], str) else None))
    nf.arrow(ax, (31.5, 19.5), (34.5, 19.5), color=nf.MUTED, lw=1.6, gap=0)
    nf.arrow(ax, (64.5, 19.5), (67.5, 19.5), color=nf.MUTED, lw=1.6, gap=0)
    nf.note(ax, 50, 3.2, t("사과 옆에서 시작한 높은 값이 한 걸음씩 바깥으로 번집니다 (진할수록 큰 값)",
                           "the high value next to the apple spreads one step at a time (darker = larger)"))


@nf.figure("policy-arrows", size=(8.5, 3.9))
def policy_arrows(ax, t):
    cell, x0, y0 = 11, 6, 37
    route = {(2, 0), (1, 0), (0, 0), (0, 1), (0, 2)}
    colors = {}
    for i in range(3):
        for j in range(4):
            if (i, j) in route:
                colors[(i, j)] = nf.AMBER_SOFT
    colors.update({(0, 3): nf.GREEN_SOFT, (1, 3): nf.RED_SOFT, (1, 1): nf.GRAY_SOFT, (2, 3): nf.BLUE_SOFT})
    vals = [[f"{FINAL[i][j]:.3f}" if not isinstance(FINAL[i][j], str) else "" for j in range(4)] for i in range(3)]
    vals[0][3], vals[1][3] = "+1", "−1"
    vals[1][1] = t("벽", "wall")
    vals[2][0] = "S  " + vals[2][0]
    c = nf.grid(ax, x0, y0, vals, cell=cell, cell_h=9.5, colors=colors, fs=10)
    dirs = {">": (1, 0), "<": (-1, 0), "^": (0, 1)}
    for i in range(3):
        for j in range(4):
            a = ARROWS[i][j]
            if a:
                cx, cy = c[i][j]
                dx, dy = dirs[a]
                nf.arrow(ax, (cx - dx * 2.6, cy + 2.9 - dy * 1.3), (cx + dx * 2.6, cy + 2.9 + dy * 1.3), color=nf.INDIGO,
                         lw=2, gap=0)
    nf.text(ax, 70, 35, t("출발점에서 따라가면", "Follow the arrows from S"), bold=True, fs=10.5, ha="left")
    nf.text(ax, 70, 27, t("위, 위, 오른쪽, 오른쪽, 오른쪽", "up, up, right, right, right"), fs=10.5, ha="left")
    nf.text(ax, 70, 19.5, t("5걸음 → 사과", "5 steps → apple"), fs=10.5, ha="left")
    nf.text(ax, 70, 12, "0.9 × 0.9 × 0.9 × 0.9 = 0.6561", fs=10.5, ha="left", color=nf.GREEN, bold=True)
    nf.note(ax, 27, 3.2, t("(2,3)의 화살표는 폭탄을 피해 왼쪽으로 돌아갑니다", "the arrow at (2,3) turns left, away from the bomb"),
            color=nf.RED)


@nf.figure("policy-iteration-steps", size=(7, 3.3), kind="plot")
def policy_iteration_steps(ax, t):
    changed = [2, 2, 2, 1, 0]
    x = np.arange(1, 6)
    ax.bar(x, changed, color=[nf.INDIGO] * 4 + [nf.GREEN], width=0.6)
    for xx, v in zip(x, changed):
        ax.text(xx, v + 0.06, str(v), ha="center", va="bottom", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([t(f"{k}단계", f"step {k}") for k in x])
    ax.set_ylim(0, 3.4)
    ax.set_yticks([0, 1, 2])
    ax.text(4.3, 2.3, t("바뀐 칸 없음: 멈춤\n(가치 반복과 같은 정책)", "nothing changed: stop\n(same policy as value iteration)"),
            ha="center", va="bottom", fontsize=10, color=nf.INK)
    ax.annotate("", xy=(5, 0.5), xytext=(4.9, 2.2), arrowprops=dict(arrowstyle="->", color=nf.GREEN))
    nf.style(ax, t("정책 개선 단계", "policy improvement step"), t("행동이 바뀐 칸 수", "squares whose action changed"))


# ---------------------------------------------------------------- section 5

@nf.figure("monte-carlo-backwards", size=(8.5, 3.8))
def monte_carlo_backwards(ax, t):
    xs = [20, 50, 80]
    rets = [-3, -2, -1]
    boxes = []
    for k, x in enumerate(xs):
        nf.box(ax, x, 12, 18, 7, t(f"걸음 {k + 1}", f"step {k + 1}"), fc=nf.WHITE, fs=10.5)
        nf.text(ax, x, 5, t("보상 −1", "reward −1"), fs=10.5, color=nf.MUTED)
        boxes.append(nf.box(ax, x, 27, 18, 8, f"G = {rets[k]}".replace("-", "−"), fc=nf.GREEN_SOFT, ec=nf.GREEN,
                            bold=True, fs=11))
    nf.arrow(ax, (xs[0] + 9.5, 12), (xs[1] - 9.5, 12), color=nf.MUTED, lw=1.3, gap=0)
    nf.arrow(ax, (xs[1] + 9.5, 12), (xs[2] - 9.5, 12), color=nf.MUTED, lw=1.3, gap=0)
    nf.arrow(ax, boxes[2], boxes[1], "−1 + (−1)", color=nf.INDIGO, lw=2, off=2.4, tc=nf.INK)
    nf.arrow(ax, boxes[1], boxes[0], "−1 + (−2)", color=nf.INDIGO, lw=2, off=2.4, tc=nf.INK)
    nf.text(ax, 4, 38.5, t("판이 끝난 뒤, 끝에서부터 거꾸로 수익 G를 구합니다 (γ = 1)",
                           "after the episode, work out G backwards from the end (γ = 1)"), ha="left", fs=10.5, bold=True)


# ---------------------------------------------------------------- section 6

@nf.figure("td-vs-monte-carlo", size=(8.5, 3.8))
def td_vs_monte_carlo(ax, t):
    for row, (y, title, early) in enumerate([(31, t("몬테카를로", "Monte Carlo"), False),
                                            (13, t("시간차 학습", "Temporal difference"), True)]):
        nf.text(ax, 2, y + 8.5, title, bold=True, ha="left", fs=10.5)
        prev = None
        for k in range(5):
            x = 12 + k * 17
            b = nf.box(ax, x, y, 11, 7, str(k + 1), fc=nf.WHITE, fs=10.5)
            if prev:
                nf.arrow(ax, prev, b, color=nf.MUTED, lw=1.3, gap=0.3)
            prev = b
            if early and k < 4:
                nf.node(ax, x, y - 6, "", r=1.3, fc=nf.AMBER)
        end = nf.box(ax, 97 - 1, y, 6, 7, t("끝", "end"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
        nf.arrow(ax, prev, end, color=nf.MUTED, lw=1.3, gap=0.3)
        nf.node(ax, 96, y - 6, "", r=1.3, fc=nf.AMBER)
    nf.note(ax, 98.5, 39.5, t("끝나야 한 번 고칩니다", "one update, only when the episode is over"), color=nf.INK, ha="right")
    nf.note(ax, 98.5, 21.5, t("한 걸음마다 고칩니다", "an update at every step"), color=nf.INK, ha="right")
    nf.node(ax, 28, 1.9, "", r=1.3, fc=nf.AMBER)
    nf.note(ax, 31, 1.9, t("= 추정을 고치는 때", "= a moment when the estimate is corrected"), ha="left")


@nf.figure("td-update-line", size=(8.5, 3.4))
def td_update_line(ax, t):
    lo, hi = 8, 92

    def X(v):                                  # the value -12 sits at x = 8 and 0 at x = 92
        return lo + (v + 12) / 12 * (hi - lo)

    ax.plot([X(-12), X(0.6)], [20, 20], color=nf.LINE, lw=3, zorder=1, solid_capstyle="round")
    for v in (-12, -9, -6, -3, 0):
        ax.plot([X(v), X(v)], [18.6, 21.4], color=nf.MUTED, lw=1.3)
        nf.text(ax, X(v), 15, f"{v}".replace("-", "−"), fs=10, color=nf.MUTED)
    nf.node(ax, X(0), 20, "", r=1.9, fc=nf.INDIGO)
    nf.node(ax, X(-11), 20, "", r=1.9, fc=nf.GREEN)
    nf.node(ax, X(-5.5), 20, "", r=1.9, fc=nf.AMBER)
    nf.text(ax, X(0) - 2, 33, t("지금의 Q = 0", "current Q = 0"), color=nf.INDIGO, bold=True, fs=10.5, ha="center")
    nf.text(ax, X(-11) + 4, 33, t("목표값 = −11", "target = −11"), color=nf.GREEN, bold=True, fs=10.5)
    nf.text(ax, X(-5.5), 33, t("새 Q = −5.5", "new Q = −5.5"), color="#b26a00", bold=True, fs=10.5)
    nf.arrow(ax, (X(0) - 2, 28.8), (X(-5.5) + 3, 28.8), color=nf.AMBER, lw=2, gap=0)
    nf.text(ax, X(-2.75) + 1, 26.2, t("α = 0.5: 절반만 이동", "α = 0.5: half of the way"), fs=9.5, color=nf.MUTED)
    nf.note(ax, 50, 6.5, t("목표값 = −1 + 1 × (−10) = −11    새 Q = 0 + 0.5 × (−11 − 0) = −5.5",
                           "target = −1 + 1 × (−10) = −11    new Q = 0 + 0.5 × (−11 − 0) = −5.5"), color=nf.INK, fs=10)


@nf.figure("sarsa-or-q-learning", size=(8.5, 4.2))
def sarsa_or_q_learning(ax, t):
    s2 = nf.box(ax, 15, 21, 20, 10, t("다음 상태 s′", "next state s′"), fc=nf.WHITE, fs=10.5, bold=True)
    good = nf.box(ax, 50, 33, 24, 8, t("가장 좋은 행동", "the best action"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    bad = nf.box(ax, 50, 9, 24, 8, t("탐험으로 고른 행동 a′", "action a′ picked by exploring"), fc=nf.RED_SOFT, ec=nf.RED,
                 fs=10)
    nf.arrow(ax, s2, good, color=nf.MUTED, lw=1.4)
    nf.arrow(ax, s2, bad, color=nf.MUTED, lw=1.4)
    nf.box(ax, 85, 33, 26, 9, t("Q-learning\n목표에 max Q(s′, ·)를 씀", "Q-learning\nuses max Q(s′, ·)"), fc=nf.GREEN_SOFT,
           ec=nf.GREEN, fs=10, bold=True)
    nf.box(ax, 85, 9, 26, 9, t("SARSA\n목표에 Q(s′, a′)를 씀", "SARSA\nuses Q(s′, a′)"), fc=nf.RED_SOFT, ec=nf.RED,
           fs=10, bold=True)
    nf.arrow(ax, (62.5, 33), (71.5, 33), color=nf.GREEN, lw=2, gap=0)
    nf.arrow(ax, (62.5, 9), (71.5, 9), color=nf.RED, lw=2, gap=0)
    nf.note(ax, 85, 25.5, t("실수해도 완벽하게 한다고 가정", "assumes perfect play from now on"))
    nf.note(ax, 85, 16.5, t("자신의 실수까지 계산에 넣음", "counts its own slips too"))


@nf.figure("cliff-routes", size=(8.5, 4.1))
def cliff_routes(ax, t):
    cell = 5.4
    x0 = 3

    def draw(rows, top, colour, title, detail):
        vals = [[("S" if ch == "S" else "G" if ch == "G" else t("절벽", "cliff") if ch == "C" else "") for ch in r]
                for r in rows]
        cols = {}
        for i, r in enumerate(rows):
            for j, ch in enumerate(r):
                cols[(i, j)] = (colour if ch == "*" else nf.RED_SOFT if ch == "C" else nf.GREEN_SOFT if ch == "G"
                                else nf.INDIGO_SOFT if ch == "S" else None)
        nf.grid(ax, x0, top, vals, cell=cell, cell_h=3.9, fs=8.5, colors=cols)
        nf.text(ax, x0, top + 2.8, title, bold=True, ha="left", fs=10.5)
        nf.text(ax, x0 + 12 * cell + 3, top - 7.8, detail, ha="left", fs=10)

    draw(CLIFF_SARSA, 41, nf.BLUE_SOFT, t("SARSA: 17걸음, 위쪽으로 멀리 돌아감", "SARSA: 17 steps, far round the top"),
         t("학습 중 보상\n−26.2", "reward while\nlearning −26.2"))
    draw(CLIFF_Q, 20.5, nf.AMBER_SOFT, t("Q-learning: 13걸음, 절벽 바로 위", "Q-learning: 13 steps, right above the cliff"),
         t("학습 중 보상\n−52.1", "reward while\nlearning −52.1"))
    nf.note(ax, 50, 1.8, t("색칠한 칸이 학습이 끝난 뒤 그리디 경로입니다", "the coloured squares are the greedy route after learning"))


# ---------------------------------------------------------------- story

@nf.figure("story-bead-rules", size=(8.5, 3.9))
def story_bead_rules(ax, t):
    nf.text(ax, 16, 42, t("판 중에 뽑은 구슬", "A bead drawn during a game"), bold=True, fs=10.5)
    nf.box(ax, 16, 27, 24, 14, "", fc=nf.AMBER_SOFT, ec="#b26a00")
    beads = [(8, 29, nf.INDIGO), (13, 24, nf.GREEN), (18, 29.5, nf.RED), (23, 24, nf.INDIGO), (11, 32, nf.GREEN),
             (21, 33, nf.RED)]
    for x, y, c in beads:
        ax.add_patch(Circle((x, y), 1.7, facecolor=c, edgecolor=nf.WHITE, linewidth=0.8, zorder=4))
    ax.add_patch(Circle((16, 13), 2.2, facecolor=nf.INDIGO, edgecolor=nf.INK, linewidth=1.4, zorder=4))
    nf.note(ax, 16, 6.5, t("상자에서 무작위로 하나", "one, drawn at random"))
    outs = [(t("이김", "win"), t("같은 색 구슬\n3개 더 넣기", "add 3 more beads\nof that colour"), nf.GREEN, 3, True),
            (t("비김", "draw"), t("같은 색 구슬\n1개 더 넣기", "add 1 more bead\nof that colour"), nf.AMBER, 1, True),
            (t("짐", "loss"), t("꺼낸 구슬을\n돌려놓지 않기", "do not put\nthe bead back"), nf.RED, 0, False)]
    for k, (name, rule, col, extra, back) in enumerate(outs):
        yy = 34 - k * 12
        b = nf.box(ax, 49, yy, 12, 8, name, fc=nf.WHITE, ec=col, fs=10.5, bold=True)
        nf.arrow(ax, (31, 20), (42, yy), color=nf.MUTED, lw=1.2, gap=0.5)
        nf.arrow(ax, b, (58, yy), color=col, lw=1.8, gap=0.4)
        for e in range(extra):
            ax.add_patch(Circle((62 + e * 4.2, yy), 1.7, facecolor=nf.INDIGO, edgecolor=nf.INK, linewidth=0.8, zorder=4))
        if not back:
            nf.text(ax, 62, yy, "x", color=nf.RED, fs=14, bold=True)
        nf.text(ax, 76, yy, rule, fs=9.5, ha="left")


nf.run(__file__)
