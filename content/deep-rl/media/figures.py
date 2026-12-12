# Concept pictures for the notes of "Deep reinforcement learning".
#   python3 content/deep-rl/media/figures.py              draw every picture (Korean and English)
#   python3 content/deep-rl/media/figures.py one-hot      draw one
# t("한국어", "English") picks the label for the language being drawn.
# Numbers come from the notes and the example outputs (dqn.out, reinforce.out) or are computed here.
import math
import pathlib
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
import notefig as nf  # noqa: E402

GAMMA = 0.9
Q_START = [0.656, 0.59, 0.59, 0.656]          # dqn.out: up, down, left, right
Q_BEFORE = [-0.159, 0.047, -0.026, -0.096]    # dqn.out
POLICY = [">>>+", "^#^-", "^>^<"]             # dqn.out


def softmax(v):
    e = np.exp(np.array(v, dtype=float))
    return e / e.sum()


# ---------------------------------------------------------------- section 0

@nf.figure("table-too-big", size=(8, 3.4))
def table_too_big(ax, t):
    nf.text(ax, 17, 38, t("앞 장: 칸마다 숫자 하나", "Before: a number per square"), bold=True)
    nf.grid(ax, 5, 32, [["Q"] * 4 for _ in range(3)], cell=6.5, cell_h=6.5,
            colors=lambda i, j, v: nf.GRAY_SOFT if (i, j) == (1, 1) else nf.GREEN_SOFT)
    nf.note(ax, 17, 8, t("12칸이면 표 하나로 충분", "12 squares: one table is enough"))
    nf.text(ax, 62, 38, t("이 장: 상황이 너무 많다", "This chapter: far too many situations"), bold=True)
    items = [t("비디오 게임 화면", "a video-game screen"), t("바둑판", "a Go board"),
             t("로봇 팔의 관절 각도", "a robot arm's joint angles")]
    for k, s in enumerate(items):
        y = 30 - k * 8.5
        b = nf.box(ax, 50, y, 32, 6.5, s, fc=nf.WHITE, ec=nf.MUTED, fs=10)
        nf.arrow(ax, b, (71, y), color=nf.RED, lw=1.4)
        nf.text(ax, 73, y, t("표를 못 만든다", "no table possible"), fs=9.5, color=nf.RED, ha="left")
    nf.note(ax, 62, 4.5, t("가능한 상황이 원자 수만큼 많다", "as many situations as there are atoms"))


# ---------------------------------------------------------------- section 1

@nf.figure("memorize-vs-rule", size=(8, 3.4), kind="plot", panels=("plot", "plot"))
def memorize_vs_rule(axs, t):
    rng = np.random.default_rng(3)
    xs = np.linspace(0, 10, 11)
    ys = 0.4 + 0.5 * np.sin(xs / 3.2) + rng.normal(0, 0.03, xs.size)
    xx = np.linspace(0, 10, 200)
    a, b = axs
    a.plot(xs[::2], ys[::2], "o", color=nf.INDIGO, ms=6)
    for x in (1, 3, 5, 7, 9):
        a.plot([x], [0.05], marker="x", color=nf.RED, ms=7)
    a.set_ylim(0, 1.15)
    a.set_title(t("표: 본 칸만 안다", "Table: only squares seen"), fontsize=10.5)
    nf.style(a, t("상황", "situation"), t("가치", "value"))
    b.plot(xs[::2], ys[::2], "o", color=nf.INDIGO, ms=6)
    b.plot(xx, 0.4 + 0.5 * np.sin(xx / 3.2), color=nf.GREEN, lw=2.2)
    b.set_ylim(0, 1.15)
    b.set_title(t("신경망: 비슷하면 비슷한 값", "Network: similar in, similar out"), fontsize=10.5)
    nf.style(b, t("상황", "situation"), t("가치", "value"))
    a.text(5, 0.17, t("x = 못 본 상황: 값을 모름", "x = unseen: no value"), ha="center", fontsize=9, color=nf.RED)


@nf.figure("one-hot", size=(8, 3.4))
def one_hot(ax, t):
    nf.text(ax, 16, 38, t("격자 세계", "the grid world"), bold=True)
    labels = [[f"{i}" for i in range(r * 4, r * 4 + 4)] for r in range(3)]
    nf.grid(ax, 3, 33, labels, cell=6.5, cell_h=6.5, fs=10,
            colors=lambda i, j, v: nf.AMBER if (i, j) == (2, 0) else (nf.GRAY_SOFT if (i, j) == (1, 1) else None))
    nf.note(ax, 16, 9.5, t("칸 (2,0) = 8번 칸 (출발)", "square (2,0) = number 8 (start)"))
    nf.arrow(ax, (31, 23.5), (37, 23.5), color=nf.AMBER, lw=2)
    vals = [1 if k == 8 else 0 for k in range(12)]
    nf.text(ax, 67, 38, t("신경망 입력: 숫자 12개", "network input: 12 numbers"), bold=True)
    cells = nf.grid(ax, 38, 27, [vals], cell=5, cell_h=6, fs=11,
                    colors=lambda i, j, v: nf.AMBER if v == 1 else nf.WHITE, bold={(0, 8)})
    for k in (0, 8, 11):
        nf.note(ax, cells[0][k][0], 20.5, str(k), fs=9.5)
    nf.note(ax, 67, 16, t("8번 자리만 1, 나머지는 0", "only place 8 is 1, the rest are 0"))
    nf.text(ax, 67, 8.5, "[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]", fs=10.5, bold=True)


@nf.figure("q-network", size=(8, 4.2))
def q_network(ax, t):
    ins = [nf.node(ax, 12, 45 - k * 3.3, r=1.35, fc=nf.AMBER if k == 8 else nf.GRAY_SOFT, ec=nf.MUTED, lw=1) for k in range(12)]
    hid = [nf.node(ax, 44, 42 - k * 2.4, r=1.0, fc=nf.INDIGO_SOFT, ec=nf.INDIGO, lw=1) for k in range(8)]
    outs = [nf.node(ax, 74, 38 - k * 7, r=2.0, fc=nf.GREEN) for k in range(4)]
    for a_ in ins[::2]:
        for h in hid[::2]:
            nf.line(ax, a_, h, color=nf.LINE, lw=0.6, gap=0)
    for h in hid[::2]:
        for o in outs:
            nf.line(ax, h, o, color=nf.LINE, lw=0.6, gap=0)
    nf.text(ax, 12, 51, t("입력 12", "input: 12"), bold=True)
    nf.note(ax, 12, 3, t("원-핫 (8번이 1)", "one-hot (place 8 is 1)"))
    nf.text(ax, 44, 51, t("은닉 유닛 32", "hidden units: 32"), bold=True)
    nf.note(ax, 44, 3, t("(그림에는 일부만)", "(only some drawn)"))
    nf.text(ax, 84, 51, t("출력 4: Q 값", "output 4: Q values"), bold=True)
    for k, name in enumerate(t(["위", "아래", "왼쪽", "오른쪽"], ["up", "down", "left", "right"])):
        nf.text(ax, 78.5, 38 - k * 7, f"{name}  " + f"{Q_BEFORE[k]:+.3f}".replace("-", "−"), fs=10, ha="left")
    nf.note(ax, 84, 3, t("학습 전 출발 칸: 뒤죽박죽", "start square, untrained"))


# ---------------------------------------------------------------- section 2

@nf.figure("replay-buffer", size=(8, 3.6))
def replay_buffer(ax, t):
    nf.text(ax, 17, 41, t("그냥 쓰면", "Without a buffer"), bold=True)
    prev = None
    for k in range(4):
        b = nf.box(ax, 6 + k * 11, 30, 6.5, 7, "", fc=nf.RED_SOFT, ec=nf.RED)
        nf.text(ax, 6 + k * 11, 30, f"#{k + 1}", fs=9.5)
        if prev:
            nf.arrow(ax, prev, b, lw=1.2, color=nf.MUTED, gap=0.2)
        prev = b
    nf.note(ax, 17, 19.5, t("방금 한 움직임만 연달아:\n서로 너무 닮았다", "only the latest moves, in a row:\nvery alike"), color=nf.RED)
    nf.text(ax, 72, 41, t("재생 버퍼", "Replay buffer"), bold=True)
    nf.note(ax, 72, 36.5, t("최근 움직임 2000개 (상태, 행동, 보상, 다음 상태)", "last 2000 moves (state, action, reward, next state)"))
    pick = {1, 4, 6, 9, 12, 14, 17, 19}
    for k in range(20):
        x, y = 51 + (k % 10) * 4.6, 28 - (k // 10) * 5.2
        ax.add_patch(Rectangle((x - 2, y - 2), 4, 4, facecolor=nf.AMBER if k in pick else nf.GRAY_SOFT,
                               edgecolor=nf.MUTED, lw=1, zorder=2))
    nf.arrow(ax, (72, 15.5), (72, 9.5), color=nf.AMBER, lw=2)
    nf.box(ax, 72, 5, 40, 6, t("무작위로 64개를 꺼내 배운다", "learn from 64 random draws"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)


@nf.figure("target-network", size=(8, 3.1))
def target_network(ax, t):
    q = nf.box(ax, 20, 28, 28, 11, t("Q-신경망\n(계속 배움)", "Q-network\n(keeps learning)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO)
    tg = nf.box(ax, 78, 28, 30, 11, t("타깃 네트워크\n(얼린 복사본)", "target network\n(frozen copy)"), fc=nf.BLUE_SOFT, ec=nf.BLUE)
    nf.arrow(ax, q, tg, t("100번 학습마다 한 번 복사", "copied once every 100 updates"), color=nf.BLUE, off=3)
    y = nf.box(ax, 78, 8, 34, 8, "y = r + γ · max Q", fc=nf.GREEN_SOFT, ec=nf.GREEN, bold=True, fs=10.5)
    nf.arrow(ax, tg, y, t("목표값 계산", "computes the target"), color=nf.GREEN, off=-9)
    loss = nf.box(ax, 20, 8, 28, 8, t("손실: 추측과 y의 차이", "loss: guess vs y"), fc=nf.RED_SOFT, ec=nf.RED, fs=10)
    nf.arrow(ax, y, loss, color=nf.RED)
    nf.arrow(ax, loss, q, t("이 차이를 줄이도록 고침", "fix to shrink it"), color=nf.RED, off=-8.5)


@nf.figure("hand-update", size=(8, 3.4))
def hand_update(ax, t):
    s = nf.node(ax, 8, 35, "(2,0)", r=5, fs=9.5)
    s2 = nf.node(ax, 32, 35, "(1,0)", r=5, fs=9.5, fc=nf.AMBER, tc=nf.INK)
    nf.arrow(ax, s, s2, t("위로, 보상 r = 0", "up, reward r = 0"), off=3.5)
    nf.note(ax, 22, 24.5, t("타깃 네트워크: 최고 Q = 0.729", "target network: best Q = 0.729"))
    c1 = nf.box(ax, 75, 35, 46, 7, "y = 0 + 0.9 × 0.729 = 0.6561", fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10.5, bold=True)
    nf.arrow(ax, s2, c1, color=nf.GREEN, lw=1.8)
    nf.text(ax, 75, 26.5, t("지금 신경망의 추측: 0.2 (가정)", "current network's guess: 0.2 (assumed)"), fs=10, color=nf.MUTED)
    c2 = nf.box(ax, 75, 18, 46, 7, t("차이 0.6561 − 0.2 = 0.456", "gap 0.6561 − 0.2 = 0.456"), fc=nf.WHITE, ec=nf.MUTED, fs=10.5)
    c3 = nf.box(ax, 75, 6.5, 46, 7, t("손실 = 0.456² ≈ 0.208", "loss = 0.456² ≈ 0.208"), fc=nf.RED_SOFT, ec=nf.RED, fs=10.5, bold=True)
    nf.arrow(ax, c2, c3, color=nf.RED, lw=1.8)
    nf.note(ax, 25, 9, t("→ 손실을 줄이는 쪽으로\n신경망을 조금 고친다", "→ nudge the network\nto shrink the loss"))


@nf.figure("dqn-result", size=(8, 3.4), panels=("canvas", "plot"), widths=[1, 1])
def dqn_result(axes, t):
    ax, pl = axes
    top = nf.height(ax)
    nf.text(ax, 50, top - 9, t("학습 후 칸마다 고른 행동", "action chosen per square"), fs=10.5, bold=True)
    nf.grid(ax, 6, top - 20, [list(r) for r in POLICY], cell=22, cell_h=14, fs=14, bold={(0, 3), (1, 3)},
            colors=lambda i, j, v: nf.GREEN_SOFT if v == "+" else (nf.RED_SOFT if v == "-" else (nf.GRAY_SOFT if v == "#" else None)))
    nf.note(ax, 50, top - 70, t("+ 사과  − 폭탄  # 벽", "+ apple  − bomb  # wall"))
    names = t(["위", "아래", "왼쪽", "오른쪽"], ["up", "down", "left", "right"])
    cols = [nf.GREEN, nf.MUTED, nf.MUTED, nf.GREEN]
    pl.bar(names, Q_START, color=cols, width=0.6)
    for i, v in enumerate(Q_START):
        pl.text(i, v + 0.015, f"{v:.3f}".rstrip("0") if v == 0.59 else f"{v:.3f}", ha="center", fontsize=9.5)
    pl.set_ylim(0, 0.8)
    pl.set_title(t("출발 칸의 Q 값", "Q values of the start square"), fontsize=10.5)
    nf.style(pl, None, "Q")


# ---------------------------------------------------------------- section 3

@nf.figure("policy-network", size=(8, 2.6))
def policy_network(ax, t):
    a = nf.box(ax, 11, 20, 17, 10, t("상태\n(원-핫 12개)", "state\n(12 one-hot)"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=10)
    b = nf.box(ax, 35, 20, 17, 10, t("신경망", "neural\nnetwork"), fs=10)
    c = nf.box(ax, 59, 20, 17, 10, t("선호도 4개", "4 preferences"), fc=nf.BLUE_SOFT, ec=nf.BLUE, fs=10)
    d = nf.box(ax, 83, 20, 20, 10, t("소프트맥스\n→ 확률", "softmax\n→ probabilities"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    for p, q in [(a, b), (b, c), (c, d)]:
        nf.arrow(ax, p, q, lw=1.6)
    e = nf.box(ax, 83, 5.5, 30, 6, t("확률대로 행동을 뽑는다", "draw an action by chance"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=10)
    nf.arrow(ax, d, e, color=nf.GREEN)
    nf.note(ax, 35, 5.5, t("가치가 아니라 행동의 확률을 직접 낸다", "outputs action chances, not values"))


@nf.figure("policy-update", size=(8, 3.6), kind="plot", panels=("plot", "plot", "plot"))
def policy_update(axs, t):
    before = softmax([0, 0, 0, 0])
    good = softmax([-0.164, -0.164, -0.164, 0.492])
    bad = softmax([0.25, 0.25, 0.25, -0.75])
    for a, p, title, col in [(axs[0], before, t("처음", "before"), nf.MUTED),
                             (axs[1], good, t("G = +0.656 (좋음)", "G = +0.656 (good)"), nf.GREEN),
                             (axs[2], bad, t("G = −1.000 (나쁨)", "G = −1.000 (bad)"), nf.RED)]:
        cols = [nf.GRAY_SOFT] * 3 + [col]
        a.bar(["1", "2", "3", "4"], p, color=[nf.LINE] * 3 + [col], width=0.6)
        for i, v in enumerate(p):
            a.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold" if i == 3 else "normal")
        a.set_ylim(0, 0.5)
        a.set_title(title, fontsize=10.5)
        nf.style(a, t("행동", "action"), t("확률", "probability") if a is axs[0] else None)


# ---------------------------------------------------------------- section 4

@nf.figure("baseline-advantage", size=(8, 3.6), kind="plot")
def baseline_advantage(ax, t):
    rets = [0.66, 0.59, 0.53]
    base = 0.59
    adv = [r - base for r in rets]
    xs = np.arange(3)
    ax.bar(xs, rets, color=nf.BLUE_SOFT, edgecolor=nf.BLUE, width=0.55)
    ax.axhline(base, color=nf.AMBER, lw=2.2)
    ax.text(2.45, base + 0.012, t("기준선 0.59", "baseline 0.59"), color=nf.INK, fontsize=10, ha="right", va="bottom")
    for i, (r, a_) in enumerate(zip(rets, adv)):
        ax.text(i, 0.35, f"G = {r:.2f}", ha="center", fontsize=10.5)
        col = nf.GREEN if a_ > 0.001 else (nf.RED if a_ < -0.001 else nf.MUTED)
        word = t("올린다", "raise") if a_ > 0.001 else (t("내린다", "lower") if a_ < -0.001 else t("그대로", "keep"))
        ax.text(i, 0.1, t("어드밴티지 ", "advantage ") + f"{a_:+.2f}".replace("-", "−") + f"\n{word}", ha="center", fontsize=10.5, color=col, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(t(["에피소드 1", "에피소드 2", "에피소드 3"], ["episode 1", "episode 2", "episode 3"]))
    ax.set_ylim(0, 0.8)
    nf.style(ax, None, t("수익 G", "return G"))


@nf.figure("baseline-results", size=(8, 3.3), kind="plot", panels=("plot", "plot"))
def baseline_results(axs, t):
    labels = t(["기준선 없음", "기준선 있음"], ["no baseline", "with baseline"])
    for a, vals, title, ymax in [(axs[0], [0.616, 0.521], t("마지막 50 에피소드 평균 수익", "return, last 50 episodes"), 0.8),
                                 (axs[1], [1.37, 0.85], t("기울기 크기의 퍼짐", "spread of gradient size"), 1.7)]:
        a.bar(labels, vals, color=[nf.MUTED, nf.INDIGO], width=0.5)
        for i, v in enumerate(vals):
            a.text(i, v - ymax * 0.07, f"{v}", ha="center", fontsize=11, fontweight="bold", color=nf.WHITE)
        a.set_ylim(0, ymax)
        a.set_title(title, fontsize=10.5)
        nf.style(a, None, None)
    axs[0].axhline(0.656, color=nf.GREEN, lw=1.5, linestyle="--")
    axs[0].text(0.5, 0.68, t("가능한 최댓값 0.656", "best possible 0.656"), ha="center", fontsize=9.5, color=nf.GREEN)
    axs[1].text(0.5, 1.5, t("퍼짐은 줄었다", "spread shrank"), ha="center", fontsize=10.5, color=nf.GREEN)


@nf.figure("actor-critic", size=(8, 3.2))
def actor_critic(ax, t):
    actor = nf.box(ax, 19, 28, 30, 11, t("액터\n행동을 고른다 (정책)", "actor\npicks actions (policy)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10)
    critic = nf.box(ax, 81, 28, 30, 11, t("크리틱\n평가한다 (가치 V)", "critic\nrates the state (value V)"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    env = nf.box(ax, 50, 7, 28, 7, t("환경 (격자 세계)", "environment (grid world)"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=10)
    nf.arrow(ax, (19, 22), (38, 10), color=nf.INDIGO, lw=1.8)
    nf.text(ax, 15, 13, t("행동", "action"), fs=9.5, color=nf.INDIGO)
    nf.arrow(ax, (62, 10), (81, 22), color=nf.MUTED, lw=1.8)
    nf.text(ax, 87, 13, t("보상, 다음 상태", "reward, next state"), fs=9.5, color=nf.MUTED)
    nf.arrow(ax, critic, actor, t("평소보다 좋았다/나빴다", "better / worse than usual"), color=nf.AMBER, lw=2, off=2.5)
    nf.note(ax, 50, 36, t("선수(액터)와 코치(크리틱)", "player (actor) and coach (critic)"))


# ---------------------------------------------------------------- section 5

@nf.figure("small-steps", size=(8, 3.4))
def small_steps(ax, t):
    nf.text(ax, 25, 37, t("한 번에 크게 고치면", "One big change"), bold=True)
    old = nf.node(ax, 8, 20, t("옛 정책", "old"), r=5.5, fc=nf.INDIGO, fs=9)
    far = nf.node(ax, 42, 20, t("새 정책", "new"), r=5.5, fc=nf.RED, fs=9)
    nf.arrow(ax, old, far, color=nf.RED, lw=2.2)
    nf.note(ax, 25, 5, t("넘어진다: 학습이 무너진다", "falls over: learning collapses"), color=nf.RED)
    nf.text(ax, 75, 37, t("조금씩만 고치기 (TRPO, PPO)", "Small steps only (TRPO, PPO)"), bold=True)
    ax.add_patch(Circle((70, 22), 13.5, facecolor=nf.GREEN_SOFT, edgecolor=nf.GREEN, linestyle="--", linewidth=1.3, zorder=0))
    o2 = nf.node(ax, 63, 22, t("옛", "old"), r=4.2, fc=nf.INDIGO, fs=9)
    n2 = nf.node(ax, 77, 22, t("새", "new"), r=4.2, fc=nf.GREEN, fs=9)
    nf.arrow(ax, o2, n2, color=nf.GREEN, lw=2.2, gap=0.2)
    nf.note(ax, 75, 5, t("울타리 안에서만 움직인다\n(PPO: 넘으면 잘라 낸다)", "stay inside the fence\n(PPO: clip anything beyond)"))


@nf.figure("method-family", size=(8.5, 3.4))
def method_family(ax, t):
    r = nf.box(ax, 12, 32, 20, 7, "REINFORCE", fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10, bold=True)
    b = nf.box(ax, 37, 32, 22, 7, t("+ 기준선", "+ baseline"), fs=10)
    ac = nf.box(ax, 62, 32, 22, 7, t("액터-크리틱", "actor-critic"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10, bold=True)
    nf.arrow(ax, r, b)
    nf.arrow(ax, b, ac)
    a2 = nf.box(ax, 90, 33, 18, 9, t("A2C / A3C\n(여러 환경)", "A2C / A3C\n(many envs)"), fs=9.5)
    dd = nf.box(ax, 90, 21, 18, 9, t("DDPG, SAC\n(연속 행동)", "DDPG, SAC\n(continuous)"), fs=9.5)
    nf.arrow(ax, ac, a2)
    nf.arrow(ax, ac, dd)
    tr = nf.box(ax, 30, 14, 24, 9, t("TRPO\n(정책을 조금씩만)", "TRPO\n(small policy steps)"), fs=9.5)
    pp = nf.box(ax, 64, 14, 22, 9, t("PPO\n(더 간단하게)", "PPO\n(simpler)"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5, bold=True)
    nf.arrow(ax, r, tr, rad=0.1)
    nf.arrow(ax, tr, pp)
    nf.note(ax, 50, 3.5, t("PPO는 언어 모델의 RLHF에서 주로 쓰임", "PPO is mainly used in RLHF for language models"), fs=9.5)


# ---------------------------------------------------------------- section 6

@nf.figure("reward-hacking", size=(8, 3.5))
def reward_hacking(ax, t):
    nf.text(ax, 25, 38, t("의도", "What we meant"), bold=True)
    nf.robot(ax, 6, 18, s=9, color=nf.INDIGO)
    d1 = nf.box(ax, 22, 22, 12, 7, t("먼지", "dust"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=9.5)
    bin1 = nf.box(ax, 40, 22, 14, 7, t("먼지통", "bin"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.arrow(ax, d1, bin1, color=nf.GREEN, lw=1.8)
    nf.note(ax, 25, 8.5, t("방을 깨끗이 한다", "clean the room"), color=nf.GREEN)
    nf.text(ax, 75, 38, t("보상: 먼지통의 먼지 양", "Reward: dust in the bin"), bold=True)
    nf.robot(ax, 55, 18, s=9, color=nf.RED)
    nf.box(ax, 76, 28, 14, 7, t("먼지통", "bin"), fc=nf.GREEN_SOFT, ec=nf.GREEN, fs=9.5)
    nf.box(ax, 76, 11, 14, 7, t("바닥", "floor"), fc=nf.GRAY_SOFT, ec=nf.MUTED, fs=9.5)
    nf.arrow(ax, (72.5, 23.5), (72.5, 15.5), color=nf.RED)
    nf.text(ax, 71, 19.5, t("쏟는다", "dump"), fs=9.5, color=nf.RED, ha="right")
    nf.arrow(ax, (79.5, 15.5), (79.5, 23.5), color=nf.RED)
    nf.text(ax, 81, 19.5, t("다시 빨아들인다", "suck up"), fs=9.5, color=nf.RED, ha="left")
    nf.note(ax, 75, 3, t("점수는 오르지만 방은 그대로", "score goes up, room stays dirty"), color=nf.RED)


@nf.figure("rlhf-loop", size=(8.5, 3.8))
def rlhf_loop(ax, t):
    s1 = nf.box(ax, 14, 33, 22, 11, t("같은 질문에\n답을 여러 개 만든다", "write several\nanswers to one question"), fs=9.5)
    s2 = nf.box(ax, 40, 33, 22, 11, t("사람이 더 좋은\n쪽을 고른다", "a person picks\nthe better one"), fs=9.5)
    s3 = nf.box(ax, 66, 33, 22, 11, t("보상 모델을 학습:\n선호를 흉내 낸다", "train a reward model:\nimitate the picks"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=9.5)
    for k, b in enumerate([s1, s2, s3]):
        nf.badge(ax, b.x - 9, b.y + 7.5, k + 1, r=2.1)
    nf.arrow(ax, s1, s2)
    nf.arrow(ax, s2, s3)
    lm = nf.box(ax, 22, 11, 26, 10, t("언어 모델\n(에이전트)", "language model\n(agent)"), fc=nf.INDIGO_SOFT, ec=nf.INDIGO, fs=10)
    rm = nf.box(ax, 76, 11, 26, 10, t("보상 모델", "reward model"), fc=nf.AMBER_SOFT, ec=nf.AMBER, fs=10)
    nf.badge(ax, 11, 17.5, 4, r=2.1)
    nf.arrow(ax, (35.5, 14), (62.5, 14), t("답 (행동)", "answer (action)"), color=nf.INDIGO, off=2.2)
    nf.arrow(ax, (62.5, 8), (35.5, 8), t("점수 (보상)", "score (reward)"), color=nf.AMBER, off=-2.2)
    nf.note(ax, 50, 1.5, t("PPO로 언어 모델을 고친다", "PPO updates the language model"), fs=9.5)


# ---------------------------------------------------------------- story

@nf.figure("story-games", size=(8, 3.2))
def story_games(ax, t):
    ax.plot([6, 94], [18, 18], color=nf.MUTED, lw=2, zorder=1)
    nf.text(ax, 50, 36, t("자기 대국 판 수가 늘어날수록", "The more self-play games, the more it knew"), bold=True)
    marks = [(12, t("몇천 판", "a few thousand"), t("기본 전술", "basic tactics"), nf.BLUE),
             (42, t("수만 판", "tens of thousands"), t("더 세련된 개념", "subtler ideas"), nf.INDIGO),
             (76, t("150만 판 가량", "about 1.5 million"), t("(한 버전) 1993년 최고수와\n40판, 1점 차로 짐", "(one version) 1993: lost by\n1 point over 40 games"), nf.GREEN)]
    for x, a, b, col in marks:
        nf.node(ax, x, 18, r=2.2, fc=col)
        nf.text(ax, x, 26.5, a, fs=10.5, bold=True)
        nf.note(ax, x, 9.5, b, fs=9.5)
    nf.arrow(ax, (86, 18), (95, 18), color=nf.MUTED, lw=2)
    nf.note(ax, 50, 1.5, t("개념을 보여 주는 스케치입니다 (간격은 비례하지 않습니다).", "A sketch of the idea (spacing is not to scale)."))


nf.run(__file__)
