# 경험으로 배우기: 절벽에서의 몬테카를로, SARSA, Q-러닝
# 이제 에이전트는 규칙을 모릅니다. 행동하고 무슨 일이 일어나는지 볼 수 있을 뿐입니다.
# 절벽 걷기(Sutton & Barto): 4x12 격자, 왼쪽 아래(S)에서 출발해 오른쪽 아래(G)가
# 목표이고, 그 사이 칸들은 절벽(C)입니다. 절벽을 밟으면 -100을 받고 출발점으로
# 돌아갑니다. 그 밖의 한 걸음은 -1입니다. 두 TD 방법 모두 엡실론 = 0.1로
# 탐험하는데, 서로 다른 길을 배웁니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# %%
# 코드가 무언가를 배우기 전에, 지어낸 숫자로 TD 갱신을 손으로 한 번 해 봅니다.
q_now = 0.0       # Q(s, a)에 대한 지금의 추측: 여기서 이 행동은 얼마나 좋은가?
reward = -1.0     # 방금 그 행동의 비용
q_next = -10.0    # 도착한 칸에 대한 지금의 추측
alpha, gamma = 0.5, 1.0
target = reward + gamma * q_next                  # 실제 한 걸음을 반영한 더 나은 추측
q_new = q_now + alpha * (target - q_now)          # 그쪽으로 절반만큼 옮기기
print(f"target = {reward} + {gamma} x {q_next} = {target}")
print(f"new Q  = {q_now} + {alpha} x ({target} - {q_now}) = {q_new}")

# %%
# 절벽 세계. 칸은 (행, 열)이고 행동은 0-3의 숫자입니다.
H, W = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]           # 위, 아래, 왼쪽, 오른쪽


def step(s, a):
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    r, c = min(max(r, 0), H - 1), min(max(c, 0), W - 1)    # 격자 밖으로 나가지 않기
    if r == 3 and 0 < c < 11:                        # 절벽에서 떨어짐
        return START, -100.0, False
    return (r, c), -1.0, (r, c) == GOAL


# 엡실론-그리디: 대개는 가장 좋아 보이는 행동, 가끔은 무작위 행동.
def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))   # 동점이면 무작위로 고르기


# SARSA나 Q-러닝으로 한 번 학습합니다. Q에는 (칸, 행동)마다 숫자 하나가 있습니다.
def run(method, episodes=500, alpha=0.5, gamma=1.0, eps=0.1, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((H, W, 4))
    totals = []
    for _ in range(episodes):
        s, total, done = START, 0.0, False
        a = eps_greedy(Q, s, eps, rng)
        while not done:
            s2, r, done = step(s, a)
            total += r
            a2 = eps_greedy(Q, s2, eps, rng)         # 다음에 실제로 할 행동
            if method == "sarsa":                    # 온-정책: 그 행동의 가치
                target = r + gamma * Q[s2][a2] * (not done)
            else:                                    # Q-러닝: 가장 좋은 행동의 가치
                target = r + gamma * Q[s2].max() * (not done)
            Q[s][a] += alpha * (target - Q[s][a])    # 위에서 손으로 한 갱신
            s, a = s2, a2
        totals.append(total)
    return Q, np.array(totals)


# 탐험 없이 출발점에서 가장 좋아 보이는 행동만 따라가며 지나간 칸을 기록합니다.
def greedy_path(Q):
    s, path = START, [START]
    for _ in range(50):
        s, _, done = step(s, int(Q[s].argmax()))
        path.append(s)
        if done:
            break
    return path


# 격자를 글자로 그립니다: S 출발, G 목표, C 절벽, * 경로.
def draw(path):
    rows = []
    for r in range(H):
        row = ""
        for c in range(W):
            if (r, c) == START:
                row += "S"
            elif (r, c) == GOAL:
                row += "G"
            elif r == 3:
                row += "C"
            elif (r, c) in path:
                row += "*"
            else:
                row += "."
        rows.append(row)
    return "\n".join(rows)


# %%
# 방법마다 30번 학습하고(난수 시드를 바꿔 가며) 평균을 냅니다.
results = {}
for method in ["sarsa", "q-learning"]:
    runs = [run(method, seed=k) for k in range(30)]
    curve = np.mean([t for _, t in runs], axis=0)
    Q, _ = runs[0]
    results[method] = curve
    path = greedy_path(Q)
    print(f"{method}: reward per episode while learning (last 100 episodes, 30 runs) {curve[-100:].mean():.1f}")
    print(f"  greedy route after learning: {len(path) - 1} steps")
    print(draw(path))
    print()


# %%
# 같은 절벽에서의 몬테카를로: 에피소드가 끝날 때만, 실제로 받은 수익 쪽으로
# 갱신합니다. 기다려야 하므로, 수백 걸음을 헤매는 초기 에피소드에서는 아주
# 느리게 배웁니다.
def monte_carlo(episodes=500, eps=0.1, seed=0, max_len=500):
    rng = np.random.default_rng(seed)
    Q = np.zeros((H, W, 4))
    N = np.zeros((H, W, 4))
    totals = []
    for _ in range(episodes):
        s, done, trace = START, False, []
        while not done and len(trace) < max_len:
            a = eps_greedy(Q, s, eps, rng)
            s2, r, done = step(s, a)
            trace.append((s, a, r))
            s = s2
        G = 0.0
        for s_t, a_t, r_t in reversed(trace):        # 수익을 끝에서부터 거꾸로 계산
            G = r_t + G
            N[s_t][a_t] += 1
            Q[s_t][a_t] += (G - Q[s_t][a_t]) / N[s_t][a_t]
        totals.append(sum(r for _, _, r in trace))
    return Q, np.array(totals)


mc_runs = [monte_carlo(seed=k) for k in range(10)]
results["monte carlo"] = np.mean([t for _, t in mc_runs], axis=0)
mc_path = greedy_path(mc_runs[0][0])
print(f"monte carlo: reward per episode (last 100 episodes, 10 runs) {results['monte carlo'][-100:].mean():.1f}")
print(f"  greedy route after learning: {len(mc_path) - 1} steps "
      f"({'reaches the goal' if mc_path[-1] == GOAL else 'does not reach the goal'})")

# %%
# 학습 곡선: 에피소드당 보상, 10개 에피소드씩 평균을 내 매끄럽게.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, names, ylim in [(axes[0], ["sarsa", "q-learning"], (-150, 0)),
                        (axes[1], ["sarsa", "q-learning", "monte carlo"], (-600, 0))]:
    for name in names:
        ax.plot(np.convolve(results[name], np.ones(10) / 10, mode="valid"), label=name)
    ax.set_ylim(*ylim)
    ax.set_xlabel("episode")
    ax.set_ylabel("reward per episode")
    ax.legend(fontsize=8)
axes[0].set_title("TD methods")
axes[1].set_title("with Monte Carlo (wider scale)")
fig.tight_layout()
fig.savefig("cliff.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: run()의 eps를 0.01로 바꾸거나, 에피소드가 지날수록 eps가 줄어들게
# 만들어 보세요. SARSA의 경로가 절벽 쪽으로 가까워지나요? 왜 그럴까요?
