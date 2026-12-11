# 탐험과 활용: 슬롯머신(밴디트) 문제
# 슬롯머신의 손잡이("팔") 여러 개가 각각 평균을 모르는 무작위 보상을 줍니다.
# 한 번 당길 때마다 보상도 얻고 무언가를 배우기도 하므로, 지금까지 가장 좋았던 팔을
# 쓰는 것(활용)과 다른 팔을 시도해 보는 것(탐험) 사이에서 균형을 잡아야 합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# %%
# 준비 운동: 팔이 3개인 슬롯머신 하나를 10번 당기며 모든 숫자를 따라가 봅니다.
# 진짜 평균은 에이전트에게 숨겨져 있고, 에이전트는 보상만 봅니다.
demo_rng = np.random.default_rng(1)
hidden_means = [1.0, 2.0, 1.5]     # 1번 팔이 가장 좋지만 에이전트는 모릅니다
estimate = [0.0, 0.0, 0.0]         # 각 팔의 평균에 대한 에이전트의 현재 추정
pulls = [0, 0, 0]                  # 각 팔을 당긴 횟수
eps = 0.3                          # 30%는 탐험 (일부러 높게 잡아 탐험이 보이게)

for t in range(1, 11):
    # 주사위를 굴려 정합니다: 탐험(아무 팔)할까, 활용(가장 좋아 보이는 팔)할까?
    if demo_rng.random() < eps:
        arm = int(demo_rng.integers(3))
        how = "explore"
    else:
        arm = int(np.argmax(estimate))
        how = "exploit"
    reward = demo_rng.normal(hidden_means[arm], 1.0)
    pulls[arm] += 1
    # 지난 보상을 모두 저장하지 않고 이 팔의 평균을 갱신합니다.
    estimate[arm] += (reward - estimate[arm]) / pulls[arm]
    shown = ", ".join(f"{e:5.2f}" for e in estimate)
    print(f"pull {t:2}: {how:7} arm {arm}  reward {reward:5.2f}  estimates [{shown}]")
print("pulls per arm:", pulls)

# %%
# 본 실험: 팔이 10개인 서로 다른 슬롯머신 500대를 각각 1000번씩, 네 가지 전략으로.
# 500대의 평균을 내면 운의 영향이 줄어듭니다.
rng = np.random.default_rng(0)
RUNS, STEPS, ARMS = 500, 1000, 10
true_means = rng.normal(0, 1, (RUNS, ARMS))      # 한 행 = 한 머신의 숨겨진 평균 10개


# play()는 한 전략으로 500대를 한꺼번에 돌리고, 매 단계의 평균 보상을 돌려줍니다.
# Q와 N의 각 행은 머신 한 대의 것입니다.
def play(choose):
    Q = np.zeros((RUNS, ARMS))                    # 각 팔의 추정 평균
    N = np.zeros((RUNS, ARMS))                    # 각 팔을 당긴 횟수
    rewards = np.zeros(STEPS)
    rows = np.arange(RUNS)                        # 0, 1, ..., 499: 머신마다 번호 하나
    for t in range(STEPS):
        a = choose(Q, N, t)                       # 머신마다 고른 팔
        r = rng.normal(true_means[rows, a], 1)    # 머신마다 잡음 섞인 보상 하나
        N[rows, a] += 1
        Q[rows, a] += (r - Q[rows, a]) / N[rows, a]   # 위와 같은 평균 갱신
        rewards[t] = r.mean()
    return rewards


# 엡실론-그리디: 확률 eps로 아무 팔, 나머지는 가장 좋아 보이는 팔.
def epsilon_greedy(eps):
    def choose(Q, N, t):
        greedy = Q.argmax(axis=1)
        explore = rng.random(RUNS) < eps
        return np.where(explore, rng.integers(0, ARMS, RUNS), greedy)
    return choose


# UCB: 몇 번 안 당겨 본 팔일수록 큰 보너스를 더합니다.
def ucb(c=2.0):
    def choose(Q, N, t):
        bonus = c * np.sqrt(np.log(t + 1) / np.maximum(N, 1e-9))
        return np.where(N == 0, np.inf, Q + bonus).argmax(axis=1)   # 안 당겨 본 팔부터
    return choose


strategies = {"greedy (eps=0)": epsilon_greedy(0.0), "eps=0.01": epsilon_greedy(0.01),
              "eps=0.1": epsilon_greedy(0.1), "UCB (c=2)": ucb(2.0)}
curves = {name: play(f) for name, f in strategies.items()}
best = true_means.max(axis=1).mean()              # 정답을 다 아는 사람이 한 번에 얻을 보상
print(f"best possible average reward: {best:.3f}")
for name, curve in curves.items():
    print(f"{name:15} average reward, last 100 steps: {curve[-100:].mean():.3f}")

# %%
# 네 전략의 학습 곡선을 그립니다 (읽기 쉽게 20단계씩 평균을 내서 매끄럽게).
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for name, curve in curves.items():
    ax.plot(np.convolve(curve, np.ones(20) / 20, mode="valid"), label=name)
ax.axhline(best, color="gray", linestyle="--", linewidth=1, label="best arm")
ax.set_xlabel("step")
ax.set_ylabel("average reward (500 bandits)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("bandit.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 준비 운동의 eps를 0.0으로 바꿔 다시 실행하세요. 에이전트는 어느 팔에
# 갇히나요? 그다음 본 실험에서 UCB의 c를 0.5와 5로 바꿔 보세요.
