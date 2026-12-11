# 정책 경사: 기준선이 있을 때와 없을 때의 REINFORCE
# 가치를 배운 뒤 가장 좋은 행동을 고르는 대신, 정책 네트워크가 각 행동의 "확률"을
# 내고, 그것을 직접 조정합니다. 높은 수익이 뒤따른 행동이 더 자주 나오게 됩니다.
# 기준선(학습한 "평소" 수익)을 빼면 갱신의 잡음이 줄어듭니다.

# %%
import numpy as np
import torch
from torch import nn


# 소프트맥스는 아무 숫자 네 개("선호도")를 합이 1인 확률로 바꿉니다.
def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# %%
# 가장 작은 예로 핵심 아이디어 보기: 상황은 하나, 행동은 넷.
prefs = np.zeros(4)                       # 선호도가 같으면 확률도 같음
print("probabilities before:      ", softmax(prefs).round(3))

# 행동 3을 골랐고, 그 에피소드의 수익이 G였다고 합시다.
action, lr = 3, 1.0
for G in [0.656, -1.0]:
    grad_log_p = -softmax(prefs)          # 소프트맥스에서는: 모든 확률에 마이너스를 붙이고 ...
    grad_log_p[action] += 1               # ... 고른 행동에만 1을 더합니다
    new_prefs = prefs + lr * G * grad_log_p
    print(f"return G = {G:6.3f} -> new probabilities:", softmax(new_prefs).round(3))

# %%
# 같은 규칙을 3x4 격자 세계에서 신경망으로:
#   . . . +1  /  . # . -1  /  S . . .      (가장 좋은 수익 0.9^4 = 0.656)
H, W = 3, 4
WALL, GOAL, BOMB, START = (1, 1), (0, 3), (1, 3), (2, 0)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # 위, 아래, 왼쪽, 오른쪽
ARROWS = "^v<>"
GAMMA, MAX_STEPS = 0.9, 20


def step(s, a):
    n = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
    if not (0 <= n[0] < H and 0 <= n[1] < W) or n == WALL:
        n = s
    if n == GOAL:
        return n, 1.0, True
    if n == BOMB:
        return n, -1.0, True
    return n, 0.0, False


def one_hot(s):
    x = torch.zeros(H * W)
    x[s[0] * W + s[1]] = 1.0
    return x


def policy_grid(act):
    rows = []
    for r in range(H):
        row = ""
        for c in range(W):
            s = (r, c)
            row += {WALL: "#", GOAL: "+", BOMB: "-"}.get(s) or ARROWS[act(s)]
        rows.append(row)
    return "\n".join(rows)


# %%
# REINFORCE: 행동을 확률에 따라 뽑으며 에피소드 하나를 끝까지 진행한 뒤, 했던
# 행동들의 로그 확률을 그 뒤에 따라온 수익만큼 밀어 올립니다.
def reinforce(use_baseline, episodes=400, seed=0):
    torch.manual_seed(seed)
    policy = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))   # 액터
    value = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 1))    # 기준선
    popt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    vopt = torch.optim.Adam(value.parameters(), lr=1e-2)
    returns_seen, grad_sizes = [], []
    for _ in range(episodes):
        # 1. 정책의 확률에 따라 행동을 뽑으며 에피소드 하나를 진행합니다.
        s, logps, rewards, states = START, [], [], []
        for _ in range(MAX_STEPS):
            dist = torch.distributions.Categorical(logits=policy(one_hot(s)))
            a = dist.sample()
            states.append(one_hot(s))
            logps.append(dist.log_prob(a))
            s, r, done = step(s, int(a))
            rewards.append(r)
            if done:
                break
        # 2. 걸음마다의 할인된 수익을 끝에서부터 거꾸로 계산합니다.
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.insert(0, G)
        returns = torch.tensor(returns)
        S = torch.stack(states)
        # 3. 어드밴티지: 이번 수익이 평소보다 얼마나 좋았나?
        if use_baseline:
            v = value(S).squeeze(1)
            adv = returns - v.detach()
            vloss = ((v - returns) ** 2).mean()    # 기준선이 수익을 예측하도록 가르치기
            vopt.zero_grad()
            vloss.backward()
            vopt.step()
        else:
            adv = returns
        # 4. 정책 경사 한 걸음 (마이너스: 옵티마이저는 내리막으로 가므로).
        loss = -(torch.stack(logps) * adv).sum()
        popt.zero_grad()
        loss.backward()
        grad_sizes.append(float(sum(p.grad.norm() ** 2 for p in policy.parameters()) ** 0.5))
        popt.step()
        returns_seen.append(float(returns[0]))
    act = lambda s: int(policy(one_hot(s)).argmax())
    return act, np.array(returns_seen), np.array(grad_sizes)


# %%
# 기준선이 있을 때와 없을 때, 시드를 다섯 개씩.
for use_baseline in [False, True]:
    finals, spreads = [], []
    for seed in range(5):
        act, rets, sizes = reinforce(use_baseline, seed=seed)
        finals.append(rets[-50:].mean())
        spreads.append(sizes.std())
    label = "with baseline   " if use_baseline else "without baseline"
    print(f"REINFORCE {label}: return over the last 50 episodes {np.mean(finals):.3f} (5 seeds), "
          f"spread of gradient size {np.mean(spreads):.2f}")
with torch.no_grad():
    print("most likely action in every square (with baseline, last seed):")
    print(policy_grid(act))

# %%
# 해 보기: 작은 예의 lr을 3.0으로 바꿔 한 번의 갱신이 확률을 얼마나 움직이는지
# 보세요. 그다음 reinforce()의 episodes=400을 1000으로 바꿔 보세요. 에피소드가
# 많아지면 기준선이 이기나요?
