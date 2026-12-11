# DQN: Q-값 표 대신 신경망
# 표에는 상태마다 한 줄이 필요한데, 실제 문제에는 상태가 너무 많습니다. DQN(심층
# Q-네트워크)은 작은 신경망이 Q(s, a)를 대신 추측하게 하고, 학습을 안정시키는
# 요령 두 가지를 더합니다: 재생 버퍼와 타깃 네트워크. 앞 장의 3x4 격자 세계를
# 쓰므로 정답을 압니다: 출발 칸의 가치는 0.9^4 = 0.656입니다.

# %%
import random
from collections import deque

import torch
from torch import nn

torch.manual_seed(0)
random.seed(0)

# 격자 세계:  . . . +1  /  . # . -1  /  S . . .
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


# 신경망은 칸이 아니라 숫자를 읽습니다. "원-핫": 숫자 12개가 모두 0이고,
# 그 칸의 자리에만 1이 하나 있습니다.
def one_hot(s):
    x = torch.zeros(H * W)
    x[s[0] * W + s[1]] = 1.0
    return x


print("the start square (2,0) as input:", one_hot(START).int().tolist())


# 탐험 없이 출발점에서 정책을 따라가 보고, 걸음 수와 마지막 보상을 알려 줍니다.
def evaluate(act):
    s = START
    for steps in range(1, MAX_STEPS + 1):
        s, r, done = step(s, act(s))
        if done:
            return steps, r
    return MAX_STEPS, 0.0


# 칸마다 고른 행동을 화살표로 보여 줍니다.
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
# Q-네트워크: 입력 12개(원-핫으로 나타낸 칸) -> 은닉 유닛 32개 -> 출력 4개,
# 즉 행동마다 추측한 Q-값 하나. 타깃 네트워크는 가끔씩만 갱신하는 사본이라서,
# 우리가 쫓는 목표값이 매 걸음 움직이지 않습니다.
qnet = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
target = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
target.load_state_dict(qnet.state_dict())
opt = torch.optim.Adam(qnet.parameters(), lr=1e-3)
buffer = deque(maxlen=2000)                         # 재생 버퍼: 최근 이동 2000개

with torch.no_grad():
    print("Q-values of the start square before training:", qnet(one_hot(START)).numpy().round(3))


def greedy_dqn(s):
    with torch.no_grad():
        return int(qnet(one_hot(s)).argmax())


# %%
# 학습: 에피소드를 진행하며 이동을 모두 저장하고, 한 걸음마다 저장해 둔 이동
# 64개를 무작위로 뽑아 배웁니다.
updates = 0
for episode in range(1, 301):
    eps = max(0.05, 1.0 - episode / 150)            # 처음엔 많이 탐험하고, 갈수록 덜
    s = START
    for _ in range(MAX_STEPS):
        a = random.randrange(4) if random.random() < eps else greedy_dqn(s)
        s2, r, done = step(s, a)
        buffer.append((s, a, r, s2, done))          # 이 이동을 기억하기
        s = s2
        if len(buffer) >= 64:
            batch = random.sample(buffer, 64)       # 최근 64개가 아니라 무작위 64개
            X = torch.stack([one_hot(b[0]) for b in batch])
            A = torch.tensor([b[1] for b in batch])
            R = torch.tensor([b[2] for b in batch])
            X2 = torch.stack([one_hot(b[3]) for b in batch])
            D = torch.tensor([float(b[4]) for b in batch])
            with torch.no_grad():                   # TD 목표값은 고정된 사본이 계산
                y = R + GAMMA * target(X2).max(1).values * (1 - D)
            q = qnet(X).gather(1, A[:, None]).squeeze(1)   # 실제로 한 행동의 Q-값
            loss = nn.functional.mse_loss(q, y)     # 추측이 목표값에서 얼마나 먼가
            opt.zero_grad()
            loss.backward()
            opt.step()
            updates += 1
            if updates % 100 == 0:                  # 갱신 100번마다 사본을 새로 고침
                target.load_state_dict(qnet.state_dict())
        if done:
            break
    if episode in (50, 150, 300):
        steps, r = evaluate(greedy_dqn)
        where = "the apple" if r > 0 else "the bomb" if r < 0 else "nothing"
        print(f"episode {episode:3}: greedy policy reaches {where} in {steps} steps")

# %%
print("greedy policy after training:")
print(policy_grid(greedy_dqn))
with torch.no_grad():
    q_start = qnet(one_hot(START))
print("Q-values of the start square after training:", q_start.numpy().round(3))
print(f"value of the start square: {q_start.max():.3f}   (exact answer: 0.656)")

# %%
# 해 보기: TD 목표값을 target 대신 qnet으로 계산하고(고정된 사본 없이), 버퍼를
# maxlen=64로 줄여 보세요. 학습이 여전히 안정적인가요? 시드를 바꿔 몇 번 돌려 보세요.
