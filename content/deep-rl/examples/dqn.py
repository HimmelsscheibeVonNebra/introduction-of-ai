# DQN: a neural network instead of a table of Q-values
# A table needs one row per state; real problems have far too many states for
# that. DQN (deep Q-network) lets a small neural network guess Q(s, a) instead,
# and adds two tricks that keep learning stable: a replay buffer and a target
# network. We use the 3x4 gridworld of the previous chapter, whose exact answer
# we know: the start square is worth 0.9^4 = 0.656.

# %%
import random
from collections import deque

import torch
from torch import nn

torch.manual_seed(0)
random.seed(0)

# The gridworld:  . . . +1  /  . # . -1  /  S . . .
H, W = 3, 4
WALL, GOAL, BOMB, START = (1, 1), (0, 3), (1, 3), (2, 0)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right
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


# A network reads numbers, not squares. "One-hot": 12 numbers, all 0 except
# a single 1 at the square's position.
def one_hot(s):
    x = torch.zeros(H * W)
    x[s[0] * W + s[1]] = 1.0
    return x


print("the start square (2,0) as input:", one_hot(START).int().tolist())


# Follow a policy from the start without exploring; report steps and final reward.
def evaluate(act):
    s = START
    for steps in range(1, MAX_STEPS + 1):
        s, r, done = step(s, act(s))
        if done:
            return steps, r
    return MAX_STEPS, 0.0


# Show the chosen action in every square as an arrow.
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
# The Q-network: 12 inputs (the one-hot square) -> 32 hidden units -> 4 outputs,
# one guessed Q-value per action. The target network is a copy that we update
# only now and then, so the targets we chase do not move at every step.
qnet = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
target = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
target.load_state_dict(qnet.state_dict())
opt = torch.optim.Adam(qnet.parameters(), lr=1e-3)
buffer = deque(maxlen=2000)                         # the replay buffer: the last 2000 moves

with torch.no_grad():
    print("Q-values of the start square before training:", qnet(one_hot(START)).numpy().round(3))


def greedy_dqn(s):
    with torch.no_grad():
        return int(qnet(one_hot(s)).argmax())


# %%
# Training: play episodes, store every move, and after each move learn from a
# random batch of 64 stored moves.
updates = 0
for episode in range(1, 301):
    eps = max(0.05, 1.0 - episode / 150)            # explore a lot at first, less later
    s = START
    for _ in range(MAX_STEPS):
        a = random.randrange(4) if random.random() < eps else greedy_dqn(s)
        s2, r, done = step(s, a)
        buffer.append((s, a, r, s2, done))          # remember this move
        s = s2
        if len(buffer) >= 64:
            batch = random.sample(buffer, 64)       # 64 random old moves, not the last 64
            X = torch.stack([one_hot(b[0]) for b in batch])
            A = torch.tensor([b[1] for b in batch])
            R = torch.tensor([b[2] for b in batch])
            X2 = torch.stack([one_hot(b[3]) for b in batch])
            D = torch.tensor([float(b[4]) for b in batch])
            with torch.no_grad():                   # TD target, computed by the frozen copy
                y = R + GAMMA * target(X2).max(1).values * (1 - D)
            q = qnet(X).gather(1, A[:, None]).squeeze(1)   # the Q-value of the move made
            loss = nn.functional.mse_loss(q, y)     # how far the guesses are from the targets
            opt.zero_grad()
            loss.backward()
            opt.step()
            updates += 1
            if updates % 100 == 0:                  # every 100 updates: refresh the copy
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
# Try: compute the TD target with qnet instead of target (no frozen copy), and
# shrink the buffer to maxlen=64. Is learning still stable? Run it a few times
# with different seeds.
