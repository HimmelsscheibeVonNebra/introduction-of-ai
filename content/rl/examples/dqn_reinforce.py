# Neural networks meet RL: DQN and REINFORCE on the gridworld
# Tables of values stop working when there are too many states to list, so we
# replace them with neural networks. DQN (deep Q-network) learns Q(s, a) with
# two stabilisers: a replay buffer and a target network. REINFORCE learns the
# POLICY directly by gradient ascent on expected return; subtracting a
# baseline reduces the variance of its gradient. Both run on the 3x4
# gridworld from the first example, so we can compare with the exact answer.

# %%
import random
from collections import deque

import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
random.seed(0)
np.random.seed(0)

H, W = 3, 4
WALL, GOAL, BOMB, START = (1, 1), (0, 3), (1, 3), (2, 0)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ARROWS = "^v<>"
GAMMA, MAX_STEPS = 0.9, 20


def one_hot(s):
    x = torch.zeros(H * W)
    x[s[0] * W + s[1]] = 1.0
    return x


def step(s, a):
    n = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
    if not (0 <= n[0] < H and 0 <= n[1] < W) or n == WALL:
        n = s
    if n == GOAL:
        return n, 1.0, True
    if n == BOMB:
        return n, -1.0, True
    return n, 0.0, False


def evaluate(act):
    """Follow a (deterministic) policy from START; return steps taken and final reward."""
    s, steps = START, 0
    for steps in range(1, MAX_STEPS + 1):
        s, r, done = step(s, act(s))
        if done:
            return steps, r
    return steps, 0.0


def policy_grid(act):
    rows = []
    for r in range(H):
        row = ""
        for c in range(W):
            s = (r, c)
            row += {WALL: "#", GOAL: "+", BOMB: "-"}.get(s, ARROWS[act(s)] if s not in (WALL, GOAL, BOMB) else "")
        rows.append(row)
    return "\n".join(rows)


# %%
# DQN
qnet = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
target = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
target.load_state_dict(qnet.state_dict())
opt = torch.optim.Adam(qnet.parameters(), lr=1e-3)
buffer = deque(maxlen=2000)


def greedy_dqn(s):
    with torch.no_grad():
        return int(qnet(one_hot(s)).argmax())


updates = 0
for episode in range(1, 301):
    eps = max(0.05, 1.0 - episode / 150)              # explore a lot at first, less later
    s = START
    for _ in range(MAX_STEPS):
        a = random.randrange(4) if random.random() < eps else greedy_dqn(s)
        s2, r, done = step(s, a)
        buffer.append((s, a, r, s2, done))
        s = s2
        if len(buffer) >= 64:                         # learn from a random replayed batch
            batch = random.sample(buffer, 64)
            X = torch.stack([one_hot(b[0]) for b in batch])
            A = torch.tensor([b[1] for b in batch])
            R = torch.tensor([b[2] for b in batch])
            X2 = torch.stack([one_hot(b[3]) for b in batch])
            D = torch.tensor([float(b[4]) for b in batch])
            with torch.no_grad():                     # TD target from the FROZEN network
                y = R + GAMMA * target(X2).max(1).values * (1 - D)
            q = qnet(X).gather(1, A[:, None]).squeeze(1)
            loss = nn.functional.mse_loss(q, y)
            opt.zero_grad(); loss.backward(); opt.step()
            updates += 1
            if updates % 100 == 0:                    # refresh the target network
                target.load_state_dict(qnet.state_dict())
        if done:
            break
    if episode in (50, 150, 300):
        steps, r = evaluate(greedy_dqn)
        print(f"DQN episode {episode:3}: greedy policy reaches {'the apple' if r > 0 else 'the bomb' if r < 0 else 'nothing'} in {steps} steps")

print("DQN greedy policy:")
print(policy_grid(greedy_dqn))
with torch.no_grad():
    print(f"DQN value of the start state: {qnet(one_hot(START)).max():.3f}   (exact answer: 0.656)")

# %%
# REINFORCE, with and without a baseline
def reinforce(use_baseline, episodes=400, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))
    value = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 1))
    popt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    vopt = torch.optim.Adam(value.parameters(), lr=1e-2)
    returns_seen, grad_norms = [], []
    for _ in range(episodes):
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
        G, returns = 0.0, []
        for r in reversed(rewards):                   # discounted return from each step
            G = r + GAMMA * G
            returns.insert(0, G)
        returns = torch.tensor(returns)
        S = torch.stack(states)
        if use_baseline:                              # advantage = return - predicted value
            v = value(S).squeeze(1)
            adv = returns - v.detach()
            vloss = ((v - returns) ** 2).mean()
            vopt.zero_grad(); vloss.backward(); vopt.step()
        else:
            adv = returns
        loss = -(torch.stack(logps) * adv).sum()
        popt.zero_grad(); loss.backward()
        grad_norms.append(float(sum(p.grad.norm() ** 2 for p in policy.parameters()) ** 0.5))
        popt.step()
        returns_seen.append(float(returns[0]))
    act = lambda s: int(policy(one_hot(s)).argmax())
    return act, np.array(returns_seen), np.array(grad_norms)


for use_baseline in [False, True]:
    finals, norms = [], []
    for seed in range(5):
        act, rets, g = reinforce(use_baseline, seed=seed)
        finals.append(rets[-50:].mean())
        norms.append(g.std())
    label = "with baseline   " if use_baseline else "without baseline"
    print(f"REINFORCE {label}: return over the last 50 episodes {np.mean(finals):.3f} (5 seeds), "
          f"spread of gradient size {np.mean(norms):.2f}")
with torch.no_grad():
    print("REINFORCE (with baseline) greedy policy:")
    print(policy_grid(act))

# %%
# The best possible return from the start is 0.9^4 = 0.656: five moves, and
# the reward of 1 on the fifth is discounted four times. DQN finds an optimal
# greedy policy and a start value matching dynamic programming's 0.656.
# REINFORCE needs no Q-values at all; it samples actions, so its average
# return stays a little below 0.656 while the policy is still random-ish.
# The baseline (a learned value function -- the "critic" of actor-critic
# methods) makes the gradient size much steadier (0.85 vs 1.37), though in
# 400 episodes it did not raise the final return here: lower variance is not
# automatically faster learning. PPO, used to fine-tune language models with
# human feedback (Chapter 29), is a carefully clipped version of this
# policy-gradient update.
# Try: remove the target network (use qnet in the TD target). Is learning
# still stable?
