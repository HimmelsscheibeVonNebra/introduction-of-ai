# Policy gradients: REINFORCE, with and without a baseline
# Instead of learning values and then picking the best action, a policy network
# outputs the PROBABILITY of each action, and we adjust it directly: actions that
# were followed by a high return become more likely. Subtracting a baseline (a
# learned "usual" return) makes the updates less noisy.

# %%
import numpy as np
import torch
from torch import nn


# Softmax turns any four numbers ("preferences") into probabilities that add up to 1.
def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# %%
# The core idea on the smallest possible example: one situation, four actions.
prefs = np.zeros(4)                       # equal preferences -> equal probabilities
print("probabilities before:      ", softmax(prefs).round(3))

# We happened to choose action 3, and the episode's return was G.
action, lr = 3, 1.0
for G in [0.656, -1.0]:
    grad_log_p = -softmax(prefs)          # for softmax: minus every probability ...
    grad_log_p[action] += 1               # ... plus 1 for the action we chose
    new_prefs = prefs + lr * G * grad_log_p
    print(f"return G = {G:6.3f} -> new probabilities:", softmax(new_prefs).round(3))

# %%
# The same rule with a neural network on the 3x4 gridworld:
#   . . . +1  /  . # . -1  /  S . . .      (best possible return 0.9^4 = 0.656)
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
# REINFORCE: play a whole episode by sampling actions, then push up the
# log-probability of every action taken, weighted by the return that followed.
def reinforce(use_baseline, episodes=400, seed=0):
    torch.manual_seed(seed)
    policy = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 4))   # the actor
    value = nn.Sequential(nn.Linear(H * W, 32), nn.ReLU(), nn.Linear(32, 1))    # the baseline
    popt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    vopt = torch.optim.Adam(value.parameters(), lr=1e-2)
    returns_seen, grad_sizes = [], []
    for _ in range(episodes):
        # 1. Play one episode, sampling each action from the policy's probabilities.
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
        # 2. The discounted return from every step, computed from the end backwards.
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.insert(0, G)
        returns = torch.tensor(returns)
        S = torch.stack(states)
        # 3. Advantage: how much better than usual was this return?
        if use_baseline:
            v = value(S).squeeze(1)
            adv = returns - v.detach()
            vloss = ((v - returns) ** 2).mean()    # teach the baseline to predict returns
            vopt.zero_grad()
            vloss.backward()
            vopt.step()
        else:
            adv = returns
        # 4. The policy-gradient step (minus sign: optimizers go downhill).
        loss = -(torch.stack(logps) * adv).sum()
        popt.zero_grad()
        loss.backward()
        grad_sizes.append(float(sum(p.grad.norm() ** 2 for p in policy.parameters()) ** 0.5))
        popt.step()
        returns_seen.append(float(returns[0]))
    act = lambda s: int(policy(one_hot(s)).argmax())
    return act, np.array(returns_seen), np.array(grad_sizes)


# %%
# Five seeds each, with and without the baseline.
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
# Try: set lr in the small example to 3.0 and see how far one update moves the
# probabilities. Then change episodes=400 to 1000 in reinforce(). Does the
# baseline win with more episodes?
