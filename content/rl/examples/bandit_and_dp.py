# Bandits, then planning with the Bellman equation
# Part 1, the bandit problem: ten slot machines with unknown average payouts.
# Every pull earns a reward AND teaches you something, so you must balance
# exploiting the best machine so far against exploring the others.
# Part 2, a Markov decision process: a small gridworld whose rules we know.
# Value iteration and policy iteration solve it exactly with the Bellman
# equation -- dynamic programming, no trial and error needed.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
RUNS, STEPS, ARMS = 500, 1000, 10
true_means = rng.normal(0, 1, (RUNS, ARMS))          # one 10-armed bandit per run


def play(choose):
    """Run all bandits in parallel; return the average reward at each step."""
    Q = np.zeros((RUNS, ARMS))                        # estimated value of each arm
    N = np.zeros((RUNS, ARMS))                        # how often each arm was pulled
    rewards = np.zeros(STEPS)
    rows = np.arange(RUNS)
    for t in range(STEPS):
        a = choose(Q, N, t)
        r = rng.normal(true_means[rows, a], 1)
        N[rows, a] += 1
        Q[rows, a] += (r - Q[rows, a]) / N[rows, a]  # incremental mean
        rewards[t] = r.mean()
    return rewards


def epsilon_greedy(eps):
    def choose(Q, N, t):
        greedy = Q.argmax(axis=1)
        explore = rng.random(RUNS) < eps
        return np.where(explore, rng.integers(0, ARMS, RUNS), greedy)
    return choose


def ucb(c=2.0):
    def choose(Q, N, t):
        bonus = c * np.sqrt(np.log(t + 1) / np.maximum(N, 1e-9))
        return np.where(N == 0, np.inf, Q + bonus).argmax(axis=1)   # untried arms first
    return choose


strategies = {"greedy (eps=0)": epsilon_greedy(0.0), "eps=0.01": epsilon_greedy(0.01),
              "eps=0.1": epsilon_greedy(0.1), "UCB (c=2)": ucb(2.0)}
curves = {name: play(f) for name, f in strategies.items()}
best = true_means.max(axis=1).mean()
print(f"best possible average reward: {best:.3f}")
for name, c in curves.items():
    print(f"{name:15} average reward, last 100 steps: {c[-100:].mean():.3f}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for name, c in curves.items():
    ax.plot(np.convolve(c, np.ones(20) / 20, mode="valid"), label=name)
ax.axhline(best, color="gray", linestyle="--", linewidth=1, label="best arm")
ax.set_xlabel("step")
ax.set_ylabel("average reward (500 bandits)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("bandit.png", dpi=110)
print("saved bandit.png")
# notebook-only: plt.show()

# %%
# Part 2: a 3x4 gridworld (the one used in Deep Learning from Scratch 4).
#   . . . +1        (0,3): apple, reward +1, episode ends
#   . # . -1        (1,1): wall;  (1,3): bomb, reward -1, episode ends
#   S . . .         start at (2,0); every other move: reward 0
# Actions: up, down, left, right. Moving into a wall or off the grid: stay put.
H, W = 3, 4
WALL, GOAL, BOMB = (1, 1), (0, 3), (1, 3)
ACTIONS = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
STATES = [(r, c) for r in range(H) for c in range(W) if (r, c) != WALL]
GAMMA = 0.9


def step(s, a):
    if s in (GOAL, BOMB):
        return s, 0.0                                 # terminal: nothing more happens
    dr, dc = ACTIONS[a]
    n = (s[0] + dr, s[1] + dc)
    if not (0 <= n[0] < H and 0 <= n[1] < W) or n == WALL:
        n = s
    reward = 1.0 if n == GOAL else -1.0 if n == BOMB else 0.0
    return n, reward


def value_iteration(tol=1e-6):
    V = {s: 0.0 for s in STATES}
    for sweep in range(1, 1000):
        delta = 0.0
        for s in STATES:
            if s in (GOAL, BOMB):
                continue
            # Bellman optimality equation: V(s) = max_a [ r + gamma * V(s') ]
            best = max(r + GAMMA * V[n] for n, r in (step(s, a) for a in ACTIONS))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < tol:
            return V, sweep


def greedy_policy(V):
    pi = {}
    for s in STATES:
        if s in (GOAL, BOMB):
            continue
        pi[s] = max(ACTIONS, key=lambda a: step(s, a)[1] + GAMMA * V[step(s, a)[0]])
    return pi


def policy_iteration():
    pi = {s: "^" for s in STATES if s not in (GOAL, BOMB)}    # start: always go up
    for it in range(1, 100):
        V = {s: 0.0 for s in STATES}                          # 1. evaluate the policy
        for _ in range(500):
            for s, a in pi.items():
                n, r = step(s, a)
                V[s] = r + GAMMA * V[n]
        new_pi = greedy_policy(V)                             # 2. improve it greedily
        if new_pi == pi:
            return pi, V, it
        pi = new_pi


def show(V, pi):
    lines = []
    for r in range(H):
        cells = []
        for c in range(W):
            s = (r, c)
            if s == WALL:
                cells.append("  ####  ")
            elif s == GOAL:
                cells.append("  +1    ")
            elif s == BOMB:
                cells.append("  -1    ")
            else:
                cells.append(f" {pi[s]} {V[s]:.3f}")
        lines.append(" |".join(cells))
    return "\n".join(lines)


V_vi, sweeps = value_iteration()
pi_vi = greedy_policy(V_vi)
print(f"\nvalue iteration converged after {sweeps} sweeps:")
print(show(V_vi, pi_vi))
pi_pi, V_pi, its = policy_iteration()
print(f"\npolicy iteration converged after {its} improvement steps; same policy: {pi_pi == pi_vi}")

# %%
# Next to the apple a state is worth 1.0 (the reward itself); every extra
# step multiplies by gamma: 0.9, 0.81, 0.729, 0.656 at the start. Going up
# and over the top and going right along the bottom are equally short, so
# they tie; both keep away from the bomb. Dynamic programming needs the full rules of the
# world (step() above). The next example learns the same kind of answer
# without them, from experience alone.
# Try: set GAMMA = 0.5 or 0.99. Does the policy change? What about the values?
