# Learning from experience: Monte Carlo, SARSA and Q-learning on the cliff
# Now the agent does NOT know the rules; it can only act and see what happens.
# Cliff walking (Sutton & Barto): a 4x12 grid, start bottom-left (S), goal
# bottom-right (G), and the cells between them are a cliff (C): stepping there
# costs -100 and sends the agent back to the start. Every other step costs -1.
# Both TD methods explore with epsilon = 0.1 -- and they learn different routes.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# %%
# One TD update by hand, with made-up numbers, before any code learns anything.
q_now = 0.0       # our current guess for Q(s, a): how good is this move here?
reward = -1.0     # what the move just cost
q_next = -10.0    # our current guess for the square we landed on
alpha, gamma = 0.5, 1.0
target = reward + gamma * q_next                  # a better guess, using one real step
q_new = q_now + alpha * (target - q_now)          # move halfway towards it
print(f"target = {reward} + {gamma} x {q_next} = {target}")
print(f"new Q  = {q_now} + {alpha} x ({target} - {q_now}) = {q_new}")

# %%
# The cliff world. A square is (row, column); actions are numbers 0-3.
H, W = 4, 12
START, GOAL = (3, 0), (3, 11)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]           # up, down, left, right


def step(s, a):
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    r, c = min(max(r, 0), H - 1), min(max(c, 0), W - 1)    # stay inside the grid
    if r == 3 and 0 < c < 11:                        # fell off the cliff
        return START, -100.0, False
    return (r, c), -1.0, (r, c) == GOAL


# Epsilon-greedy: usually the best-looking action, sometimes a random one.
def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))   # break ties randomly


# One learning run of SARSA or Q-learning. Q has one number per (square, action).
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
            a2 = eps_greedy(Q, s2, eps, rng)         # the action we will really take next
            if method == "sarsa":                    # on-policy: value of that action
                target = r + gamma * Q[s2][a2] * (not done)
            else:                                    # Q-learning: value of the BEST action
                target = r + gamma * Q[s2].max() * (not done)
            Q[s][a] += alpha * (target - Q[s][a])    # the update we did by hand above
            s, a = s2, a2
        totals.append(total)
    return Q, np.array(totals)


# Follow the best-looking action from the start (no exploration) and record the squares.
def greedy_path(Q):
    s, path = START, [START]
    for _ in range(50):
        s, _, done = step(s, int(Q[s].argmax()))
        path.append(s)
        if done:
            break
    return path


# Draw the grid as text: S start, G goal, C cliff, * the route.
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
# Learn 30 times with each method (different random seeds) and average.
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
# Monte Carlo on the same cliff: update only at the END of each episode, towards
# the return that actually happened. It must wait -- and early episodes that
# wander for hundreds of steps teach it slowly.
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
        for s_t, a_t, r_t in reversed(trace):        # returns, computed from the end backwards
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
# Learning curves: reward per episode, smoothed over 10 episodes.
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
# Try: set eps = 0.01 in run(), or make eps shrink over the episodes. Does SARSA's
# route move closer to the cliff? Why?
