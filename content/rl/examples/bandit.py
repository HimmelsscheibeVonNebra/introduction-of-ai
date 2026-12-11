# Exploration versus exploitation: the slot-machine (bandit) problem
# A row of slot machines ("arms") each pays a random reward whose average we do
# not know. Every pull earns a reward AND teaches us something, so we must balance
# using the best arm so far (exploiting) against trying the others (exploring).

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# %%
# Warm-up: ONE machine with 3 arms and 10 pulls, so we can follow every number.
# The true averages are hidden from the agent; it only sees the rewards.
demo_rng = np.random.default_rng(1)
hidden_means = [1.0, 2.0, 1.5]     # arm 1 is the best, but the agent does not know that
estimate = [0.0, 0.0, 0.0]         # the agent's current guess of each arm's average
pulls = [0, 0, 0]                  # how many times each arm has been pulled
eps = 0.3                          # explore 30% of the time (high, so we see it happen)

for t in range(1, 11):
    # Roll a die: explore (random arm) or exploit (best-looking arm)?
    if demo_rng.random() < eps:
        arm = int(demo_rng.integers(3))
        how = "explore"
    else:
        arm = int(np.argmax(estimate))
        how = "exploit"
    reward = demo_rng.normal(hidden_means[arm], 1.0)
    pulls[arm] += 1
    # Update this arm's running average without storing all old rewards.
    estimate[arm] += (reward - estimate[arm]) / pulls[arm]
    shown = ", ".join(f"{e:5.2f}" for e in estimate)
    print(f"pull {t:2}: {how:7} arm {arm}  reward {reward:5.2f}  estimates [{shown}]")
print("pulls per arm:", pulls)

# %%
# The real experiment: 500 different 10-armed machines, 1000 pulls each, and
# four strategies. Averaging over 500 machines smooths out luck.
rng = np.random.default_rng(0)
RUNS, STEPS, ARMS = 500, 1000, 10
true_means = rng.normal(0, 1, (RUNS, ARMS))      # one row = one machine's 10 hidden averages


# play() runs all 500 machines at once with one strategy and returns the
# average reward at every step. Each row of Q and N belongs to one machine.
def play(choose):
    Q = np.zeros((RUNS, ARMS))                    # estimated average of each arm
    N = np.zeros((RUNS, ARMS))                    # how often each arm was pulled
    rewards = np.zeros(STEPS)
    rows = np.arange(RUNS)                        # 0, 1, ..., 499: one index per machine
    for t in range(STEPS):
        a = choose(Q, N, t)                       # the arm chosen on each machine
        r = rng.normal(true_means[rows, a], 1)    # one noisy reward per machine
        N[rows, a] += 1
        Q[rows, a] += (r - Q[rows, a]) / N[rows, a]   # the same running average as above
        rewards[t] = r.mean()
    return rewards


# Epsilon-greedy: with probability eps a random arm, otherwise the best-looking one.
def epsilon_greedy(eps):
    def choose(Q, N, t):
        greedy = Q.argmax(axis=1)
        explore = rng.random(RUNS) < eps
        return np.where(explore, rng.integers(0, ARMS, RUNS), greedy)
    return choose


# UCB: add a bonus that is large for arms we have tried only a few times.
def ucb(c=2.0):
    def choose(Q, N, t):
        bonus = c * np.sqrt(np.log(t + 1) / np.maximum(N, 1e-9))
        return np.where(N == 0, np.inf, Q + bonus).argmax(axis=1)   # untried arms first
    return choose


strategies = {"greedy (eps=0)": epsilon_greedy(0.0), "eps=0.01": epsilon_greedy(0.01),
              "eps=0.1": epsilon_greedy(0.1), "UCB (c=2)": ucb(2.0)}
curves = {name: play(f) for name, f in strategies.items()}
best = true_means.max(axis=1).mean()              # what a know-it-all would earn per pull
print(f"best possible average reward: {best:.3f}")
for name, curve in curves.items():
    print(f"{name:15} average reward, last 100 steps: {curve[-100:].mean():.3f}")

# %%
# Draw the four learning curves (smoothed over 20 steps so they are readable).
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
# Try: change eps in the warm-up to 0.0 and rerun. Which arm does the agent get
# stuck on? Then try c = 0.5 and c = 5 for UCB in the experiment.
