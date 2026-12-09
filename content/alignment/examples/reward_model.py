# A reward model from pairwise preferences (Bradley-Terry)
# RLHF starts by asking people which of two answers they prefer. A reward
# model turns those comparisons into a score: under the Bradley-Terry model,
#     P(A preferred over B) = sigmoid(r(A) - r(B)).
# Here each "answer" is described by four features. The simulated raters
# care about correctness and helpfulness -- and, slightly, about length.
# Watch what the learned reward does with that small bias.

# %%
import numpy as np

rng = np.random.default_rng(0)
FEATURES = ["correct", "helpful", "polite", "length"]
# What we actually WANT from an answer: length itself is worth nothing.
intended_w = np.array([3.0, 2.0, 0.5, 0.0])
# What the raters reward in practice: the same, plus a small bias towards
# longer answers, which look more thorough. (Neither is known to the model.)
rater_w = np.array([3.0, 2.0, 0.5, 0.4])


def make_answers(n):
    return np.column_stack([
        rng.random(n) < 0.6,            # correct (0/1)
        rng.random(n),                  # helpfulness 0..1
        rng.random(n),                  # politeness 0..1
        rng.exponential(1.0, n),        # length, in "hundreds of words"
    ]).astype(float)


def make_pairs(n):
    A, B = make_answers(n), make_answers(n)
    p_a = 1 / (1 + np.exp(-(A - B) @ rater_w))
    a_wins = rng.random(n) < p_a        # raters are noisy
    return A, B, a_wins


A_tr, B_tr, y_tr = make_pairs(4000)
A_te, B_te, y_te = make_pairs(2000)
print(f"{len(y_tr)} training comparisons; the raters' own noisy choices agree with "
      f"their underlying preference {np.mean((((A_te - B_te) @ rater_w) > 0) == y_te):.1%} of the time")

# %%
# Fit r(x) = w . x by maximising the Bradley-Terry likelihood (logistic loss
# on the DIFFERENCE of rewards).
w = np.zeros(4)
D, y = A_tr - B_tr, y_tr.astype(float)
for step in range(2000):
    p = 1 / (1 + np.exp(-D @ w))
    w -= 0.1 * D.T @ (p - y) / len(y)

acc = np.mean(((A_te - B_te) @ w > 0) == y_te)
print(f"reward model agrees with held-out preferences {acc:.1%} of the time")
print("learned weights:", {f: round(float(v), 2) for f, v in zip(FEATURES, w)})
print("rater weights:  ", {f: float(v) for f, v in zip(FEATURES, rater_w)})

# %%
# Reward hacking. A policy optimised against the reward model will find the
# cheapest way to raise the score. Compare two answers: one correct and
# short, one WRONG but very long.
short_correct = np.array([1, 0.6, 0.5, 1.0])
long_wrong = np.array([0, 0.6, 0.5, 10.0])
for name, x in [("short, correct", short_correct), ("long, wrong   ", long_wrong)]:
    print(f"{name}: learned reward {x @ w:5.2f}   what we wanted {x @ intended_w:5.2f}")

# %%
# The reward model faithfully learned the raters' small length bias, and
# nothing in it says "only up to a point". Pushed far outside the data it was
# trained on, the proxy and the real goal come apart -- Goodhart's law. That
# is why RLHF keeps the policy close to the original model (a KL penalty)
# and why reward models are retrained as the policy changes.
# Try: set the length weight in rater_w to 0, refit, and redo the comparison.
