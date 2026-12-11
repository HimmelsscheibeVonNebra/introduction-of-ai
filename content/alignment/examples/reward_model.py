# A reward model from pairwise preferences
# People find it easier to say which of two answers is better than to write a
# perfect answer. A reward model turns many such "A is better than B" choices
# into a score for any answer -- and then we see how that score can be fooled.

# %%
import numpy as np

# The sigmoid squashes any number into a probability between 0 and 1.
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# The Bradley-Terry idea: the bigger the gap between two rewards, the more
# surely the higher-scored answer is preferred.
for gap in [-2, -1, 0, 1, 2]:
    print(f"reward of A minus reward of B = {gap:+d} -> P(A preferred) = {sigmoid(gap):.2f}")

# %%
# Each "answer" is described by four numbers (features).
rng = np.random.default_rng(0)
FEATURES = ["correct", "helpful", "polite", "length"]

# What we really WANT from an answer: its length is worth nothing by itself.
intended_w = np.array([3.0, 2.0, 0.5, 0.0])
# What the raters reward in practice: the same, plus a small liking for long
# answers, which look thorough. The model never sees either list.
rater_w = np.array([3.0, 2.0, 0.5, 0.4])


def make_answers(n):
    return np.column_stack([
        rng.random(n) < 0.6,            # correct: 1 (60% of answers) or 0
        rng.random(n),                  # helpfulness from 0 to 1
        rng.random(n),                  # politeness from 0 to 1
        rng.exponential(1.0, n),        # length, in "hundreds of words"
    ]).astype(float)


# Simulated raters compare two random answers. Like real people they are
# noisy: the better answer only wins with probability sigmoid(gap).
def make_pairs(n):
    A = make_answers(n)
    B = make_answers(n)
    p_a = sigmoid((A - B) @ rater_w)
    a_wins = rng.random(n) < p_a
    return A, B, a_wins


A_tr, B_tr, y_tr = make_pairs(4000)
A_te, B_te, y_te = make_pairs(2000)
print(f"{len(y_tr)} training comparisons and {len(y_te)} held back for testing")
print(f"the raters' noisy choices agree with their own underlying preference "
      f"{np.mean((((A_te - B_te) @ rater_w) > 0) == y_te):.1%} of the time")

# %%
# Fit the reward model r(answer) = w . features. Training is logistic
# regression on the DIFFERENCE of two answers, by gradient descent.
w = np.zeros(4)
D = A_tr - B_tr
y = y_tr.astype(float)
for step in range(2000):
    p = sigmoid(D @ w)                     # predicted P(A preferred)
    w -= 0.1 * D.T @ (p - y) / len(y)      # step downhill on the loss

acc = np.mean(((A_te - B_te) @ w > 0) == y_te)
print(f"reward model agrees with the held-out choices {acc:.1%} of the time")
print("learned weights:", {f: round(float(v), 2) for f, v in zip(FEATURES, w)})
print("rater weights:  ", {f: float(v) for f, v in zip(FEATURES, rater_w)})

# %%
# Reward hacking. A model trained to raise this score will look for the
# cheapest way to do it. Compare a short correct answer with a WRONG but very
# long one.
short_correct = np.array([1, 0.6, 0.5, 1.0])
long_wrong = np.array([0, 0.6, 0.5, 10.0])
for name, x in [("short, correct", short_correct), ("long, wrong   ", long_wrong)]:
    print(f"{name}: learned reward {x @ w:5.2f}   what we wanted {x @ intended_w:5.2f}")

# %%
# The reward model faithfully learned the raters' small taste for length,
# and nothing in it says "only up to a point". Far outside its training data,
# the stand-in score and the real goal come apart: Goodhart's law. This is
# why RLHF keeps the model close to where it started.
# Try: set the length weight in rater_w to 0, run again and redo the comparison.
