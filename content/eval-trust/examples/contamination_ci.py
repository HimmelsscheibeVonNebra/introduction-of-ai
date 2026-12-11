# Benchmark contamination and confidence intervals
# A benchmark score means something only if the test questions were NOT in the
# training data, and if the test is big enough. Here we play both roles: we
# build a word-problem benchmark, leak a quarter of it into the training data,
# and check (1) whether n-gram overlap finds the leaked questions, (2) how the
# leak changes the scores of two simulated models, and (3) how uncertain a
# score from a few hundred questions really is.

# %%
import numpy as np

# One random number generator with a fixed seed, so every run gives the same numbers.
rng = np.random.default_rng(0)

# Building blocks for simple word problems.
names = ["Mina", "Joon", "Sara", "Leo", "Yuna", "Omar", "Hana", "Tom", "Ari", "Ben"]
things = ["apples", "books", "coins", "stamps", "pencils", "tickets", "cards", "shells"]
verbs = ["buys", "finds", "receives", "collects", "wins", "borrows"]


# make_question() writes one random word problem and returns it with its answer.
def make_question():
    n, t, v = rng.choice(names), rng.choice(things), rng.choice(verbs)
    a, b = rng.integers(3, 60, size=2)
    day = rng.choice(["Monday", "Friday", "Sunday"])
    q = f"{n} has {a} {t} and {v} {b} more {t} on {day}. How many {t} does {n} have now?"
    return q, int(a + b)


# 3,000 training questions, 300 fresh test questions, and 100 test questions
# copied straight out of the training data: the "leak".
train = [make_question() for _ in range(3000)]
fresh = [make_question() for _ in range(300)]
leaked = [train[i] for i in rng.choice(len(train), 100, replace=False)]
benchmark = fresh + leaked
is_leaked_truth = np.array([False] * len(fresh) + [True] * len(leaked))   # we know the truth; a real tester would not
print("a benchmark question:", benchmark[0][0], "->", benchmark[0][1])
print(f"benchmark: {len(benchmark)} questions ({is_leaked_truth.mean():.0%} copied from the training data)")

# %%
# An n-gram is a run of n words in a row. Two texts that share many n-grams
# share whole phrases -- a sign that one may have been copied from the other.
def ngrams(text, n=8):
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


# A small demo with n = 3 before the real check.
s1 = "the cat sat on the mat"
s2 = "a cat sat on the sofa"
g1, g2 = ngrams(s1, 3), ngrams(s2, 3)
print("3-grams of s1:  ", sorted(g1))
print("shared with s2: ", sorted(g1 & g2))
print(f"overlap of s1 with s2: {len(g1 & g2)} of {len(g1)} = {len(g1 & g2) / len(g1):.2f}")

# %%
# The real check: for each benchmark question, the share of its 8-grams that
# also appear somewhere in the training data.
train_grams = set()
for q, _ in train:
    train_grams |= ngrams(q)

overlap = np.array([len(ngrams(q) & train_grams) / max(1, len(ngrams(q))) for q, _ in benchmark])
flagged = overlap >= 0.8                       # our rule: 80% or more shared -> "contaminated"
caught = (flagged & is_leaked_truth).sum()
false_alarms = (flagged & ~is_leaked_truth).sum()
print(f"flagged as contaminated: {flagged.sum()}  (caught {caught} of {len(leaked)} leaked, {false_alarms} false alarms)")
print(f"mean 8-gram overlap: leaked {overlap[is_leaked_truth].mean():.2f}, fresh {overlap[~is_leaked_truth].mean():.2f}")

# %%
# Two simulated models. Model A memorised its training data: on a leaked
# question it recalls the answer 95% of the time; otherwise it is right 62%
# of the time. Model B memorised nothing and is right 66% of the time.
# So on new questions, B is the better model.
train_answers = {q: a for q, a in train}


def model_a(q):
    if q in train_answers and rng.random() < 0.95:
        return True
    return rng.random() < 0.62


def model_b(q):
    return rng.random() < 0.66


# One True/False per question: did the model get it right?
correct_a = np.array([model_a(q) for q, _ in benchmark])
correct_b = np.array([model_b(q) for q, _ in benchmark])
clean = ~flagged                               # the questions our check did NOT flag
print(f"clean questions: {clean.sum()}")
print(f"\n{'':10}{'all items':>16}{'clean items only':>20}")
print(f"{'model A':10}{correct_a.mean():>16.3f}{correct_a[clean].mean():>20.3f}")
print(f"{'model B':10}{correct_b.mean():>16.3f}{correct_b[clean].mean():>20.3f}")

# %%
# The bootstrap. Draw the questions again WITH replacement (some twice, some
# not at all), score the model on the new draw, and repeat many times. The
# spread of those scores shows how much the score depends on which questions
# happened to be in the test.
# First a tiny demo: a model that got 3 of 5 questions right.
tiny = np.array([1, 1, 0, 1, 0])
demo_rng = np.random.default_rng(42)
for k in range(5):
    pick = demo_rng.integers(0, 5, size=5)     # 5 positions; repeats allowed
    print(f"  resample {k + 1}: questions {pick.tolist()} -> score {tiny[pick].mean():.1f}")

# %%
# Now the real thing: 5,000 resamples of the clean questions for each model.
def bootstrap_ci(correct, reps=5000):
    idx = rng.integers(0, len(correct), size=(reps, len(correct)))   # reps rows of random positions
    scores = correct[idx].mean(axis=1)                               # one score per row
    return np.percentile(scores, [2.5, 97.5])                        # the middle 95% of the scores


for name, c in [("model A, clean", correct_a[clean]), ("model B, clean", correct_b[clean])]:
    lo, hi = bootstrap_ci(c)
    print(f"{name}: {c.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

# The same width from a formula: standard error = sqrt(p * (1 - p) / n),
# and a 95% interval reaches about 1.96 standard errors on each side.
for name, c in [("model A, clean", correct_a[clean]), ("model B, clean", correct_b[clean])]:
    p, n = c.mean(), len(c)
    se = np.sqrt(p * (1 - p) / n)
    print(f"{name}: formula: standard error {se:.3f} -> 95% CI [{p - 1.96 * se:.3f}, {p + 1.96 * se:.3f}]")

# %%
# Comparing two models: resample the questions once and score BOTH models on
# the same resampled questions (a paired bootstrap). Look at B minus A.
ca, cb = correct_a[clean], correct_b[clean]
idx = rng.integers(0, len(ca), size=(5000, len(ca)))
diffs = cb[idx].mean(axis=1) - ca[idx].mean(axis=1)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"B minus A on clean items: {cb.mean() - ca.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
print(f"B ahead in {np.mean(diffs > 0):.0%} of the 5,000 resamples")

# %%
# On the full benchmark model A looks better, only because it saw a quarter
# of the test. On the clean questions the ranking flips -- but with about 300
# questions the interval for the difference includes zero, so the honest
# report is "no reliable difference". Fresh questions share about half their
# 8-grams with the training data because both come from the same templates,
# so overlap detection needs a threshold, and it gives some false alarms.
# Try: change the threshold 0.8 to 0.5 and to 0.95. Then make 3,000 fresh
# questions instead of 300: how wide is the interval for B minus A now?
