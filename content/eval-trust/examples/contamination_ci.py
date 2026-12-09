# Benchmark contamination and confidence intervals
# A benchmark score is only meaningful if the test questions were NOT in the
# training data. Here a simulated model partly memorises its training set;
# 25% of the benchmark leaked into that training set. We (1) detect leaked
# items by n-gram overlap, (2) compare the score on all items with the score on
# the clean items, and (3) attach bootstrap confidence intervals and a paired
# test before claiming that one model beats another.
# Both "models" are simulations with known accuracy -- so we can check the
# evaluation method against the truth.

# %%
import numpy as np

rng = np.random.default_rng(0)
names = ["Mina", "Joon", "Sara", "Leo", "Yuna", "Omar", "Hana", "Tom", "Ari", "Ben"]
things = ["apples", "books", "coins", "stamps", "pencils", "tickets", "cards", "shells"]
verbs = ["buys", "finds", "receives", "collects", "wins", "borrows"]


def make_question():
    n, t, v = rng.choice(names), rng.choice(things), rng.choice(verbs)
    a, b = rng.integers(3, 60, size=2)
    q = f"{n} has {a} {t} and {v} {b} more {t} on {rng.choice(['Monday', 'Friday', 'Sunday'])}. How many {t} does {n} have now?"
    return q, int(a + b)


train = [make_question() for _ in range(3000)]
fresh = [make_question() for _ in range(300)]
leaked = [train[i] for i in rng.choice(len(train), 100, replace=False)]
benchmark = fresh + leaked                       # 400 items, 25% leaked
is_leaked_truth = np.array([False] * 300 + [True] * 100)
print(f"benchmark: {len(benchmark)} items ({is_leaked_truth.mean():.0%} copied from the training data)")

# %%
# Detect contamination: share of a test question's word 8-grams that also
# occur somewhere in the training corpus.
def ngrams(text, n=8):
    w = text.lower().split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


train_grams = set().union(*(ngrams(q) for q, _ in train))
overlap = np.array([len(ngrams(q) & train_grams) / max(1, len(ngrams(q))) for q, _ in benchmark])
flagged = overlap >= 0.8
tp = (flagged & is_leaked_truth).sum()
print(f"flagged as contaminated: {flagged.sum()}  (caught {tp} of 100 leaked, {flagged.sum() - tp} false alarms)")
print(f"mean 8-gram overlap: leaked {overlap[is_leaked_truth].mean():.2f}, fresh {overlap[~is_leaked_truth].mean():.2f}")

# %%
# Two simulated models. Model A memorised its training data: on a leaked item
# it recalls the answer 95% of the time; otherwise it reasons correctly 62% of
# the time. Model B never memorised and reasons correctly 66% of the time.
train_answers = {q: a for q, a in train}


def model_a(q):
    if q in train_answers and rng.random() < 0.95:
        return True
    return rng.random() < 0.62


def model_b(q):
    return rng.random() < 0.66


correct_a = np.array([model_a(q) for q, _ in benchmark])
correct_b = np.array([model_b(q) for q, _ in benchmark])
clean = ~flagged
print(f"\n{'':10}{'all 400 items':>16}{'clean items only':>20}")
print(f"{'model A':10}{correct_a.mean():>16.3f}{correct_a[clean].mean():>20.3f}")
print(f"{'model B':10}{correct_b.mean():>16.3f}{correct_b[clean].mean():>20.3f}")

# %%
# Bootstrap: resample the test items with replacement many times and look at
# the spread of the score. That spread is the uncertainty of the benchmark.
def bootstrap_ci(correct, reps=5000):
    idx = rng.integers(0, len(correct), size=(reps, len(correct)))
    scores = correct[idx].mean(axis=1)
    return np.percentile(scores, [2.5, 97.5])


for name, c in [("model A, clean", correct_a[clean]), ("model B, clean", correct_b[clean])]:
    lo, hi = bootstrap_ci(c)
    print(f"{name}: {c.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]")

# Paired bootstrap on the SAME items: is B really better than A on clean data?
ca, cb = correct_a[clean], correct_b[clean]
idx = rng.integers(0, len(ca), size=(5000, len(ca)))
diffs = cb[idx].mean(1) - ca[idx].mean(1)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"\nB minus A on clean items: {cb.mean() - ca.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
      f"(B ahead in {np.mean(diffs > 0):.0%} of resamples)")

# %%
# On the full benchmark model A looks clearly better, purely because it saw a
# quarter of the test. On clean items the ranking flips -- but with about 300
# items the interval for the difference includes zero, so the honest report is
# "no reliable difference". Note also that fresh items share about half their
# 8-grams with the training data, because both come from the same templates:
# overlap detection needs a threshold, and it produces false alarms.
# Rule of thumb: a 300-item benchmark cannot separate models that differ by a
# few points.
# Try: make the benchmark 3,000 fresh items. How wide is the interval now?
