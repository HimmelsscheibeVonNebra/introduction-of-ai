# How biased is an LLM judge? Measuring and reducing it
# "LLM-as-judge": a model reads two answers to the same question and says
# which is better. It is cheap and scales -- but judges have known biases:
# preferring whichever answer is shown FIRST (position bias), preferring
# LONGER answers (verbosity bias), and preferring answers written by their
# own model family (self-preference). This file uses a SIMULATED judge with
# those biases built in, and 1,000 answer pairs whose true quality we know,
# so every measurement can be checked against the truth.

# %%
import numpy as np

rng = np.random.default_rng(0)
N = 1000
quality = rng.normal(0, 1, size=(N, 2))           # true quality of answers 0 and 1
length = rng.integers(80, 400, size=(N, 2))       # words; independent of quality
same_family = rng.random((N, 2)) < 0.3            # written by the judge's own model family
truth = (quality[:, 1] > quality[:, 0]).astype(int)   # 1 if answer 1 is truly better


def simulated_judge(first, second, i, position_bias=0.6, verbosity=0.004, self_pref=0.5, noise=0.5):
    """Score difference (second minus first) -> which answer the judge prefers.
    A real judge's biases are unknown; these are chosen for illustration."""
    s_first = quality[i, first] + position_bias + verbosity * length[i, first] + self_pref * same_family[i, first]
    s_second = quality[i, second] + verbosity * length[i, second] + self_pref * same_family[i, second]
    s_second += rng.normal(0, noise)
    return s_second - s_first                     # > 0 means the judge prefers the second shown


def cohens_kappa(a, b):
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return (po - pe) / (1 - pe)


# %%
# 1. Judge every pair once, answer 0 shown first.
d01 = np.array([simulated_judge(0, 1, i) for i in range(N)])
verdict = (d01 > 0).astype(int)
print(f"single order: agreement with truth {np.mean(verdict == truth):.3f}, "
      f"Cohen's kappa {cohens_kappa(verdict, truth):.3f}")
print(f"  judge picks the FIRST answer {np.mean(verdict == 0):.0%} of the time "
      f"(truth: answer 0 is better in {np.mean(truth == 0):.0%})")

# %%
# 2. Position bias: show every pair in BOTH orders. A consistent judge should
# pick the same answer both times.
d10 = np.array([simulated_judge(1, 0, i) for i in range(N)])     # answer 1 shown first
pick_ab = (d01 > 0).astype(int)                 # index of preferred answer, order (0, 1)
pick_ba = (d10 <= 0).astype(int)                # index of preferred answer, order (1, 0)
flips = np.mean(pick_ab != pick_ba)
print(f"\nverdict changes when the order is swapped: {flips:.0%} of pairs")

# 3. Mitigation: average the two orders; the position bias cancels out.
avg = (d01 - d10) / 2                           # > 0 favours answer 1
both = (avg > 0).astype(int)
print(f"both orders averaged: agreement {np.mean(both == truth):.3f}, kappa {cohens_kappa(both, truth):.3f}")
consistent = pick_ab == pick_ba
print(f"keeping only order-consistent verdicts: {consistent.mean():.0%} of pairs kept, "
      f"agreement {np.mean(pick_ab[consistent] == truth[consistent]):.3f}")

# %%
# 4. Verbosity bias: among pairs where the judge (both orders averaged) is
# WRONG, is the wrongly chosen answer usually the longer one?
wrong = both != truth
chosen_longer = np.where(both == 1, length[:, 1] > length[:, 0], length[:, 0] > length[:, 1])
print(f"\nwhen the judge is wrong, it chose the longer answer {chosen_longer[wrong].mean():.0%} of the time "
      f"(about 50% would mean no length bias)")

# 5. Self-preference: how often does the judge pick its own family's answer,
# compared with how often that answer is truly better?
mixed = same_family[:, 0] != same_family[:, 1]
own_idx = np.where(same_family[:, 1], 1, 0)
print(f"pairs with exactly one own-family answer: {mixed.sum()}")
print(f"  judge picks its own family's answer {np.mean(both[mixed] == own_idx[mixed]):.0%}; "
      f"it is truly better {np.mean(truth[mixed] == own_idx[mixed]):.0%}")

# %%
# Swapping the order removes position bias, but not verbosity or
# self-preference: those survive any re-ordering. Remedies: judge with a
# different model family, cap or normalise length, use reference answers or
# rubrics, and -- above all -- validate the judge against human labels on a
# sample before trusting it on the rest.
# Try: set self_pref=0 and verbosity=0. How close to perfect agreement can the
# noise level of 0.5 alone let the judge get?
