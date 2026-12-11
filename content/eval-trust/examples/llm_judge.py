# How biased is an LLM judge?
# "LLM-as-judge": a language model reads two answers to the same question and
# says which one is better. It is cheap and fast, but judges have known
# habits: they prefer the answer shown FIRST (position bias), LONGER answers
# (verbosity bias), and answers written by their own model family
# (self-preference). We cannot look inside a real judge, so we use a SIMULATED
# judge with these habits built in, on 1,000 answer pairs whose true quality
# we know. That way every measurement can be checked against the truth.

# %%
import numpy as np

rng = np.random.default_rng(0)
N = 1000                                              # number of answer pairs
quality = rng.normal(0, 1, size=(N, 2))               # true quality of answer 0 and answer 1 (higher = better)
length = rng.integers(80, 400, size=(N, 2))           # length in words; has nothing to do with quality
same_family = rng.random((N, 2)) < 0.3                # True = written by the judge's own model family
truth = (quality[:, 1] > quality[:, 0]).astype(int)   # 1 if answer 1 is truly better, 0 if answer 0 is

# Look at the first three pairs.
for i in range(3):
    print(f"pair {i}: quality {quality[i, 0]:+.2f} vs {quality[i, 1]:+.2f}, "
          f"length {length[i, 0]} vs {length[i, 1]}, own family {same_family[i, 0]} vs {same_family[i, 1]}"
          f" -> better answer: {truth[i]}")

# %%
# The simulated judge gives each answer a score: its true quality, plus a
# bonus for being shown first, plus a little for every word, plus a bonus if
# it comes from the judge's own family -- and some random noise.
# A real judge's habits are unknown; these sizes are made up for the lesson.
def simulated_judge(first, second, i, position_bias=0.6, verbosity=0.004, self_pref=0.5, noise=0.5):
    s_first = quality[i, first] + position_bias + verbosity * length[i, first] + self_pref * same_family[i, first]
    s_second = quality[i, second] + verbosity * length[i, second] + self_pref * same_family[i, second]
    s_second += rng.normal(0, noise)
    return s_second - s_first                         # > 0 means the judge prefers the answer shown second


# %%
# Cohen's kappa: agreement, corrected for the agreement two people would
# reach by pure luck.
def cohens_kappa(a, b):
    po = np.mean(a == b)                                                 # observed agreement
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))   # agreement expected by luck
    return (po - pe) / (1 - pe)


# A check by hand: 10 verdicts, 8 of them agree with the truth.
judge_demo = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
truth_demo = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
print(f"demo: agreement {np.mean(judge_demo == truth_demo):.1f}, kappa {cohens_kappa(judge_demo, truth_demo):.2f}")

# %%
# 1. Judge every pair once, always showing answer 0 first.
d01 = np.array([simulated_judge(0, 1, i) for i in range(N)])
verdict = (d01 > 0).astype(int)                       # 1 = the judge prefers answer 1
print(f"single order: agreement with truth {np.mean(verdict == truth):.3f}, "
      f"Cohen's kappa {cohens_kappa(verdict, truth):.3f}")
print(f"  judge picks the FIRST answer {np.mean(verdict == 0):.0%} of the time "
      f"(truth: answer 0 is better in {np.mean(truth == 0):.0%})")

# %%
# 2. Swap the order: show answer 1 first and judge every pair again.
# A judge without position bias would pick the same answer both times.
d10 = np.array([simulated_judge(1, 0, i) for i in range(N)])
pick_ab = (d01 > 0).astype(int)                     # winner when answer 0 was shown first
pick_ba = (d10 <= 0).astype(int)                    # winner when answer 1 was shown first
flips = np.mean(pick_ab != pick_ba)
print(f"verdict changes when the order is swapped: {flips:.0%} of pairs")

# %%
# 3. Two fixes. (a) Average the two orders: the first-place bonus appears once
# on each side and cancels out. (b) Keep only the pairs where both orders agree.
avg = (d01 - d10) / 2                               # > 0 favours answer 1
both = (avg > 0).astype(int)
print(f"both orders averaged: agreement {np.mean(both == truth):.3f}, kappa {cohens_kappa(both, truth):.3f}")
consistent = pick_ab == pick_ba
print(f"keeping only order-consistent verdicts: {consistent.mean():.0%} of pairs kept, "
      f"agreement {np.mean(pick_ab[consistent] == truth[consistent]):.3f}")

# %%
# 4. Verbosity: when the averaged judge is WRONG, did it pick the longer answer?
wrong = both != truth
chosen_longer = np.where(both == 1, length[:, 1] > length[:, 0], length[:, 0] > length[:, 1])
print(f"wrong verdicts: {wrong.sum()}; the judge chose the longer answer in "
      f"{chosen_longer[wrong].mean():.0%} of them (about 50% would mean no length bias)")

# 5. Self-preference: pairs where exactly one answer comes from the judge's family.
mixed = same_family[:, 0] != same_family[:, 1]
own_idx = np.where(same_family[:, 1], 1, 0)         # which answer is the judge's own family's
print(f"pairs with exactly one own-family answer: {mixed.sum()}")
print(f"  judge picks its own family's answer {np.mean(both[mixed] == own_idx[mixed]):.0%}; "
      f"it is truly better {np.mean(truth[mixed] == own_idx[mixed]):.0%}")

# %%
# Swapping the order removes position bias, but not verbosity or
# self-preference: those survive any re-ordering. Remedies: a judge from a
# different model family, controlling for length, reference answers or a
# rubric, and -- above all -- checking the judge against human labels on a
# sample before trusting it on the rest.
# Try: set position_bias=0 and see what happens to the flip rate. Then also
# set self_pref=0 and verbosity=0: how good can a judge with noise 0.5 get?
