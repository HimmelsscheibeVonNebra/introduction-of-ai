# Anonymised is not anonymous
# A "de-identified" health-style dataset has no names -- but it keeps postcode,
# birth year and sex. A public list (think of a member directory) has names
# with the same three columns. Linking the two re-identifies people. We then
# try two defences: k-anonymity (generalise until every row has k look-alikes)
# and differential privacy (answer only aggregate queries, with calibrated
# noise from the Laplace mechanism). All people here are synthetic.

# %%
import numpy as np

rng = np.random.default_rng(0)
n = 5000
postcode = rng.integers(10000, 10200, n)           # 200 postcode areas
birth_year = rng.integers(1950, 2006, n)
sex = rng.integers(0, 2, n)
condition = rng.random(n) < 0.08                    # the sensitive column
names = np.array([f"person_{i:04d}" for i in range(n)])

# %%
# Linkage attack: the attacker knows the quasi-identifiers of 300 people.
known = rng.choice(n, 300, replace=False)


def reidentify(pc, by, sx):
    """Return how many known people match exactly one released row."""
    keys = list(zip(pc, by, sx))
    counts = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return sum(counts[keys[i]] == 1 for i in known), counts


hits, counts = reidentify(postcode, birth_year, sex)
sizes = np.array([counts[k] for k in zip(postcode, birth_year, sex)])
print(f"released rows unique on (postcode, birth year, sex): {np.mean(sizes == 1):.0%}")
print(f"attacker re-identifies {hits} of 300 known people ({hits / 300:.0%}) and learns their condition\n")

# %%
# k-anonymity by generalisation: coarser postcodes and birth decades.
print("generalisation               smallest group   rows with k>=5   re-identified")
for pc_digits, year_bin in [(0, 1), (0, 5), (1, 1), (1, 5), (1, 10)]:
    pc = postcode // 10 ** pc_digits
    by = birth_year // year_bin
    hits, counts = reidentify(pc, by, sex)
    sizes = np.array([counts[k] for k in zip(pc, by, sex)])
    label = f"postcode/{10 ** pc_digits}, {year_bin}-year bins"
    print(f"{label:28s} {sizes.min():8d} {np.mean(sizes >= 5):14.0%} {hits:11d}")
print("(k-anonymity still fails if everyone in a group has the same condition -- "
      "and coarser data answers fewer questions)\n")

# %%
# Differential privacy: release only counts, with Laplace noise of scale
# sensitivity / epsilon. One person changes a count by at most 1.
def dp_count(mask, epsilon, rng):
    return mask.sum() + rng.laplace(0, 1 / epsilon)


rng_dp = np.random.default_rng(1)
region = postcode // 10                              # 20 regions
true = np.array([condition[region == r].sum() for r in np.unique(region)])
print(f"query: number with the condition in each of 20 regions (true counts {true.min()}-{true.max()})")
print("epsilon   mean abs error   relative error")
for eps in [0.01, 0.1, 1.0, 10.0]:
    noisy = np.array([dp_count(condition & (region == r), eps, rng_dp) for r in np.unique(region)])
    err = np.abs(noisy - true)
    print(f"{eps:7.2f} {err.mean():14.1f} {np.mean(err / true):15.0%}")

# Why it protects: compare the answers with and without one person.
someone = known[condition[known]][0]          # someone who has the condition
with_p = condition[region == region[someone]]
without = np.delete(condition, someone)[np.delete(region, someone) == region[someone]]
print(f"\none person's effect on a count: {with_p.sum()} vs {without.sum()}; "
      f"with epsilon 1 the noise has standard deviation {np.sqrt(2):.1f}, so the two are hard to tell apart")
# A repeated query spends budget: k answers at epsilon each cost k*epsilon.
avg = np.mean([dp_count(condition & (region == region.min()), 1.0, rng_dp) for _ in range(100)])
print(f"averaging 100 noisy answers (total epsilon 100) gives {avg:.1f} vs true {true[0]} -- the budget is gone")

# %%
# Removing names is not anonymisation: a few ordinary columns together are
# often unique. Generalising helps but loses detail and has its own holes.
# Differential privacy gives a mathematical bound on what any one person's
# presence can reveal, at a price in accuracy set by epsilon -- and every
# extra query spends more of the privacy budget.
# Try: release the counts per postcode (200 areas) instead of per region
# with epsilon 1. Are the answers still useful?
