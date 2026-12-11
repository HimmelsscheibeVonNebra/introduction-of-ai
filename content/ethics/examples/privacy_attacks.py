# Anonymised is not anonymous
# A "de-identified" dataset has no names, but it keeps postcode, birth year
# and sex. A public list (think of a member directory) has names with the
# same three columns. Linking the two tables re-identifies people. Then we try
# two defences: k-anonymity (make every row look like at least k others) and
# differential privacy (answer only counts, with carefully sized random noise).
# All people here are synthetic.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# Warm-up by hand: a released table without names, and a public directory with names.
#            (postcode, birth year, sex, has the condition?)
released = [(10012, 1990, "F", "yes"),
            (10012, 1990, "M", "no"),
            (10045, 1985, "F", "no"),
            (10045, 1985, "F", "yes"),
            (10078, 2001, "M", "no")]
directory = [("Kim", 10012, 1990, "F"), ("Lee", 10045, 1985, "F"), ("Park", 10078, 2001, "M")]

for name, pc, year, sx in directory:
    matches = [row[3] for row in released if row[:3] == (pc, year, sx)]
    if len(matches) == 1:
        print(f"{name}: exactly one matching row -> re-identified, condition = {matches[0]}")
    else:
        print(f"{name}: {len(matches)} matching rows -> not sure which one (conditions {matches})")

# %%
# A larger synthetic dataset: 5,000 people.
rng = np.random.default_rng(0)
n = 5000
postcode = rng.integers(10000, 10200, n)           # 200 postcode areas
birth_year = rng.integers(1950, 2006, n)
sex = rng.integers(0, 2, n)
condition = rng.random(n) < 0.08                    # the sensitive column (8% have it)

# %%
# Linkage attack: the attacker knows the three columns for 300 people.
known = rng.choice(n, 300, replace=False)


def reidentify(pc, by, sx):
    # Count how many rows share each (postcode, year, sex) combination, then
    # count the known people whose combination appears exactly once.
    keys = list(zip(pc, by, sx))
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    hits = sum(counts[keys[i]] == 1 for i in known)
    return hits, counts


hits, counts = reidentify(postcode, birth_year, sex)
sizes = np.array([counts[key] for key in zip(postcode, birth_year, sex)])
print(f"released rows unique on (postcode, birth year, sex): {np.mean(sizes == 1):.0%}")
print(f"attacker re-identifies {hits} of 300 known people ({hits / 300:.0%}) and learns their condition")

# %%
# k-anonymity by generalisation: coarser postcodes and wider birth-year bins.
print(f"{'generalisation':32s} {'smallest group':>14s} {'rows with k>=5':>16s} {'re-identified':>14s}")
for pc_digits, year_bin in [(0, 1), (0, 5), (1, 1), (1, 5), (1, 10)]:
    pc = postcode // 10 ** pc_digits                 # // 10 joins 10 postcodes into one area
    by = birth_year // year_bin                      # // 5 puts 5 birth years into one bin
    hits, counts = reidentify(pc, by, sex)
    sizes = np.array([counts[key] for key in zip(pc, by, sex)])
    place = "exact postcode" if pc_digits == 0 else "10-postcode area"
    years = "exact year" if year_bin == 1 else f"{year_bin}-year bins"
    print(f"{place + ', ' + years:32s} {sizes.min():14d} {np.mean(sizes >= 5):16.0%} {hits:14d}")
print("(k-anonymity still fails if everyone in a group has the same condition, "
      "and coarser data answers fewer questions)")

# %%
# Differential privacy: release only counts, plus Laplace noise of size 1 / epsilon.
# One person changes a count by at most 1, so noise of that size hides them.
def dp_count(mask, epsilon, rng):
    return mask.sum() + rng.laplace(0, 1 / epsilon)


rng_dp = np.random.default_rng(1)
region = postcode // 10                              # 20 regions
true = np.array([condition[region == r].sum() for r in np.unique(region)])
print(f"query: number with the condition in each of 20 regions (true counts {true.min()}-{true.max()})")
print(f"{'epsilon':>7s} {'mean abs error':>16s} {'relative error':>16s}")
for eps in [0.01, 0.1, 1.0, 10.0]:
    noisy = np.array([dp_count(condition & (region == r), eps, rng_dp) for r in np.unique(region)])
    err = np.abs(noisy - true)
    print(f"{eps:7.2f} {err.mean():16.1f} {np.mean(err / true):16.0%}")

# Why it protects: compare a count with and without one person.
someone = known[condition[known]][0]                 # a known person who has the condition
with_p = condition[region == region[someone]]
without = np.delete(condition, someone)[np.delete(region, someone) == region[someone]]
print(f"one person's effect on a count: {with_p.sum()} vs {without.sum()}; "
      f"with epsilon 1 the noise has standard deviation {np.sqrt(2):.1f}, so the two are hard to tell apart")
# Asking the same question again spends more budget: 100 answers at epsilon 1 cost epsilon 100.
avg = np.mean([dp_count(condition & (region == region.min()), 1.0, rng_dp) for _ in range(100)])
print(f"averaging 100 noisy answers (total epsilon 100) gives {avg:.1f} vs true {true[0]} -- the budget is gone")

# %%
# Picture: how likely is each released answer if the true count is 22 (you are
# in the data) or 21 (you are not)? The smaller epsilon, the more the curves overlap.
xs = np.linspace(10, 33, 2301)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, eps in zip(axes, [0.1, 1.0, 10.0]):
    scale = 1 / eps
    with_you = np.exp(-np.abs(xs - 22) / scale) / (2 * scale)      # Laplace curve around 22
    without_you = np.exp(-np.abs(xs - 21) / scale) / (2 * scale)   # Laplace curve around 21
    biggest_ratio = np.max(with_you / without_you)
    print(f"epsilon {eps:4.1f}: an answer is at most {biggest_ratio:,.2f} times more likely "
          f"with you than without you (e^epsilon = {np.exp(eps):,.2f})")
    ax.plot(xs, with_you, color="tab:red", label="true count 22 (with you)")
    ax.plot(xs, without_you, color="tab:blue", linestyle="--", label="true count 21 (without you)")
    ax.set_ylim(bottom=0)
    ax.set_title(f"epsilon = {eps}")
    ax.set_xlabel("released answer")
axes[0].set_ylabel("how likely")
axes[0].legend(fontsize=7, loc="lower center")
fig.tight_layout()
fig.savefig("dp_noise.png", dpi=100)  # script-only

# %%
# Try: release the counts per postcode (200 areas) instead of per region,
# with epsilon 1. Are the answers still useful? Which epsilon would you need?
