# Dice and coins: chance, averages and the bell curve
# A fair die and a fair coin, first worked out by hand and then checked by
# simulation. We watch a running average settle down, and watch sums of dice
# turn into a bell-shaped curve.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# A random-number generator with a seed, so every run gives the same numbers.
rng = np.random.default_rng(seed=7)

# %%
# A random variable is a number that depends on chance. Our random variable is
# the face of a fair die. Its distribution says how likely each value is:
# six faces, each with probability 1/6.
faces = [1, 2, 3, 4, 5, 6]
probability = 1 / 6
print("probability of each face:", round(probability, 4))
print("all probabilities add up to:", round(len(faces) * probability, 4))

# %%
# Expectation: each value times its probability, added up. It is the average
# you would get in the long run.
expectation = 0
for face in faces:
    expectation = expectation + face * probability
print("expectation:", round(expectation, 4))

# Variance: how far values are from the expectation, squared, then averaged
# with the same probabilities. The standard deviation is its square root.
variance = 0
for face in faces:
    variance = variance + (face - expectation) ** 2 * probability
print(f"variance: {variance:.4f}   (35/12 = {35 / 12:.4f})")
print("standard deviation:", round(variance ** 0.5, 4))

# %%
# Now roll the die 60,000 times on the computer. Each face should come up
# about one time in six.
rolls = rng.integers(1, 7, size=60_000)
counts = np.bincount(rolls)[1:]
for face, count in zip(faces, counts):
    print(f"face {face}: {count:5d} times  ({count / len(rolls):.4f} of all rolls)")
print(f"simulated mean {rolls.mean():.3f}  variance {rolls.var():.3f}")

# %%
# The law of large numbers: the more rolls we average, the closer the average
# gets to the expectation 3.5. np.cumsum gives the running total, and dividing
# by 1, 2, 3, ... gives the running average.
running_average = np.cumsum(rolls) / np.arange(1, len(rolls) + 1)
for n in [10, 100, 1_000, 10_000, 60_000]:
    print(f"after {n:6d} rolls the average is {running_average[n - 1]:.3f}")

# The same for a coin: 1 means heads, 0 means tails.
flips = rng.integers(0, 2, size=10_000)
heads_so_far = np.cumsum(flips) / np.arange(1, len(flips) + 1)
for n in [10, 100, 1_000, 10_000]:
    print(f"after {n:6d} flips the share of heads is {heads_so_far[n - 1]:.3f}")

# %%
# A picture of the same idea: three separate series of 5,000 rolls. At first
# they wander; later all of them settle near 3.5.
fig, ax = plt.subplots(figsize=(6, 3.6))
roll_number = np.arange(1, 5_001)
for run in range(3):
    series = rng.integers(1, 7, size=5_000)
    ax.plot(roll_number, np.cumsum(series) / roll_number, lw=1.2, label=f"series {run + 1}")
ax.axhline(3.5, color="black", ls="--", lw=1, label="expectation 3.5")
ax.set_xscale("log")
ax.set_xlabel("number of rolls (log scale)")
ax.set_ylabel("running average")
ax.set_title("The average of many rolls settles down")
ax.legend()
fig.tight_layout()
fig.savefig("running_average.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Adding dice. With two dice there are 6 x 6 = 36 equally likely pairs. Count
# how many pairs give each total.
pair_counts = {}
for a in faces:
    for b in faces:
        pair_counts[a + b] = pair_counts.get(a + b, 0) + 1
for total, count in pair_counts.items():
    print(f"total {total:2d}: {count} of 36 pairs  {'#' * count}")

# %%
# Sums of more and more dice, 20,000 trials each. Rolling a handful of dice and
# adding them up gives a histogram that grows into a bell shape.
trials = 20_000
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, n_dice in zip(axes, [1, 2, 5, 30]):
    sums = rng.integers(1, 7, size=(trials, n_dice)).sum(axis=1)
    ax.hist(sums, bins=np.arange(sums.min() - 0.5, sums.max() + 1.5), color="#4c78a8")
    ax.set_title(f"sum of {n_dice} dice")
    ax.set_xlabel("total")
    print(f"dice per trial {n_dice:2d}: mean {sums.mean():7.2f}  standard deviation {sums.std():5.2f}")
axes[0].set_ylabel("number of trials")
fig.tight_layout()
fig.savefig("dice_sums.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Theory for 30 dice: the mean is 30 x 3.5 and the variance is 30 x 35/12.
print("theory for 30 dice: mean", 30 * 3.5, " standard deviation", round((30 * 35 / 12) ** 0.5, 2))

# %%
# Try: roll 6 dice instead of 1 in the first simulation and predict the mean
# before you run it. Then change the seed from 7 to 8: which numbers change,
# and which stay about the same?
