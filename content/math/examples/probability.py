# Probability by simulation
# Random variables, the law of large numbers, the normal distribution,
# maximum likelihood, and Bayes' rule -- each checked by counting.

# %%
import numpy as np

rng = np.random.default_rng(7)

# A fair die: expectation 3.5, variance 35/12 = 2.917
rolls = rng.integers(1, 7, size=100_000)
print("theory:     mean 3.500  variance 2.917")
print(f"simulation: mean {rolls.mean():.3f}  variance {rolls.var():.3f}")

# %%
# Law of large numbers: the running average settles toward 3.5.
for n in [10, 100, 1_000, 10_000, 100_000]:
    print(f"after {n:>7} rolls the average is {rolls[:n].mean():.3f}")

# %%
# The normal distribution. About 68% of samples lie within 1 standard
# deviation of the mean, 95% within 2.
heights = rng.normal(loc=170, scale=8, size=50_000)       # cm
for k in [1, 2, 3]:
    inside = np.mean(np.abs(heights - 170) < k * 8)
    print(f"within {k} sd: {inside:.3f}")

# %%
# Maximum likelihood: which (mu, sigma) makes the observed data most probable?
# For a normal distribution the answer is the sample mean and the sample
# standard deviation. Check it with a brute-force grid search.
sample = rng.normal(loc=170, scale=8, size=200)


def log_likelihood(mu, sigma, x):
    return np.sum(-0.5 * np.log(2 * np.pi * sigma ** 2) - (x - mu) ** 2 / (2 * sigma ** 2))


grid_mu = np.linspace(160, 180, 401)
grid_sigma = np.linspace(4, 12, 161)
best = max(((m, s) for m in grid_mu for s in grid_sigma),
           key=lambda ms: log_likelihood(ms[0], ms[1], sample))
print(f"grid search MLE:  mu={best[0]:.2f}  sigma={best[1]:.2f}")
print(f"closed form:      mu={sample.mean():.2f}  sigma={sample.std():.2f}")

# %%
# Bayes' rule: a test for a disease that 1% of people have.
# The test catches 95% of sick people and wrongly flags 5% of healthy people.
# You test positive. How likely is it that you are sick?
p_sick = 0.01
p_pos_given_sick = 0.95
p_pos_given_healthy = 0.05
p_pos = p_pos_given_sick * p_sick + p_pos_given_healthy * (1 - p_sick)
print(f"Bayes' rule: P(sick | positive) = {p_pos_given_sick * p_sick / p_pos:.3f}")

# Check by simulating one million people.
sick = rng.random(1_000_000) < p_sick
positive = np.where(sick, rng.random(sick.size) < p_pos_given_sick,
                    rng.random(sick.size) < p_pos_given_healthy)
print(f"simulation:  P(sick | positive) = {sick[positive].mean():.3f}")
