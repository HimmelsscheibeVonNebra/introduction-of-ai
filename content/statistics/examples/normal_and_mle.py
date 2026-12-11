# The normal distribution and maximum likelihood
# Heights follow a bell curve. We count how many fall within 1, 2 and 3
# standard deviations of the mean, then ask the reverse question: given
# measurements, which curve fits them best?

# %%
import math

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(seed=7)

# %%
# The normal distribution is described by two numbers: the mean (the centre of
# the bell) and the standard deviation sd (how wide it is). We invent 50,000
# adult heights in cm with mean 170 and sd 8.
mean = 170
sd = 8
heights = rng.normal(loc=mean, scale=sd, size=50_000)
print("first five heights:", heights[:5].round(1))
print(f"sample mean {heights.mean():.2f}   sample sd {heights.std():.2f}")

# %%
# The 68-95-99.7 rule: count the share of heights that lie within 1, 2 and 3
# standard deviations of the mean. abs() is the distance from the mean.
for k in [1, 2, 3]:
    inside = np.mean(np.abs(heights - mean) < k * sd)
    print(f"within {k} sd ({mean - k * sd} to {mean + k * sd} cm): {inside:.3f}")

# %%
# The height of the bell curve at x, called the density. At the centre it is
# 1 / (sd * sqrt(2 * pi)); further away it falls off quickly.
def normal_density(x, mean, sd):
    return np.exp(-((x - mean) ** 2) / (2 * sd ** 2)) / (sd * math.sqrt(2 * math.pi))


print("density at the mean, by hand:", round(1 / (sd * math.sqrt(2 * math.pi)), 5))
print("density at the mean, function:", round(float(normal_density(170, mean, sd)), 5))
print("density 2 sd away:", round(float(normal_density(186, mean, sd)), 5))

# %%
# A picture: the histogram of the simulated heights with the bell curve on top.
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(heights, bins=60, density=True, color="#c5d8f0", label="50,000 simulated heights")
xs = np.linspace(135, 205, 300)
ax.plot(xs, normal_density(xs, mean, sd), color="tab:red", lw=2, label="normal curve")
for k, shade in [(3, 0.08), (2, 0.12), (1, 0.18)]:
    ax.axvspan(mean - k * sd, mean + k * sd, color="tab:blue", alpha=shade)
ax.set_xlabel("height (cm)")
ax.set_ylabel("density")
ax.set_title("Shaded bands: 1, 2 and 3 sd around the mean")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig("normal_heights.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Maximum likelihood, first with a coin. We flip a coin 10 times and see 7
# heads. If the chance of heads were p, the probability of exactly this
# sequence of results is p * p * ... (7 times) times (1 - p) three times.
# Try some values of p and see which one makes our data most probable.
heads = 7
tails = 3
for p in [0.3, 0.5, 0.7, 0.9]:
    likelihood = p ** heads * (1 - p) ** tails
    print(f"p = {p}: likelihood {likelihood:.6f}")

# %%
# Try every p from 0 to 1 in steps of 0.01 and pick the best one.
grid_p = np.linspace(0, 1, 101)
likelihoods = grid_p ** heads * (1 - grid_p) ** tails
best_p = grid_p[likelihoods.argmax()]
print(f"best p by search: {best_p:.2f}   heads / flips = {heads / (heads + tails):.2f}")

fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.plot(grid_p, likelihoods, color="tab:green", lw=2)
ax.axvline(best_p, color="black", ls="--", lw=1, label=f"best p = {best_p:.2f}")
ax.set_xlabel("p (chance of heads)")
ax.set_ylabel("likelihood of 7 heads in 10 flips")
ax.set_title("The data are most probable at p = 0.7")
ax.legend()
fig.tight_layout()
fig.savefig("coin_likelihood.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Now the same idea for a bell curve. We have 200 measured heights and ask:
# which mean and sd make them most probable? Multiplying 200 small densities
# gives a number too tiny to handle, so we add their logarithms instead. The
# biggest log-likelihood is at the same place as the biggest likelihood.
sample = rng.normal(loc=170, scale=8, size=200)


def log_likelihood(mu, sigma, data):
    return np.sum(np.log(normal_density(data, mu, sigma)))


best_score = -np.inf
best_mu = None
best_sigma = None
for mu in np.arange(160, 180.01, 0.25):
    for sigma in np.arange(4, 12.01, 0.25):
        score = log_likelihood(mu, sigma, sample)
        if score > best_score:
            best_score = score
            best_mu = mu
            best_sigma = sigma
print(f"grid search:  mean {best_mu:.2f}  sd {best_sigma:.2f}")

# The answer is known in closed form: the average of the data and its spread.
print(f"closed form:  mean {sample.mean():.2f}  sd {sample.std():.2f}")

# %%
# Try: change the sample size from 200 to 20 and run again. Is the fitted
# mean still close to 170? Run it with a few seeds and see how much it moves.
