# Batch normalization, by hand and in a deep network
# Batch normalization rescales the numbers a layer produces so that, over a
# batch, each feature has mean 0 and spread 1. We do it on four numbers by hand,
# watch it rescue a 10-layer network with bad starting weights, and see how
# a test-time example is normalized.

# %%
import numpy as np

# %%
# By hand: one feature (say, the output of one hidden unit) for a batch of 4 pictures.
z = np.array([2.0, 4.0, 6.0, 12.0])
mean = z.mean()                                   # the average of the batch
var = ((z - mean) ** 2).mean()                    # the variance: average squared distance from the mean
print(f"mean = {mean},  variance = {var},  standard deviation = {np.sqrt(var):.3f}")

# Subtract the mean, divide by the standard deviation (1e-5 avoids dividing by 0).
z_hat = (z - mean) / np.sqrt(var + 1e-5)
print("normalized:", z_hat.round(3), "  new mean:", round(float(z_hat.mean()), 3),
      "  new variance:", round(float(z_hat.var()), 3))

# The network may still want a different mean and spread, so it learns two numbers:
# gamma (stretch) and beta (shift). Starting at gamma = 1 and beta = 0 changes nothing.
gamma, beta = 2.0, 0.5
print("after stretch and shift:", (gamma * z_hat + beta).round(3))

# %%
# A whole batch: 6 pictures with 3 features each. Normalize every COLUMN (feature)
# separately, using the 6 values in that column.
rng = np.random.default_rng(0)
batch = rng.normal([10.0, -3.0, 0.5], [4.0, 0.1, 50.0], size=(6, 3))
print("column means before:", batch.mean(axis=0).round(2), " column stds before:", batch.std(axis=0).round(2))
normalized = (batch - batch.mean(axis=0)) / np.sqrt(batch.var(axis=0) + 1e-5)
print("column means after: ", normalized.mean(axis=0).round(2), " column stds after: ", normalized.std(axis=0).round(2))

# %%
# A 10-layer network with 100 units per layer and ReLU. Four sizes of random
# starting weights, once without and once with batch normalization.
x0 = rng.normal(0, 1, (1000, 100))


def relu(z):
    return np.maximum(0, z)


def last_layer_std(scale, use_batchnorm, layers=10, n=100):
    weight_rng = np.random.default_rng(1)         # the same random weights with and without batch norm
    x = x0
    for _ in range(layers):
        W = weight_rng.normal(0, 1, (n, n)) * scale
        z = x @ W
        if use_batchnorm:
            z = (z - z.mean(axis=0)) / np.sqrt(z.var(axis=0) + 1e-5)    # normalize each unit over the batch
        x = relu(z)
    return x.std()


sizes = {"std 0.01": 0.01, "std 1.0": 1.0, "Xavier 1/sqrt(n)": 0.1, "He sqrt(2/n)": np.sqrt(2 / 100)}
print("spread of the outputs after 10 ReLU layers:")
print(f"  {'weights':17} {'without':>10} {'with batch norm':>16}")
for name, scale in sizes.items():
    print(f"  {name:17} {last_layer_std(scale, False):10.2e} {last_layer_std(scale, True):16.3f}")

# %%
# At test time there may be only ONE picture, so there is no batch to average over.
# During training we therefore keep a running average of each feature's mean and variance
# and use those numbers later. Here: 200 training batches of 32 values.
true_mean, true_std = 5.0, 2.0
running_mean, running_var = 0.0, 1.0
momentum = 0.1                                    # how fast the running average follows new batches
for step in range(200):
    values = rng.normal(true_mean, true_std, 32)
    running_mean = (1 - momentum) * running_mean + momentum * values.mean()
    running_var = (1 - momentum) * running_var + momentum * values.var()
print(f"running mean {running_mean:.2f} (true {true_mean}),  running std {np.sqrt(running_var):.2f} (true {true_std})")

single = 7.0                                      # one test value, normalized with the running numbers
print("one test value 7.0 becomes", round((single - running_mean) / np.sqrt(running_var + 1e-5), 3))

# %%
# Layer normalization (used in Transformers) normalizes across the FEATURES of one
# picture instead of across the batch, so it needs no batch and no running average.
one_picture = np.array([2.0, 4.0, 6.0, 12.0])
layer_norm = (one_picture - one_picture.mean()) / np.sqrt(one_picture.var() + 1e-5)
print("layer norm of one picture:", layer_norm.round(3))

# %%
# Try: change the batch size 6 to 2 in the second cell. Are the normalized columns still sensible?
# Try: add a "sigmoid" or "tanh" network to the third cell. Does batch norm help there too?
