# Why initialisation matters, and what batch normalisation does
# Push 1,000 random inputs through 10 layers of 100 units and watch the
# activations. With weights that are too small, the signal dies; too large,
# and it explodes or saturates. Xavier and He initialisation keep it alive.
# Batch normalisation re-centres every layer's outputs, whatever the start.

# %%
import numpy as np

rng = np.random.default_rng(0)
x0 = rng.normal(0, 1, (1000, 100))


def run(activation, scale_fn, batchnorm=False, layers=10, n=100):
    x = x0
    stds = []
    for _ in range(layers):
        W = rng.normal(0, 1, (n, n)) * scale_fn(n)
        z = x @ W
        if batchnorm:                                    # normalise over the batch
            z = (z - z.mean(axis=0)) / np.sqrt(z.var(axis=0) + 1e-5)
        x = activation(z)
        stds.append(x.std())
    return stds


relu = lambda z: np.maximum(0, z)
inits = {
    "std 0.01": lambda n: 0.01,
    "std 1.0": lambda n: 1.0,
    "Xavier 1/sqrt(n)": lambda n: 1 / np.sqrt(n),
    "He sqrt(2/n)": lambda n: np.sqrt(2 / n),
}

for act_name, act in [("tanh", np.tanh), ("ReLU", relu)]:
    print(f"\n{act_name}: standard deviation of activations, layer 1 ... 10")
    for init_name, scale in inits.items():
        stds = run(act, scale)
        print(f"  {init_name:17}" + " ".join(f"{s:8.2e}" for s in stds[::3]) + f"   (last {stds[-1]:.2e})")

# %%
print("\nReLU with batch normalisation:")
for init_name, scale in inits.items():
    stds = run(relu, scale, batchnorm=True)
    print(f"  {init_name:17} last layer std {stds[-1]:.3f}")

# %%
# How saturated are tanh units with std-1.0 weights? Saturated units
# (|output| > 0.99) have a derivative near 0, so almost no gradient flows back.
x = x0
for _ in range(10):
    x = np.tanh(x @ (rng.normal(0, 1, (100, 100))))
print(f"\ntanh, std 1.0 init: {np.mean(np.abs(x) > 0.99):.0%} of units saturated after 10 layers")

# %%
# Rules of thumb: Xavier (Glorot) for tanh/sigmoid, He for ReLU. Batch
# normalisation (and its cousin layer normalisation, used in transformers)
# makes training much less sensitive to these choices and allows larger
# learning rates. Dropout and weight decay, the other regularisers of this
# chapter, are switched on during training only.
