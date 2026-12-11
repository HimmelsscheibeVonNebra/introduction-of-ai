# Why the starting weights matter
# A signal that passes through 10 layers is multiplied by 10 weight matrices.
# Weights a little too small and it fades to nothing; a little too large and it
# explodes, or pushes tanh units into saturation. Xavier and He initialization
# pick the size of the random starting weights so the signal survives.

# %%
import numpy as np

# The problem in one line: multiply by the same number ten times.
for factor in [0.5, 1.0, 2.0]:
    print(f"multiply by {factor} ten times: {factor ** 10:g}")

# %%
# 1,000 random inputs, pushed through 10 layers of 100 units each.
# Random numbers that are the same on every run (seed 0)
rng = np.random.default_rng(0)
x0 = rng.normal(0, 1, (1000, 100))


# Push the inputs through the layers and record how spread out the outputs are
# (their standard deviation) after each layer.
def run(activation, scale_fn, layers=10, n=100):
    x = x0
    stds = []
    for _ in range(layers):
        W = rng.normal(0, 1, (n, n)) * scale_fn(n)    # random weights of the chosen size
        x = activation(x @ W)
        stds.append(x.std())                          # how spread out the outputs are
    return stds


# ReLU: negative numbers become 0
def relu(z):
    return np.maximum(0, z)


# Four ways to choose the size of the random starting weights
inits = {
    "std 0.01": lambda n: 0.01,
    "std 1.0": lambda n: 1.0,
    "Xavier 1/sqrt(n)": lambda n: 1 / np.sqrt(n),
    "He sqrt(2/n)": lambda n: np.sqrt(2 / n),
}

# A healthy network keeps the spread near 1: not shrinking to 0, not exploding
for act_name, act in [("tanh", np.tanh), ("ReLU", relu)]:
    print(f"\n{act_name}: standard deviation of the outputs at layers 1, 4, 7, 10")
    for init_name, scale in inits.items():
        stds = run(act, scale)
        print(f"  {init_name:17}" + " ".join(f"{s:9.2e}" for s in stds[::3]))

# %%
# tanh with std-1.0 weights looks healthy above, but almost every unit is
# saturated (|output| > 0.99). There the slope of tanh is nearly 0.
# Pass the inputs through 10 tanh layers with std-1.0 weights
x = x0
for _ in range(10):
    x = np.tanh(x @ rng.normal(0, 1, (100, 100)))
print(f"\ntanh, std 1.0: {np.mean(np.abs(x) > 0.99):.0%} of the units are saturated after 10 layers")

# %%
# The gradient travels the same road backwards. Start with gradient 1 at every
# output of layer 10 and pass it back through the layers (backpropagation).
def gradient_stds(scale, layers=10, n=100):
    rng_g = np.random.default_rng(1)
    x = x0
    weights, outputs = [], []
    for _ in range(layers):
        W = rng_g.normal(0, 1, (n, n)) * scale
        x = np.tanh(x @ W)
        weights.append(W)
        outputs.append(x)
    grad = np.ones_like(x)
    stds = []
    for W, out in zip(reversed(weights), reversed(outputs)):
        grad = (grad * (1 - out ** 2)) @ W.T          # back through tanh, then through W
        stds.append(grad.std())
    return stds[::-1]                                 # layer 1 first


print("\ntanh: standard deviation of the gradient arriving at layers 1, 4, 7, 10")
for init_name, scale in [("std 0.01", 0.01), ("std 1.0", 1.0), ("Xavier 1/sqrt(n)", 0.1)]:
    stds = gradient_stds(scale)
    print(f"  {init_name:17}" + " ".join(f"{s:9.2e}" for s in stds[::3]))

# %%
# Why not start every weight at the same value? Then every hidden unit computes
# the same thing, receives the same gradient, and stays a copy of the others.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)
W1 = np.full((2, 3), 0.5)                             # 2 inputs -> 3 hidden units, all 0.5
W2 = np.full((3, 1), 0.5)
for step in range(500):
    h = np.tanh(X @ W1)
    out = 1 / (1 + np.exp(-(h @ W2)))
    d_out = (out - Y) / len(X)
    d_h = (d_out @ W2.T) * (1 - h ** 2)
    W2 -= 1.0 * h.T @ d_out
    W1 -= 1.0 * X.T @ d_h
print("\nW1 after 500 steps (one column per hidden unit):")
print(W1.round(3))
print("answers for XOR:", out[:, 0].round(2))

# %%
# Try: add a sigmoid network to the first table. Which initialization keeps
# its outputs healthy?
# Try: start W1 with small random numbers instead of 0.5. Do the columns differ now?
