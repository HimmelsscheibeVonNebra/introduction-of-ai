# Solving XOR with one hidden layer, and checking backpropagation
# Chapter 1 showed that a single perceptron cannot learn XOR. Add a hidden
# layer of 4 units and it can. We write the forward pass, the backward pass
# (the chain rule, layer by layer) and then CHECK every gradient against a
# numerical derivative -- the test every hand-written network should pass.

# %%
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

rng = np.random.default_rng(1)   # try 0: training gets stuck in a local minimum
params = {
    "W1": rng.normal(0, 1, (2, 4)), "b1": np.zeros(4),
    "W2": rng.normal(0, 1, (4, 1)), "b2": np.zeros(1),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(p, X):
    h_pre = X @ p["W1"] + p["b1"]          # (4, 4)
    h = np.tanh(h_pre)                     # hidden layer
    out = sigmoid(h @ p["W2"] + p["b2"])   # (4, 1) probability of "1"
    return h, out


def loss(p):
    _, out = forward(p, X)
    eps = 1e-12
    return float(-np.mean(y * np.log(out + eps) + (1 - y) * np.log(1 - out + eps)))


def backward(p):
    """Gradients of the cross-entropy loss by the chain rule."""
    h, out = forward(p, X)
    n = len(X)
    d_logit = (out - y) / n                # sigmoid + cross-entropy combine neatly
    grads = {"W2": h.T @ d_logit, "b2": d_logit.sum(axis=0)}
    d_h = d_logit @ p["W2"].T
    d_hpre = d_h * (1 - h ** 2)            # derivative of tanh
    grads["W1"] = X.T @ d_hpre
    grads["b1"] = d_hpre.sum(axis=0)
    return grads


# %%
# Gradient check: compare backprop with a central difference for every parameter.
def numerical_grad(p, name, eps=1e-5):
    g = np.zeros_like(p[name])
    for idx in np.ndindex(p[name].shape):
        old = p[name][idx]
        p[name][idx] = old + eps
        up = loss(p)
        p[name][idx] = old - eps
        down = loss(p)
        p[name][idx] = old
        g[idx] = (up - down) / (2 * eps)
    return g


analytic = backward(params)
for name in params:
    num = numerical_grad(params, name)
    rel = np.abs(num - analytic[name]).max() / (np.abs(num).max() + 1e-12)
    print(f"{name}: max relative difference {rel:.2e}")

# %%
lr = 1.0
for step in range(1, 2001):
    grads = backward(params)
    for name in params:
        params[name] -= lr * grads[name]
    if step in (1, 100, 500, 2000):
        print(f"step {step:4}  loss {loss(params):.4f}")

_, out = forward(params, X)
for xi, p in zip(X, out[:, 0]):
    print(f"XOR{tuple(int(v) for v in xi)} -> {p:.3f}")

# %%
# What did the hidden layer learn? Its units turn the four corners into a
# new representation in which the two classes CAN be split by one line.
h, _ = forward(params, X)
print("hidden representation (rows = inputs):")
print(h.round(2))

# %%
# Not every start works: with default_rng(0) the loss stalls at about 0.35
# and two of the four answers stay near 0.5. Gradient descent only finds a
# LOCAL minimum. Try a few seeds, or 8 hidden units instead of 4.
