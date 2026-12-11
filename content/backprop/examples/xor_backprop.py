# Backpropagation by hand: from loss functions to XOR
# First two loss functions, which turn "how wrong is the guess?" into one number.
# Then a calculation of four small steps, whose gradient we pass backwards by
# hand. Then a network with one hidden layer learns XOR: we write the forward
# pass, the backward pass (the chain rule, layer by layer), and CHECK every
# gradient against a numerical derivative.

# %%
import numpy as np

# %%
# Loss function 1, for predicting a number (regression): the squared error.
# The right answer is 5. A guess of 3 is 2 away, so the loss is 2 * 2 = 4.
for guess in (3.0, 4.5, 5.0):
    print(f"right answer 5, guess {guess}: squared error = {(guess - 5) ** 2}")

# Loss function 2, for choosing a class (classification): cross-entropy.
# It is -log(probability the network gave to the RIGHT answer): a confident
# right answer costs almost nothing, a confident wrong answer costs a lot.
for p_right in (0.9, 0.5, 0.1, 0.01):
    print(f"probability given to the right answer {p_right:4}: cross-entropy = {-np.log(p_right):.3f}")

# A tiny graph: prediction = w*x + b, error = prediction - y, loss = error^2
x, y = 2.0, 5.0          # one example: the input is 2, the right answer is 5
w, b = 3.0, 1.0          # the current weight and bias

# Forward pass, one node at a time
wx = w * x
pred = wx + b
err = pred - y
loss = err ** 2
print(f"forward : w*x = {wx}, + b = {pred}, - y = {err}, squared = {loss}")

# Backward pass: start with 1 at the loss and multiply by each node's local slope
d_err = 1.0 * 2 * err        # square node: its slope is 2 * err
d_pred = d_err * 1           # "minus y" node: passes the gradient on unchanged
d_b = d_pred * 1             # plus node: copies the gradient to both inputs
d_wx = d_pred * 1
d_w = d_wx * x               # times node: multiply by the OTHER input
print(f"backward: dL/derr = {d_err}, dL/dpred = {d_pred}, dL/db = {d_b}, dL/dw = {d_w}")

# Check dL/dw numerically: nudge w a tiny bit up and down and compare the losses
h = 1e-4
numeric = (((w + h) * x + b - y) ** 2 - ((w - h) * x + b - y) ** 2) / (2 * h)
print(f"numerical dL/dw = {numeric:.4f}")

# %%
# Now XOR. A single perceptron cannot learn it; a hidden layer of 4 units can.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)

rng = np.random.default_rng(1)   # try 0: training gets stuck in a local minimum
params = {
    "W1": rng.normal(0, 1, (2, 4)), "b1": np.zeros(4),
    "W2": rng.normal(0, 1, (4, 1)), "b2": np.zeros(1),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(p, X):
    h_pre = X @ p["W1"] + p["b1"]          # 4 examples x 4 hidden units
    h = np.tanh(h_pre)                     # hidden layer
    out = sigmoid(h @ p["W2"] + p["b2"])   # probability that the answer is 1
    return h, out


def loss_of(p):
    _, out = forward(p, X)
    eps = 1e-12                            # avoids log(0)
    return float(-np.mean(Y * np.log(out + eps) + (1 - Y) * np.log(1 - out + eps)))


# Gradients of the loss by the chain rule, from the output back to the input
def backward(p):
    h, out = forward(p, X)
    n = len(X)
    d_logit = (out - Y) / n                # sigmoid + cross-entropy combine neatly
    grads = {"W2": h.T @ d_logit, "b2": d_logit.sum(axis=0)}
    d_h = d_logit @ p["W2"].T              # back through the output layer
    d_hpre = d_h * (1 - h ** 2)            # back through tanh (its slope is 1 - tanh^2)
    grads["W1"] = X.T @ d_hpre
    grads["b1"] = d_hpre.sum(axis=0)
    return grads


# %%
# Gradient check: compare backprop with a numerical derivative for every parameter.
def numerical_grad(p, name, eps=1e-5):
    g = np.zeros_like(p[name])
    for idx in np.ndindex(p[name].shape):
        old = p[name][idx]
        p[name][idx] = old + eps
        up = loss_of(p)
        p[name][idx] = old - eps
        down = loss_of(p)
        p[name][idx] = old                 # put the original value back
        g[idx] = (up - down) / (2 * eps)
    return g


analytic = backward(params)
for name in params:
    num = numerical_grad(params, name)
    rel = np.abs(num - analytic[name]).max() / (np.abs(num).max() + 1e-12)
    print(f"{name}: largest relative difference {rel:.2e}")

# %%
# Train: 2,000 steps of gradient descent with learning rate 1.0
lr = 1.0
for step in range(1, 2001):
    grads = backward(params)
    for name in params:
        params[name] -= lr * grads[name]
    if step in (1, 100, 500, 2000):
        print(f"step {step:4}  loss {loss_of(params):.4f}")

_, out = forward(params, X)
for xi, p in zip(X, out[:, 0]):
    print(f"XOR{tuple(int(v) for v in xi)} -> {p:.3f}")

# %%
# What did the hidden layer learn? Its 4 units turn the four corners into a
# new representation in which ONE straight line can split the two classes.
h, _ = forward(params, X)
print("hidden representation (one row per input):")
print(h.round(2))

# %%
# Try: start from default_rng(0). The loss stalls at about 0.35 and two answers
# stay near 0.5: gradient descent only finds a LOCAL minimum. Try 8 hidden units.
