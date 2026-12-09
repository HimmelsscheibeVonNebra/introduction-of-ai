# A two-layer network from scratch, built from layers
# Following "Deep Learning from Scratch": each layer is a small class with a
# forward() and a backward() method. Stack Affine -> ReLU -> Affine ->
# SoftmaxWithLoss, and backpropagation is just calling backward() in reverse
# order. Trained on scikit-learn's 8x8 handwritten digits (1,797 images).

# %%
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


class Affine:
    def __init__(self, W, b):
        self.W, self.b = W, b

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


class ReLU:
    def forward(self, x):
        self.mask = x <= 0
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout = dout.copy()
        dout[self.mask] = 0
        return dout


class SoftmaxWithLoss:
    def forward(self, x, t):
        x = x - x.max(axis=1, keepdims=True)            # numerical stability
        self.y = np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)
        self.t = t
        return float(-np.mean(np.log(self.y[np.arange(len(t)), t] + 1e-12)))

    def backward(self):
        dx = self.y.copy()
        dx[np.arange(len(self.t)), self.t] -= 1
        return dx / len(self.t)


class TwoLayerNet:
    def __init__(self, n_in, n_hidden, n_out, rng):
        self.layers = [
            Affine(rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)), np.zeros(n_hidden)),
            ReLU(),
            Affine(rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)), np.zeros(n_out)),
        ]
        self.last = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        return self.last.forward(self.predict(x), t)

    def gradient(self, x, t):
        self.loss(x, t)
        dout = self.last.backward()
        for layer in reversed(self.layers):            # backprop = reverse order
            dout = layer.backward(dout)

    def accuracy(self, x, t):
        return float(np.mean(self.predict(x).argmax(axis=1) == t))


# %%
digits = load_digits()
X = digits.data / 16.0                                 # pixels 0..1
X_train, X_test, y_train, y_test = train_test_split(X, digits.target, test_size=0.3,
                                                    random_state=0, stratify=digits.target)
rng = np.random.default_rng(0)
net = TwoLayerNet(64, 50, 10, rng)
affines = [l for l in net.layers if isinstance(l, Affine)]

print(f"before training: test accuracy {net.accuracy(X_test, y_test):.3f} (chance = 0.100)")
batch, lr = 32, 0.1
for epoch in range(1, 31):
    order = rng.permutation(len(X_train))
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        net.gradient(X_train[idx], y_train[idx])
        for a in affines:                              # plain SGD update
            a.W -= lr * a.dW
            a.b -= lr * a.db
    if epoch in (1, 5, 10, 20, 30):
        print(f"epoch {epoch:2}  loss {net.loss(X_train, y_train):.3f}  "
              f"train acc {net.accuracy(X_train, y_train):.3f}  test acc {net.accuracy(X_test, y_test):.3f}")

# %%
pred = net.predict(X_test).argmax(axis=1)
wrong = np.flatnonzero(pred != y_test)
print(f"\n{len(wrong)} of {len(y_test)} test digits misclassified; first few (true -> predicted):",
      [(int(y_test[i]), int(pred[i])) for i in wrong[:6]])
