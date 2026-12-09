# SGD, Momentum, AdaGrad and Adam on the same landscape
# f(x, y) = x^2 / 20 + y^2 is a long, narrow valley: steep across, almost flat
# along. Plain SGD zig-zags across it; the other optimisers were invented to
# fix exactly that. Same start, same number of steps, each with its own
# hand-picked learning rate.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np


def grad(p):
    x, y = p
    return np.array([x / 10.0, 2.0 * y])


class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, p, g):
        return p - self.lr * g


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, 0

    def step(self, p, g):
        self.v = self.beta * self.v - self.lr * g      # velocity remembers past gradients
        return p + self.v


class AdaGrad:
    def __init__(self, lr):
        self.lr, self.h = lr, 0

    def step(self, p, g):
        self.h = self.h + g * g                        # per-parameter sum of squares
        return p - self.lr * g / (np.sqrt(self.h) + 1e-7)


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.m, self.v, self.t = lr, b1, b2, 0, 0, 0

    def step(self, p, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g        # momentum
        self.v = self.b2 * self.v + (1 - self.b2) * g * g    # adaptive scale
        m_hat = self.m / (1 - self.b1 ** self.t)             # bias correction
        v_hat = self.v / (1 - self.b2 ** self.t)
        return p - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


optimisers = {"SGD": SGD(0.95), "Momentum": Momentum(0.1), "AdaGrad": AdaGrad(1.5), "Adam": Adam(0.3)}
paths = {}
for name, opt in optimisers.items():
    p = np.array([-7.0, 2.0])
    path = [p]
    for _ in range(30):
        p = opt.step(p, grad(p))
        path.append(p)
    paths[name] = np.array(path)
    final = paths[name][-1]
    print(f"{name:9} after 30 steps: ({final[0]:6.3f}, {final[1]:6.3f})   f = {final[0]**2 / 20 + final[1]**2:.4f}")

# %%
xs, ys = np.meshgrid(np.linspace(-8, 8, 200), np.linspace(-3, 3, 200))
fig, axes = plt.subplots(2, 2, figsize=(9, 5.4))
for ax, (name, path) in zip(axes.ravel(), paths.items()):
    ax.contour(xs, ys, xs ** 2 / 20 + ys ** 2, levels=15, cmap="viridis", linewidths=0.6)
    ax.plot(path[:, 0], path[:, 1], "o-", color="#d9480f", markersize=3)
    ax.plot(0, 0, "+", color="black", markersize=12)
    ax.set_title(name)
fig.tight_layout()
fig.savefig("optimizers.png", dpi=100)
print("saved optimizers.png")
# notebook-only: plt.show()

# %%
# SGD's step must be small enough not to explode in the steep y direction, so
# it crawls along x. Momentum builds up speed along the valley floor. AdaGrad
# and Adam scale each coordinate by its own gradient history, so the steep and
# the flat direction get different effective step sizes. AdamW (used to train
# most transformers) is Adam with weight decay applied separately.
