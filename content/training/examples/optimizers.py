# SGD, Momentum, AdaGrad and Adam on the same landscape
# f(x, y) = x^2 / 20 + y^2 is a long, narrow valley: steep across (y), almost
# flat along (x). Plain SGD zig-zags across it; the other optimizers were
# invented to fix exactly that. Same start, same number of steps, each with its
# own hand-picked learning rate. Then: AdamW's weight decay, a learning-rate
# schedule, and why tiny updates can vanish in 16-bit numbers.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np


# The landscape: f is the height at the point p = (x, y); we want the lowest point (0, 0)
def f(p):
    x, y = p
    return x ** 2 / 20 + y ** 2


# The gradient of f: how steeply f rises in the x and in the y direction
def grad(p):
    x, y = p
    return np.array([x / 10.0, 2.0 * y])


# %%
# Three steps of plain SGD by hand: new point = point - learning rate * gradient
p = np.array([-7.0, 2.0])
lr = 0.95
for step in range(1, 4):
    g = grad(p)
    p = p - lr * g
    print(f"step {step}: gradient ({g[0]:.3f}, {g[1]:.3f})  ->  point ({p[0]:.3f}, {p[1]:.3f})   f = {f(p):.3f}")

# %%
# The four optimizers. Each one turns the gradient g into a step in its own way.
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
        self.h = self.h + g * g                        # running sum of squares, per coordinate
        return p - self.lr * g / (np.sqrt(self.h) + 1e-7)


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.m, self.v, self.t = lr, b1, b2, 0, 0, 0

    def step(self, p, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g        # momentum
        self.v = self.b2 * self.v + (1 - self.b2) * g * g    # size of recent gradients
        m_hat = self.m / (1 - self.b1 ** self.t)             # bias correction for the
        v_hat = self.v / (1 - self.b2 ** self.t)             # first few steps
        return p - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


# Run each optimizer for 30 steps from the same start point and record its path
optimizers = {"SGD": SGD(0.95), "Momentum": Momentum(0.1), "AdaGrad": AdaGrad(1.5), "Adam": Adam(0.3)}
paths = {}
for name, opt in optimizers.items():
    p = np.array([-7.0, 2.0])
    path = [p]
    for _ in range(30):
        p = opt.step(p, grad(p))
        path.append(p)
    paths[name] = np.array(path)
    final = paths[name][-1]
    print(f"{name:9} after 30 steps: ({final[0]:6.3f}, {final[1]:6.3f})   f = {f(final):.4f}")

# %%
# Draw the four paths on the contour lines of the valley. The + is the minimum.
xs, ys = np.meshgrid(np.linspace(-8, 8, 200), np.linspace(-3, 3, 200))
fig, axes = plt.subplots(2, 2, figsize=(9, 5.4))
for ax, (name, path) in zip(axes.ravel(), paths.items()):
    ax.contour(xs, ys, xs ** 2 / 20 + ys ** 2, levels=15, cmap="viridis", linewidths=0.6)
    ax.plot(path[:, 0], path[:, 1], "o-", color="#d9480f", markersize=3)
    ax.plot(0, 0, "+", color="black", markersize=12)
    ax.set_title(name)
fig.tight_layout()
fig.savefig("optimizers.png", dpi=100)  # script-only

# %%
# AdamW = Adam + weight decay applied straight to the weights: shrink every weight a
# little (here by 5%), then take the usual Adam step. Test it with a gradient of 0:
# plain Adam leaves the weight alone, AdamW still pulls it towards 0.
w_adam = np.array([1.0])
w_adamw = np.array([1.0])
adam, adamw = Adam(0.1), Adam(0.1)
no_gradient = np.array([0.0])
for step in range(1, 6):
    w_adam = adam.step(w_adam, no_gradient)
    w_adamw = adamw.step(w_adamw * (1 - 0.1 * 0.5), no_gradient)    # shrink by (1 - lr * decay)
    print(f"step {step}: Adam weight {w_adam[0]:.4f}   AdamW weight {w_adamw[0]:.4f}")

# %%
# A learning-rate schedule: warm up for 100 steps, then follow a cosine curve to 0.
def schedule(step, total=1000, warmup=100, peak=0.001):
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * progress))


for s in [0, 50, 100, 325, 550, 775, 1000]:
    print(f"step {s:4}: learning rate {schedule(s):.6f}")

# %%
# Why mixed precision keeps a 32-bit copy of the weights: in 16-bit numbers a
# tiny update can be rounded away completely.
update = 0.0001
print("float32: 1.0 + 0.0001 =", np.float32(1.0) + np.float32(update))
print("float16: 1.0 + 0.0001 =", np.float16(1.0) + np.float16(update))
print("float16 can only step from 1.0 to", np.nextafter(np.float16(1.0), np.float16(2.0)))

# %%
# Try: raise SGD's learning rate from 0.95 to 1.05. What happens, and why?
# (Look at the y direction, where the gradient is 2y.)
# Try: give Adam 100 steps instead of 30. Where does it end?
