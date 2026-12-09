# A scaling law in miniature
# Train next-character models of six different sizes on the same text, with
# the same budget of training steps, and measure their loss on held-out text.
# Plotted against the number of parameters on log-log axes, the losses fall
# along a smooth curve that a power law  L(N) = E + A * N^(-alpha)  fits well.
# This regularity -- seen over many orders of magnitude in real LLMs -- is
# why labs can predict how good a bigger model will be before training it.

# %%
import math
import random

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import curve_fit
from torch import nn

random.seed(0)
torch.manual_seed(0)

# A synthetic language with real structure: a small grammar, agreement and
# word-level regularities, so bigger models have more to learn.
nouns = ["robot", "student", "teacher", "river", "garden", "engine", "library", "farmer", "pilot", "doctor"]
verbs = ["sees", "builds", "cleans", "follows", "paints", "repairs", "visits", "moves"]
adjs = ["small", "quiet", "old", "bright", "busy", "green", "heavy", "clever"]
advs = ["slowly", "carefully", "today", "again", "quickly"]


def sentence():
    def np_():
        return f"the {random.choice(adjs)} {random.choice(nouns)}" if random.random() < 0.6 else f"the {random.choice(nouns)}"
    s = f"{np_()} {random.choice(verbs)} {np_()}"
    if random.random() < 0.5:
        s += f" {random.choice(advs)}"
    if random.random() < 0.3:
        s += f" and {random.choice(verbs)} {np_()}"
    return s + ". "


text = "".join(sentence() for _ in range(40000))
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
split = int(0.9 * len(data))
train, val = data[:split], data[split:]
CTX = 16
print(f"{len(text):,} characters, vocabulary {len(chars)}; context {CTX} characters")


class CharModel(nn.Module):
    """Embed the last CTX characters, flatten, then an MLP of the given width predicts the next one."""

    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(len(chars), 4)
        self.mlp = nn.Sequential(nn.Linear(4 * CTX, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(), nn.Linear(width, len(chars)))

    def forward(self, x):
        return self.mlp(self.emb(x).flatten(1))


def batch(source, n):
    ix = torch.randint(len(source) - CTX - 1, (n,))
    x = torch.stack([source[i:i + CTX] for i in ix])
    return x, source[ix + CTX]


val_x, val_y = batch(val, 20000)

# %%
results = []
for width in [2, 3, 4, 6, 8, 12, 16, 32, 64, 128]:
    torch.manual_seed(1)
    model = CharModel(width)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(1500):
        x, y = batch(train, 256)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        v = nn.functional.cross_entropy(model(val_x), val_y).item()
    results.append((n_params, v))
    print(f"width {width:3}: {n_params:7,} parameters  held-out loss {v:.3f} nats/char")

# %%
N = np.array([r[0] for r in results], dtype=float)
L = np.array([r[1] for r in results])


def power_law(n, E, A, alpha):
    return E + A * n ** (-alpha)


(E, A, alpha), _ = curve_fit(power_law, N, L, p0=[0.3, 100, 1.0], maxfev=20000)
print(f"\nfit on all models: L(N) = {E:.3f} + {A:.1f} * N^(-{alpha:.2f})")
print(f"uniform guessing would be ln({len(chars)}) = {math.log(len(chars)):.3f}")

# Extrapolation test: fit ONLY the six smallest models, then predict the rest.
(E6, A6, a6), _ = curve_fit(power_law, N[:6], L[:6], p0=[0.3, 100, 1.0], maxfev=20000)
print("\nfit on the 6 smallest models only, then predict the larger ones:")
for n, l in zip(N[6:], L[6:]):
    print(f"  {int(n):6,} parameters: predicted {power_law(n, E6, A6, a6):.3f}, actual {l:.3f}")

grid = np.logspace(np.log10(N.min()) - 0.1, np.log10(N.max()) + 0.5, 100)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(N, L, "o", color="#d9480f", label="trained models")
ax.loglog(grid, power_law(grid, E, A, alpha), color="#4f46c8", label=f"fit, alpha = {alpha:.2f}")
ax.axhline(E, color="gray", linestyle="--", linewidth=0.8, label="irreducible loss E")
ax.set_xlabel("parameters N"); ax.set_ylabel("held-out loss (nats/char)")
ax.legend()
fig.tight_layout()
fig.savefig("scaling_law.png", dpi=110)
print("saved scaling_law.png")
# notebook-only: plt.show()

# %%
# The small models improve fast; then the curve flattens towards E, a floor
# no model can beat because the text itself is random (which noun, which
# verb...). The extrapolation test is a warning: fitted only on models that
# had not yet reached the flat part, the law predicts NEGATIVE loss for larger
# models -- impossible. A fit is only as good as the range it was fitted on.
# Real scaling laws vary parameters, data AND compute together; here every
# model got the same 1,500 steps. Try: refit using the 8 smallest models, or
# double the steps for every model. How do E and alpha change?
