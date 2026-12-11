# A tiny diffusion model, with classifier-free guidance
# Forward process: add a little noise to the data, step after step, until only noise is left.
# Learning: train a network to predict the noise that was added. Generation: start from pure noise and remove the
# predicted noise one step at a time. The data are 2-D points on two half-moons, and the network is also told WHICH moon.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import make_moons
from torch import nn

# Fix the random seed so that every run gives exactly the same numbers.
torch.manual_seed(0)

# %%
# The training data: 4000 points on two half-moons, labelled 0 (one moon) or 1 (the other).
# We shift and rescale the points so that they are centred at 0 with spread about 1, which suits noise of spread 1.
X_np, y_np = make_moons(n_samples=4000, noise=0.05, random_state=0)
X = torch.tensor((X_np - X_np.mean(0)) / X_np.std(0), dtype=torch.float32)
y = torch.tensor(y_np)
print("points:", X.shape[0], " numbers per point:", X.shape[1])

# %%
# The noise schedule: 100 steps; beta is the amount of noise added at each step.
# alpha_bar[t] is the product of (1 - beta) up to step t: how much of the original signal is still left.
T = 100
betas = torch.linspace(1e-4, 0.2, T)
alphas = 1 - betas
alpha_bar = torch.cumprod(alphas, dim=0)
print(f"signal left after t=10: {alpha_bar[9].sqrt():.3f}, t=50: {alpha_bar[49].sqrt():.3f}, t=100: {alpha_bar[-1].sqrt():.3f}")


# %%
# The denoiser is a small neural network. It receives a noisy point, the step number t, and the moon label c,
# and it answers with its guess of the noise that was added. Label 2 means "no label given".
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        # An embedding is a learnable list of numbers for each step number (or label): its "name tag" for the network.
        self.t_emb = nn.Embedding(T, 32)
        self.c_emb = nn.Embedding(3, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x, t, c):
        # Glue the point (2 numbers) and the name tags (32 numbers) side by side, then run the network.
        return self.net(torch.cat([x, self.t_emb(t) + self.c_emb(c)], dim=1))


# %%
# Training. Each round: take 256 real points, hide the label 15% of the time (needed for guidance later),
# pick a random step t for each point, jump straight to step t with the one-jump formula, and ask the network
# to guess the noise. The loss is the average squared difference between its guess and the true noise.
model = Denoiser()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for step in range(1, 4001):
    idx = torch.randint(len(X), (256,))
    x0, c = X[idx], y[idx].clone()
    c[torch.rand(256) < 0.15] = 2                    # for about 15% of the points, replace the label by "none"
    t = torch.randint(T, (256,))
    eps = torch.randn_like(x0)                       # the true noise
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * eps
    loss = ((model(xt, t, c) - eps) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 1000, 4000):
        print(f"step {step:4}: noise-prediction loss {loss.item():.3f}")


# %%
# Generating: start from pure noise and walk backwards from step 100 to step 1. At each step the network guesses the
# noise, we subtract a little of it, and (except at the last step) add a little fresh randomness.
# Guidance: ask the network twice, with the label and without, and push the guess further in the direction "with minus without".
@torch.no_grad()
def sample(n, cls, guidance=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)               # start from pure noise
    c = torch.full((n,), cls)
    none = torch.full((n,), 2)
    for t in reversed(range(T)):
        tt = torch.full((n,), t)
        eps = model(x, tt, c)
        if guidance:
            eps = eps + guidance * (eps - model(x, tt, none))
        x = (x - betas[t] / (1 - alpha_bar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn(n, 2, generator=g)
    return x


# A score card: what fraction of the generated points have their nearest real point on the requested moon,
# and how far (on average) is each generated point from the nearest real point?
def on_correct_moon(points, cls):
    d = torch.cdist(points, X)
    return (y[d.argmin(1)] == cls).float().mean().item(), d.min(1).values.mean().item()


# %%
# Ask for moon 0 with three guidance strengths and score the results.
print("\nasked for moon 0:")
results = {}
for w in [0.0, 1.0, 3.0]:
    pts = sample(1000, 0, guidance=w)
    results[w] = pts
    frac, dist = on_correct_moon(pts, 0)
    print(f"  guidance {w:3.1f}: {frac:.1%} on the requested moon, mean distance to real data {dist:.3f}")

# %%
# Draw: the training data, samples with no label, and samples of moon 0 with guidance 0 and 3.
uncond = sample(1000, 2, seed=1)
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
panels = [("training data", X, y), ("no class given", uncond, None),
          ("moon 0, guidance 0", results[0.0], None), ("moon 0, guidance 3", results[3.0], None)]
for ax, (title, pts, col) in zip(axes, panels):
    if col is None:
        ax.scatter(pts[:, 0], pts[:, 1], s=2, color="#4f46c8")
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=2, c=col, cmap="coolwarm")
    ax.set_title(title)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("diffusion_2d.png", dpi=100)  # script-only
print("saved diffusion_2d.png")
# notebook-only: plt.show()

# %%
# The network never learned a formula for "moon". At every noise level it learned which direction leads back towards the data.
# A little guidance removes stray points; too much (3) over-sharpens into a thin arc that overshoots the tips.
# Try: guidance 10, or T = 20 steps (change betas to linspace(1e-4, 0.5, T)). What breaks first?
