# A tiny diffusion model, with classifier-free guidance
# Forward process: add a little Gaussian noise to the data, step after step,
# until it is pure noise. Learning: train a network to predict the noise that
# was added. Generation: start from pure noise and remove the predicted noise
# one step at a time (DDPM). The data are 2-D points on two half-moons, so
# every step can be plotted. The model is also told WHICH moon to draw, and
# "guidance" strengthens that instruction -- the same idea that makes a text
# prompt steer an image generator.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import make_moons
from torch import nn

torch.manual_seed(0)
X_np, y_np = make_moons(n_samples=4000, noise=0.05, random_state=0)
X = torch.tensor((X_np - X_np.mean(0)) / X_np.std(0), dtype=torch.float32)
y = torch.tensor(y_np)

T = 100                                              # number of noise steps
betas = torch.linspace(1e-4, 0.2, T)                  # noise added at each step
alphas = 1 - betas
alpha_bar = torch.cumprod(alphas, dim=0)             # how much signal survives to step t
print(f"signal left after t=10: {alpha_bar[9].sqrt():.3f}, t=50: {alpha_bar[49].sqrt():.3f}, t=100: {alpha_bar[-1].sqrt():.3f}")


class Denoiser(nn.Module):
    """Predicts the noise eps from (noisy point, step t, class c). Class 2 = 'no class given'."""

    def __init__(self):
        super().__init__()
        self.t_emb = nn.Embedding(T, 32)
        self.c_emb = nn.Embedding(3, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x, t, c):
        return self.net(torch.cat([x, self.t_emb(t) + self.c_emb(c)], dim=1))


model = Denoiser()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for step in range(1, 4001):
    idx = torch.randint(len(X), (256,))
    x0, c = X[idx], y[idx].clone()
    c[torch.rand(256) < 0.15] = 2                    # sometimes hide the class (for guidance)
    t = torch.randint(T, (256,))
    eps = torch.randn_like(x0)
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * eps   # jump straight to step t
    loss = ((model(xt, t, c) - eps) ** 2).mean()     # "predict the noise"
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (1, 1000, 4000):
        print(f"step {step:4}: noise-prediction loss {loss.item():.3f}")

# %%
@torch.no_grad()
def sample(n, cls, guidance=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)               # start from pure noise
    c = torch.full((n,), cls)
    none = torch.full((n,), 2)
    for t in reversed(range(T)):
        tt = torch.full((n,), t)
        eps = model(x, tt, c)
        if guidance:                                 # classifier-free guidance
            eps = eps + guidance * (eps - model(x, tt, none))
        x = (x - betas[t] / (1 - alpha_bar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn(n, 2, generator=g)
    return x


def on_correct_moon(points, cls):
    """Fraction of generated points whose nearest real point belongs to the requested moon."""
    d = torch.cdist(points, X)
    return (y[d.argmin(1)] == cls).float().mean().item(), d.min(1).values.mean().item()


print("\nasked for moon 0:")
results = {}
for w in [0.0, 1.0, 3.0]:
    pts = sample(1000, 0, guidance=w)
    results[w] = pts
    frac, dist = on_correct_moon(pts, 0)
    print(f"  guidance {w:3.1f}: {frac:.1%} on the requested moon, mean distance to real data {dist:.3f}")

# %%
uncond = sample(1000, 2, seed=1)
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
panels = [("training data", X, y), ("no class given", uncond, None),
          ("moon 0, guidance 0", results[0.0], None), ("moon 0, guidance 3", results[3.0], None)]
for ax, (title, pts, col) in zip(axes, panels):
    if col is None:
        ax.scatter(pts[:, 0], pts[:, 1], s=2, color="#4f46c8")
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=2, c=col, cmap="coolwarm")
    ax.set_title(title); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("diffusion_2d.png", dpi=100)
print("saved diffusion_2d.png")
# notebook-only: plt.show()

# %%
# The network never learned a formula for "moon". It learned, at every noise
# level, which direction leads back towards the data. Guidance pushes the
# prediction further in the direction "with the class" minus "without it":
# with guidance 1, stray points disappear and samples sit closer to real
# data. Too much guidance (3) over-sharpens: a thin arc that overshoots past
# the tips, so the distance to real data grows again. The unconditional
# samples are poor because only 15% of training steps hid the class.
# Try: guidance 10, or T = 20 steps. What breaks first?
