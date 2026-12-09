# A variational autoencoder (VAE) on handwritten digits
# An encoder squeezes each 8x8 digit into a 2-number latent code z; a decoder
# turns z back into an image. Training maximises the ELBO: reconstruct well
# (likelihood term) while keeping the codes close to a standard normal
# distribution (KL term). Afterwards we can DRAW NEW DIGITS by decoding
# random z, and walk smoothly from one digit to another in latent space.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)     # (1797, 64), pixels in 0..1
labels = digits.target
LATENT = 2


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
        self.mu = nn.Linear(128, LATENT)
        self.logvar = nn.Linear(128, LATENT)
        self.dec = nn.Sequential(nn.Linear(LATENT, 128), nn.ReLU(), nn.Linear(128, 64))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return torch.sigmoid(self.dec(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # reparameterisation trick
        return self.decode(z), mu, logvar


def elbo_terms(x, x_hat, mu, logvar):
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / len(x)          # -log p(x|z)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(x)         # KL(q(z|x) || N(0, I))
    return recon, kl


model = VAE()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for epoch in range(1, 201):
    perm = torch.randperm(len(X))
    for i in range(0, len(X), 128):
        x = X[perm[i:i + 128]]
        x_hat, mu, logvar = model(x)
        recon, kl = elbo_terms(x, x_hat, mu, logvar)
        loss = recon + kl                                    # = -ELBO
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (1, 10, 50, 200):
        with torch.no_grad():
            x_hat, mu, logvar = model(X)
            recon, kl = elbo_terms(X, x_hat, mu, logvar)
        print(f"epoch {epoch:3}: reconstruction {recon.item():6.2f}  KL {kl.item():5.2f}  -ELBO {recon.item() + kl.item():6.2f} (per image)")

# %%
# Where did each digit class land in the 2-D latent space?
with torch.no_grad():
    mu, _ = model.encode(X)
mu = mu.numpy()
print("\nmean latent code per digit:")
for d in range(10):
    m = mu[labels == d].mean(axis=0)
    print(f"  {d}: ({m[0]:5.2f}, {m[1]:5.2f})")

# %%
# Generate: decode random z from the prior N(0, I), and interpolate 0 -> 1 -> ... in z.
with torch.no_grad():
    samples = model.decode(torch.randn(16, LATENT)).numpy().reshape(-1, 8, 8)
    a, b = torch.tensor(mu[labels == 0].mean(0)), torch.tensor(mu[labels == 7].mean(0))
    path = torch.stack([a + t * (b - a) for t in np.linspace(0, 1, 8)])
    walk = model.decode(path).numpy().reshape(-1, 8, 8)

fig = plt.figure(figsize=(11, 4))
gs = fig.add_gridspec(4, 13)
ax = fig.add_subplot(gs[:, 0:4])
sc = ax.scatter(mu[:, 0], mu[:, 1], c=labels, cmap="tab10", s=5)
fig.colorbar(sc, ax=ax, ticks=range(10)); ax.set_title("latent codes (colour = digit)")
for k in range(16):                                   # 4x4 grid of new samples
    ax = fig.add_subplot(gs[k // 4, 5 + k % 4])
    ax.imshow(samples[k], cmap="gray_r"); ax.axis("off")
    if k == 1:
        ax.set_title("new digits from random z", loc="left", fontsize=9)
for k in range(8):                                    # 2 columns x 4 rows: the walk
    ax = fig.add_subplot(gs[k // 2, 10 + k % 2])
    ax.imshow(walk[k], cmap="gray_r"); ax.axis("off")
    if k == 0:
        ax.set_title("walk 0 -> 7", loc="left", fontsize=9)
fig.savefig("vae_digits.png", dpi=100)
print("saved vae_digits.png")
# notebook-only: plt.show()

# %%
# A 2-number code is very tight, so samples are blurry -- but they are NEW
# images, not copies. The KL term is what makes random z decode to sensible
# digits: without it, codes could sit anywhere and gaps between them would
# decode to noise. Try: LATENT = 8 (sharper reconstructions, but you can no
# longer plot the space), or remove the KL term and sample again.
