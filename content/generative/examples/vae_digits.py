# A variational autoencoder (VAE) on handwritten digits
# An encoder squeezes each 8x8 digit into a code of just 2 numbers; a decoder turns the code back into a picture.
# After training we can draw NEW digits by decoding random codes, and walk smoothly from one digit to another.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F

# Fix the random seed so that every run gives exactly the same numbers.
torch.manual_seed(0)

# %%
# Load 1797 small pictures of handwritten digits. Each picture is 8 x 8 = 64
# pixels with brightness 0..16. We divide by 16 so brightness runs from 0 to 1.
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
labels = digits.target   # the true digit of each picture; used only for colouring plots, never for training
print("pictures:", X.shape[0], " numbers per picture:", X.shape[1])

# The "code" of each picture will have only 2 numbers. That is a very tight squeeze.
LATENT = 2

# %%
# Two ideas of the VAE, calculated by hand with small numbers before we use them in code.
# 1) The encoder does not output one code, but a mean and a "log-variance" for each of the 2 code numbers.
mu_demo = torch.tensor([1.0, -0.5])
logvar_demo = torch.tensor([0.0, -1.0])
sigma_demo = torch.exp(0.5 * logvar_demo)     # standard deviation = how wide the cloud of possible codes is
print("sigma =", [round(s, 3) for s in sigma_demo.tolist()])

# 2) The reparameterisation trick: draw the code as mean + sigma * (a standard random number).
#    Here we pick the random numbers ourselves (0.5 and -1.0) so that you can check the result by hand.
eps_demo = torch.tensor([0.5, -1.0])
z_demo = mu_demo + sigma_demo * eps_demo
print("z = mu + sigma * eps =", [round(v, 3) for v in z_demo.tolist()])

# 3) The KL term measures how far this cloud is from a standard bell curve (mean 0, spread 1).
#    Per code number: -0.5 * (1 + logvar - mu^2 - exp(logvar)).
kl_each = -0.5 * (1 + logvar_demo - mu_demo ** 2 - logvar_demo.exp())
print("KL per code number =", [round(k, 3) for k in kl_each.tolist()], " total =", round(kl_each.sum().item(), 3))

# %%
# The VAE as a small neural network, in three parts: encoder, "mu" and "logvar" heads, decoder.
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: 64 pixels -> 128 numbers (a hidden layer).
        self.enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
        # Two heads read the hidden layer: one gives the mean, one gives the log-variance of the code.
        self.mu = nn.Linear(128, LATENT)
        self.logvar = nn.Linear(128, LATENT)
        # Decoder: 2 code numbers -> 128 hidden numbers -> 64 pixels.
        self.dec = nn.Sequential(nn.Linear(LATENT, 128), nn.ReLU(), nn.Linear(128, 64))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        # sigmoid squeezes each output into 0..1, like a pixel brightness
        return torch.sigmoid(self.dec(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        # Reparameterisation trick: the randomness comes from randn_like, outside the learned parts.
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


# %%
# The loss has two parts. Together they are called "minus ELBO"; smaller is better.
def elbo_terms(x, x_hat, mu, logvar):
    # Part 1: how badly did we redraw the picture? (summed over pixels, averaged over pictures)
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / len(x)
    # Part 2: how far are the codes from a standard bell curve? (the KL term from the hand example)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(x)
    return recon, kl


# %%
# Training: show the pictures in shuffled batches of 128, 200 rounds (epochs) over all data.
model = VAE()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for epoch in range(1, 201):
    order = torch.randperm(len(X))                 # a fresh shuffled order each epoch
    for i in range(0, len(X), 128):
        x = X[order[i:i + 128]]                    # slicing: the next 128 pictures
        x_hat, mu, logvar = model(x)
        recon, kl = elbo_terms(x, x_hat, mu, logvar)
        loss = recon + kl                          # = minus ELBO
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch in (1, 10, 50, 200):
        # Measure on all pictures; no_grad means "we are only measuring, not learning".
        with torch.no_grad():
            x_hat, mu, logvar = model(X)
            recon, kl = elbo_terms(X, x_hat, mu, logvar)
        print(f"epoch {epoch:3}: reconstruction {recon.item():6.2f}  KL {kl.item():5.2f}  -ELBO {recon.item() + kl.item():6.2f} (per image)")

# %%
# Where did each kind of digit land in the 2-number code space? Average the codes of each digit.
with torch.no_grad():
    mu, _ = model.encode(X)
mu = mu.numpy()
print("\nmean latent code per digit:")
for d in range(10):
    m = mu[labels == d].mean(axis=0)
    print(f"  {d}: ({m[0]:5.2f}, {m[1]:5.2f})")

# %%
# Generate: decode 16 random codes drawn from the standard bell curve.
# Then walk in a straight line from the average code of "0" to the average code of "7", decoding 8 points on the way.
with torch.no_grad():
    samples = model.decode(torch.randn(16, LATENT)).numpy().reshape(-1, 8, 8)
    a, b = torch.tensor(mu[labels == 0].mean(0)), torch.tensor(mu[labels == 7].mean(0))
    path = torch.stack([a + t * (b - a) for t in np.linspace(0, 1, 8)])
    walk = model.decode(path).numpy().reshape(-1, 8, 8)

# %%
# Draw one picture: the code space (left), new digits (middle), the walk from 0 to 7 (right).
fig = plt.figure(figsize=(11, 4))
gs = fig.add_gridspec(4, 13)
ax = fig.add_subplot(gs[:, 0:4])
sc = ax.scatter(mu[:, 0], mu[:, 1], c=labels, cmap="tab10", s=5)
fig.colorbar(sc, ax=ax, ticks=range(10))
ax.set_title("latent codes (colour = digit)")
for k in range(16):
    ax = fig.add_subplot(gs[k // 4, 5 + k % 4])
    ax.imshow(samples[k], cmap="gray_r")
    ax.axis("off")
    if k == 1:
        ax.set_title("new digits from random z", loc="left", fontsize=9)
for k in range(8):
    ax = fig.add_subplot(gs[k // 2, 10 + k % 2])
    ax.imshow(walk[k], cmap="gray_r")
    ax.axis("off")
    if k == 0:
        ax.set_title("walk 0 -> 7", loc="left", fontsize=9)
fig.savefig("vae_digits.png", dpi=100)  # script-only
print("saved vae_digits.png")
# notebook-only: plt.show()

# %%
# Try: set LATENT = 8 (sharper pictures, but you can no longer plot the code space), or change the loss to
# "loss = recon" (no KL term) and generate again. Without the KL term, where do the new digits come from?
