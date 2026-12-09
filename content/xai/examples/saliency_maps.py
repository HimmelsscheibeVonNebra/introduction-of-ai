# Saliency maps for a small CNN -- and a sanity check
# Which pixels made the network say "3"? Three classic answers:
#   gradient        |d score / d pixel|
#   gradient x input  the gradient weighted by the pixel's own value
#   occlusion       how much the score drops when a 2x2 patch is blanked
# Then the sanity check of Adebayo et al. (2018): randomise the network's
# weights. If a map barely changes, it was showing the INPUT, not the model.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(digits.target)
tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 2 * 2, 10),
    )


cnn = make_cnn()
opt = torch.optim.Adam(cnn.parameters(), lr=3e-3)
for epoch in range(40):
    perm = torch.randperm(len(tr))
    for i in range(0, len(perm), 64):
        b = torch.tensor(tr)[perm[i:i + 64]]
        loss = nn.functional.cross_entropy(cnn(X[b]), y[b])
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    acc = (cnn(X[te]).argmax(1) == y[te]).float().mean().item()
print(f"test accuracy {acc:.3f}")

# %%
def gradient(model, x, cls):
    x = x.clone().requires_grad_(True)
    model(x)[0, cls].backward()
    return x.grad[0, 0].abs().numpy()


def grad_times_input(model, x, cls):
    x = x.clone().requires_grad_(True)
    model(x)[0, cls].backward()
    return (x.grad * x)[0, 0].detach().numpy()


def occlusion(model, x, cls, size=2):
    with torch.no_grad():
        base = model(x)[0, cls].item()
        heat = np.zeros((8, 8))
        for i in range(0, 8, size):
            for j in range(0, 8, size):
                z = x.clone()
                z[0, 0, i:i + size, j:j + size] = 0
                heat[i:i + size, j:j + size] = base - model(z)[0, cls].item()
    return heat


METHODS = {"gradient": gradient, "gradient x input": grad_times_input, "occlusion": occlusion}
idx = int(te[(y[te] == 3).nonzero()[0, 0]])            # a test image of a 3
x = X[idx:idx + 1]
maps = {name: f(cnn, x, 3) for name, f in METHODS.items()}

# %%
# Sanity check: same architecture, random weights (the model knows nothing).
torch.manual_seed(1)
random_cnn = make_cnn()
random_maps = {name: f(random_cnn, x, 3) for name, f in METHODS.items()}


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a.ravel())), np.argsort(np.argsort(b.ravel()))
    return float(np.corrcoef(ra, rb)[0, 1])


print("\nrank correlation between the map of the TRAINED and of a RANDOM network")
print("(high = the map does not depend on what the model learned):")
for name in METHODS:
    print(f"  {name:17} {rank_corr(np.abs(maps[name]), np.abs(random_maps[name])):+.2f}")
print(f"  {'the input itself':17} {rank_corr(np.abs(maps['gradient x input']), x[0, 0].numpy()):+.2f}"
      "  (gradient x input vs. the raw pixels)")

# %%
fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
axes[0, 0].imshow(x[0, 0], cmap="gray_r"); axes[0, 0].set_title("input (a 3)")
axes[1, 0].axis("off"); axes[1, 0].text(0.1, 0.5, "random\nweights", fontsize=12)
for k, name in enumerate(METHODS, start=1):
    axes[0, k].imshow(np.abs(maps[name]), cmap="hot"); axes[0, k].set_title(name)
    axes[1, k].imshow(np.abs(random_maps[name]), cmap="hot")
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig("saliency.png", dpi=100)
print("saved saliency.png")
# notebook-only: plt.show()

# %%
# A map that looks equally plausible for a trained and an untrained network
# is an edge detector for the input, not an explanation of the model.
# Gradient x input fails the check badly here: multiplying by the input makes
# it look like the digit whatever the gradient says (it correlates 0.95 with
# the raw pixels). Occlusion also scores high, partly for a dull reason: a
# blank patch changes nothing in either network, so both maps share many
# zeros. The plain gradient depends most on what the model learned.
# Try: occlusion with size=1 and size=4, and compare only the pixels where the
# digit is drawn. Which map would you show to a user?
