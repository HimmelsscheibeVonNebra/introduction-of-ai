# Saliency maps for a small CNN -- and a sanity check
# Which pixels made the network say "3"? Three classic ways to colour them:
#   gradient           how much the score changes when a pixel changes a little
#   gradient x input   the gradient multiplied by the pixel's own brightness
#   occlusion          how much the score drops when a 2x2 patch is blacked out
# Then the sanity check of Adebayo et al. (2018): repeat everything with a
# network whose weights are random. If a map barely changes, it was showing
# the INPUT, not what the model learned.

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
digits = load_digits()                                   # 1,797 handwritten digits, 8x8 pixels
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)   # brightness 0..1, shape (N, 1, 8, 8)
y = torch.tensor(digits.target)
tr, te = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)


# A small CNN: two convolution layers, then one layer that picks one of 10 digits.
def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 2 * 2, 10),
    )


# Train it for 40 passes over the training images, 64 images at a time.
cnn = make_cnn()
opt = torch.optim.Adam(cnn.parameters(), lr=3e-3)
for epoch in range(40):
    perm = torch.randperm(len(tr))
    for i in range(0, len(perm), 64):
        b = torch.tensor(tr)[perm[i:i + 64]]
        loss = nn.functional.cross_entropy(cnn(X[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    acc = (cnn(X[te]).argmax(1) == y[te]).float().mean().item()
print(f"test accuracy {acc:.3f}")

# %%
# Three ways to make a map. Each returns an 8x8 array: one number per pixel.
def gradient(model, x, cls):
    x = x.clone().requires_grad_(True)       # ask PyTorch to track how the score depends on x
    model(x)[0, cls].backward()              # compute d(score of class cls) / d(each pixel)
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
                z[0, 0, i:i + size, j:j + size] = 0                    # black out one patch
                heat[i:i + size, j:j + size] = base - model(z)[0, cls].item()
    return heat


METHODS = {"gradient": gradient, "gradient x input": grad_times_input, "occlusion": occlusion}
idx = int(te[(y[te] == 3).nonzero()[0, 0]])            # the first test image of a 3
x = X[idx:idx + 1]
with torch.no_grad():
    probs = torch.softmax(cnn(x), dim=1)[0]
print(f"the trained network says '3' with probability {probs[3].item():.3f}")
maps = {name: f(cnn, x, 3) for name, f in METHODS.items()}

# %%
# The sanity check: the same network design with random weights. It knows
# nothing about digits, so an honest explanation of it should look different.
torch.manual_seed(1)
random_cnn = make_cnn()
random_maps = {name: f(random_cnn, x, 3) for name, f in METHODS.items()}


# Rank correlation: turn each map into ranks (1st brightest pixel, 2nd, ...)
# and measure how similar the two rankings are: +1 identical, 0 unrelated.
def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a.ravel())), np.argsort(np.argsort(b.ravel()))
    return float(np.corrcoef(ra, rb)[0, 1])


print("rank correlation between the map of the TRAINED and of a RANDOM network")
print("(high = the map does not depend on what the model learned):")
for name in METHODS:
    print(f"  {name:17} {rank_corr(np.abs(maps[name]), np.abs(random_maps[name])):+.2f}")
print(f"  {'the input itself':17} {rank_corr(np.abs(maps['gradient x input']), x[0, 0].numpy()):+.2f}"
      "  (gradient x input vs. the raw pixels)")

# %%
# Draw the input and the six maps: top row trained network, bottom row random one.
fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
axes[0, 0].imshow(x[0, 0], cmap="gray_r")
axes[0, 0].set_title("input (a 3)")
axes[1, 0].axis("off")
axes[1, 0].text(0.1, 0.5, "random\nweights", fontsize=12)
for k, name in enumerate(METHODS, start=1):
    axes[0, k].imshow(np.abs(maps[name]), cmap="hot")
    axes[0, k].set_title(name)
    axes[1, k].imshow(np.abs(random_maps[name]), cmap="hot")
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig("saliency.png", dpi=100)  # script-only
print("saved saliency.png")  # script-only
# notebook-only: plt.show()

# %%
# A map that looks just as plausible for a trained and an untrained network
# is a picture of the input, not an explanation of the model. Gradient x input
# fails badly here: multiplying by the pixels makes it look like the digit
# whatever the gradient says. Occlusion also scores high, partly for a dull
# reason: a blank patch changes nothing in either network, so both maps share
# many zeros. The plain gradient depends most on what the model learned.
# Try: run occlusion with size=1 and size=4, and compare the maps only on
# the pixels where the digit is drawn. Which map would you show to a user?
