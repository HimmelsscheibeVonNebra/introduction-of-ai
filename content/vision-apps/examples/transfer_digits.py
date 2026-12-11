# Transfer learning on digits: learn 0-4 with moved pictures, reuse it for 5-9
# Step 1: train a small CNN on plenty of pictures of the digits 0-4. The pictures are
# randomly moved by up to one pixel, so the filters learn to cope with that.
# Step 2: now we must recognise 5-9, but we have only a few labelled pictures of
# each, and all of them are neatly centred. We compare four plans: new filters
# trained from scratch, random filters that are never trained (a control), the old
# filters kept frozen with a new last layer, and the old filters gently fine-tuned.
# We test on centred pictures and on pictures that are off-centre, averaged over
# several random choices of the few labelled pictures.

# %%
import copy

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

digits = load_digits()
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)   # (images, 1, 8, 8)
y = torch.tensor(digits.target)
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)

# The old task uses the digits 0-4. The new task uses 5-9, which we will rename
# 0-4 so that a 5-way output layer fits both.
old_train = [i for i in idx_train if y[i] < 5]
old_test = [i for i in idx_test if y[i] < 5]
new_pool = [i for i in idx_train if y[i] >= 5]       # we may label only a few of these
new_test = [i for i in idx_test if y[i] >= 5]
print(f"old task (0-4): {len(old_train)} training pictures")
print(f"new task (5-9): we will label only a few of {len(new_pool)}; {len(new_test)} pictures to test")


# %%
# Move every picture dx pixels right and dy pixels down; the empty edge stays blank.
def shift(images, dx, dy):
    out = torch.zeros_like(images)
    H, W = images.shape[2:]
    out[:, :, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        images[:, :, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


# Give every picture its own random move of -1, 0 or +1 pixel in each direction.
def random_shift(images):
    out = torch.empty_like(images)
    dx = torch.randint(-1, 2, (len(images),))
    dy = torch.randint(-1, 2, (len(images),))
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            chosen = (dx == sx) & (dy == sy)           # True for the pictures that get this move
            if chosen.any():
                out[chosen] = shift(images[chosen], sx, sy)
    return out


# The "feature" part: convolution layers that turn a picture into 128 numbers.
def make_features():
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
    )


# Train only the given parameters with Adam. If moved=True, each batch is randomly
# moved first (data augmentation).
def train(model, params, Xs, ys, steps, lr, moved=False):
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(steps):
        b = torch.randint(0, len(Xs), (min(64, len(Xs)),))   # a random batch
        batch = random_shift(Xs[b]) if moved else Xs[b]
        opt.zero_grad()
        loss_fn(model(batch), ys[b]).backward()
        opt.step()


# Accuracy: the share of pictures whose highest score is the right answer.
def accuracy(model, Xs, ys):
    with torch.no_grad():
        return (model(Xs).argmax(1) == ys).float().mean().item()


# %%
# Step 1: learn the old task (digits 0-4) from 630 pictures, moved at random.
torch.manual_seed(0)
features = make_features()
old_model = nn.Sequential(features, nn.Linear(128, 5))
train(old_model, old_model.parameters(), X[old_train], y[old_train], steps=800, lr=3e-3, moved=True)
print(f"old task, test accuracy: {accuracy(old_model, X[old_test], y[old_test]):.3f}")

# %%
# Step 2: four plans for the new task. Each one gets a new last layer.
def new_model(plan):
    if plan in ("from scratch", "random filters, frozen"):
        feats = make_features()                       # fresh random filters
    else:
        feats = copy.deepcopy(features)               # the filters learned on 0-4
    model = nn.Sequential(feats, nn.Linear(128, 5))   # always a new last layer
    if plan in ("random filters, frozen", "pretrained, frozen"):
        for p in feats.parameters():
            p.requires_grad = False                   # freeze: these numbers will not change
    return model


plans = ["from scratch", "random filters, frozen", "pretrained, frozen", "pretrained, fine-tuned"]
lrs = {"from scratch": 3e-3, "random filters, frozen": 3e-3, "pretrained, frozen": 3e-3, "pretrained, fine-tuned": 1e-3}
for plan in plans:
    m = new_model(plan)
    trained = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{plan:>24}: trains {trained:,} of {sum(p.numel() for p in m.parameters()):,} numbers")

# %%
# The two test sets for the new task: centred pictures, and the same pictures moved at random.
Xn_centred, yn = X[new_test], y[new_test] - 5
torch.manual_seed(123)
Xn_moved = random_shift(Xn_centred)

ks = [1, 2, 5, 10]                                    # labelled pictures per digit
draws = 6                                             # random choices of the labelled pictures
rng = np.random.default_rng(0)
results = {test: {plan: [] for plan in plans} for test in ("centred", "off-centre")}
for k in ks:
    scores = {test: {plan: [] for plan in plans} for test in results}
    for draw in range(draws):
        # pick k random labelled pictures of each of the digits 5-9 (a list comprehension)
        pick = [i for d in range(5, 10) for i in rng.choice([j for j in new_pool if y[j] == d], k, replace=False)]
        for plan in plans:
            torch.manual_seed(draw)                   # same random start for every plan
            model = new_model(plan)
            trainable = [p for p in model.parameters() if p.requires_grad]
            train(model, trainable, X[pick], y[pick] - 5, steps=150, lr=lrs[plan])
            scores["centred"][plan].append(accuracy(model, Xn_centred, yn))
            scores["off-centre"][plan].append(accuracy(model, Xn_moved, yn))
    for test in results:
        for plan in plans:
            results[test][plan].append(float(np.mean(scores[test][plan])))

for test in results:
    print(f"\nnew task (5-9), {test} test pictures, accuracy averaged over {draws} random picks")
    print(f"{'pictures per digit':>18} " + " ".join(f"{p:>22}" for p in plans))
    for row, k in enumerate(ks):
        print(f"{k:>18} " + " ".join(f"{results[test][p][row]:22.3f}" for p in plans))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, test in zip(axes, results):
    for plan, style in zip(plans, ["o-", "x:", "s-", "^-"]):
        ax.plot(ks, results[test][plan], style, label=plan)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("labelled pictures per digit (5-9)")
    ax.set_title(f"{test} test pictures")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("test accuracy")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig("transfer.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Try: set `moved=False` in the Step 1 training line, so the old task never saw moved
# pictures. Does the advantage on off-centre pictures shrink? Or change `ks` to [20, 40].
