# Overfitting: memorizing instead of learning
# A network with far more weights than examples can memorize 300 handwritten
# digits perfectly. We watch the training loss and the validation loss, and try
# weight decay, dropout and early stopping against overfitting.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# One CPU thread: the numbers come out exactly the same on every run.
torch.set_num_threads(1)

# %%
# Three piles of pictures: 300 to learn from (train), 600 to judge and choose
# with (validation), and the rest kept untouched until the very end (test).
digits = load_digits()
X = digits.data / 16.0                    # 64 pixel values per picture, scaled to 0..1
y = digits.target
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=300, random_state=0, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, train_size=600, random_state=0, stratify=y_rest)
print("pictures in train / validation / test:", len(X_train), len(X_val), len(X_test))

# PyTorch works with tensors (arrays that can compute gradients), so convert once.
def tensors(images, labels):
    return torch.tensor(images, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


train_x, train_y = tensors(X_train, y_train)
val_x, val_y = tensors(X_val, y_val)
test_x, test_y = tensors(X_test, y_test)

# %%
# A network that is much too big for 300 pictures: 64 -> 256 -> 256 -> 10 scores.
# (64*256 + 256) + (256*256 + 256) + (256*10 + 10) = 85,002 numbers to learn.
# nn.Dropout(p) switches off a random fraction p of the units while training.
def make_net(dropout):
    return nn.Sequential(
        nn.Linear(64, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 10),
    )


# Train for a number of epochs and record the losses after every epoch. One epoch
# here is one step on all 300 pictures at once. The recorded losses are measured
# in "eval" mode, which switches dropout off, so they are not disturbed by it.
def fit(weight_decay, dropout, epochs=300):
    torch.manual_seed(0)                                 # the same starting weights every time
    net = make_net(dropout)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        net.train()                                      # training mode: dropout is active
        optimizer.zero_grad()                            # forget the previous gradients
        loss_fn(net(train_x), train_y).backward()        # forward pass, then backpropagation
        optimizer.step()                                 # one AdamW step
        net.eval()                                       # evaluation mode: dropout is off
        with torch.no_grad():                            # no gradients needed for measuring
            train_loss = loss_fn(net(train_x), train_y).item()
            val_out = net(val_x)
            val_loss = loss_fn(val_out, val_y).item()
            val_acc = (val_out.argmax(dim=1) == val_y).float().mean().item()
        history.append((train_loss, val_loss, val_acc))
    return net, np.array(history)


# %%
# Four runs that differ only in the regularization.
settings = {"plain": (0.0, 0.0), "weight decay 3": (3.0, 0.0),
            "dropout 0.5": (0.0, 0.5), "both": (3.0, 0.5)}
runs = {}
for name, (wd, p) in settings.items():
    runs[name] = fit(wd, p)[1]

# Training loss, validation loss and validation accuracy at a few epochs
for name, h in runs.items():
    print(f"\n{name}")
    for epoch in (25, 50, 100, 200, 300):
        train_loss, val_loss, val_acc = h[epoch - 1]
        print(f"  epoch {epoch:3}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  val acc {val_acc:.3f}")

# %%
# Early stopping: the best moment is the epoch with the lowest validation loss.
print()
for name, h in runs.items():
    best = int(h[:, 1].argmin()) + 1
    print(f"{name:15} lowest val loss {h[:, 1].min():.3f} at epoch {best:3};  at epoch 300 it is {h[-1, 1]:.3f}")

# Stop the plain network at its best epoch and measure on the untouched test pictures.
best_plain = int(runs["plain"][:, 1].argmin()) + 1
for label, epochs in [("plain, trained to epoch 300", 300), (f"plain, stopped at epoch {best_plain}", best_plain)]:
    net, _ = fit(0.0, 0.0, epochs)
    net.eval()
    with torch.no_grad():
        test_acc = (net(test_x).argmax(dim=1) == test_y).float().mean().item()
    print(f"{label:30} test accuracy {test_acc:.3f}")

# %%
# Picture: the learning curves. Left: the plain network. Its training loss keeps
# falling towards 0, but the validation loss turns upward after the best epoch.
# Right: the validation loss of all four runs.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs_axis = np.arange(1, 301)
h = runs["plain"]
axes[0].plot(epochs_axis, h[:, 0], label="train loss", lw=2)
axes[0].plot(epochs_axis, h[:, 1], label="validation loss", lw=2)
axes[0].axvline(best_plain, color="gray", ls="--")
axes[0].annotate(f"early stopping:\nepoch {best_plain}", (best_plain, 0.6), xytext=(best_plain + 15, 0.6))
axes[0].set_title("Plain network: memorizing the training set")
for name, h in runs.items():
    axes[1].plot(epochs_axis, h[:, 1], label=name, lw=2)
axes[1].set_title("Validation loss with and without regularization")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
axes[1].set_ylim(0.15, 0.6)               # zoom in on the interesting part
fig.tight_layout()
fig.savefig("overfitting.png", dpi=100)  # script-only

# %%
# Try: change dropout from 0.5 to 0.8 or weight decay from 3 to 10. Which curve moves?
# Try: train on 100 pictures instead of 300 (train_size=100). Does the gap grow?
