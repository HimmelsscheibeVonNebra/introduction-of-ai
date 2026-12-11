# Data augmentation and hyperparameter search
# Part 1: make extra training pictures by shifting the digits, look at them, and
# check honestly whether they help. Part 2: choose the learning rate and the weight
# decay with a validation set, comparing a grid with a random search.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import shift
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)   # one CPU thread: the same numbers on every run

# The same three piles as in the overfitting example: 300 train, 600 validation, the rest test
digits = load_digits()
X = digits.data / 16.0
y = digits.target
X_train, X_rest, y_train, y_rest = train_test_split(X, y, train_size=300, random_state=0, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, train_size=600, random_state=0, stratify=y_rest)

# %%
# Augmentation: move every picture one pixel up, down, left and right. The label
# (which digit it is) does not change, so we get 5 times as many training pictures.
def augment(images, labels):
    pictures = images.reshape(-1, 8, 8)               # back to 8 x 8 pictures
    all_images, all_labels = [pictures], [labels]
    for move in [(0, 1), (0, -1), (1, 0), (-1, 0)]:   # (rows, columns) to move
        moved = np.stack([shift(p, move, order=0, mode="constant") for p in pictures])
        all_images.append(moved)
        all_labels.append(labels)
    return np.concatenate(all_images).reshape(-1, 64), np.concatenate(all_labels)


X_aug, y_aug = augment(X_train, y_train)
print("training pictures before / after augmentation:", len(X_train), len(X_aug))

# Look at one digit and its four shifted copies
fig, axes = plt.subplots(1, 5, figsize=(9, 2))
titles = ["original", "right", "left", "down", "up"]
for k, ax in enumerate(axes):
    ax.imshow(X_aug[k * len(X_train)].reshape(8, 8), cmap="gray_r")   # picture 0 of each block
    ax.set_title(titles[k])
    ax.axis("off")
fig.tight_layout()
fig.savefig("augmentation.png", dpi=100)  # script-only

# %%
# A small network and a function that trains it and returns the validation accuracy.
def train_and_score(images, labels, lr, weight_decay, epochs=150, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.tensor(images, dtype=torch.float32)
    t = torch.tensor(labels, dtype=torch.long)
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss_fn(net(x), t).backward()
        optimizer.step()
    with torch.no_grad():
        predictions = net(torch.tensor(X_val, dtype=torch.float32)).argmax(dim=1)
    return (predictions == torch.tensor(y_val)).float().mean().item()


# Does the augmentation help here? Same network, same settings, three random seeds.
for seed in range(3):
    plain = train_and_score(X_train, y_train, 1e-3, 0.0, seed=seed)
    augmented = train_and_score(X_aug, y_aug, 1e-3, 0.0, seed=seed)
    print(f"seed {seed}: validation accuracy plain {plain:.3f}   with shifted copies {augmented:.3f}")

# %%
# Hyperparameter search. We try 9 combinations of learning rate and weight decay
# and judge each one on the validation set (never on the test set).
# Grid search: 3 values of each, 3 x 3 = 9 combinations.
grid = [(lr, wd) for lr in (1e-4, 1e-3, 1e-2) for wd in (0.01, 0.1, 1.0)]

# Random search: 9 combinations, each number drawn at random on a LOG scale.
# 10 ** uniform(-4, -1) is a number between 0.0001 and 0.1, equally likely at
# every power of ten.
rng = np.random.default_rng(0)
random_trials = [(10 ** rng.uniform(-4, -1), 10 ** rng.uniform(-2, 1)) for _ in range(9)]

for name, trials in [("grid", grid), ("random", random_trials)]:
    print(f"\n{name} search")
    results = []
    for lr, wd in trials:
        acc = train_and_score(X_train, y_train, lr, wd, epochs=100)
        results.append((acc, lr, wd))
        print(f"  learning rate {lr:.5f}  weight decay {wd:.3f}  validation accuracy {acc:.3f}")
    best = max(results)
    print(f"  best: learning rate {best[1]:.5f}, weight decay {best[2]:.3f} -> {best[0]:.3f}")
    print(f"  different learning rates tried: {len(set(r[1] for r in results))}")

# %%
# Try: add 4 more shifted copies (diagonal moves) to the augmentation. Does it change the result?
# Try: search 20 random combinations instead of 9. How often does the best value change?
