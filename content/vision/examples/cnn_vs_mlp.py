# A CNN in PyTorch, and why convolution suits images
# From here on we let a framework do the backward pass (Chapter 20 showed what
# it does inside). Train a small CNN and a fully connected network (MLP) of
# similar size on the 8x8 digits, then test both on digits SHIFTED by one
# pixel. The CNN shares the same small filters across every position, so it
# copes with the shift far better.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)   # (N, 1, 8, 8)
y = torch.tensor(digits.target)
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)
X_train, X_test, y_train, y_test = X[idx_train], X[idx_test], y[idx_train], y[idx_test]

cnn = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),     # 16 filters of 3x3
    nn.MaxPool2d(2),                                           # 8x8 -> 4x4
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
    nn.MaxPool2d(2),                                           # 4x4 -> 2x2
    nn.Flatten(), nn.Linear(32 * 2 * 2, 10),
)
mlp = nn.Sequential(nn.Flatten(), nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 10))
for name, model in [("CNN", cnn), ("MLP", mlp)]:
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters")

# %%
def train(model, epochs=40):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        perm = torch.randperm(len(X_train))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(X_train[b]), y_train[b])
            loss.backward()                  # autograd, as in Chapter 20
            opt.step()
    return model


def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def shift(X, dx, dy):
    """Move every image dx pixels right and dy pixels down, filling with blank."""
    out = torch.zeros_like(X)
    H, W = X.shape[2:]
    out[:, :, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        X[:, :, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


for name, model in [("CNN", cnn), ("MLP", mlp)]:
    train(model)
    shifted = [accuracy(model, shift(X_test, dx, dy), y_test) for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
    print(f"{name}: test accuracy {accuracy(model, X_test, y_test):.3f}   "
          f"shifted by 1 pixel: {np.mean(shifted):.3f} on average")

# %%
# What did the first layer learn? Print the 3x3 weights of the first 4 filters.
w = cnn[0].weight.detach().numpy()[:4, 0]
for k in range(4):
    print(f"filter {k}:\n{w[k].round(2)}")

# %%
# Both networks reach similar accuracy on centred digits. Shifting the input
# by a single pixel hurts the MLP far more: every pixel position has its own
# weights, so it must learn each position separately. Convolution shares
# weights across positions (and pooling adds a little tolerance), which is why
# CNNs dominated computer vision from AlexNet (2012) onwards.
