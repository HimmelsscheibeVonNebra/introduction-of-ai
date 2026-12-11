# A CNN in PyTorch vs a plain network
# Train a small convolutional network (CNN) and a fully connected network
# (MLP) of about the same size on the 8x8 digits. Both do well on digits in
# the usual place. Then move every test digit by ONE pixel: the CNN, which
# uses the same small filters everywhere, copes far better.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)                                   # same random start every run
digits = load_digits()
# PyTorch works on tensors (arrays like NumPy's). Shape: (images, channels, rows, columns).
X = torch.tensor(digits.images / 16.0, dtype=torch.float32).unsqueeze(1)
y = torch.tensor(digits.target)
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=digits.target)
X_train, X_test, y_train, y_test = X[idx_train], X[idx_test], y[idx_train], y[idx_test]
print("training images:", tuple(X_train.shape), " test images:", tuple(X_test.shape))

# %%
# The CNN: two blocks of convolution -> ReLU -> pooling, then one ordinary layer.
cnn = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),     # 16 filters of 3x3
    nn.MaxPool2d(2),                                           # 8x8 -> 4x4
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),    # 32 filters of 16x3x3
    nn.MaxPool2d(2),                                           # 4x4 -> 2x2
    nn.Flatten(), nn.Linear(32 * 2 * 2, 10),                   # 128 numbers -> 10 scores
)
# The MLP: flatten the 64 pixels and use two fully connected layers.
mlp = nn.Sequential(nn.Flatten(), nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 10))

# Follow one image through the CNN and print its shape after every layer.
h = X_train[:1]
print("input", tuple(h.shape))
for layer in cnn:
    h = layer(h)
    print(f"  after {layer.__class__.__name__:9} {tuple(h.shape)}")

for name, model in [("CNN", cnn), ("MLP", mlp)]:
    print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters")


# %%
# Training: show the images in batches of 64, measure the loss, let
# loss.backward() compute every gradient, and let Adam take a step.
def train(model, epochs=40):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        perm = torch.randperm(len(X_train))               # a new shuffled order every epoch
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(X_train[b]), y_train[b])
            loss.backward()
            opt.step()
    return model


# Accuracy: the share of images whose highest score is the right digit.
def accuracy(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


# Move every image dx pixels right and dy pixels down; the empty edge stays blank.
def shift(X, dx, dy):
    out = torch.zeros_like(X)
    H, W = X.shape[2:]
    out[:, :, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        X[:, :, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


# %%
for name, model in [("CNN", cnn), ("MLP", mlp)]:
    train(model)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]            # right, left, down, up
    shifted = [accuracy(model, shift(X_test, dx, dy), y_test) for dx, dy in moves]
    print(f"{name}: test accuracy {accuracy(model, X_test, y_test):.3f}   "
          f"moved by 1 pixel: {np.mean(shifted):.3f} on average")

# %%
# What did the first layer learn? The 3x3 weights of its first 4 filters.
w = cnn[0].weight.detach().numpy()[:4, 0]
for k in range(4):
    print(f"filter {k}:\n{w[k].round(2)}")

# %%
# Try: train both networks on randomly moved copies of the training images
# (data augmentation) and test the moved digits again. Who gains more?
