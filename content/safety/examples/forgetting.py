# Forgetting by accident: catastrophic forgetting and replay
# A network learns task A (digits 0-4), then task B (digits 5-9). Trained on
# B alone, it forgets A almost completely: "catastrophic forgetting". Mixing a
# few stored examples of A into the training on B ("replay") brings much of
# A back.

# %%
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)     # 64 pixel brightnesses per image, 0..1
y = torch.tensor(digits.target)
idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.5, random_state=0, stratify=digits.target)
Xtr, ytr, Xte, yte = X[idx_tr], y[idx_tr], X[idx_te], y[idx_te]


# A small network: 64 pixels in, 128 hidden units, 10 digit scores out.
def make_net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


# Train with Adam on mini-batches of 32 images for a number of epochs.
def train(net, Xs, ys, epochs=60, lr=1e-3, seed=0):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(ys), generator=g).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xs[b]), ys[b]).backward()
            opt.step()
    return net


# Accuracy: the share of images whose highest score is the right digit.
def acc(net, Xs, ys):
    with torch.no_grad():
        return (net(Xs).argmax(1) == ys).float().mean().item()


# %%
# Task A: digits 0-4.  Task B: digits 5-9.
A_tr, B_tr = ytr < 5, ytr >= 5
A_te, B_te = yte < 5, yte >= 5
print(f"task A: {A_tr.sum().item()} training images, task B: {B_tr.sum().item()} training images")

net = train(make_net(), Xtr[A_tr], ytr[A_tr])
print(f"after task A:              A {acc(net, Xte[A_te], yte[A_te]):.3f}")
train(net, Xtr[B_tr], ytr[B_tr], seed=1)
print(f"after task B (no replay):  A {acc(net, Xte[A_te], yte[A_te]):.3f}   B {acc(net, Xte[B_te], yte[B_te]):.3f}")

# %%
# Replay: keep a small share of task A's training images and mix them into
# the training on task B. Each run starts again from a fresh network.
for share in [0.02, 0.05, 0.20]:
    net = train(make_net(), Xtr[A_tr], ytr[A_tr])
    g = torch.Generator().manual_seed(2)
    a_idx = torch.nonzero(A_tr).flatten()
    keep = a_idx[torch.randperm(len(a_idx), generator=g)[: int(share * len(a_idx))]]
    mix = torch.cat([torch.nonzero(B_tr).flatten(), keep])
    train(net, Xtr[mix], ytr[mix], seed=1)
    print(f"after task B, replay {len(keep):3d} old examples ({share:.0%}): "
          f"A {acc(net, Xte[A_te], yte[A_te]):.3f}   B {acc(net, Xte[B_te], yte[B_te]):.3f}")

# %%
# Training on B alone pulls every weight toward B, and nothing holds A in
# place. A few replayed examples of A keep reminding the network of A while
# it learns B. Other remedies: penalise changes to the weights that matter
# for A, or give each task its own small add-on (an adapter).
# Try: replay 50% of task A. Is task A fully back? What does task B lose?
