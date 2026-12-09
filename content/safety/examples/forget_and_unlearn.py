# Forgetting by accident, forgetting on purpose
# Part 1: a network trained on one task and then on another loses the first
# (catastrophic forgetting); replaying a few old examples prevents it.
# Part 2: a model must "unlearn" some training examples (say a user asked
# for their data to be removed). We compare retraining without them, which
# is exact but costly, with a cheap gradient-ascent shortcut, and use a
# simple membership test to ask: does the model still behave as if it saw
# those examples?

# %%
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
y = torch.tensor(digits.target)
idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.5, random_state=0, stratify=digits.target)
Xtr, ytr, Xte, yte = X[idx_tr], y[idx_tr], X[idx_te], y[idx_te]


def make_net(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


def train(net, Xs, ys, epochs=60, lr=1e-3, seed=0):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for b in torch.randperm(len(ys), generator=g).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xs[b]), ys[b]).backward()
            opt.step()
    return net


def acc(net, Xs, ys):
    with torch.no_grad():
        return (net(Xs).argmax(1) == ys).float().mean().item()


# %% Part 1: catastrophic forgetting
A_tr, B_tr = ytr < 5, ytr >= 5          # task A: digits 0-4, task B: digits 5-9
A_te, B_te = yte < 5, yte >= 5

net = train(make_net(), Xtr[A_tr], ytr[A_tr])
print(f"after task A:              A {acc(net, Xte[A_te], yte[A_te]):.3f}")
train(net, Xtr[B_tr], ytr[B_tr], seed=1)
print(f"after task B (no replay):  A {acc(net, Xte[A_te], yte[A_te]):.3f}   B {acc(net, Xte[B_te], yte[B_te]):.3f}")

for share in [0.02, 0.05, 0.20]:
    net = train(make_net(), Xtr[A_tr], ytr[A_tr])
    g = torch.Generator().manual_seed(2)
    a_idx = torch.nonzero(A_tr).flatten()
    keep = a_idx[torch.randperm(len(a_idx), generator=g)[: int(share * len(a_idx))]]
    mix = torch.cat([torch.nonzero(B_tr).flatten(), keep])
    train(net, Xtr[mix], ytr[mix], seed=1)
    print(f"after task B, replay {len(keep):3d} old examples ({share:.0%}): "
          f"A {acc(net, Xte[A_te], yte[A_te]):.3f}   B {acc(net, Xte[B_te], yte[B_te]):.3f}")

# %% Part 2: unlearning
# Forget set: 40 training images. To make memorisation visible,
# they carry wrong labels (think of them as one user's odd, personal data).
g = torch.Generator().manual_seed(3)
forget = torch.randperm(len(ytr), generator=g)[:40]
ytr_noisy = ytr.clone()
ytr_noisy[forget] = (ytr[forget] + 1 + torch.randint(0, 9, (40,), generator=g)) % 10
retain = torch.ones(len(ytr), dtype=torch.bool)
retain[forget] = False


def losses(net, Xs, ys):
    with torch.no_grad():
        return nn.functional.cross_entropy(net(Xs), ys, reduction="none")


def membership_auc(net):
    """How well does 'low loss' separate forget-set examples (with their stored
    labels) from unseen test examples given random wrong labels? 0.5 = no trace."""
    gw = torch.Generator().manual_seed(4)
    fake = (yte + 1 + torch.randint(0, 9, (len(yte),), generator=gw)) % 10
    l_in, l_out = losses(net, Xtr[forget], ytr_noisy[forget]), losses(net, Xte, fake)
    return (l_in[:, None] < l_out[None, :]).float().mean().item()


def describe(name, net):
    fa = acc(net, Xtr[forget], ytr_noisy[forget])
    print(f"{name:28s} test acc {acc(net, Xte, yte):.3f}   recalls forget-set labels {fa:5.1%}   "
          f"membership AUC {membership_auc(net):.2f}")


print()
original = train(make_net(), Xtr, ytr_noisy, epochs=200)
describe("original (saw forget set)", original)
retrained = train(make_net(), Xtr[retain], ytr_noisy[retain], epochs=200)
describe("retrained without it", retrained)

for steps in [10, 20, 30, 60]:
    net = make_net()
    net.load_state_dict(original.state_dict())
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    for _ in range(steps):           # gradient ASCENT on the forget set
        opt.zero_grad()
        (-nn.functional.cross_entropy(net(Xtr[forget]), ytr_noisy[forget])).backward()
        opt.step()
    describe(f"gradient ascent, {steps} steps", net)

# %%
# Forgetting is easy to cause and hard to control. Replaying a small share of
# old data protects the old task. For unlearning, retraining without the data
# is the reference answer (membership AUC near 0.5, accuracy intact).
# Gradient ascent is much cheaper but has no guarantee: few steps leave clear
# traces, and by the time the membership test can no longer tell, the model
# itself is ruined. "Looks forgotten" is not "provably forgotten".
# Try: in gradient ascent, also take normal steps on a few retain examples
# (a common fix) and see whether test accuracy holds up.
