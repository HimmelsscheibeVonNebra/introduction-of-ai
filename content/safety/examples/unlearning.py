# Forgetting on purpose: unlearning and a membership test
# Someone asks for their data to be removed from a trained model. The exact
# answer is to train again without it, which costs a lot for a big model. A
# cheap shortcut is "gradient ascent": push the model to do WORSE on those
# examples. A membership test then asks: does the model still behave as if it
# had seen them?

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


# The same small network and training loop as in forgetting.py.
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


# %%
# The forget set: 40 training images. To make memorising easy to see, they
# carry WRONG labels (think of them as one person's unusual, personal data).
g = torch.Generator().manual_seed(3)
forget = torch.randperm(len(ytr), generator=g)[:40]
ytr_noisy = ytr.clone()
ytr_noisy[forget] = (ytr[forget] + 1 + torch.randint(0, 9, (40,), generator=g)) % 10
retain = torch.ones(len(ytr), dtype=torch.bool)
retain[forget] = False
print(f"{len(forget)} images to forget, {retain.sum().item()} to keep")
print("first five: true labels", ytr[forget[:5]].tolist(), "-> stored labels", ytr_noisy[forget[:5]].tolist())

# %%
# The membership test, first by hand: 2 forget-set examples and 3 unseen
# examples, with their losses (a low loss means the label looks familiar).
demo_in = torch.tensor([0.1, 0.5])
demo_out = torch.tensor([0.3, 0.8, 1.2])
pairs = (demo_in[:, None] < demo_out[None, :]).float()     # 1 where the forget example has the lower loss
print(pairs)
print(f"AUC = {pairs.mean().item():.3f}  (share of pairs where the forget example has the lower loss)")


def losses(net, Xs, ys):
    with torch.no_grad():
        return nn.functional.cross_entropy(net(Xs), ys, reduction="none")


def membership_auc(net):
    # Compare the forget set (with its stored labels) with unseen test images
    # given random wrong labels. 1.0 = clearly remembered, 0.5 = no trace.
    gw = torch.Generator().manual_seed(4)
    fake = (yte + 1 + torch.randint(0, 9, (len(yte),), generator=gw)) % 10
    l_in, l_out = losses(net, Xtr[forget], ytr_noisy[forget]), losses(net, Xte, fake)
    return (l_in[:, None] < l_out[None, :]).float().mean().item()


def describe(name, net):
    fa = acc(net, Xtr[forget], ytr_noisy[forget])
    print(f"{name:28s} test acc {acc(net, Xte, yte):.3f}   recalls forget-set labels {fa:5.1%}   "
          f"membership AUC {membership_auc(net):.2f}")


# %%
# The exact answer: train once WITH the forget set (the original model) and
# once WITHOUT it (retrained from scratch).
original = train(make_net(), Xtr, ytr_noisy, epochs=200)
describe("original (saw forget set)", original)
retrained = train(make_net(), Xtr[retain], ytr_noisy[retain], epochs=200)
describe("retrained without it", retrained)

# %%
# The shortcut: start from the original model and take a few steps of
# gradient ASCENT on the forget set -- steps that make its loss BIGGER.
for steps in [10, 20, 30, 60]:
    net = make_net()
    net.load_state_dict(original.state_dict())
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    for _ in range(steps):
        opt.zero_grad()
        (-nn.functional.cross_entropy(net(Xtr[forget]), ytr_noisy[forget])).backward()
        opt.step()
    describe(f"gradient ascent, {steps} steps", net)

# %%
# Retraining without the data is the reference answer: no trace left
# (membership AUC near 0.5) and accuracy intact. Gradient ascent is much
# cheaper but comes with no guarantee: a few steps leave clear traces, and by
# the time the membership test can no longer tell, the model itself is
# ruined. "Looks forgotten" is not "provably forgotten".
# Try: in each gradient-ascent step, also take a normal training step on a
# few retain examples (a common fix). Does the test accuracy hold up?
