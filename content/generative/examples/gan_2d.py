# A tiny GAN: a forger and a detective
# The real data are points in 8 small blobs arranged on a ring. A generator (the forger) turns random numbers into fake points.
# A discriminator (the detective) scores how real a point looks. Then we make the game unfair and watch "mode collapse".

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# %%
# The real data: 8 blob centres sit on a circle of radius 1.5, like the numbers on a clock face.
angles = torch.arange(8) * (2 * np.pi / 8)
centres = 1.5 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)


# A function that makes n real points: pick a blob for each point, then add a little noise around its centre.
def real_points(n):
    blob = torch.randint(8, (n,))
    return centres[blob] + 0.08 * torch.randn(n, 2)


torch.manual_seed(0)
print("three real points:")
print(real_points(3))

# %%
# The scoring rule by hand. The detective D gives every point a "probability of being real".
# Binary cross-entropy turns a probability into a penalty: -log(probability given to the right answer).
p_real_point = 0.8   # D's opinion of a REAL point (the right answer is "real")
p_fake_point = 0.3   # D's opinion of a FAKE point (the right answer is "fake", so D should say a low number)
penalty_real = -np.log(p_real_point)
penalty_fake = -np.log(1 - p_fake_point)
print(f"D's penalty on the real point: {penalty_real:.3f}")
print(f"D's penalty on the fake point: {penalty_fake:.3f}")
# The forger wants the opposite: it is happy when D calls its fake "real", so its penalty is -log(p_fake_point).
print(f"forger's penalty: {-np.log(p_fake_point):.3f}  (big, because D was not fooled)")


# %%
# The two networks. Both are small "multilayer perceptrons": layers of numbers with ReLU in between.
def make_networks():
    # G (generator): 2 random numbers in -> 2 numbers out (the x and y of a fake point).
    G = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    # D (discriminator): a point in -> 1 score out (high = "looks real", low = "looks fake").
    D = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    return G, D


# %%
# A report card: how good are the fakes? Make 2000 fakes and see which blob each one lands in.
def check(G, D):
    with torch.no_grad():
        fake = G(torch.randn(2000, 2))
        dist = torch.cdist(fake, centres)              # distance from every fake to every centre
        nearest = dist.min(dim=1)                      # the closest centre for each fake
        in_blob = nearest.values < 0.3                 # close enough to count as "inside a blob"
        per_blob = torch.bincount(nearest.indices[in_blob], minlength=8)   # how many fakes in each blob
        # D's opinion, turned into a probability of "real" with the sigmoid function
        d_real = torch.sigmoid(D(real_points(2000))).mean().item()
        d_fake = torch.sigmoid(D(fake)).mean().item()
    covered = int((per_blob > 40).sum())               # a blob counts as covered if it holds over 2% of the fakes
    return in_blob.float().mean().item(), covered, d_real, d_fake


# %%
# The training game. Each round has two moves: first the detective learns, then the forger learns.
def train(d_lr, steps, report_at, seed=0):
    torch.manual_seed(seed)
    G, D = make_networks()
    opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()                       # sigmoid + binary cross-entropy in one step
    says_real = torch.ones(256, 1)                     # the answer "real" is written as 1
    says_fake = torch.zeros(256, 1)                    # the answer "fake" is written as 0
    for step in range(1, steps + 1):
        # Move 1, the detective: real points should score "real", fakes "fake".
        real = real_points(256)
        fake = G(torch.randn(256, 2))
        loss_D = bce(D(real), says_real) + bce(D(fake.detach()), says_fake)   # detach: do not change G in this move
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()
        # Move 2, the forger: change G so that D calls its fakes "real".
        loss_G = bce(D(fake), says_real)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
        if step in report_at:
            in_blob, covered, d_real, d_fake = check(G, D)
            print(f"  step {step:4}: {in_blob:4.0%} of fakes in a blob, blobs covered {covered}/8, "
                  f"D says real {d_real:.2f}, fake {d_fake:.2f}")
    return G


# %%
# A fair game: both players learn at the same speed (learning rate 0.001).
print("balanced game (D learning rate 0.001)")
G_good = train(d_lr=1e-3, steps=3000, report_at=(1, 500, 1000, 2000, 3000))

# %%
# An unfair game: the detective learns 10 times more slowly, so it is a poor judge.
print("lazy detective (D learning rate 0.0001)")
G_lazy = train(d_lr=1e-4, steps=3000, report_at=(1000, 2000, 3000))

# %%
# Draw real points and the fakes of both forgers, side by side. Orange plus signs mark the blob centres.
with torch.no_grad():
    pictures = [("real data", real_points(2000)),
                ("GAN, balanced game", G_good(torch.randn(2000, 2))),
                ("GAN, lazy detective", G_lazy(torch.randn(2000, 2)))]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, (title, pts) in zip(axes, pictures):
    ax.scatter(pts[:, 0], pts[:, 1], s=2, color="#4f46c8")
    ax.scatter(centres[:, 0], centres[:, 1], s=60, marker="+", color="#d9480f")
    ax.set_title(title)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("gan_2d.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# In the balanced game the fakes end up in all 8 blobs, and D can no longer tell real from fake:
# it gives both a score near 0.5. With a lazy detective, G finds one spot that fools D and puts almost every fake there.
# That is mode collapse. Try: change the seed in train(...), or give D a learning rate of 0.002.
