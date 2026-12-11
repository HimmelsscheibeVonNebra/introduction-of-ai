# Adding noise step by step, and in one jump
# The forward process of a diffusion model: each step shrinks the picture a little and adds a little random noise.
# We calculate it by hand with one point, check the one-jump formula, and draw points and a tiny digit getting noisier.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

# A random number generator with a fixed seed, so that every run gives the same numbers.
rng = np.random.default_rng(0)

# %%
# One noising step by hand. Take one point x0 = (2, 1) and a noise amount beta = 0.1.
# New point = sqrt(1 - beta) * old point + sqrt(beta) * noise, where "noise" is a pair of random numbers.
x0 = np.array([2.0, 1.0])
beta = 0.1
noise = np.array([0.5, -1.0])          # we pick the "random" numbers ourselves so you can check the arithmetic
x1 = np.sqrt(1 - beta) * x0 + np.sqrt(beta) * noise
print("sqrt(1 - beta) =", round(float(np.sqrt(1 - beta)), 3), "  sqrt(beta) =", round(float(np.sqrt(beta)), 3))
print("x0 =", x0, " x1 =", np.round(x1, 3))

# %%
# A noise schedule: a list of beta values, one for each step. Here 5 steps, each noisier than the last.
betas = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
alphas = 1 - betas                     # the fraction kept at each step (before the square root)
alpha_bar = np.cumprod(alphas)         # alpha_bar[t] = alphas[0] * alphas[1] * ... * alphas[t]
print("step  beta  alpha  alpha_bar  signal=sqrt(alpha_bar)  noise=sqrt(1-alpha_bar)")
for t in range(5):
    print(f"{t + 1:4}  {betas[t]:.1f}   {alphas[t]:.1f}   {alpha_bar[t]:.4f}      {np.sqrt(alpha_bar[t]):.3f}                   {np.sqrt(1 - alpha_bar[t]):.3f}")

# %%
# The one-jump formula: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise.
# By hand for step 3 with the same x0 and the same noise as above.
t = 2                                  # Python counts from 0, so index 2 is step 3
jump = np.sqrt(alpha_bar[t]) * x0 + np.sqrt(1 - alpha_bar[t]) * noise
print("jump straight to step 3:", np.round(jump, 3))

# %%
# Is one jump really the same as three small steps? Test it on 20000 copies of the number 2.0.
# Going step by step uses fresh noise each time, so single values differ; but the mean and the spread must agree.
copies = np.full(20000, 2.0)
for t in range(3):
    copies = np.sqrt(1 - betas[t]) * copies + np.sqrt(betas[t]) * rng.standard_normal(20000)
print(f"three small steps: mean {copies.mean():.3f}, spread {copies.std():.3f}")
print(f"one jump formula : mean {np.sqrt(alpha_bar[2]) * 2.0:.3f}, spread {np.sqrt(1 - alpha_bar[2]):.3f}")

# %%
# Now a longer schedule of 50 small steps, and two things to noise: a ring of 300 points, and an 8x8 picture of a digit.
T = 50
betas = np.linspace(0.005, 0.15, T)
alpha_bar = np.cumprod(1 - betas)
angle = rng.uniform(0, 2 * np.pi, 300)
ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)                    # 300 points on a circle of radius 1
digit = load_digits().images[0] / 8.0 - 1.0                                # pixels now run from -1 to +1
steps = [0, 5, 10, 20, 35, 50]
for t in steps[1:]:
    print(f"after {t:2} steps: signal left {np.sqrt(alpha_bar[t - 1]):.3f}, noise {np.sqrt(1 - alpha_bar[t - 1]):.3f}")

# %%
# Draw the top row (points) and the bottom row (picture) at the chosen steps, each reached with ONE jump.
fig, axes = plt.subplots(2, len(steps), figsize=(12, 4.6))
for col, t in enumerate(steps):
    keep = 1.0 if t == 0 else np.sqrt(alpha_bar[t - 1])
    spread = 0.0 if t == 0 else np.sqrt(1 - alpha_bar[t - 1])
    pts = keep * ring + spread * rng.standard_normal(ring.shape)
    img = keep * digit + spread * rng.standard_normal(digit.shape)
    axes[0, col].scatter(pts[:, 0], pts[:, 1], s=4, color="#4f46c8")
    axes[0, col].set_xlim(-3, 3)
    axes[0, col].set_ylim(-3, 3)
    axes[0, col].set_aspect("equal")
    axes[0, col].set_title(f"step {t}")
    axes[1, col].imshow(img, cmap="gray_r", vmin=-2, vmax=2)
    axes[1, col].axis("off")
fig.tight_layout()
fig.savefig("noising_by_hand.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: change the schedule (for example betas = np.linspace(0.005, 0.05, T)). How much of the ring is left after 50 steps?
# Then ask: if a network could undo ONE small step at a time, could it walk from the last picture back to the first?
