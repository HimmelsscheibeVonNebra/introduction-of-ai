# Plotting with matplotlib
# Draw the three activation functions you will meet in Chapter 19 and save
# the figure. In a notebook, plt.show() displays it below the cell.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-5, 5, 201)
functions = {
    "sigmoid": 1 / (1 + np.exp(-x)),
    "tanh": np.tanh(x),
    "ReLU": np.maximum(0, x),
}

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
for name, y in functions.items():
    ax.plot(x, y, label=name, linewidth=2)
ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)
ax.set_ylim(-1.5, 3)
ax.set_xlabel("input x")
ax.set_ylabel("output")
ax.set_title("Activation functions")
ax.legend()
fig.tight_layout()
fig.savefig("activations.png", dpi=120)
print("saved activations.png")
# notebook-only: plt.show()

# %%
for name, y in functions.items():
    print(f"{name:8} f(-5)={y[0]:6.3f}  f(0)={y[100]:6.3f}  f(5)={y[-1]:6.3f}")
