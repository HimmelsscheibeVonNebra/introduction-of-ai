# Plotting with matplotlib
# First a tiny line chart to learn the pattern, then the three activation
# functions you will meet again in the neural-network chapters.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# A week of study hours.
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
hours = [1.0, 2.5, 2.0, 3.0, 1.5, 4.0, 0.5]

# The pattern for every plot: make a figure (fig) with one set of axes (ax),
# draw on ax, label everything, then show or save.
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(days, hours, marker="o")
ax.set_xlabel("day")
ax.set_ylabel("hours studied")
ax.set_title("My study week")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("study_week.png", dpi=110)
print("total hours:", sum(hours))
# notebook-only: plt.show()

# %%
# A smooth curve is many points joined by short straight lines.
# np.linspace(-5, 5, 201) makes 201 evenly spaced numbers from -5 to 5.
x = np.linspace(-5, 5, 201)
print("x has", len(x), "points:", x[:3], "...", x[-1])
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
# Read three values off each curve: at x = -5 (first point), 0 (middle) and 5 (last).
for name, y in functions.items():
    print(f"{name:8} f(-5)={y[0]:6.3f}  f(0)={y[100]:6.3f}  f(5)={y[-1]:6.3f}")

# %%
# Try: add softplus(x) = log(1 + e^x) to the dictionary (np.log(1 + np.exp(x)))
# and run the plot again. Which curve does it look like, and where does it differ?
