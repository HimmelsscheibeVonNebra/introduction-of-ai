# Slopes and derivatives
# How steep is a curve at one point? We measure the slope between two points
# on the curve and slide the second point closer and closer to the first.
# The number the slopes settle on is the derivative.

# %%
import math

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np


# Our curve: a valley whose lowest point is at x = 3.
def f(x):
    return (x - 3) ** 2 + 1


# A table of values: put x in, get f(x) out.
for x in range(7):
    print(f"x = {x}   f(x) = {f(x)}")

# %%
# The slope between two points of the curve: how far f goes up,
# divided by how far we moved to the right ("rise over run").
def slope_between(x1, x2):
    return (f(x2) - f(x1)) / (x2 - x1)


print("slope from x=3 to x=5:", slope_between(3, 5))

# %%
# Keep the first point at x = 5 and move the second point closer each time.
# h is the distance between the two points.
x = 5
for h in [2, 1, 0.1, 0.01, 0.001]:
    print(f"h = {h:<6} slope from x=5 to x={x + h:<6} = {slope_between(x, x + h):.4f}")

# %%
# The slopes settle on 4: the steepness of the curve exactly AT x = 5.
# That number is the derivative, written f'(5).
# A computer gets very close by taking one tiny step to each side of x
# (the "central difference"):
def numerical_derivative(func, x, h=0.0001):
    return (func(x + h) - func(x - h)) / (2 * h)


# Algebra gives the derivative of f as a formula: f'(x) = 2(x - 3).
def df(x):
    return 2 * (x - 3)


# The formula and the tiny-step estimate agree everywhere.
for x in [0, 3, 5]:
    print(f"x = {x}: formula {df(x):7.4f}   tiny step {numerical_derivative(f, x):7.4f}")

# %%
# Three derivative rules, each checked with tiny steps.


def cube(x):
    return x ** 3


def square_of_line(x):
    return (2 * x + 1) ** 2


# Power rule: x^3 has derivative 3x^2. At x = 2 that is 3 * 4 = 12.
print(f"x^3 at x=2:      rule {3 * 2 ** 2:.4f}   tiny step {numerical_derivative(cube, 2):.4f}")
# The number e: e^x is its own derivative. At x = 1 both are e = 2.718...
print(f"e^x at x=1:      rule {math.exp(1):.4f}   tiny step {numerical_derivative(math.exp, 1):.4f}")
# Chain rule: (2x + 1)^2 has derivative 2(2x + 1) * 2. At x = 1 that is 2 * 3 * 2 = 12.
print(f"(2x+1)^2 at x=1: rule {2 * (2 * 1 + 1) * 2:.4f}   tiny step {numerical_derivative(square_of_line, 1):.4f}")

# %%
# A picture: lines through the point (5, f(5)) and a second point h further
# right. As h shrinks they turn towards the tangent, the line that just
# touches the curve at x = 5 and has slope f'(5) = 4.
xs = np.linspace(0, 7.5, 200)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(xs, f(xs), color="black", lw=2, label="f(x) = (x - 3)² + 1")
for h, color in [(2, "#c5d8f0"), (1, "#7fa7dc"), (0.5, "#3b74c4")]:
    s = slope_between(5, 5 + h)
    ax.plot(xs, f(5) + s * (xs - 5), color=color, lw=1.5, label=f"h = {h}: slope {s:.1f}")
    ax.plot(5 + h, f(5 + h), "o", color=color)
ax.plot(xs, f(5) + df(5) * (xs - 5), "--", color="tab:red", lw=2, label="tangent: slope 4")
ax.plot(5, f(5), "o", color="tab:red", markersize=8)
ax.set_xlim(0, 7.5)
ax.set_ylim(-2, 20)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=8)
ax.set_title("Slopes between two points approach the slope at x = 5")
fig.tight_layout()
fig.savefig("secants.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Try: change the curve to f(x) = x ** 2 and predict the slope at x = 5 before
# you run it. Then try a tiny step h that is far too small, like 1e-12. What
# goes wrong, and why might a computer struggle with very tiny numbers?
