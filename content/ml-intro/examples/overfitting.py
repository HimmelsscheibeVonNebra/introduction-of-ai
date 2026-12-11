# Underfitting, overfitting and why we hold data back
# Fit curves of growing flexibility (polynomials of degree 0 to 15) to 20 noisy
# points from a sine wave. Training error always falls as the curve gets more
# flexible; the error on NEW data does not. That gap is overfitting.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)


def true_function(x):
    return np.sin(2 * np.pi * x)


# Three separate sets drawn from the same process:
x_train = np.sort(rng.random(20))                                   # to fit the curves
y_train = true_function(x_train) + rng.normal(0, 0.25, size=20)
x_test = rng.random(200)                                            # for the final report
y_test = true_function(x_test) + rng.normal(0, 0.25, size=200)
x_val = rng.random(20)                                              # to choose the degree
y_val = true_function(x_val) + rng.normal(0, 0.25, size=20)


def mse(y, y_hat):
    # Mean squared error: the average of the squared mistakes.
    return float(np.mean((y - y_hat) ** 2))


# %%
# A degree-1 polynomial is a straight line: y = a*x + b.
a, b = np.polyfit(x_train, y_train, 1)
print(f"degree 1 fit: y = {a:.2f} * x + {b:.2f}")

# %%
# Fit every degree from 0 to 15 and measure the error on each set.
print(f"{'degree':>6}  {'train MSE':>10}  {'valid MSE':>10}  {'test MSE':>10}")
fits = {}
valid_err = {}
for degree in range(0, 16):
    coeffs = np.polyfit(x_train, y_train, degree)
    fits[degree] = coeffs
    train_err = mse(y_train, np.polyval(coeffs, x_train))
    valid_err[degree] = mse(y_val, np.polyval(coeffs, x_val))
    test_err = mse(y_test, np.polyval(coeffs, x_test))
    if degree in (0, 1, 2, 3, 4, 6, 9, 12, 15):
        print(f"{degree:>6}  {train_err:>10.3f}  {valid_err[degree]:>10.3f}  {test_err:>10.3f}")

# %%
# Choose the degree on the VALIDATION set, then report the test error once.
chosen = min(valid_err, key=valid_err.get)
print(f"degree chosen on validation data: {chosen}")
print(f"its test MSE (reported once, at the end): {mse(y_test, np.polyval(fits[chosen], x_test)):.3f}")

# %%
# Draw the curves for degree 1, 4 and 15 next to each other.
grid = np.linspace(0, 1, 400)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, degree, label in zip(axes, [1, 4, 15], ["underfit", "good fit", "overfit"]):
    ax.plot(grid, true_function(grid), color="gray", linestyle="--", label="true function")
    ax.plot(grid, np.polyval(fits[degree], grid), color="#4f46c8", linewidth=2, label="model")
    ax.scatter(x_train, y_train, s=18, color="#d9480f", zorder=3, label="training data")
    ax.set_title(f"degree {degree}: {label}")
    ax.set_ylim(-2, 2)
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig("overfitting.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# Try: use 200 training points instead of 20 (change both 20s in the
# x_train and y_train lines). Does degree 15 still overfit?
