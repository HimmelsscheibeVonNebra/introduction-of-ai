# Fitting a straight line by hand
# Five students: hours studied and exam score. Which straight line fits best?
# We score three candidate lines by their mean squared error, then compute the
# best line ("least squares") step by step and check it with NumPy.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

hours = np.array([1, 2, 3, 4, 5])
score = np.array([52, 55, 61, 64, 68])


def mse(intercept, slope):
    # Predict with the line, then average the squared mistakes.
    predicted = intercept + slope * hours
    errors = score - predicted
    return np.mean(errors ** 2)


# %%
# Two guesses, checked student by student.
for name, intercept, slope in [("guess A", 50, 3), ("guess B", 45, 5)]:
    predicted = intercept + slope * hours
    print(f"{name}: score = {intercept} + {slope} * hours")
    print("   predicted:", predicted, "  errors:", score - predicted,
          "  squared:", (score - predicted) ** 2, "  MSE:", mse(intercept, slope))

# %%
# The least-squares line, step by step.
x_mean = hours.mean()
y_mean = score.mean()
dx = hours - x_mean                  # how far each x is from the average x
dy = score - y_mean                  # how far each y is from the average y
print("x mean", x_mean, "| y mean", y_mean)
print("dx:", dx, "  dy:", dy, "  dx*dy:", dx * dy, "  dx*dx:", dx * dx)
slope = np.sum(dx * dy) / np.sum(dx * dx)
intercept = y_mean - slope * x_mean
print(f"slope = {np.sum(dx * dy)} / {np.sum(dx * dx)} = {slope:.1f}")
print(f"intercept = {y_mean} - {slope:.1f} * {x_mean} = {intercept:.1f}")
print(f"least squares: score = {intercept:.1f} + {slope:.1f} * hours, MSE {mse(intercept, slope):.2f}")

# %%
# Check with NumPy, and predict a new student who studies 6 hours.
check_slope, check_intercept = np.polyfit(hours, score, 1)
print(f"np.polyfit gives slope {check_slope:.1f}, intercept {check_intercept:.1f}")
print(f"prediction for 6 hours: {intercept + slope * 6:.1f}")

# %%
# Draw the points, the line, and each error as a red vertical segment.
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.scatter(hours, score, color="#4f46c8", zorder=3, label="students")
grid = np.array([0.5, 5.5])
ax.plot(grid, intercept + slope * grid, color="#d9480f", lw=2, label="least-squares line")
for x, y in zip(hours, score):
    ax.plot([x, x], [y, intercept + slope * x], color="red", lw=1.5)
ax.set_xlabel("hours studied")
ax.set_ylabel("exam score")
ax.set_title("errors (residuals) shown in red")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("residuals.png", dpi=110)  # script-only

# %%
# Try: change the last score from 68 to 80 (one unusual student). How much do
# the slope and the MSE change? Squaring makes big errors count a lot.
