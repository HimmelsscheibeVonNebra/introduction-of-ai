# Forecasting baselines by hand on a tiny series
# Twelve numbers, for example the sales of a shop in each season of three years
# (4 seasons per year). We forecast the last year from the first two with three
# honest baselines and a very small learned model, and measure each one's error.

# %%
import numpy as np

series = np.array([10, 14, 8, 20,      # year 1: spring, summer, autumn, winter
                   12, 15, 10, 22,     # year 2
                   14, 18, 11, 24])    # year 3
period = 4                             # the pattern repeats every 4 steps
train = series[:8]                     # the PAST: what we are allowed to look at
test = series[8:]                      # the FUTURE: what we try to predict
print("train:", train, " test:", test)


# The mean absolute error (MAE): the average size of the mistakes, ignoring their sign.
def mae(forecast, truth):
    return np.mean(np.abs(forecast - truth))


# %%
# Baseline 1, "naive": tomorrow will be like today. Repeat the last known value.
naive = np.full(4, train[-1])
print("naive forecast        :", naive)
print("  mistakes:", np.abs(naive - test), " MAE =", mae(naive, test))

# Baseline 2, "seasonal naive": this season will be like the same season last year.
seasonal_naive = train[-period:]
print("seasonal naive        :", seasonal_naive)
print("  mistakes:", np.abs(seasonal_naive - test), " MAE =", mae(seasonal_naive, test))

# Baseline 3, "moving average": the average of the last 4 known values, repeated.
moving_average = np.full(4, train[-4:].mean())
print("moving average (last 4):", moving_average)
print("  mistakes:", np.abs(moving_average - test), " MAE =", mae(moving_average, test))

# %%
# A learned model, linear autoregression: predict a value from the value 4 steps earlier,
# value = a * (value 4 steps earlier) + b. Find a and b by least squares on the training pairs.
earlier = train[:-period]              # 10, 14, 8, 20
later = train[period:]                 # 12, 15, 10, 22
print("training pairs (earlier -> later):", [(int(e), int(l)) for e, l in zip(earlier, later)])
a, b = np.polyfit(earlier, later, 1)   # the straight line that fits the pairs best
print(f"learned: value = {a:.3f} * (value 4 steps earlier) + {b:.3f}")

# Forecast the test year from the last known year, using the learned line.
learned = a * seasonal_naive + b
print("learned forecast      :", learned.round(2))
print("  mistakes:", np.abs(learned - test).round(2), " MAE =", round(mae(learned, test), 3))

# %%
# The table of results.
print("\nmodel                  MAE")
for name, forecast in [("naive", naive), ("moving average", moving_average), ("seasonal naive", seasonal_naive), ("linear autoregression", learned)]:
    print(f"{name:<22} {mae(forecast, test):.3f}")

# %%
# Try: change the last year of the series so that the sales jump by 10 in the winter
# (24 -> 34). Which forecasts are hurt most? Then add a fourth year of data and
# check the training pairs again.
