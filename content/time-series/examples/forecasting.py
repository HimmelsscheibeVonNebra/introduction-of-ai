# Forecasting a seasonal series: honest baselines first, then a learned model
# A synthetic "electricity demand" series with a daily cycle, a weekly cycle and
# random noise. We predict the next hour with baselines (naive, seasonal naive,
# moving average, seasonal average), with a linear autoregression, and with a small
# recurrent network (GRU), and compare their errors with the best possible error.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# 12 weeks of hourly values: a level of 10, a daily wave (period 24 hours), a weaker weekly wave
# (period 168 hours), and random noise with standard deviation 0.5.
rng = np.random.default_rng(0)
hours = np.arange(24 * 7 * 12)
signal = 10 + 3 * np.sin(2 * np.pi * hours / 24) + 1.5 * np.sin(2 * np.pi * hours / (24 * 7))
series = (signal + rng.normal(0, 0.5, len(hours))).astype(np.float32)
print(f"{len(series)} hourly values; first 6:", series[:6].round(2))

# %%
# Cut the series by TIME: the first 80% is the past (training), the last 20% is the
# future (test). A random cut would let the model peek at the future.
window = 48                                           # the model may look at the last 48 hours
# Each row of X is 48 hours in a row; y holds the hour that follows. (a list comprehension)
X = np.stack([series[i:i + window] for i in range(len(series) - window)])
y = series[window:]
split = int(0.8 * len(y))
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]
print(f"{len(y_train)} training windows, {len(y_test)} test windows")


# The mean absolute error: the average size of the mistakes.
def mae(prediction):
    return float(np.mean(np.abs(prediction - y_test)))


# %%
# The baselines. Each uses only the 48 hours before the hour to predict.
# X_test[:, -1] is the last hour, X_test[:, -24] the same hour yesterday.
baselines = {
    "naive (last hour)": X_test[:, -1],
    "seasonal naive (same hour yesterday)": X_test[:, -24],
    "moving average (last 24 hours)": X_test[:, -24:].mean(axis=1),
    "seasonal average (same hour, last 2 days)": (X_test[:, -24] + X_test[:, -48]) / 2,
}
results = {name: mae(pred) for name, pred in baselines.items()}

# %%
# A learned model: linear autoregression. The forecast is a weighted sum of the last 48
# hours plus a constant. Least squares finds the 49 best weights on the training windows.
design = np.hstack([X_train, np.ones((len(X_train), 1))])           # a column of ones for the constant
weights, *_ = np.linalg.lstsq(design, y_train, rcond=None)
linear_pred = np.hstack([X_test, np.ones((len(X_test), 1))]) @ weights
results["linear autoregression (48 weights)"] = mae(linear_pred)
print("number of learned weights:", len(weights))

# %%
# A small recurrent network (GRU) reads the same 48 hours one step at a time.
mean, std = series[:split].mean(), series[:split].std()           # scale with training numbers only
Xt_train = torch.tensor((X_train - mean) / std).unsqueeze(-1)       # (windows, 48 steps, 1 feature)
yt_train = torch.tensor((y_train - mean) / std)
Xt_test = torch.tensor((X_test - mean) / std).unsqueeze(-1)


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.gru(x)                       # the hidden state after every step
        return self.head(out[:, -1]).squeeze(-1)   # use the last one to predict


torch.manual_seed(0)
model = Forecaster()
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
for epoch in range(12):
    order = torch.randperm(len(Xt_train))
    for i in range(0, len(order), 64):
        b = order[i:i + 64]
        loss = nn.functional.mse_loss(model(Xt_train[b]), yt_train[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    gru_pred = model(Xt_test).numpy() * std + mean
results["GRU on the last 48 hours"] = mae(gru_pred)

# %%
# The result table. The noise has standard deviation 0.5, so even a perfect forecaster
# is wrong by 0.5 * sqrt(2 / pi) = 0.399 on average: nobody can predict random noise.
floor = 0.5 * np.sqrt(2 / np.pi)
print(f"{'model':<44} {'MAE':>6}")
for name, value in sorted(results.items(), key=lambda item: -item[1]):
    print(f"{name:<44} {value:6.3f}")
print(f"{'best possible (the noise floor)':<44} {floor:6.3f}")

# %%
# Draw the last 3 days of the test set: truth against the forecasts.
n = 72
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(y_test[-n:], color="black", label="truth")
ax.plot(baselines["seasonal naive (same hour yesterday)"][-n:], "--", color="tab:orange", label="seasonal naive")
ax.plot(linear_pred[-n:], color="tab:blue", label="linear autoregression")
ax.plot(gru_pred[-n:], ":", color="tab:green", label="GRU")
ax.set_xlabel("hours (last 3 days of the test set)")
ax.set_ylabel("demand")
ax.legend(ncol=4, fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("forecast.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: change the noise from 0.5 to 2.0 in the series (and 0.5 in `floor`). Which models
# suffer most? Or cut `window` to 6 hours: does the linear model still work?
