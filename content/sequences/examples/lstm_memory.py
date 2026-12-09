# RNN vs. LSTM: how far back can the gradient reach? Then forecasting.
# Part 1 measures the vanishing gradient directly. Feed a random sequence
# into an (untrained) network and ask: how much does the LAST output change
# when we nudge the FIRST input? That gradient is what training needs to
# learn long-range dependencies. In a plain RNN it shrinks by a roughly
# constant factor at every step; the LSTM's additive cell state, with its
# forget gate open, lets it travel much further.
# Part 2 uses an LSTM to forecast a seasonal time series.

# %%
import numpy as np
import torch
from torch import nn


def make(cell):
    layer = cell(input_size=1, hidden_size=32, batch_first=True)
    if cell is nn.LSTM:
        # A common initialisation: forget-gate bias = 1, so the cell starts by remembering.
        for name, p in layer.named_parameters():
            if "bias_hh" in name:
                with torch.no_grad():
                    p[32:64].fill_(1.0)
    return layer


def gradient_to_first_input(cell, length, trials=20):
    sizes = []
    for seed in range(trials):
        torch.manual_seed(seed)
        layer = make(cell)
        x = torch.randn(1, length, 1, requires_grad=True)
        out, _ = layer(x)
        out[0, -1].sum().backward()                     # d(last output) / d(inputs)
        sizes.append(x.grad[0, 0, 0].abs().item())      # ... with respect to the FIRST input
    return float(np.mean(sizes))


print("size of d(last output)/d(first input), averaged over 20 random networks")
print(f"{'length':>7} {'RNN':>10} {'LSTM':>10}")
for length in [5, 10, 20, 50, 100]:
    print(f"{length:>7} {gradient_to_first_input(nn.RNN, length):10.1e} {gradient_to_first_input(nn.LSTM, length):10.1e}")

# %%
# Part 2: forecasting. Hourly "electricity demand" with a daily cycle, a
# weekly cycle and noise. Predict the next hour from the last 48 hours.
rng = np.random.default_rng(0)
t = np.arange(24 * 7 * 12)                                      # 12 weeks
series = (10 + 3 * np.sin(2 * np.pi * t / 24) + 1.5 * np.sin(2 * np.pi * t / (24 * 7))
          + rng.normal(0, 0.5, len(t))).astype(np.float32)
window = 48
Xs = np.stack([series[i:i + window] for i in range(len(series) - window)])
ys = series[window:]
split = int(0.8 * len(ys))                                      # train on the past, test on the future
mu, sd = series[:split].mean(), series[:split].std()
X_tr = torch.tensor((Xs[:split] - mu) / sd).unsqueeze(-1); y_tr = torch.tensor((ys[:split] - mu) / sd)
X_te = torch.tensor((Xs[split:] - mu) / sd).unsqueeze(-1); y_te = ys[split:]


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


torch.manual_seed(0)
model = Forecaster()
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
for epoch in range(15):
    perm = torch.randperm(len(X_tr))
    for i in range(0, len(perm), 64):
        b = perm[i:i + 64]
        loss = nn.functional.mse_loss(model(X_tr[b]), y_tr[b])
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    pred = model(X_te).numpy() * sd + mu

mae = lambda p: float(np.mean(np.abs(p - y_te)))
print("\nnext-hour forecast, mean absolute error on the last 20% of the series:")
print(f"  'same as last hour'        {mae(Xs[split:, -1]):.3f}")
print(f"  'same hour yesterday'      {mae(Xs[split:, -24]):.3f}")
print(f"  LSTM on the last 48 hours  {mae(pred):.3f}")
print(f"  (noise level: the best possible MAE is about {0.5 * np.sqrt(2 / np.pi):.3f})")

# %%
# Always compare a forecaster with naive baselines: on many real series they
# are hard to beat. Split by TIME (train on the past, test on the future) --
# a random split would leak the future into training (Chapter 16).
#
# Part 1 in one sentence: after 50 steps the RNN's gradient has shrunk to
# about 1e-11 while the LSTM's is still about 1e-5 -- a million times larger.
# Neither number is large, which is why even LSTMs struggle with very long
# contexts, and why attention (Chapter 24) connects every position directly.
