# 계절성 시계열 예측: 정직한 기준선 먼저, 그다음 학습 모델
# 하루 주기, 일주일 주기, 무작위 잡음이 있는 가상의 "전력 수요" 시계열입니다.
# 다음 시간을 기준선(단순, 계절 단순, 이동 평균, 계절 평균)과 선형 자기회귀,
# 작은 순환 신경망(GRU)으로 예측하고, 오차를 가능한 최선의 오차와
# 비교합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# 12주치 시간별 값: 수준 10, 하루 파동(주기 24시간), 더 약한 주간 파동
# (주기 168시간), 표준편차 0.5인 무작위 잡음.
rng = np.random.default_rng(0)
hours = np.arange(24 * 7 * 12)
signal = 10 + 3 * np.sin(2 * np.pi * hours / 24) + 1.5 * np.sin(2 * np.pi * hours / (24 * 7))
series = (signal + rng.normal(0, 0.5, len(hours))).astype(np.float32)
print(f"{len(series)} hourly values; first 6:", series[:6].round(2))

# %%
# 시계열을 시간으로 자릅니다. 앞 80%는 과거(학습), 뒤 20%는
# 미래(시험)입니다. 무작위로 자르면 모델이 미래를 엿보게 됩니다.
window = 48                                           # 모델은 최근 48시간을 볼 수 있습니다
# X의 한 행은 연속된 48시간이고 y는 그다음 시간입니다. (리스트 컴프리헨션)
X = np.stack([series[i:i + window] for i in range(len(series) - window)])
y = series[window:]
split = int(0.8 * len(y))
X_train, y_train = X[:split], y[:split]
X_test, y_test = X[split:], y[split:]
print(f"{len(y_train)} training windows, {len(y_test)} test windows")


# 평균 절대 오차: 실수 크기의 평균.
def mae(prediction):
    return float(np.mean(np.abs(prediction - y_test)))


# %%
# 기준선들. 모두 예측할 시간 직전 48시간만 씁니다.
# X_test[:, -1]은 바로 전 시간, X_test[:, -24]는 어제 같은 시간입니다.
baselines = {
    "naive (last hour)": X_test[:, -1],
    "seasonal naive (same hour yesterday)": X_test[:, -24],
    "moving average (last 24 hours)": X_test[:, -24:].mean(axis=1),
    "seasonal average (same hour, last 2 days)": (X_test[:, -24] + X_test[:, -48]) / 2,
}
results = {name: mae(pred) for name, pred in baselines.items()}

# %%
# 학습 모델: 선형 자기회귀. 예측은 최근 48시간의 가중합에 상수를 더한 것입니다.
# 최소제곱법이 학습용 구간에서 가장 좋은 가중치 49개를 찾습니다.
design = np.hstack([X_train, np.ones((len(X_train), 1))])           # 상수를 위한 1의 열
weights, *_ = np.linalg.lstsq(design, y_train, rcond=None)
linear_pred = np.hstack([X_test, np.ones((len(X_test), 1))]) @ weights
results["linear autoregression (48 weights)"] = mae(linear_pred)
print("number of learned weights:", len(weights))

# %%
# 작은 순환 신경망(GRU)이 같은 48시간을 한 단계씩 읽습니다.
mean, std = series[:split].mean(), series[:split].std()           # 학습 데이터의 숫자로만 크기를 맞춥니다
Xt_train = torch.tensor((X_train - mean) / std).unsqueeze(-1)       # (구간 수, 48단계, 특징 1개)
yt_train = torch.tensor((y_train - mean) / std)
Xt_test = torch.tensor((X_test - mean) / std).unsqueeze(-1)


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.gru(x)                       # 단계마다의 은닉 상태
        return self.head(out[:, -1]).squeeze(-1)   # 마지막 것으로 예측합니다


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
# 결과표. 잡음의 표준편차가 0.5이므로 완벽한 예측기도 평균적으로
# 0.5 * sqrt(2 / pi) = 0.399만큼 틀립니다. 무작위 잡음은 아무도 맞힐 수 없습니다.
floor = 0.5 * np.sqrt(2 / np.pi)
print(f"{'model':<44} {'MAE':>6}")
for name, value in sorted(results.items(), key=lambda item: -item[1]):
    print(f"{name:<44} {value:6.3f}")
print(f"{'best possible (the noise floor)':<44} {floor:6.3f}")

# %%
# 시험 집합의 마지막 3일을 그립니다. 정답과 예측을 비교합니다.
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
# 해 보기: 시계열의 잡음을 0.5에서 2.0으로 바꿔 보세요(`floor`의 0.5도). 어떤 모델이
# 가장 크게 영향을 받나요? 또는 `window`를 6시간으로 줄여 보세요. 선형 모델이 여전히 잘 되나요?
