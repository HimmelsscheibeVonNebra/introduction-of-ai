# 선형 회귀를 세 가지 방법으로
# 체질량지수(BMI)로 1년 뒤 질병이 얼마나 진행될지 예측합니다 (scikit-learn의 당뇨병
# 데이터, 환자 442명). 같은 직선을 정확한 최소제곱 공식, 경사하강법, scikit-learn으로
# 맞춰서 셋이 일치하는지 봅니다. 그다음 예측이 얼마나 좋은지 재고, 규제도 해 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# scikit-learn에 들어 있는 데이터를 불러옵니다. 환자 한 명이 한 행입니다. BMI 열을
# 입력(x)으로, 질병 진행 점수를 정답(y)으로 씁니다.
data = load_diabetes(scaled=False)
bmi = data.data[:, data.feature_names.index("bmi")]
y = data.target
print(f"{len(y)} patients, BMI {bmi.min():.1f}-{bmi.max():.1f}, progression {y.min():.0f}-{y.max():.0f}")

# %%
# 1. 정확한 공식. 1로 된 열을 붙이면 직선이 절편을 가질 수 있습니다.
#    그러면 np.linalg.solve가 "정규 방정식" (X^T X) w = X^T y를 풉니다.
X = np.column_stack([np.ones_like(bmi), bmi])
w_exact = np.linalg.solve(X.T @ X, X.T @ y)

# 2. 경사하강법: w = (0, 0)에서 시작해서 MSE의 내리막을 따라 걷습니다.
#    BMI를 먼저 표준화합니다. 그러지 않으면 걸음을 아주 작게 해야 합니다.
mu, sd = bmi.mean(), bmi.std()
Xs = np.column_stack([np.ones_like(bmi), (bmi - mu) / sd])
w = np.zeros(2)
for step in range(501):
    # 예측 빼기 정답을 환자 442명 모두에 대해 한꺼번에 구합니다.
    errors = Xs @ w - y
    if step in (0, 10, 50, 100, 500):
        print(f"step {step:3}: MSE {np.mean(errors ** 2):9.1f}")
    # 기울기는 MSE의 오르막 방향을 가리킵니다. 그 반대로 한 걸음 가고, 0.1(학습률)이
    # 한 걸음의 크기를 정합니다.
    gradient = 2 / len(y) * Xs.T @ errors
    w = w - 0.1 * gradient
w_gd = np.array([w[0] - w[1] * mu / sd, w[1] / sd])     # BMI 단위로 되돌리기

# 3. scikit-learn은 같은 일을 한 줄로 합니다.
lr = LinearRegression().fit(bmi.reshape(-1, 1), y)

print(f"exact formula:    y = {w_exact[0]:8.2f} + {w_exact[1]:.3f} * BMI")
print(f"gradient descent: y = {w_gd[0]:8.2f} + {w_gd[1]:.3f} * BMI")
print(f"scikit-learn:     y = {lr.intercept_:8.2f} + {lr.coef_[0]:.3f} * BMI")

# %%
# 얼마나 좋을까요? 테스트용 환자를 떼어 놓고, 항상 학습용 환자의 평균을 예측하는
# 기준선과 비교합니다. R^2 = 1 - MSE / 기준선 MSE.
X_train, X_test, y_train, y_test = train_test_split(data.data, y, random_state=0)
baseline_mse = np.mean((y_test - y_train.mean()) ** 2)
print(f"baseline (always the average): test MSE {baseline_mse:.0f}")
bmi_only = LinearRegression().fit(X_train[:, [2]], y_train)
all_ten = LinearRegression().fit(X_train, y_train)
for name, pred in [("BMI only", bmi_only.predict(X_test[:, [2]])),
                   ("all 10 features", all_ten.predict(X_test))]:
    mse = np.mean((y_test - pred) ** 2)
    print(f"{name:16} test MSE {mse:5.0f}   R^2 = {1 - mse / baseline_mse:.2f}")

# %%
# 규제: 큰 가중치에 벌점을 줍니다. 벌점이 특징을 공평하게 다루도록 특징을 먼저
# 표준화합니다. Ridge는 모든 가중치를 줄이고, Lasso는 일부를 0으로 만듭니다.
models = {"plain": LinearRegression(), "ridge (alpha=10)": Ridge(alpha=10), "lasso (alpha=5)": Lasso(alpha=5)}
print(f"{'feature':8}" + "".join(f"{name:>18}" for name in models))
weights = {}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(X_train, y_train)
    weights[name] = pipe[-1].coef_
for i, feature in enumerate(data.feature_names):
    print(f"{feature:8}" + "".join(f"{weights[name][i]:18.1f}" for name in models))
print("weights that are exactly 0 in lasso:", int(np.sum(weights["lasso (alpha=5)"] == 0)))
# 보통 회귀에서 s1과 s2의 가중치가 왜 그렇게 이상할까요? 두 열은 상관이 아주 커서
# (거의 같은 정보를 담고 있어서) 그렇습니다.
print(f"correlation of s1 and s2: {np.corrcoef(data.data[:, 4], data.data[:, 5])[0, 1]:.2f}")

# %%
# 환자들과 최소제곱 직선을 그립니다.
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(bmi, y, s=10, alpha=0.5, color="#4f46c8", label="patients")
grid = np.linspace(bmi.min(), bmi.max(), 2)
ax.plot(grid, w_exact[0] + w_exact[1] * grid, color="#d9480f", linewidth=2, label="least-squares line")
ax.set_xlabel("body-mass index (kg/m²)")
ax.set_ylabel("disease progression after 1 year")
ax.legend()
fig.tight_layout()
fig.savefig("linreg.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 경사하강법 반복문에서 걸음 크기 0.1을 1.2로 바꿔 보세요. MSE는 어떻게
# 되나요? (미적분 장의 학습률 이야기와 비교해 보세요.)
