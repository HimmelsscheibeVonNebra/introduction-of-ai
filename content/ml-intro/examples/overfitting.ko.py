# 과소적합, 과적합, 그리고 데이터를 따로 떼어 두는 이유
# 사인 곡선에서 뽑은 잡음 섞인 점 20개에 점점 유연해지는 곡선(0차에서 15차 다항식)을
# 맞춥니다. 곡선이 유연해질수록 학습 오차는 계속 줄지만, 새 데이터의 오차는 그렇지
# 않습니다. 이 차이가 과적합입니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)


def true_function(x):
    return np.sin(2 * np.pi * x)


# 같은 과정에서 뽑은 서로 다른 세 데이터 묶음:
x_train = np.sort(rng.random(20))                                   # 곡선을 맞추는 데 사용
y_train = true_function(x_train) + rng.normal(0, 0.25, size=20)
x_test = rng.random(200)                                            # 마지막 보고용
y_test = true_function(x_test) + rng.normal(0, 0.25, size=200)
x_val = rng.random(20)                                              # 차수를 고르는 데 사용
y_val = true_function(x_val) + rng.normal(0, 0.25, size=20)


def mse(y, y_hat):
    # 평균제곱오차: 오차를 제곱한 값들의 평균.
    return float(np.mean((y - y_hat) ** 2))


# %%
# 1차 다항식은 직선입니다: y = a*x + b.
a, b = np.polyfit(x_train, y_train, 1)
print(f"degree 1 fit: y = {a:.2f} * x + {b:.2f}")

# %%
# 0차부터 15차까지 모두 맞추고, 세 묶음에서 각각 오차를 잽니다.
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
# 차수는 검증 세트로 고르고, 테스트 오차는 마지막에 딱 한 번만 보고합니다.
chosen = min(valid_err, key=valid_err.get)
print(f"degree chosen on validation data: {chosen}")
print(f"its test MSE (reported once, at the end): {mse(y_test, np.polyval(fits[chosen], x_test)):.3f}")

# %%
# 세 가지 차수(1, 4, 15)의 곡선을 그림으로 그립니다.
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
# 해 보기: 20개 대신 학습 점 200개를 쓰세요 (x_train과 y_train 줄의 20을 둘 다 바꿉니다).
# 15차는 여전히 과적합하나요?
