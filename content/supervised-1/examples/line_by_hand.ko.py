# 직선을 손으로 맞추기
# 학생 다섯 명의 공부 시간과 시험 점수. 어떤 직선이 가장 잘 맞을까요?
# 후보 직선 세 개를 평균제곱오차로 채점하고, 가장 좋은 직선("최소제곱")을 한 단계씩
# 계산한 다음 NumPy로 확인합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

hours = np.array([1, 2, 3, 4, 5])
score = np.array([52, 55, 61, 64, 68])


def mse(intercept, slope):
    # 직선으로 예측한 다음, 틀린 정도를 제곱해서 평균을 냅니다.
    predicted = intercept + slope * hours
    errors = score - predicted
    return np.mean(errors ** 2)


# %%
# 짐작 두 개를 학생별로 하나씩 확인합니다.
for name, intercept, slope in [("guess A", 50, 3), ("guess B", 45, 5)]:
    predicted = intercept + slope * hours
    print(f"{name}: score = {intercept} + {slope} * hours")
    print("   predicted:", predicted, "  errors:", score - predicted,
          "  squared:", (score - predicted) ** 2, "  MSE:", mse(intercept, slope))

# %%
# 최소제곱 직선을 한 단계씩.
x_mean = hours.mean()
y_mean = score.mean()
dx = hours - x_mean                  # 각 x가 x의 평균에서 얼마나 떨어져 있는지
dy = score - y_mean                  # 각 y가 y의 평균에서 얼마나 떨어져 있는지
print("x mean", x_mean, "| y mean", y_mean)
print("dx:", dx, "  dy:", dy, "  dx*dy:", dx * dy, "  dx*dx:", dx * dx)
slope = np.sum(dx * dy) / np.sum(dx * dx)
intercept = y_mean - slope * x_mean
print(f"slope = {np.sum(dx * dy)} / {np.sum(dx * dx)} = {slope:.1f}")
print(f"intercept = {y_mean} - {slope:.1f} * {x_mean} = {intercept:.1f}")
print(f"least squares: score = {intercept:.1f} + {slope:.1f} * hours, MSE {mse(intercept, slope):.2f}")

# %%
# NumPy로 확인하고, 6시간 공부하는 새 학생의 점수를 예측합니다.
check_slope, check_intercept = np.polyfit(hours, score, 1)
print(f"np.polyfit gives slope {check_slope:.1f}, intercept {check_intercept:.1f}")
print(f"prediction for 6 hours: {intercept + slope * 6:.1f}")

# %%
# 점들과 직선을 그리고, 각 오차를 빨간 세로 선분으로 표시합니다.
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
# 해 보기: 마지막 점수를 68에서 80으로 바꿔 보세요 (유별난 학생 한 명). 기울기와
# MSE가 얼마나 변하나요? 제곱을 하기 때문에 큰 오차가 크게 반영됩니다.
