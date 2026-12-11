# 경사하강법: 내리막으로 걷기
# 이 과목의 거의 모든 모델은 같은 방식으로 배웁니다. 자기 오차의 기울기를 재고,
# 내리막 쪽으로 작게 한 걸음 옮기고, 이것을 되풀이합니다. NumPy만으로 해 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np


# slope_and_derivative.py의 골짜기. 가장 낮은 점은 x = 3입니다.
def f(x):
    return (x - 3) ** 2 + 1


# f의 도함수: x에서의 기울기.
def df(x):
    return 2 * (x - 3)


# %%
# 손으로 한 걸음. x = 0에서 학습률 0.1로 출발합니다.
x = 0.0
learning_rate = 0.1
slope = df(x)
x = x - learning_rate * slope
print("slope at x=0:", slope, "-> new x:", round(x, 4))

# 새 자리에서 두 번째 걸음.
slope = df(x)
x = x - learning_rate * slope
print("slope at x=0.6:", round(slope, 4), "-> new x:", round(x, 4))

# %%
# 같은 규칙을 여러 번 되풀이합니다. 학습률 네 가지로.
def descend(learning_rate, x=0.0, steps=8):
    path = [x]
    for _ in range(steps):
        x = x - learning_rate * df(x)
        path.append(x)
    return path


for lr in [0.1, 0.5, 0.9, 1.1]:
    path = descend(lr)
    print(f"lr={lr:<4} x: " + " ".join(f"{p:6.2f}" for p in path))

# %%
# 각 실행을 곡선 위에 그립니다. 숫자는 걸음의 순서입니다.
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, lr in zip(axes, [0.1, 0.5, 0.9, 1.1]):
    path = np.array(descend(lr))
    left, right = min(path.min(), 0) - 1, max(path.max(), 6) + 1
    xs = np.linspace(left, right, 300)
    ax.plot(xs, f(xs), color="lightgray", lw=2)
    ax.plot(path, f(path), "o-", color="tab:red", markersize=4, lw=1)
    for i in range(4):
        if i == 0 or path[i] != path[i - 1]:
            ax.annotate(str(i), (path[i], f(path[i])), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title(f"learning rate {lr}")
    ax.set_xlabel("x")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("learning_rates.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 입력이 두 개: 길고 좁은 그릇 f(x, y) = x^2 + 10y^2.
# 그래디언트는 두 기울기를 벡터 하나로 모은 것입니다: (2x, 20y).
def bowl(p):
    x, y = p
    return x ** 2 + 10 * y ** 2


def gradient(p):
    x, y = p
    return np.array([2 * x, 20 * y])


p = np.array([4.0, 1.5])
print("height at (4, 1.5):", bowl(p))
print("gradient at (4, 1.5):", gradient(p))
step = p - 0.09 * gradient(p)
print("one step against the gradient:", step.round(4), "height", round(float(bowl(step)), 4))

# %%
# 학습률 0.09로 서른 걸음.
trail = [p]
for _ in range(30):
    p = p - 0.09 * gradient(p)
    trail.append(p)
trail = np.array(trail)
for i in [0, 1, 2, 3, 10, 30]:
    print(f"step {i:2}: x = {trail[i][0]:7.4f}   y = {trail[i][1]:7.4f}   height {bowl(trail[i]):8.4f}")

# %%
# 등고선 지도 위의 경로 (고리 하나가 높이 하나, 등산 지도처럼).
xs, ys = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-2, 2, 200))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.contour(xs, ys, xs ** 2 + 10 * ys ** 2, levels=15, cmap="viridis", linewidths=0.8)
ax.plot(trail[:, 0], trail[:, 1], "o-", color="#d9480f", markersize=3, label="gradient descent, learning rate 0.09")
ax.plot(0, 0, "*", color="black", markersize=10, label="lowest point")
ax.set_aspect("equal")
ax.set_title("Gradient descent on f(x, y) = x² + 10y²")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("gd_path.png", dpi=120)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 2차원 학습률을 0.09에서 0.11로 바꿔 다시 실행해 보세요.
# y를 지켜보세요. 기울기 20y를 써서 보이는 현상을 설명할 수 있나요?
