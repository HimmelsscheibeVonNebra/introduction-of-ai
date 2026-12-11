# 기울기와 미분
# 곡선의 한 점은 얼마나 가파를까? 곡선 위 두 점 사이의 기울기를 재고, 두 번째 점을
# 첫 번째 점 쪽으로 점점 더 가까이 옮겨 봅니다. 기울기들이 다가가는 숫자가
# 바로 미분입니다.

# %%
import math

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np


# 우리의 곡선: 가장 낮은 점이 x = 3에 있는 골짜기.
def f(x):
    return (x - 3) ** 2 + 1


# 값의 표: x를 넣으면 f(x)가 나옵니다.
for x in range(7):
    print(f"x = {x}   f(x) = {f(x)}")

# %%
# 곡선 위 두 점 사이의 기울기: f가 올라간 만큼을
# 오른쪽으로 움직인 만큼으로 나눕니다("올라간 높이 ÷ 간 거리").
def slope_between(x1, x2):
    return (f(x2) - f(x1)) / (x2 - x1)


print("slope from x=3 to x=5:", slope_between(3, 5))

# %%
# 첫 번째 점은 x = 5에 두고, 두 번째 점을 매번 더 가까이 옮깁니다.
# h는 두 점 사이의 거리입니다.
x = 5
for h in [2, 1, 0.1, 0.01, 0.001]:
    print(f"h = {h:<6} slope from x=5 to x={x + h:<6} = {slope_between(x, x + h):.4f}")

# %%
# 기울기들이 4에 자리 잡습니다. 이것이 정확히 x = 5 "에서의" 곡선의 가파름입니다.
# 이 숫자가 미분이고, f'(5)라고 씁니다.
# 컴퓨터는 x의 양쪽으로 아주 작은 한 걸음씩 가 보면 매우 가까운 값을 얻습니다
# ("중앙 차분"):
def numerical_derivative(func, x, h=0.0001):
    return (func(x + h) - func(x - h)) / (2 * h)


# 대수로 구하면 f의 도함수는 공식 f'(x) = 2(x - 3)입니다.
def df(x):
    return 2 * (x - 3)


# 공식과 작은 걸음 추정값은 어디서나 일치합니다.
for x in [0, 3, 5]:
    print(f"x = {x}: formula {df(x):7.4f}   tiny step {numerical_derivative(f, x):7.4f}")

# %%
# 미분 공식 세 가지를, 각각 작은 걸음으로 확인합니다.


def cube(x):
    return x ** 3


def square_of_line(x):
    return (2 * x + 1) ** 2


# 거듭제곱 공식: x^3의 도함수는 3x^2. x = 2에서는 3 * 4 = 12.
print(f"x^3 at x=2:      rule {3 * 2 ** 2:.4f}   tiny step {numerical_derivative(cube, 2):.4f}")
# 숫자 e: e^x는 미분해도 자기 자신. x = 1에서는 둘 다 e = 2.718...
print(f"e^x at x=1:      rule {math.exp(1):.4f}   tiny step {numerical_derivative(math.exp, 1):.4f}")
# 연쇄 법칙: (2x + 1)^2의 도함수는 2(2x + 1) * 2. x = 1에서는 2 * 3 * 2 = 12.
print(f"(2x+1)^2 at x=1: rule {2 * (2 * 1 + 1) * 2:.4f}   tiny step {numerical_derivative(square_of_line, 1):.4f}")

# %%
# 그림: 점 (5, f(5))와 h만큼 오른쪽에 있는 두 번째 점을 지나는 직선들.
# h가 줄어들수록 직선이 접선 쪽으로 돌아갑니다. 접선은 x = 5에서 곡선에
# 살짝 닿기만 하는 직선이고, 기울기는 f'(5) = 4입니다.
xs = np.linspace(0, 7.5, 200)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.plot(xs, f(xs), color="black", lw=2, label="f(x) = (x - 3)² + 1")
for h, color in [(2, "#c5d8f0"), (1, "#7fa7dc"), (0.5, "#3b74c4")]:
    s = slope_between(5, 5 + h)
    ax.plot(xs, f(5) + s * (xs - 5), color=color, lw=1.5, label=f"h = {h}: slope {s:.1f}")
    ax.plot(5 + h, f(5 + h), "o", color=color)
ax.plot(xs, f(5) + df(5) * (xs - 5), "--", color="tab:red", lw=2, label="tangent: slope 4")
ax.plot(5, f(5), "o", color="tab:red", markersize=8)
ax.set_xlim(0, 7.5)
ax.set_ylim(-2, 20)
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=8)
ax.set_title("Slopes between two points approach the slope at x = 5")
fig.tight_layout()
fig.savefig("secants.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 곡선을 f(x) = x ** 2로 바꾸고, 실행하기 전에 x = 5에서의 기울기를
# 예측해 보세요. 그다음 h를 1e-12처럼 지나치게 작게 해 보세요. 무엇이 잘못되나요?
# 컴퓨터가 아주 작은 숫자를 다룰 때 왜 어려움을 겪을까요?
