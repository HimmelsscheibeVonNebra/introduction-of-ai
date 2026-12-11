# matplotlib로 그래프 그리기
# 먼저 작은 꺾은선 그래프로 기본 틀을 익히고, 그다음 신경망 장에서 다시 만날
# 활성화 함수 세 개를 그립니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# 한 주 동안 공부한 시간.
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
hours = [1.0, 2.5, 2.0, 3.0, 1.5, 4.0, 0.5]

# 모든 그래프의 기본 틀: 그림(fig)과 축 한 벌(ax)을 만들고, ax 위에 그리고,
# 모든 것에 이름을 붙인 다음, 화면에 보이거나 파일로 저장합니다.
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(days, hours, marker="o")
ax.set_xlabel("day")
ax.set_ylabel("hours studied")
ax.set_title("My study week")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("study_week.png", dpi=110)
print("total hours:", sum(hours))
# notebook-only: plt.show()

# %%
# 매끄러운 곡선은 아주 많은 점을 짧은 직선으로 이은 것입니다.
# np.linspace(-5, 5, 201)은 -5부터 5까지 고르게 떨어진 숫자 201개를 만듭니다.
x = np.linspace(-5, 5, 201)
print("x has", len(x), "points:", x[:3], "...", x[-1])
functions = {
    "sigmoid": 1 / (1 + np.exp(-x)),
    "tanh": np.tanh(x),
    "ReLU": np.maximum(0, x),
}

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
for name, y in functions.items():
    ax.plot(x, y, label=name, linewidth=2)
ax.axhline(0, color="gray", linewidth=0.5)
ax.axvline(0, color="gray", linewidth=0.5)
ax.set_ylim(-1.5, 3)
ax.set_xlabel("input x")
ax.set_ylabel("output")
ax.set_title("Activation functions")
ax.legend()
fig.tight_layout()
fig.savefig("activations.png", dpi=120)
print("saved activations.png")
# notebook-only: plt.show()

# %%
# 곡선마다 값 세 개를 읽습니다: x = -5(첫 점), 0(가운데), 5(마지막 점)에서.
for name, y in functions.items():
    print(f"{name:8} f(-5)={y[0]:6.3f}  f(0)={y[100]:6.3f}  f(5)={y[-1]:6.3f}")

# %%
# 해 보기: softplus(x) = log(1 + e^x)를 딕셔너리에 추가하고 (np.log(1 + np.exp(x)))
# 그래프를 다시 그려 보세요. 어느 곡선과 닮았고, 어디서 다른가요?
