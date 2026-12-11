# 노이즈를 한 단계씩, 그리고 한 번에 더하기
# 확산 모델의 순방향 과정: 한 단계마다 그림을 조금 줄이고 무작위 노이즈를 조금 더합니다.
# 점 하나로 손계산하고, 한 번에 건너뛰는 공식을 확인한 뒤, 점들과 작은 숫자 그림이 점점 노이즈에 묻히는 모습을 그립니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

# 씨앗(seed)을 고정한 난수 생성기. 실행할 때마다 똑같은 숫자가 나오게 합니다.
rng = np.random.default_rng(0)

# %%
# 노이즈 한 단계를 손으로. 점 하나 x0 = (2, 1)과 노이즈 양 beta = 0.1을 잡습니다.
# 새 점 = sqrt(1 - beta) * 옛 점 + sqrt(beta) * 노이즈. 여기서 "노이즈"는 무작위 숫자 한 쌍입니다.
x0 = np.array([2.0, 1.0])
beta = 0.1
noise = np.array([0.5, -1.0])          # 계산을 확인할 수 있도록 "무작위" 숫자를 우리가 직접 골랐습니다
x1 = np.sqrt(1 - beta) * x0 + np.sqrt(beta) * noise
print("sqrt(1 - beta) =", round(float(np.sqrt(1 - beta)), 3), "  sqrt(beta) =", round(float(np.sqrt(beta)), 3))
print("x0 =", x0, " x1 =", np.round(x1, 3))

# %%
# 노이즈 일정: 단계마다 beta 값을 하나씩 적은 목록. 여기서는 5단계이고, 뒤로 갈수록 노이즈가 셉니다.
betas = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
alphas = 1 - betas                     # 단계마다 남는 비율(제곱근을 씌우기 전)
alpha_bar = np.cumprod(alphas)         # alpha_bar[t] = alphas[0] * alphas[1] * ... * alphas[t]
print("step  beta  alpha  alpha_bar  signal=sqrt(alpha_bar)  noise=sqrt(1-alpha_bar)")
for t in range(5):
    print(f"{t + 1:4}  {betas[t]:.1f}   {alphas[t]:.1f}   {alpha_bar[t]:.4f}      {np.sqrt(alpha_bar[t]):.3f}                   {np.sqrt(1 - alpha_bar[t]):.3f}")

# %%
# 한 번에 건너뛰는 공식: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise.
# 위와 같은 x0, 같은 노이즈로 3단계를 손으로 계산합니다.
t = 2                                  # Python은 0부터 세므로 번호 2가 3단계입니다
jump = np.sqrt(alpha_bar[t]) * x0 + np.sqrt(1 - alpha_bar[t]) * noise
print("jump straight to step 3:", np.round(jump, 3))

# %%
# 한 번에 건너뛰는 것이 정말 작은 세 걸음과 같을까요? 숫자 2.0의 사본 20000개로 시험해 봅니다.
# 한 걸음씩 가면 매번 새 노이즈를 쓰므로 값 하나하나는 다르지만, 평균과 퍼짐은 같아야 합니다.
copies = np.full(20000, 2.0)
for t in range(3):
    copies = np.sqrt(1 - betas[t]) * copies + np.sqrt(betas[t]) * rng.standard_normal(20000)
print(f"three small steps: mean {copies.mean():.3f}, spread {copies.std():.3f}")
print(f"one jump formula : mean {np.sqrt(alpha_bar[2]) * 2.0:.3f}, spread {np.sqrt(1 - alpha_bar[2]):.3f}")

# %%
# 이제 작은 50단계의 더 긴 일정과, 노이즈를 입힐 두 가지: 점 300개로 된 고리와 8x8 숫자 그림입니다.
T = 50
betas = np.linspace(0.005, 0.15, T)
alpha_bar = np.cumprod(1 - betas)
angle = rng.uniform(0, 2 * np.pi, 300)
ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)                    # 반지름 1인 원 위의 점 300개
digit = load_digits().images[0] / 8.0 - 1.0                                # 이제 픽셀 값은 -1에서 +1까지입니다
steps = [0, 5, 10, 20, 35, 50]
for t in steps[1:]:
    print(f"after {t:2} steps: signal left {np.sqrt(alpha_bar[t - 1]):.3f}, noise {np.sqrt(1 - alpha_bar[t - 1]):.3f}")

# %%
# 고른 단계마다 윗줄(점)과 아랫줄(그림)을 그립니다. 각각 한 번에 건너뛰어 만든 것입니다.
fig, axes = plt.subplots(2, len(steps), figsize=(12, 4.6))
for col, t in enumerate(steps):
    keep = 1.0 if t == 0 else np.sqrt(alpha_bar[t - 1])
    spread = 0.0 if t == 0 else np.sqrt(1 - alpha_bar[t - 1])
    pts = keep * ring + spread * rng.standard_normal(ring.shape)
    img = keep * digit + spread * rng.standard_normal(digit.shape)
    axes[0, col].scatter(pts[:, 0], pts[:, 1], s=4, color="#4f46c8")
    axes[0, col].set_xlim(-3, 3)
    axes[0, col].set_ylim(-3, 3)
    axes[0, col].set_aspect("equal")
    axes[0, col].set_title(f"step {t}")
    axes[1, col].imshow(img, cmap="gray_r", vmin=-2, vmax=2)
    axes[1, col].axis("off")
fig.tight_layout()
fig.savefig("noising_by_hand.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 일정을 바꿔 보세요(예: betas = np.linspace(0.005, 0.05, T)). 50단계 뒤에 고리가 얼마나 남을까요?
# 그리고 생각해 보세요. 신경망이 작은 한 단계만 되돌릴 수 있다면, 마지막 그림에서 첫 그림까지 걸어서 돌아올 수 있을까요?
