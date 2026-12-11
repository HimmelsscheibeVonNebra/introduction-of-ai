# 가이던스를 쓰는 작은 확산 모델
# 순방향 과정: 데이터에 노이즈를 조금씩, 한 단계씩 더해 결국 노이즈만 남깁니다.
# 학습: 더해진 노이즈를 알아맞히도록 신경망을 학습합니다. 생성: 순수한 노이즈에서 시작해 알아맞힌 노이즈를 한 단계씩 걷어 냅니다.
# 데이터는 두 개의 반달 모양을 이루는 2차원 점이고, 신경망에게는 어느 반달인지도 알려 줍니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import make_moons
from torch import nn

# 난수 씨앗을 고정해서, 실행할 때마다 똑같은 숫자가 나오게 합니다.
torch.manual_seed(0)

# %%
# 학습 데이터: 두 반달 위의 점 4000개. 레이블은 0(한 반달) 또는 1(다른 반달)입니다.
# 점들을 옮기고 늘려서 중심이 0, 퍼짐이 대략 1이 되게 합니다. 퍼짐 1인 노이즈와 맞추기 위해서입니다.
X_np, y_np = make_moons(n_samples=4000, noise=0.05, random_state=0)
X = torch.tensor((X_np - X_np.mean(0)) / X_np.std(0), dtype=torch.float32)
y = torch.tensor(y_np)
print("points:", X.shape[0], " numbers per point:", X.shape[1])

# %%
# 노이즈 일정: 100단계. beta는 단계마다 더하는 노이즈의 양입니다.
# alpha_bar[t]는 t단계까지 (1 - beta)를 모두 곱한 값으로, 원래 신호가 얼마나 남았는지를 나타냅니다.
T = 100
betas = torch.linspace(1e-4, 0.2, T)
alphas = 1 - betas
alpha_bar = torch.cumprod(alphas, dim=0)
print(f"signal left after t=10: {alpha_bar[9].sqrt():.3f}, t=50: {alpha_bar[49].sqrt():.3f}, t=100: {alpha_bar[-1].sqrt():.3f}")


# %%
# 노이즈 제거기는 작은 신경망입니다. 노이즈 낀 점, 단계 번호 t, 반달 레이블 c를 받아서
# "더해진 노이즈는 이것일 것이다"라는 추측을 내놓습니다. 레이블 2는 "레이블 없음"입니다.
class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        # 임베딩은 단계 번호(또는 레이블)마다 학습되는 숫자 목록입니다. 신경망에게 주는 "이름표"인 셈입니다.
        self.t_emb = nn.Embedding(T, 32)
        self.c_emb = nn.Embedding(3, 32)
        self.net = nn.Sequential(nn.Linear(2 + 32, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x, t, c):
        # 점(숫자 2개)과 이름표(숫자 32개)를 나란히 이어 붙인 다음 신경망에 넣습니다.
        return self.net(torch.cat([x, self.t_emb(t) + self.c_emb(c)], dim=1))


# %%
# 학습. 한 번에: 진짜 점 256개를 뽑고, 15%는 레이블을 숨기고(나중에 가이던스에 필요합니다),
# 점마다 무작위 단계 t를 고르고, 한 번에 건너뛰는 공식으로 t단계까지 곧장 가서,
# 신경망에게 노이즈를 알아맞히게 합니다. 손실은 추측과 진짜 노이즈의 차이를 제곱해 평균 낸 값입니다.
model = Denoiser()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for step in range(1, 4001):
    idx = torch.randint(len(X), (256,))
    x0, c = X[idx], y[idx].clone()
    c[torch.rand(256) < 0.15] = 2                    # 점의 약 15%는 레이블을 "없음"으로 바꿉니다
    t = torch.randint(T, (256,))
    eps = torch.randn_like(x0)                       # 진짜 노이즈
    xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * eps
    loss = ((model(xt, t, c) - eps) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 1000, 4000):
        print(f"step {step:4}: noise-prediction loss {loss.item():.3f}")


# %%
# 생성: 순수한 노이즈에서 시작해 100단계에서 1단계까지 거꾸로 걸어 내려옵니다. 단계마다 신경망이 노이즈를 추측하면
# 그중 조금을 빼고, (마지막 단계만 빼고) 새 무작위성을 조금 더합니다.
# 가이던스: 레이블이 있을 때와 없을 때 두 번 물어보고, 추측을 "있을 때 빼기 없을 때" 방향으로 더 밀어 줍니다.
@torch.no_grad()
def sample(n, cls, guidance=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)               # 순수한 노이즈에서 시작
    c = torch.full((n,), cls)
    none = torch.full((n,), 2)
    for t in reversed(range(T)):
        tt = torch.full((n,), t)
        eps = model(x, tt, c)
        if guidance:
            eps = eps + guidance * (eps - model(x, tt, none))
        x = (x - betas[t] / (1 - alpha_bar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn(n, 2, generator=g)
    return x


# 점수표: 생성된 점 중 가장 가까운 진짜 점이 요청한 반달에 속하는 비율은 얼마이고,
# 생성된 점은 가장 가까운 진짜 점에서 평균 얼마나 떨어져 있는가?
def on_correct_moon(points, cls):
    d = torch.cdist(points, X)
    return (y[d.argmin(1)] == cls).float().mean().item(), d.min(1).values.mean().item()


# %%
# 가이던스 세기 세 가지로 반달 0을 요청하고 결과를 채점합니다.
print("\nasked for moon 0:")
results = {}
for w in [0.0, 1.0, 3.0]:
    pts = sample(1000, 0, guidance=w)
    results[w] = pts
    frac, dist = on_correct_moon(pts, 0)
    print(f"  guidance {w:3.1f}: {frac:.1%} on the requested moon, mean distance to real data {dist:.3f}")

# %%
# 그리기: 학습 데이터, 레이블 없이 만든 표본, 가이던스 0과 3으로 만든 반달 0의 표본.
uncond = sample(1000, 2, seed=1)
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
panels = [("training data", X, y), ("no class given", uncond, None),
          ("moon 0, guidance 0", results[0.0], None), ("moon 0, guidance 3", results[3.0], None)]
for ax, (title, pts, col) in zip(axes, panels):
    if col is None:
        ax.scatter(pts[:, 0], pts[:, 1], s=2, color="#4f46c8")
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=2, c=col, cmap="coolwarm")
    ax.set_title(title)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("diffusion_2d.png", dpi=100)  # script-only
print("saved diffusion_2d.png")
# notebook-only: plt.show()

# %%
# 해 보기: 가이던스를 10으로 해 보거나, T = 20단계로 줄여 보세요(betas를 linspace(1e-4, 0.5, T)로 바꿉니다). 무엇이 먼저 망가질까요?
# 신경망은 "반달"의 공식을 배운 적이 없습니다. 노이즈 세기마다 어느 방향이 데이터로 돌아가는 길인지를 배웠을 뿐입니다.
# 가이던스가 약간 있으면 엉뚱한 점이 사라지고, 너무 많으면(3) 끝을 넘어가는 가는 호로 지나치게 날카로워집니다.
