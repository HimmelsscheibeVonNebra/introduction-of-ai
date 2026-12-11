# 손글씨 숫자 위의 변분 오토인코더(VAE)
# 인코더는 8x8 숫자 그림을 숫자 2개짜리 코드로 눌러 담고, 디코더는 그 코드를 다시 그림으로 되돌립니다.
# 학습 뒤에는 무작위 코드를 디코딩해 새 숫자를 그리고, 한 숫자에서 다른 숫자로 부드럽게 걸어가 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F

# 난수 씨앗을 고정해서, 실행할 때마다 똑같은 숫자가 나오게 합니다.
torch.manual_seed(0)

# %%
# 손글씨 숫자 그림 1797장을 불러옵니다. 한 장은 8 x 8 = 64개의 픽셀이고 밝기는 0~16입니다.
# 16으로 나눠서 밝기를 0~1로 맞춥니다.
digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
labels = digits.target   # 각 그림의 실제 숫자. 그림에 색을 입힐 때만 쓰고, 학습에는 쓰지 않습니다
print("pictures:", X.shape[0], " numbers per picture:", X.shape[1])

# 각 그림의 "코드"는 숫자 2개뿐입니다. 아주 빡빡하게 눌러 담는 셈입니다.
LATENT = 2

# %%
# VAE의 두 가지 아이디어를, 코드로 쓰기 전에 작은 숫자로 손계산해 봅니다.
# 1) 인코더는 코드 하나를 내놓는 것이 아니라, 코드 숫자마다 평균과 "로그 분산"을 내놓습니다.
mu_demo = torch.tensor([1.0, -0.5])
logvar_demo = torch.tensor([0.0, -1.0])
sigma_demo = torch.exp(0.5 * logvar_demo)     # 표준편차 = 가능한 코드들의 구름이 얼마나 넓은지
print("sigma =", [round(s, 3) for s in sigma_demo.tolist()])

# 2) 재매개변수화 기법: 코드를 "평균 + 시그마 * (표준 난수)"로 뽑습니다.
#    직접 확인할 수 있도록 난수를 우리가 골랐습니다(0.5와 -1.0).
eps_demo = torch.tensor([0.5, -1.0])
z_demo = mu_demo + sigma_demo * eps_demo
print("z = mu + sigma * eps =", [round(v, 3) for v in z_demo.tolist()])

# 3) KL 항은 이 구름이 표준 종 모양 곡선(평균 0, 퍼짐 1)에서 얼마나 떨어져 있는지 잽니다.
#    코드 숫자마다: -0.5 * (1 + logvar - mu^2 - exp(logvar)).
kl_each = -0.5 * (1 + logvar_demo - mu_demo ** 2 - logvar_demo.exp())
print("KL per code number =", [round(k, 3) for k in kl_each.tolist()], " total =", round(kl_each.sum().item(), 3))

# %%
# 작은 신경망으로 만든 VAE. 인코더, "mu"와 "logvar" 머리, 디코더의 세 부분입니다.
class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        # 인코더: 픽셀 64개 -> 숫자 128개(은닉층).
        self.enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
        # 머리 두 개가 은닉층을 읽습니다. 하나는 코드의 평균, 하나는 로그 분산을 냅니다.
        self.mu = nn.Linear(128, LATENT)
        self.logvar = nn.Linear(128, LATENT)
        # 디코더: 코드 숫자 2개 -> 은닉 숫자 128개 -> 픽셀 64개.
        self.dec = nn.Sequential(nn.Linear(LATENT, 128), nn.ReLU(), nn.Linear(128, 64))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        # 시그모이드는 각 출력을 0~1로 눌러 줍니다. 픽셀 밝기처럼요
        return torch.sigmoid(self.dec(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        # 재매개변수화 기법: 무작위성은 학습되는 부분 밖의 randn_like에서 옵니다.
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


# %%
# 손실은 두 부분입니다. 합쳐서 "마이너스 ELBO"라고 부르며, 작을수록 좋습니다.
def elbo_terms(x, x_hat, mu, logvar):
    # 부분 1: 그림을 얼마나 엉터리로 다시 그렸나? (픽셀에 대해 합, 그림에 대해 평균)
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / len(x)
    # 부분 2: 코드가 표준 종 모양 곡선에서 얼마나 떨어져 있나? (손계산에서 본 KL 항)
    kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp()) / len(x)
    return recon, kl


# %%
# 학습: 그림을 섞어서 128장씩 보여 주고, 전체 데이터를 200바퀴(에포크) 돕니다.
model = VAE()
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
for epoch in range(1, 201):
    order = torch.randperm(len(X))                 # 에포크마다 새로 섞은 순서
    for i in range(0, len(X), 128):
        x = X[order[i:i + 128]]                    # 슬라이싱: 다음 그림 128장
        x_hat, mu, logvar = model(x)
        recon, kl = elbo_terms(x, x_hat, mu, logvar)
        loss = recon + kl                          # = 마이너스 ELBO
        opt.zero_grad()
        loss.backward()
        opt.step()
    if epoch in (1, 10, 50, 200):
        # 전체 그림으로 측정합니다. no_grad는 "재기만 하고 배우지는 않는다"는 뜻입니다.
        with torch.no_grad():
            x_hat, mu, logvar = model(X)
            recon, kl = elbo_terms(X, x_hat, mu, logvar)
        print(f"epoch {epoch:3}: reconstruction {recon.item():6.2f}  KL {kl.item():5.2f}  -ELBO {recon.item() + kl.item():6.2f} (per image)")

# %%
# 숫자 종류마다 2차원 코드 공간의 어디에 자리 잡았을까요? 숫자별로 코드의 평균을 냅니다.
with torch.no_grad():
    mu, _ = model.encode(X)
mu = mu.numpy()
print("\nmean latent code per digit:")
for d in range(10):
    m = mu[labels == d].mean(axis=0)
    print(f"  {d}: ({m[0]:5.2f}, {m[1]:5.2f})")

# %%
# 생성: 표준 종 모양 곡선에서 뽑은 무작위 코드 16개를 디코딩합니다.
# 그다음 "0"의 평균 코드에서 "7"의 평균 코드까지 직선으로 걸으며, 도중의 8개 지점을 디코딩합니다.
with torch.no_grad():
    samples = model.decode(torch.randn(16, LATENT)).numpy().reshape(-1, 8, 8)
    a, b = torch.tensor(mu[labels == 0].mean(0)), torch.tensor(mu[labels == 7].mean(0))
    path = torch.stack([a + t * (b - a) for t in np.linspace(0, 1, 8)])
    walk = model.decode(path).numpy().reshape(-1, 8, 8)

# %%
# 그림 한 장으로 그립니다: 코드 공간(왼쪽), 새 숫자(가운데), 0에서 7로 가는 길(오른쪽).
fig = plt.figure(figsize=(11, 4))
gs = fig.add_gridspec(4, 13)
ax = fig.add_subplot(gs[:, 0:4])
sc = ax.scatter(mu[:, 0], mu[:, 1], c=labels, cmap="tab10", s=5)
fig.colorbar(sc, ax=ax, ticks=range(10))
ax.set_title("latent codes (colour = digit)")
for k in range(16):
    ax = fig.add_subplot(gs[k // 4, 5 + k % 4])
    ax.imshow(samples[k], cmap="gray_r")
    ax.axis("off")
    if k == 1:
        ax.set_title("new digits from random z", loc="left", fontsize=9)
for k in range(8):
    ax = fig.add_subplot(gs[k // 2, 10 + k % 2])
    ax.imshow(walk[k], cmap="gray_r")
    ax.axis("off")
    if k == 0:
        ax.set_title("walk 0 -> 7", loc="left", fontsize=9)
fig.savefig("vae_digits.png", dpi=100)  # script-only
print("saved vae_digits.png")
# notebook-only: plt.show()

# %%
# 해 보기: LATENT = 8로 바꿔 보세요(그림은 더 선명하지만 코드 공간은 더 이상 그릴 수 없습니다).
# 또는 손실을 "loss = recon"으로 바꿔(KL 항 없음) 다시 생성해 보세요. KL 항이 없으면 새 숫자는 어디서 나올까요?
