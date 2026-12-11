# 작은 GAN: 위조범과 탐정
# 진짜 데이터는 고리 모양으로 놓인 8개의 작은 덩어리에 모인 점들입니다. 생성자(위조범)는 무작위 숫자를 가짜 점으로 바꿉니다.
# 판별자(탐정)는 점이 얼마나 진짜 같은지 점수를 매깁니다. 그다음 게임을 일부러 불공평하게 만들어 "모드 붕괴"를 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# %%
# 진짜 데이터: 8개 덩어리의 중심이 시계 숫자판처럼 반지름 1.5인 원 위에 놓입니다.
angles = torch.arange(8) * (2 * np.pi / 8)
centres = 1.5 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)


# 진짜 점 n개를 만드는 함수: 점마다 덩어리 하나를 고른 다음, 그 중심 주위에 작은 잡음을 더합니다.
def real_points(n):
    blob = torch.randint(8, (n,))
    return centres[blob] + 0.08 * torch.randn(n, 2)


torch.manual_seed(0)
print("three real points:")
print(real_points(3))

# %%
# 채점 규칙을 손으로 계산해 봅니다. 탐정 D는 모든 점에 "진짜일 확률"을 매깁니다.
# 이진 교차 엔트로피는 확률을 벌점으로 바꿉니다: -log(정답에 준 확률).
p_real_point = 0.8   # 진짜 점에 대한 D의 생각(정답은 "진짜")
p_fake_point = 0.3   # 가짜 점에 대한 D의 생각(정답은 "가짜"이므로 D는 낮은 숫자를 말해야 합니다)
penalty_real = -np.log(p_real_point)
penalty_fake = -np.log(1 - p_fake_point)
print(f"D's penalty on the real point: {penalty_real:.3f}")
print(f"D's penalty on the fake point: {penalty_fake:.3f}")
# 위조범은 반대를 원합니다. D가 가짜를 "진짜"라고 불러 주면 기쁘므로, 위조범의 벌점은 -log(p_fake_point)입니다.
print(f"forger's penalty: {-np.log(p_fake_point):.3f}  (big, because D was not fooled)")


# %%
# 두 신경망. 둘 다 작은 "다층 퍼셉트론"입니다. 숫자 층들 사이에 ReLU가 끼어 있습니다.
def make_networks():
    # G(생성자): 무작위 숫자 2개 입력 -> 숫자 2개 출력(가짜 점의 x와 y).
    G = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    # D(판별자): 점 하나 입력 -> 점수 1개 출력(높으면 "진짜 같다", 낮으면 "가짜 같다").
    D = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    return G, D


# %%
# 성적표: 가짜가 얼마나 좋은가? 가짜 2000개를 만들어 각각 어느 덩어리에 떨어지는지 봅니다.
def check(G, D):
    with torch.no_grad():
        fake = G(torch.randn(2000, 2))
        dist = torch.cdist(fake, centres)              # 모든 가짜에서 모든 중심까지의 거리
        nearest = dist.min(dim=1)                      # 가짜마다 가장 가까운 중심
        in_blob = nearest.values < 0.3                 # "덩어리 안"이라고 칠 만큼 가까운가
        per_blob = torch.bincount(nearest.indices[in_blob], minlength=8)   # 덩어리마다 가짜가 몇 개인지
        # D의 의견을 시그모이드 함수로 "진짜일 확률"로 바꿉니다
        d_real = torch.sigmoid(D(real_points(2000))).mean().item()
        d_fake = torch.sigmoid(D(fake)).mean().item()
    covered = int((per_blob > 40).sum())               # 가짜의 2%가 넘게 모이면 그 덩어리를 "덮었다"고 봅니다
    return in_blob.float().mean().item(), covered, d_real, d_fake


# %%
# 학습 게임. 한 판에 두 번의 차례가 있습니다. 먼저 탐정이 배우고, 그다음 위조범이 배웁니다.
def train(d_lr, steps, report_at, seed=0):
    torch.manual_seed(seed)
    G, D = make_networks()
    opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()                       # 시그모이드 + 이진 교차 엔트로피를 한 번에
    says_real = torch.ones(256, 1)                     # "진짜"라는 정답은 1로 씁니다
    says_fake = torch.zeros(256, 1)                    # "가짜"라는 정답은 0으로 씁니다
    for step in range(1, steps + 1):
        # 차례 1, 탐정: 진짜 점은 "진짜"로, 가짜 점은 "가짜"로 채점해야 합니다.
        real = real_points(256)
        fake = G(torch.randn(256, 2))
        loss_D = bce(D(real), says_real) + bce(D(fake.detach()), says_fake)   # detach: 이번 차례에는 G를 바꾸지 않습니다
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()
        # 차례 2, 위조범: D가 가짜를 "진짜"라고 부르도록 G를 바꿉니다.
        loss_G = bce(D(fake), says_real)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
        if step in report_at:
            in_blob, covered, d_real, d_fake = check(G, D)
            print(f"  step {step:4}: {in_blob:4.0%} of fakes in a blob, blobs covered {covered}/8, "
                  f"D says real {d_real:.2f}, fake {d_fake:.2f}")
    return G


# %%
# 공평한 게임: 두 선수가 같은 속도로 배웁니다(학습률 0.001).
print("balanced game (D learning rate 0.001)")
G_good = train(d_lr=1e-3, steps=3000, report_at=(1, 500, 1000, 2000, 3000))

# %%
# 불공평한 게임: 탐정이 10배 느리게 배우므로 형편없는 심판이 됩니다.
print("lazy detective (D learning rate 0.0001)")
G_lazy = train(d_lr=1e-4, steps=3000, report_at=(1000, 2000, 3000))

# %%
# 진짜 점과 두 위조범의 가짜를 나란히 그립니다. 주황색 + 표시는 덩어리의 중심입니다.
with torch.no_grad():
    pictures = [("real data", real_points(2000)),
                ("GAN, balanced game", G_good(torch.randn(2000, 2))),
                ("GAN, lazy detective", G_lazy(torch.randn(2000, 2)))]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, (title, pts) in zip(axes, pictures):
    ax.scatter(pts[:, 0], pts[:, 1], s=2, color="#4f46c8")
    ax.scatter(centres[:, 0], centres[:, 1], s=60, marker="+", color="#d9480f")
    ax.set_title(title)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig("gan_2d.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: train(...)의 seed를 바꿔 보거나, D의 학습률을 0.002로 해 보세요.
# 공평한 게임에서는 가짜가 8개 덩어리 모두에 퍼지고, D는 진짜와 가짜를 더 이상 구별하지 못해 둘 다 0.5 근처의 점수를 줍니다.
# 게으른 탐정 아래에서는 G가 D를 속이는 한 곳을 찾아 거의 모든 가짜를 거기에 놓습니다. 이것이 모드 붕괴입니다.
