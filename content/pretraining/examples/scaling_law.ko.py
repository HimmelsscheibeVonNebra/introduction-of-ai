# 작은 규모의 스케일링 법칙
# 크기가 다른 다음 글자 예측 모델 열 개를 같은 글로, 같은 학습 횟수만큼 학습하고, 본 적 없는 글에서의 손실을 잽니다.
# 매개변수 수에 대해 로그-로그 축으로 그리면 손실이 매끄러운 곡선을 따라 내려가고, 거듭제곱 법칙 L(N) = E + A * N^(-alpha)가
# 잘 들어맞습니다. 실제 LLM에서도 여러 자릿수에 걸쳐 보이는 이 규칙성 덕분에, 연구소는 더 큰 모델을 학습하기 전에
# 얼마나 좋아질지 예측할 수 있습니다.

# %%
import math
import random

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import curve_fit
from torch import nn

# %%
# 실험에 앞서 손으로 해 보는 작은 계산 세 가지.
# 1) 퍼플렉서티 = e ** 손실: "모델이 똑같이 그럴듯한 몇 개의 선택지 사이에서 망설이고 있는가?"
loss_per_token = 2.0
print(f"a loss of {loss_per_token} nats per token = perplexity {math.exp(loss_per_token):.2f}")

# 2) 바닥이 있는 거듭제곱 법칙: L(N) = E + A * N^(-alpha). N이 커지면 둘째 항은 작아지지만, L은 E 아래로 내려가지 않습니다.
E_demo, A_demo, alpha_demo = 0.3, 100.0, 1.0
for n in [100, 1000, 10000, 100000]:
    print(f"  N = {n:6}: loss = {E_demo + A_demo * n ** (-alpha_demo):.3f}")

# 3) 학습 연산량은 약 C = 6 * N * D번의 연산입니다(N은 매개변수 수, D는 학습 토큰 수).
N_big, D_big = 1e9, 20e9
print(f"1 billion parameters on 20 billion tokens: about {6 * N_big * D_big:.1e} operations")

# %%
# 난수 씨앗을 고정해서, 실행할 때마다 똑같은 숫자가 나오게 합니다.
random.seed(0)
torch.manual_seed(0)

# 진짜 구조(작은 문법과 단어 규칙)가 있는 가짜 언어입니다. 그래서 큰 모델일수록 배울 것이 더 많습니다.
nouns = ["robot", "student", "teacher", "river", "garden", "engine", "library", "farmer", "pilot", "doctor"]
verbs = ["sees", "builds", "cleans", "follows", "paints", "repairs", "visits", "moves"]
adjs = ["small", "quiet", "old", "bright", "busy", "green", "heavy", "clever"]
advs = ["slowly", "carefully", "today", "again", "quickly"]


# 문장: "the (형용사) 명사 동사 the (형용사) 명사"이고, 가끔 부사나 두 번째 동사 부분이 붙습니다.
def sentence():
    def np_():
        return f"the {random.choice(adjs)} {random.choice(nouns)}" if random.random() < 0.6 else f"the {random.choice(nouns)}"
    s = f"{np_()} {random.choice(verbs)} {np_()}"
    if random.random() < 0.5:
        s += f" {random.choice(advs)}"
    if random.random() < 0.3:
        s += f" and {random.choice(verbs)} {np_()}"
    return s + ". "


# %%
# 문장 40,000개로 글을 만들고, 서로 다른 글자마다 번호를 붙이고, 마지막 10%는 시험용으로 따로 둡니다.
text = "".join(sentence() for _ in range(40000))
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
split = int(0.9 * len(data))
train, val = data[:split], data[split:]
CTX = 16
print(f"{len(text):,} characters, vocabulary {len(chars)}; context {CTX} characters")


# %%
# 모델: 바로 앞 16글자를 보고, 글자마다 숫자 4개(임베딩)로 바꾸고, 모두 한 줄로 늘어놓은 다음,
# 주어진 "너비"(은닉층의 크기)의 작은 신경망이 다음 글자를 예측합니다.
class CharModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(len(chars), 4)
        self.mlp = nn.Sequential(nn.Linear(4 * CTX, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(), nn.Linear(width, len(chars)))

    def forward(self, x):
        return self.mlp(self.emb(x).flatten(1))


# 배치: 글 속의 무작위 위치 n곳. x = 각 위치 바로 앞의 16글자, y = 그 뒤에 이어지는 글자.
def batch(source, n):
    ix = torch.randint(len(source) - CTX - 1, (n,))
    x = torch.stack([source[i:i + CTX] for i in ix])
    return x, source[ix + CTX]


val_x, val_y = batch(val, 20000)

# %%
# 아주 작은 모델(너비 2)부터 더 큰 모델(너비 128)까지 열 개를 각각 1500번씩 학습하고 시험 손실을 기록합니다.
# 손실은 글자당 nat 단위의 교차 엔트로피(낮을수록 좋음)이고, n_params는 모델이 배울 수 있는 숫자의 총 개수입니다.
results = []
for width in [2, 3, 4, 6, 8, 12, 16, 32, 64, 128]:
    torch.manual_seed(1)
    model = CharModel(width)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(1500):
        x, y = batch(train, 256)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v = nn.functional.cross_entropy(model(val_x), val_y).item()
    results.append((n_params, v))
    print(f"width {width:3}: {n_params:7,} parameters  held-out loss {v:.3f} nats/char")

# %%
# 열 개의 점 모두에 거듭제곱 법칙을 맞춥니다. curve_fit은 곡선이 점들에 최대한 가깝게 지나가도록 하는 E, A, alpha 값을 찾습니다.
# "uniform guessing"은 아무것도 모르는 모델의 손실입니다.
N = np.array([r[0] for r in results], dtype=float)
L = np.array([r[1] for r in results])


def power_law(n, E, A, alpha):
    return E + A * n ** (-alpha)


(E, A, alpha), _ = curve_fit(power_law, N, L, p0=[0.3, 100, 1.0], maxfev=20000)
print(f"\nfit on all models: L(N) = {E:.3f} + {A:.1f} * N^(-{alpha:.2f})")
print(f"uniform guessing would be ln({len(chars)}) = {math.log(len(chars)):.3f}")

# %%
# 외삽 시험: 가장 작은 모델 여섯 개로만 맞춘 다음, 더 큰 모델의 손실을 예측하고 실제 결과와 비교합니다.
(E6, A6, a6), _ = curve_fit(power_law, N[:6], L[:6], p0=[0.3, 100, 1.0], maxfev=20000)
print("\nfit on the 6 smallest models only, then predict the larger ones:")
for n, l in zip(N[6:], L[6:]):
    print(f"  {int(n):6,} parameters: predicted {power_law(n, E6, A6, a6):.3f}, actual {l:.3f}")

# %%
# 열 개의 점, 맞춘 곡선, 바닥 E를 로그-로그 축으로 그립니다.
grid = np.logspace(np.log10(N.min()) - 0.1, np.log10(N.max()) + 0.5, 100)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(N, L, "o", color="#d9480f", label="trained models")
ax.loglog(grid, power_law(grid, E, A, alpha), color="#4f46c8", label=f"fit, alpha = {alpha:.2f}")
ax.axhline(E, color="gray", linestyle="--", linewidth=0.8, label="irreducible loss E")
ax.set_xlabel("parameters N")
ax.set_ylabel("held-out loss (nats/char)")
ax.legend()
fig.tight_layout()
fig.savefig("scaling_law.png", dpi=110)  # script-only
print("saved scaling_law.png")
# notebook-only: plt.show()

# %%
# 해 보기: 가장 작은 모델 여덟 개로 다시 맞춰 보거나, 모든 모델의 학습 횟수를 두 배로 해 보세요. E와 alpha는 어떻게 달라질까요?
# 작은 모델들은 빠르게 좋아지다가 곡선이 E로 납작해집니다. E는 어떤 모델도 넘을 수 없는 바닥인데, 글 자체가 무작위이기 때문입니다
# (어느 명사? 어느 동사?). 외삽 시험은 경고입니다. 아직 납작한 부분에 이르지 못한 모델들로만 맞추면, 법칙이 더 큰 모델의 손실을
# 음수로 예측하는데 이는 불가능합니다. 맞춘 식은 맞출 때 쓴 범위 안에서만 믿을 만합니다.
