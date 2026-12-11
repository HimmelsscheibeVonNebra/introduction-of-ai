# 덧셈을 배우는 작은 GPT
# GPT와 같은 설계의 디코더 전용 트랜스포머이지만, 배워야 할 숫자는 수십억 개가 아니라
# 약 15만 개입니다. "37+48=085" 같은 예제에서 다음 글자를 맞히며 두 자리 덧셈을
# 배웁니다. 받아올림을 어떻게 하는지는 아무도 알려 주지 않습니다. 학습 중에 한 번도
# 보지 못한 덧셈으로 시험합니다. (노트북 CPU에서 약 1분, Colab GPU에서는 몇 초.)

# %%
import math
import random

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
# PyTorch는 신경망 라이브러리입니다. torch는 숫자(텐서)를, nn은 부품(층)을,
# F는 손실 같은 기성 함수를 담고 있습니다.
import torch
from torch import nn
from torch.nn import functional as F

# 난수 씨앗을 고정해서 실행할 때마다 같은 숫자에서 시작하게 합니다.
torch.manual_seed(0)
random.seed(0)
# GPU가 있으면 GPU를, 없으면 CPU를 씁니다 (느리지만 이 모델에는 충분합니다).
device = "cuda" if torch.cuda.is_available() else "cpu"

# 모델의 어휘 전체는 글자 12개이고, 각각 0~11번 ID를 받습니다.
chars = "0123456789+="
# stoi ("string to integer"): 글자를 ID로 바꿔 주는 딕셔너리.
stoi = {c: i for i, c in enumerate(chars)}
V, BLOCK = len(chars), 9                                 # "ab+cd=efg"는 9글자


# 문제를 9글자 문자열로 씁니다: 숫자 2개, '+', 숫자 2개, '=', 숫자 3개.
def encode(a, b):
    return f"{a:02d}+{b:02d}={a + b:03d}"


# 문제 10,000개를 모두 섞고, 1,000개는 따로 떼어 두어 학습에 한 번도 쓰지 않습니다.
# (리스트 컴프리헨션이 a, b가 각각 0~99인 모든 쌍 (a, b)를 만듭니다)
pairs = [(a, b) for a in range(100) for b in range(100)]
random.shuffle(pairs)
test_pairs, train_pairs = pairs[:1000], pairs[1000:]
# 학습 문제마다 토큰 ID 9개짜리 한 행으로 바꿉니다. 정수로 된 표가 됩니다.
data = torch.tensor([[stoi[c] for c in encode(a, b)] for a, b in train_pairs], device=device)
print(f"{len(train_pairs)} training problems, {len(test_pairs)} held-out")
print(f"example {encode(*train_pairs[0])!r} as token IDs: {data[0].tolist()}")


# %%
# 트랜스포머 블록 하나: 마스크된 셀프 어텐션, 그다음 MLP. 각각 앞에 층 정규화가 있고
# 잔차 연결로 감쌉니다.
# 클래스는 모델의 한 부분과 그것을 실행하는 코드를 한데 묶습니다. __init__은 층을
# 한 번 만들고(d = 토큰당 숫자 개수), forward는 데이터가 지나갈 때마다 무슨 일이
# 일어나는지 적습니다.
class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)                   # 질의, 키, 값을 행렬 하나로
        self.proj = nn.Linear(d, d)                      # 헤드들을 다시 섞습니다
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_head = n_head
        # 인과 마스크: 대각선과 그 아래는 True(토큰 i는 0~i번 토큰을 볼 수 있음),
        # 위쪽(미래)은 False인 9 x 9 표.
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK, BLOCK)).bool())

    def forward(self, x):
        B, T, D = x.shape                                # 배치 크기, 토큰 수, 토큰당 숫자 개수
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        # 토큰의 숫자들을 n_head 조각으로 잘라 헤드마다 한 조각씩 줍니다.
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        # 점수 = 질의 . 키 / sqrt(헤드 크기). 그다음 미래를 마이너스 무한대로 가리고
        # 소프트맥스를 합니다. 어텐션 장에서 본 그대로입니다.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.n_head)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
        # 가중치대로 값들을 섞고, 헤드들을 다시 이어 붙입니다.
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)                             # 잔차 연결 1
        return x + self.mlp(self.ln2(x))                 # 잔차 연결 2


# 모델 전체: 아래에 임베딩, 가운데에 블록 3개, 위에 글자별 점수.
class TinyGPT(nn.Module):
    def __init__(self, d=64, n_head=4, n_layer=3):
        super().__init__()
        self.tok = nn.Embedding(V, d)                    # 토큰 임베딩
        self.pos = nn.Embedding(BLOCK, d)                # 학습되는 위치 임베딩
        self.blocks = nn.Sequential(*[Block(d, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        return self.head(self.ln(self.blocks(x)))       # 각 위치에서 다음 토큰에 대한 점수


# 모델을 만듭니다. 숫자(매개변수)는 무작위로 시작하고, 학습이 그것을 바꿉니다.
model = TinyGPT().to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")


# %%
# 챗 모델이 글을 쓰는 방식으로 답합니다. "ab+cd="를 넣고, 가장 그럴듯한 다음 글자를
# 골라 이어 붙이기를 세 번 되풀이합니다 (탐욕 디코딩).
def solve(problems):
    idx = torch.tensor([[stoi[c] for c in f"{a:02d}+{b:02d}="] for a, b in problems], device=device)
    # no_grad: 지금은 질문만 할 뿐 학습하지 않으므로, 학습에 필요한 기록을 건너뜁니다.
    # 시간과 메모리를 아낍니다.
    with torch.no_grad():
        for _ in range(3):
            nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
    return ["".join(chars[i] for i in row[6:]) for row in idx.tolist()]


# 정확히 맞힌 문제의 비율.
def accuracy(problems):
    answers = solve(problems)
    return sum(ans == f"{a + b:03d}" for ans, (a, b) in zip(answers, problems)) / len(problems)


# %%
# 학습: 작은 걸음 1,500번, 걸음마다 무작위 학습 문제 256개로.
# 옵티마이저(AdamW)가 걸음마다 모델의 숫자를 조금씩 바꿉니다.
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
losses, checks = [], []
for step in range(1, 1501):
    # 무작위 학습 문제 256개를 뽑아, 마지막 글자만 빼고 모델에 보여 주고, 모든 위치에서
    # 다음 글자에 대한 점수를 내게 합니다.
    batch = data[torch.randint(len(data), (256,), device=device)]
    logits = model(batch[:, :-1])
    # 답의 숫자들만 셉니다: 앞에 나온 것으로 6, 7, 8번 위치를 예측합니다.
    loss = F.cross_entropy(logits[:, 5:].reshape(-1, V), batch[:, 6:].reshape(-1))
    # 학습 한 걸음: 이전 기울기를 지우고, 손실을 줄이려면 각 숫자를 어떻게 바꿔야 하는지
    # 계산한 뒤(역전파), 조금씩 바꿉니다.
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step == 1 or step % 50 == 0:
        checks.append((step, accuracy(test_pairs)))
    if step in (1, 250, 500, 1000, 1500):
        print(f"step {step:4}  loss {loss.item():.3f}  held-out accuracy {checks[-1][1]:.3f}")

# %%
# 학습 중에 한 번도 보지 못한 문제 여덟 개.
for (a, b), ans in zip(test_pairs[:8], solve(test_pairs[:8])):
    mark = "ok" if ans == f"{a + b:03d}" else "WRONG"
    print(f"{a:2d} + {b:2d} = {ans}   {mark}")

# %%
# 학습 곡선: 손실은 내려가고, 처음 보는 덧셈의 정확도는 껑충 뜁니다.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
ax1.plot(range(1, len(losses) + 1), losses)
ax1.set_yscale("log")
ax1.set_xlabel("training step")
ax1.set_ylabel("loss (log scale)")
ax1.set_title("Training loss")
ax2.plot([s for s, _ in checks], [a for _, a in checks], marker=".")
ax2.set_xlabel("training step")
ax2.set_ylabel("accuracy")
ax2.set_title("Accuracy on 1,000 unseen sums")
ax2.set_ylim(0, 1.05)
fig.tight_layout()
fig.savefig("tiny_gpt.png", dpi=110)  # script-only

# %%
# 해 보기: 문제 500개만으로 학습하거나(train_pairs[:500]), n_layer=1, d=16으로 바꿔
# 보세요. 떼어 둔 문제의 정확도가 언제 떨어지고, 어떤 덧셈부터 틀리나요? 그다음 위치
# 임베딩(self.pos)을 없애고 무슨 일이 생길지 예측해 보세요.
