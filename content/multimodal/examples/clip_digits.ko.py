# 작은 CLIP: 하나의 임베딩 공간에서 그림과 캡션 짝짓기
# 8x8 숫자 그림용 인코더와 짧은 캡션용 인코더를 학습해서, 그림과 "그 그림의" 캡션은 비슷한 벡터를 갖고
# 나머지 짝들은 다른 벡터를 갖게 합니다. 숫자 레이블은 쓰지 않고 (그림, 캡션) 쌍만 씁니다.
# 학습 뒤에는 우리가 쓴 캡션과 비교해서 그림을 "제로샷"으로 분류하고, 글로 그림을 검색합니다.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

# 난수 씨앗을 고정해서, 실행할 때마다 똑같은 숫자가 나오게 합니다.
torch.manual_seed(0)
rng = np.random.default_rng(0)

# %%
# 아이디어를 손으로: 그림 3장과 캡션 3개, 각각 길이가 1인 숫자 2개짜리 벡터를 이미 갖고 있다고 합시다.
# 표의 i번째 줄 = i번째 그림이 각 캡션과 얼마나 비슷한가(벡터 장에서 본 내적입니다).
pics = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
caps = np.array([[0.96, 0.28], [0.28, 0.96], [0.6, 0.8]])
sims = pics @ caps.T
print("similarity table (rows = pictures, columns = captions):")
print(np.round(sims, 3))

# 소프트맥스는 각 줄을 합이 1인 확률로 바꿉니다. 정답 캡션(대각선)이 이기기를 바랍니다.
# 5.0은 "온도" 손잡이입니다. 클수록 캡션들 사이의 경쟁이 더 뚜렷해집니다.
logits = 5.0 * sims
probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
print("probability of the right caption:", np.round(np.diag(probs), 3))
print("loss for these pictures = average of -log(right probability) =", round(float(np.mean(-np.log(np.diag(probs)))), 3))

# %%
# 데이터: 숫자 그림 1797장, 그리고 무작위로 고른 틀로 만든 그림마다 하나씩의 캡션.
NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a handwritten {n}", "the digit {n}", "someone wrote a {n}",
             "a scanned {n} that is {p}", "an {p} number written as {n}"]


# 숫자 d의 캡션 만들기: 무작위 틀의 빈칸 {n}(이름)과 {p}(짝수/홀수)를 채웁니다.
def caption(d):
    t = TEMPLATES[rng.integers(len(TEMPLATES))]
    return t.format(n=NAMES[d], p="even" if d % 2 == 0 else "odd")


digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
labels = digits.target
# 70%는 학습용, 30%는 시험용으로 나눕니다(stratify는 모든 숫자가 두 부분에 같은 비율로 들어가게 합니다).
idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=0, stratify=labels)
captions = [caption(d) for d in labels]
print("example pairs:", [(int(labels[i]), captions[i]) for i in idx_tr[:3]])

# %%
# 단어를 숫자로: 어휘(모든 단어의 목록)와, 단어마다 그 위치를 알려 주는 사전.
vocab = sorted({w for c in captions for w in c.split()} | {"photo", "of", "number", "picture"})
w2i = {w: i for i, w in enumerate(vocab)}


# "단어 주머니": 캡션을 0과 1의 목록으로 바꿉니다. 캡션에 들어 있는 어휘 단어마다 1을 씁니다.
def tokenize(texts):
    out = torch.zeros(len(texts), len(vocab))
    for r, t in enumerate(texts):
        for w in t.split():
            if w in w2i:
                out[r, w2i[w]] = 1
    return out


# %%
# 인코더 두 개. 둘 다 숫자 32개로 끝나므로, 그림과 캡션이 같은 32차원 공간에 놓입니다.
image_enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
text_enc = nn.Sequential(nn.Linear(len(vocab), 64), nn.ReLU(), nn.Linear(64, 32))
# 손계산에서 본 온도 손잡이인데, 이번에는 신경망이 스스로 배웁니다. 그 로그 값을 저장합니다.
log_temp = nn.Parameter(torch.tensor(np.log(1 / 0.1), dtype=torch.float32))


# 인코딩한 뒤 모든 벡터의 길이를 1로 맞춥니다. 그러면 내적이 곧 코사인 유사도가 됩니다.
def embed_images(x):
    return F.normalize(image_enc(x), dim=1)


def embed_texts(texts):
    return F.normalize(text_enc(tokenize(texts)), dim=1)


# %%
# 학습: 1500번 되풀이합니다. 한 번에 무작위 (그림, 캡션) 쌍 128개를 뽑아 128 x 128 유사도 표를 만듭니다.
# i번째 그림의 정답 캡션은 i번째 캡션이므로, 정답은 대각선 0, 1, 2, ...입니다.
params = list(image_enc.parameters()) + list(text_enc.parameters()) + [log_temp]
opt = torch.optim.Adam(params, lr=2e-3)
for step in range(1, 1501):
    b = rng.choice(idx_tr, 128, replace=False)
    img = embed_images(X[b])
    txt = embed_texts([captions[i] for i in b])
    logits = log_temp.exp() * img @ txt.T
    target = torch.arange(len(b))
    # 표를 줄 방향(그림 -> 캡션)과 열 방향(캡션 -> 그림)으로 읽고, 두 손실의 평균을 냅니다.
    loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 500, 1500):
        print(f"step {step:4}: contrastive loss {loss.item():.3f}")

# %%
# 제로샷 분류: 숫자마다 캡션을 하나씩 쓰고 임베딩한 다음, 시험용 그림마다 가장 비슷한 캡션의 숫자를 답으로 줍니다.
# "the digit {n}"은 학습에 쓴 틀이고, 나머지 두 프롬프트는 학습 때 본 적이 없습니다.
@torch.no_grad()
def zero_shot(prompt):
    txt = embed_texts([prompt.format(n=n) for n in NAMES])
    img = embed_images(X[idx_te])
    return float(np.mean((img @ txt.T).argmax(1).numpy() == labels[idx_te]))


for prompt in ["the digit {n}", "a photo of the number {n}", "{n}"]:
    print(f"zero-shot accuracy with prompt {prompt!r}: {zero_shot(prompt):.3f}")

# %%
# 글로 그림 찾기: 질문을 임베딩하고, 가장 가까운 시험용 그림 10장의 실제 숫자를 보여 줍니다.
# 마지막 두 질문은 숫자가 아니라 성질(홀수/짝수)을 묻습니다.
with torch.no_grad():
    img = embed_images(X[idx_te])
    for query in ["a handwritten three", "a picture of the digit eight", "an odd number", "an even number"]:
        top = (img @ embed_texts([query]).T).squeeze(1).topk(10).indices.numpy()
        print(f"{query!r:32} -> top-10 digits {labels[idx_te][top].tolist()}")

# %%
# 해 보기: 홀짝만 언급하는 캡션("an odd number")을 추가하고 다시 검색해 보세요.
# 숫자가 무엇인지는 캡션만으로 잘 배웠고, 본 적 없는 프롬프트도 학습 틀과 비슷하게 잘 통합니다.
# 하지만 홀짝은 옮겨 가지 못했습니다. "an odd number"는 대부분 8을 돌려줍니다. 학습 캡션에는 늘 숫자 이름도 있었으므로
# 모델은 정답 캡션을 찾는 데 "odd"나 "even"이 필요하지 않았고, 지름길을 배운 것입니다.
# 대조 학습 모델은 데이터 속 짝을 맞추는 데 도움이 되는 것만 배웁니다.
