# KV 캐시, prefill, decode
# 글 만들기는 반복입니다. 모델을 돌려 토큰 하나를 얻고, 그것을 붙이고, 다시 돌립니다. 아무 꾀 없이
# 하면 매번 지금까지의 글 "전체"를 처음부터 다시 계산합니다. KV 캐시는 지난 토큰의 계산 결과를
# 기억해 두어서, 매 단계 새 토큰 하나만 계산하게 해 줍니다. 먼저 일의 양을 손으로 세어 보고,
# 작은 모델로 두 방식의 시간을 잽니다.

# %%
import time

import torch
from torch import nn

# 먼저 손으로: 토큰 4개짜리 프롬프트 뒤에 새 토큰 3개를 쓰는 동안, 모델은 토큰 위치를 모두 몇 번
# 처리할까요?
prompt_len, new_tokens = 4, 3

# 캐시가 없으면 1단계에서 4개, 2단계에서 5개, 3단계에서 6개 위치를 처리합니다.
work_without_cache = sum(prompt_len + step for step in range(new_tokens))

# 캐시가 있으면 프롬프트를 한 번만(4개) 처리하고, 새 토큰은 하나에 1개씩입니다.
work_with_cache = prompt_len + new_tokens
print(f"positions processed: {work_without_cache} without cache, {work_with_cache} with cache")

# 아래 실제 실험과 같은 계산: 프롬프트 256토큰, 새 토큰 128개.
big_without = sum(256 + step for step in range(128))
big_with = 256 + 128
print(f"for 256 + 128 tokens: {big_without:,} without cache, {big_with} with cache")

# %%
# 작은 디코더입니다(글을 써 내려가는 트랜스포머, 어텐션과 트랜스포머 장 참고). 가중치는 무작위입니다.
# 글의 품질이 아니라 속도만 재기 때문입니다.
torch.manual_seed(0)
torch.set_num_threads(1)
V, D, H, L = 1000, 256, 4, 4  # 어휘 크기, 너비, 어텐션 헤드 수, 층 수


# 트랜스포머 층 하나입니다. "cache" 인자는 이전 토큰들의 키(k)와 값(v)을 담아 두는 딕셔너리입니다.
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)

    def forward(self, x, cache=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        # 캐시가 있으면 저장해 둔 키와 값을 새것 앞에 붙이고, 더 길어진 결과를 다음 단계를 위해
        # 저장합니다.
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        # 어텐션: 새 질의(query)를 모든 키와 비교합니다. 마스크는 토큰이 자기보다 뒤에 오는 토큰을
        # 훔쳐보지 못하게 막습니다.
        att = (q @ k.transpose(-2, -1)) / (D // H) ** 0.5
        mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out(y)
        return x + self.mlp(self.ln2(x))


# 디코더 전체: 토큰마다 벡터를 찾고, 위치 정보를 더하고, 층들을 통과시킨 뒤, 어휘의 모든 단어에
# 점수를 매깁니다.
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, D), nn.Embedding(2048, D)
        self.layers = nn.ModuleList(Layer() for _ in range(L))
        self.head = nn.Linear(D, V)

    def forward(self, idx, caches=None, start=0):
        x = self.tok(idx) + self.pos(torch.arange(start, start + idx.shape[1]))
        for i, layer in enumerate(self.layers):
            x = layer(x, None if caches is None else caches[i])
        return self.head(x)


model = Decoder().eval()
prompt = torch.randint(0, V, (1, 256))  # 무작위 256토큰 프롬프트
N_NEW = 128

# %%
# 방법 1, 단순한 방식: 매 단계 글 전체를 다시 넣습니다. "torch.no_grad()"는 학습하지 않는다고
# 알려 주어서, 학습에만 필요한 기록을 건너뛰게 합니다.
@torch.no_grad()
def generate_naive(prompt, n):
    idx = prompt
    for _ in range(n):
        nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


# 방법 2, 캐시 사용. PREFILL: 프롬프트 전체를 한 번에 넣습니다. DECODE: 그 뒤에는 단계마다 새 토큰
# 하나만 넣습니다. 두 단계의 시간을 따로 잽니다.
@torch.no_grad()
def generate_cached(prompt, n):
    caches = [{} for _ in range(L)]
    t0 = time.perf_counter()
    logits = model(prompt, caches)
    t_prefill = time.perf_counter() - t0
    idx = prompt
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    t0 = time.perf_counter()
    for _ in range(n):
        idx = torch.cat([idx, nxt], dim=1)
        logits = model(nxt, caches, start=idx.shape[1] - 1)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
    t_decode = time.perf_counter() - t0
    return idx, t_prefill, t_decode


# 둘 다 실행합니다. 첫 줄은 True여야 합니다. 캐시는 근사가 아니라 지름길이라서, 써 낸 토큰이
# 똑같습니다.
t0 = time.perf_counter()
a = generate_naive(prompt, N_NEW)
t_naive = time.perf_counter() - t0
b, t_prefill, t_decode = generate_cached(prompt, N_NEW)
print(f"same tokens with and without the cache: {torch.equal(a[:, :b.shape[1]], b)}")
print(f"without cache: {t_naive:.2f} s for {N_NEW} new tokens")
print(f"with cache:    {t_prefill + t_decode:.2f} s  (prefill of {prompt.shape[1]} tokens {t_prefill * 1000:.0f} ms, "
      f"then {t_decode / N_NEW * 1000:.1f} ms per new token)")
print(f"speed-up: {t_naive / (t_prefill + t_decode):.1f}x   (your timings will differ)")

# %%
# Prefill은 많은 토큰을 병렬로 처리하고, decode는 한 번에 한 토큰씩 처리합니다. 토큰당 비용은
# prefill이 훨씬 쌉니다. 하드웨어가 큰 행렬을 한꺼번에 다루기 때문입니다.
print(f"\nper token: prefill {t_prefill / prompt.shape[1] * 1000:.2f} ms vs decode {t_decode / N_NEW * 1000:.2f} ms")


# 캐시는 얼마나 커질까요? 층마다, 토큰마다, 너비의 숫자마다 키와 값(2개)을 저장하고, 각각이
# 몇 바이트씩 차지합니다.
def kv_bytes(layers, width, tokens, bytes_per=2):
    return 2 * layers * tokens * width * bytes_per


# 작은 경우를 손으로 확인합니다. 층 2개, 너비 3, 토큰 10개, 숫자당 2바이트이면
# 2 * 2 * 10 * 3 * 2 = 240바이트입니다.
print(f"\ntiny case: {kv_bytes(2, 3, 10)} bytes")
print(f"this toy model, {b.shape[1]} tokens, float32: {kv_bytes(L, D, b.shape[1], 4) / 1e6:.1f} MB")
print("an illustrative 32-layer model with width 4096, fp16:")
for tokens in [4_000, 32_000, 128_000]:
    print(f"  {tokens:>7,} tokens of context -> {kv_bytes(32, 4096, tokens) / 1e9:5.1f} GB per sequence")

# %%
# KV 캐시는 메모리를 내고 속도를 사는 거래입니다. 첫 토큰까지의 시간은 prefill이 정하고(프롬프트가
# 길수록 늘어납니다), 나머지 속도는 decode가 정합니다. decode는 가중치와 캐시를 메모리에서 읽는
# 속도에 묶여 있습니다. 문맥이 길면 가중치가 아니라 캐시가 주된 메모리 비용이 되고, 그래서
# 서버는 캐시를 공유하고 쪼개어 관리하며, 모델은 그룹 질의 어텐션(키/값 헤드를 줄임) 같은 꾀로
# 캐시를 줄입니다.
# 해 보기: 프롬프트 길이를 두 배(256에서 512)로 늘려 보세요. prefill, decode, 둘 다 중 어느 시간이 늘어나나요?
