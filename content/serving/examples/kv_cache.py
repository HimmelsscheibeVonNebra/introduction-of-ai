# The KV cache, prefill and decode
# Generating text is a loop: run the model, take one token, append it, repeat. Done
# naively, every step recomputes everything for the WHOLE text so far. A KV cache
# remembers the results for the old tokens, so each step only works on the one new token.
# We first count the work by hand, then time a small model both ways.

# %%
import time

import torch
from torch import nn

# By hand first: how many token positions does the model process while writing 3 new
# tokens after a 4-token prompt?
prompt_len, new_tokens = 4, 3

# Without a cache, step 1 processes 4 positions, step 2 processes 5, step 3 processes 6.
work_without_cache = sum(prompt_len + step for step in range(new_tokens))

# With a cache, the prompt is processed once (4 positions), then each new token costs 1.
work_with_cache = prompt_len + new_tokens
print(f"positions processed: {work_without_cache} without cache, {work_with_cache} with cache")

# The same count for the real experiment below: a 256-token prompt and 128 new tokens.
big_without = sum(256 + step for step in range(128))
big_with = 256 + 128
print(f"for 256 + 128 tokens: {big_without:,} without cache, {big_with} with cache")

# %%
# A small decoder (a transformer that writes text, see the attention and transformers
# chapters). Its weights are random: we only measure speed, not the quality of the text.
torch.manual_seed(0)
torch.set_num_threads(1)
V, D, H, L = 1000, 256, 4, 4  # vocabulary size, width, attention heads, layers


# One transformer layer. The "cache" argument is a dictionary that stores the keys (k)
# and values (v) of all earlier tokens.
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
        # If we have a cache, glue the stored keys and values in front of the new ones, and
        # store the longer result for the next step.
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        # Attention: compare the new queries with all keys. The mask stops a token from
        # looking at tokens that come after it.
        att = (q @ k.transpose(-2, -1)) / (D // H) ** 0.5
        mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out(y)
        return x + self.mlp(self.ln2(x))


# The whole decoder: look up each token's vector, add its position, pass through the
# layers, and score every word of the vocabulary.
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
prompt = torch.randint(0, V, (1, 256))  # a random 256-token prompt
N_NEW = 128

# %%
# Way 1, naive: every step feeds the whole text back in. "with torch.no_grad()" tells
# PyTorch we are not training, so it can skip the bookkeeping that training needs.
@torch.no_grad()
def generate_naive(prompt, n):
    idx = prompt
    for _ in range(n):
        nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


# Way 2, with a cache. PREFILL: feed the whole prompt once. DECODE: then feed one new
# token per step. We time the two phases separately.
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


# Run both. The first printed line must say True: the cache is a shortcut, not an
# approximation, so the written tokens are identical.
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
# Prefill processes many tokens in parallel; decode processes one at a time. Per token,
# prefill is far cheaper: the hardware works on big matrices.
print(f"\nper token: prefill {t_prefill / prompt.shape[1] * 1000:.2f} ms vs decode {t_decode / N_NEW * 1000:.2f} ms")


# How big does the cache get? It stores a key and a value (2) for every layer, every
# token and every number of the width, each taking a few bytes.
def kv_bytes(layers, width, tokens, bytes_per=2):
    return 2 * layers * tokens * width * bytes_per


# Check by hand with a tiny case: 2 layers, width 3, 10 tokens, 2 bytes each.
# 2 * 2 * 10 * 3 * 2 = 240 bytes.
print(f"\ntiny case: {kv_bytes(2, 3, 10)} bytes")
print(f"this toy model, {b.shape[1]} tokens, float32: {kv_bytes(L, D, b.shape[1], 4) / 1e6:.1f} MB")
print("an illustrative 32-layer model with width 4096, fp16:")
for tokens in [4_000, 32_000, 128_000]:
    print(f"  {tokens:>7,} tokens of context -> {kv_bytes(32, 4096, tokens) / 1e9:5.1f} GB per sequence")

# %%
# The KV cache trades memory for speed. Time to first token is set by prefill (it grows
# with the prompt); the speed of the rest is set by decode, which is limited by reading
# weights and cache from memory. Long contexts make the cache, not the weights, the main
# memory cost, which is why servers share and page it, and why models use tricks such as
# grouped-query attention (fewer K/V heads) to shrink it.
# Try: double the prompt length (256 to 512). Which time grows: prefill, decode, or both?
