# The KV cache, prefill and decode
# Generating text is a loop: run the model, take one token, append it, repeat.
# Done naively, every step recomputes attention keys and values for the WHOLE
# sequence so far. A KV cache stores each layer's keys and values, so a new
# step only processes the one new token. We build a small decoder (random
# weights -- speed is all we measure) and time both ways.

# %%
import time

import torch
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(2)
V, D, H, L = 1000, 256, 4, 4                       # vocab, width, heads, layers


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
        if cache is not None:                      # append new keys/values to the stored ones
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        S = k.shape[2]                             # total length attended over
        att = (q @ k.transpose(-2, -1)) / (D // H) ** 0.5
        mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=S - T)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out(y)
        return x + self.mlp(self.ln2(x))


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
prompt = torch.randint(0, V, (1, 256))
N_NEW = 128

# %%
@torch.no_grad()
def generate_naive(prompt, n):
    idx = prompt
    for _ in range(n):
        nxt = model(idx)[:, -1].argmax(-1, keepdim=True)   # recompute EVERYTHING
        idx = torch.cat([idx, nxt], dim=1)
    return idx


@torch.no_grad()
def generate_cached(prompt, n):
    caches = [{} for _ in range(L)]
    t0 = time.perf_counter()
    logits = model(prompt, caches)                            # PREFILL: whole prompt at once
    t_prefill = time.perf_counter() - t0
    idx = prompt
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    t0 = time.perf_counter()
    for _ in range(n):
        idx = torch.cat([idx, nxt], dim=1)
        logits = model(nxt, caches, start=idx.shape[1] - 1)  # DECODE: one new token
        nxt = logits[:, -1].argmax(-1, keepdim=True)
    t_decode = time.perf_counter() - t0
    return idx, t_prefill, t_decode


t0 = time.perf_counter(); a = generate_naive(prompt, N_NEW); t_naive = time.perf_counter() - t0
b, t_prefill, t_decode = generate_cached(prompt, N_NEW)
print(f"same tokens with and without the cache: {torch.equal(a[:, :b.shape[1]], b)}")
print(f"without cache: {t_naive:.2f} s for {N_NEW} new tokens")
print(f"with cache:    {t_prefill + t_decode:.2f} s  (prefill of {prompt.shape[1]} tokens {t_prefill * 1000:.0f} ms, "
      f"then {t_decode / N_NEW * 1000:.1f} ms per new token)")
print(f"speed-up: {t_naive / (t_prefill + t_decode):.1f}x   (your timings will differ)")

# %%
# Prefill processes many tokens in parallel; decode processes one at a time.
# Per token, prefill is far cheaper -- the hardware works on big matrices.
print(f"\nper token: prefill {t_prefill / prompt.shape[1] * 1000:.2f} ms vs decode {t_decode / N_NEW * 1000:.2f} ms")

# How big does the cache get? 2 (K and V) x layers x tokens x width x bytes.
def kv_bytes(layers, width, tokens, bytes_per=2):
    return 2 * layers * tokens * width * bytes_per


print(f"\nthis toy model, {b.shape[1]} tokens, float32: {kv_bytes(L, D, b.shape[1], 4) / 1e6:.1f} MB")
print("an illustrative 32-layer model with width 4096, fp16:")
for tokens in [4_000, 32_000, 128_000]:
    print(f"  {tokens:>7,} tokens of context -> {kv_bytes(32, 4096, tokens) / 1e9:5.1f} GB per sequence")

# %%
# The KV cache trades memory for speed. Time to first token is set by
# prefill (it grows with the prompt); the speed of the rest is set by decode,
# which is limited by reading weights and cache from memory. Long contexts
# make the cache, not the weights, the main memory cost -- which is why
# servers share and page it, and why models use tricks such as grouped-query
# attention (fewer K/V heads) to shrink it.
# Try: double the prompt length. Which time grows: prefill, decode, or both?
