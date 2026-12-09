# Train a tiny GPT to do addition
# A decoder-only transformer -- the same architecture as GPT, about 150,000
# parameters instead of billions -- learns two-digit addition from examples
# like "37+48=085" by next-token prediction alone. Nobody tells it the rules
# of carrying. We test it on sums it has NEVER seen during training.
# (About a minute on a laptop CPU; seconds on a Colab GPU.)

# %%
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

chars = "0123456789+="
stoi = {c: i for i, c in enumerate(chars)}
V, BLOCK = len(chars), 9                                 # "ab+cd=efg" is 9 characters


def encode(a, b):
    return f"{a:02d}+{b:02d}={a + b:03d}"


pairs = [(a, b) for a in range(100) for b in range(100)]
random.shuffle(pairs)
test_pairs, train_pairs = pairs[:1000], pairs[1000:]     # 1,000 sums kept unseen
data = torch.tensor([[stoi[c] for c in encode(a, b)] for a, b in train_pairs], device=device)
print(f"{len(train_pairs)} training problems, {len(test_pairs)} held-out, e.g. {encode(*train_pairs[0])!r}")

# %%
class Block(nn.Module):
    """One transformer block: masked self-attention, then an MLP, each with a residual connection."""

    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_head = n_head
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK, BLOCK)).bool())

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.n_head)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)                             # residual connection
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, d=64, n_head=4, n_layer=3):
        super().__init__()
        self.tok = nn.Embedding(V, d)                    # token embeddings (Chapter 23)
        self.pos = nn.Embedding(BLOCK, d)                # learned position embeddings
        self.blocks = nn.Sequential(*[Block(d, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        return self.head(self.ln(self.blocks(x)))       # logits for the NEXT token at each position


model = TinyGPT().to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")

# %%
def solve(problems):
    """Greedy decoding: feed 'ab+cd=' and generate three answer digits one at a time."""
    idx = torch.tensor([[stoi[c] for c in f"{a:02d}+{b:02d}="] for a, b in problems], device=device)
    with torch.no_grad():
        for _ in range(3):
            nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
    return ["".join(chars[i] for i in row[6:]) for row in idx.tolist()]


def accuracy(problems):
    answers = solve(problems)
    return sum(ans == f"{a + b:03d}" for ans, (a, b) in zip(answers, problems)) / len(problems)


opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
for step in range(1, 1501):
    batch = data[torch.randint(len(data), (256,), device=device)]
    logits = model(batch[:, :-1])
    # Only the answer digits count: predict positions 6, 7, 8 from what comes before.
    loss = F.cross_entropy(logits[:, 5:].reshape(-1, V), batch[:, 6:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 250, 500, 1000, 1500):
        print(f"step {step:4}  loss {loss.item():.3f}  held-out accuracy {accuracy(test_pairs):.3f}")

# %%
for (a, b), ans in zip(test_pairs[:8], solve(test_pairs[:8])):
    mark = "ok" if ans == f"{a + b:03d}" else "WRONG"
    print(f"{a:2d} + {b:2d} = {ans}   {mark}")

# %%
# The model never saw these sums, yet it answers them: it learned a procedure,
# carrying included, not a lookup table. Try: train on only 500 problems, or
# use n_layer=1 and d=16. When does held-out accuracy fall, and which sums
# does it get wrong first? This is the
# same recipe -- embeddings, masked attention, next-token loss -- that,
# scaled up by a factor of a million, gives a modern LLM (Chapters 28-29).
