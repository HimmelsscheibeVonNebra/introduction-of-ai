# Train a tiny GPT to do addition
# A decoder-only transformer, the same design as GPT but with about 150,000
# numbers to learn instead of billions, learns two-digit addition from
# examples like "37+48=085" by predicting the next character. Nobody tells it
# how carrying works. We test it on sums it has NEVER seen during training.
# (About a minute on a laptop CPU; seconds on a Colab GPU.)

# %%
import math
import random

import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
# PyTorch is the library for neural networks: torch holds the numbers (tensors),
# nn the building blocks (layers), F ready-made functions such as the loss.
import torch
from torch import nn
from torch.nn import functional as F

# Fix the random seeds so that every run starts from the same numbers.
torch.manual_seed(0)
random.seed(0)
# Use a GPU if there is one; otherwise the CPU (slower, but fine for this model).
device = "cuda" if torch.cuda.is_available() else "cpu"

# The model's whole vocabulary is 12 characters; each gets an ID from 0 to 11.
chars = "0123456789+="
# stoi ("string to integer"): a dictionary from each character to its ID.
stoi = {c: i for i, c in enumerate(chars)}
V, BLOCK = len(chars), 9                                 # "ab+cd=efg" is 9 characters


# Write a problem as a 9-character string: 2 digits, '+', 2 digits, '=', 3 digits.
def encode(a, b):
    return f"{a:02d}+{b:02d}={a + b:03d}"


# All 10,000 problems, shuffled; 1,000 are kept aside and never used in training.
# (the list comprehension builds every pair (a, b) with a and b from 0 to 99)
pairs = [(a, b) for a in range(100) for b in range(100)]
random.shuffle(pairs)
test_pairs, train_pairs = pairs[:1000], pairs[1000:]
# Turn each training problem into a row of 9 token IDs: a table of whole numbers.
data = torch.tensor([[stoi[c] for c in encode(a, b)] for a, b in train_pairs], device=device)
print(f"{len(train_pairs)} training problems, {len(test_pairs)} held-out")
print(f"example {encode(*train_pairs[0])!r} as token IDs: {data[0].tolist()}")


# %%
# One transformer block: masked self-attention, then an MLP, each wrapped in a
# residual connection and preceded by layer normalization.
# A class bundles a piece of the model with the code that runs it. __init__
# creates the layers once (d = numbers per token); forward says what happens
# to the data each time it passes through.
class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)                   # queries, keys and values in one matrix
        self.proj = nn.Linear(d, d)                      # mixes the heads back together
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_head = n_head
        # The causal mask: a 9 x 9 table that is True on and below the diagonal
        # (token i may look at tokens 0..i) and False above it (the future).
        self.register_buffer("mask", torch.tril(torch.ones(BLOCK, BLOCK)).bool())

    def forward(self, x):
        B, T, D = x.shape                                # batch size, tokens, numbers per token
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
        # Cut each token's numbers into n_head pieces, one piece per head.
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        # Scores = queries . keys / sqrt(head size); then hide the future with
        # minus infinity and apply softmax, exactly as in the attention chapter.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.n_head)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
        # Blend the values by the weights, then glue the heads back together.
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)                             # residual connection 1
        return x + self.mlp(self.ln2(x))                 # residual connection 2


# The whole model: embeddings at the bottom, 3 blocks, a score for each character on top.
class TinyGPT(nn.Module):
    def __init__(self, d=64, n_head=4, n_layer=3):
        super().__init__()
        self.tok = nn.Embedding(V, d)                    # token embeddings
        self.pos = nn.Embedding(BLOCK, d)                # learned position embeddings
        self.blocks = nn.Sequential(*[Block(d, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        return self.head(self.ln(self.blocks(x)))       # scores for the NEXT token at each position


# Build the model. Its numbers (parameters) start random; training will change them.
model = TinyGPT().to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")


# %%
# Answer questions the way a chat model writes: feed "ab+cd=", pick the most
# likely next character, append it, and repeat three times (greedy decoding).
def solve(problems):
    idx = torch.tensor([[stoi[c] for c in f"{a:02d}+{b:02d}="] for a, b in problems], device=device)
    # no_grad: we are only asking questions, not training, so skip the bookkeeping
    # that training needs. This saves time and memory.
    with torch.no_grad():
        for _ in range(3):
            nxt = model(idx)[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], dim=1)
    return ["".join(chars[i] for i in row[6:]) for row in idx.tolist()]


# The share of problems answered exactly right.
def accuracy(problems):
    answers = solve(problems)
    return sum(ans == f"{a + b:03d}" for ans, (a, b) in zip(answers, problems)) / len(problems)


# %%
# Training: 1,500 small steps, each on 256 random training problems.
# The optimizer changes the model's numbers a little after every step (AdamW).
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
losses, checks = [], []
for step in range(1, 1501):
    # Pick 256 random training problems, show the model all but the last character
    # of each, and let it produce scores for the next character at every position.
    batch = data[torch.randint(len(data), (256,), device=device)]
    logits = model(batch[:, :-1])
    # Only the answer digits count: predict positions 6, 7, 8 from what comes before.
    loss = F.cross_entropy(logits[:, 5:].reshape(-1, V), batch[:, 6:].reshape(-1))
    # The training step: clear old gradients, compute how each number should
    # change to reduce the loss (backpropagation), then change them a little.
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step == 1 or step % 50 == 0:
        checks.append((step, accuracy(test_pairs)))
    if step in (1, 250, 500, 1000, 1500):
        print(f"step {step:4}  loss {loss.item():.3f}  held-out accuracy {checks[-1][1]:.3f}")

# %%
# Eight problems the model never saw during training.
for (a, b), ans in zip(test_pairs[:8], solve(test_pairs[:8])):
    mark = "ok" if ans == f"{a + b:03d}" else "WRONG"
    print(f"{a:2d} + {b:2d} = {ans}   {mark}")

# %%
# Learning curves: the loss falls, and accuracy on unseen sums jumps up.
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
# Try: train on only 500 problems (train_pairs[:500]), or use n_layer=1 and
# d=16. When does held-out accuracy fall, and which sums does it get wrong
# first? Then remove the position embedding (self.pos) and predict what happens.
