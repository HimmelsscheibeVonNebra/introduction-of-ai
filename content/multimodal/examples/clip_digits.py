# A tiny CLIP: matching images and captions in one embedding space
# Two encoders -- one for 8x8 digit images, one for short captions -- are
# trained so that an image and ITS caption get similar vectors, while all
# other pairs in the batch get dissimilar ones (a contrastive loss). No class
# labels are used directly, only (image, caption) pairs. Afterwards we can
# classify images "zero-shot" by comparing them with captions we write, and
# search images with text.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)
NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a handwritten {n}", "the digit {n}", "someone wrote a {n}",
             "a scanned {n} that is {p}", "an {p} number written as {n}"]


def caption(d):
    t = TEMPLATES[rng.integers(len(TEMPLATES))]
    return t.format(n=NAMES[d], p="even" if d % 2 == 0 else "odd")


digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
labels = digits.target
idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=0, stratify=labels)
captions = [caption(d) for d in labels]
print("example pairs:", [(int(labels[i]), captions[i]) for i in idx_tr[:3]])

vocab = sorted({w for c in captions for w in c.split()} | {"photo", "of", "number", "picture"})
w2i = {w: i for i, w in enumerate(vocab)}


def tokenize(texts):
    """Bag of words: a fixed-length 0/1 vector per caption (unknown words are ignored)."""
    out = torch.zeros(len(texts), len(vocab))
    for r, t in enumerate(texts):
        for w in t.split():
            if w in w2i:
                out[r, w2i[w]] = 1
    return out


image_enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
text_enc = nn.Sequential(nn.Linear(len(vocab), 64), nn.ReLU(), nn.Linear(64, 32))
log_temp = nn.Parameter(torch.tensor(np.log(1 / 0.1), dtype=torch.float32))   # learnable temperature


def embed_images(x):
    return F.normalize(image_enc(x), dim=1)


def embed_texts(texts):
    return F.normalize(text_enc(tokenize(texts)), dim=1)


# %%
params = list(image_enc.parameters()) + list(text_enc.parameters()) + [log_temp]
opt = torch.optim.Adam(params, lr=2e-3)
for step in range(1, 1501):
    b = rng.choice(idx_tr, 128, replace=False)
    img = embed_images(X[b])
    txt = embed_texts([captions[i] for i in b])
    logits = log_temp.exp() * img @ txt.T          # (128, 128): every image vs every caption
    target = torch.arange(len(b))                  # the right caption is on the diagonal
    loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (1, 500, 1500):
        print(f"step {step:4}: contrastive loss {loss.item():.3f}")

# %%
# Zero-shot classification: write one caption per class and pick the most
# similar one. "the digit {n}" was a training template; the other two were
# never seen during training.
@torch.no_grad()
def zero_shot(prompt):
    txt = embed_texts([prompt.format(n=n) for n in NAMES])
    img = embed_images(X[idx_te])
    return float(np.mean((img @ txt.T).argmax(1).numpy() == labels[idx_te]))


for prompt in ["the digit {n}", "a photo of the number {n}", "{n}"]:
    print(f"zero-shot accuracy with prompt {prompt!r}: {zero_shot(prompt):.3f}")

# %%
# Text-to-image search, including a query about a property (odd/even) rather than a digit.
with torch.no_grad():
    img = embed_images(X[idx_te])
    for query in ["a handwritten three", "a picture of the digit eight", "an odd number", "an even number"]:
        top = (img @ embed_texts([query]).T).squeeze(1).topk(10).indices.numpy()
        print(f"{query!r:32} -> top-10 digits {labels[idx_te][top].tolist()}")

# %%
# Digit identity was learned well from captions alone, and prompts the model
# never saw classify about as well as a training template -- though a long,
# unfamiliar query such as "a picture of the digit eight" retrieves a noisy
# mix. Parity did NOT
# transfer: "an odd number" returns mostly 8s. Every training caption also
# named the digit, so the model never needed "odd" or "even" to find the
# right caption -- it learned a shortcut. Contrastive models learn exactly
# what helps them match pairs in their data, nothing more. Real CLIP was
# trained the same way on hundreds of millions of web image-text pairs.
# Try: add captions that mention ONLY parity ("an odd number") and query again.
