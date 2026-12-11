# A tiny CLIP: matching images and captions in one embedding space
# Two encoders, one for 8x8 digit images and one for short captions, are trained so that an image and ITS caption
# get similar vectors and all other pairs get different ones. No digit labels are used, only (image, caption) pairs.
# Afterwards we classify images "zero-shot" by comparing them with captions we write, and search images with text.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

# Fix the random seeds so that every run gives exactly the same numbers.
torch.manual_seed(0)
rng = np.random.default_rng(0)

# %%
# The idea by hand, with 3 pictures and 3 captions that already have 2-number vectors of length 1.
# Row i of the table = how similar picture i is to each caption (a dot product, as in the vectors chapter).
pics = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
caps = np.array([[0.96, 0.28], [0.28, 0.96], [0.6, 0.8]])
sims = pics @ caps.T
print("similarity table (rows = pictures, columns = captions):")
print(np.round(sims, 3))

# A softmax turns each row into probabilities that add up to 1. We want the correct caption (the diagonal) to win.
# The 5.0 is a "temperature" knob: bigger means a sharper contest between the captions.
logits = 5.0 * sims
probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
print("probability of the right caption:", np.round(np.diag(probs), 3))
print("loss for these pictures = average of -log(right probability) =", round(float(np.mean(-np.log(np.diag(probs)))), 3))

# %%
# The data: 1797 digit pictures, and one caption for each, made from a randomly chosen template.
NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TEMPLATES = ["a handwritten {n}", "the digit {n}", "someone wrote a {n}",
             "a scanned {n} that is {p}", "an {p} number written as {n}"]


# Make a caption for digit d: fill the blanks {n} (name) and {p} (even or odd) of a random template.
def caption(d):
    t = TEMPLATES[rng.integers(len(TEMPLATES))]
    return t.format(n=NAMES[d], p="even" if d % 2 == 0 else "odd")


digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
labels = digits.target
# Split into 70% for training and 30% for testing (stratify keeps all digits in both parts in equal proportion).
idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.3, random_state=0, stratify=labels)
captions = [caption(d) for d in labels]
print("example pairs:", [(int(labels[i]), captions[i]) for i in idx_tr[:3]])

# %%
# Turn words into numbers: a vocabulary (list of all words) and a dictionary from each word to its position.
vocab = sorted({w for c in captions for w in c.split()} | {"photo", "of", "number", "picture"})
w2i = {w: i for i, w in enumerate(vocab)}


# "Bag of words": a caption becomes a list of 0s and 1s, with a 1 for every vocabulary word it contains.
def tokenize(texts):
    out = torch.zeros(len(texts), len(vocab))
    for r, t in enumerate(texts):
        for w in t.split():
            if w in w2i:
                out[r, w2i[w]] = 1
    return out


# %%
# The two encoders. Both end in 32 numbers, so pictures and captions live in the same 32-dimensional space.
image_enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
text_enc = nn.Sequential(nn.Linear(len(vocab), 64), nn.ReLU(), nn.Linear(64, 32))
# The temperature knob from the hand example, but now the network learns it. We store its logarithm.
log_temp = nn.Parameter(torch.tensor(np.log(1 / 0.1), dtype=torch.float32))


# Encode and then scale every vector to length 1, so that a dot product equals the cosine similarity.
def embed_images(x):
    return F.normalize(image_enc(x), dim=1)


def embed_texts(texts):
    return F.normalize(text_enc(tokenize(texts)), dim=1)


# %%
# Training: 1500 rounds. Each round takes 128 random (picture, caption) pairs and builds the 128 x 128 similarity table.
# The right caption of picture i is caption i, so the targets are the diagonal 0, 1, 2, ...
params = list(image_enc.parameters()) + list(text_enc.parameters()) + [log_temp]
opt = torch.optim.Adam(params, lr=2e-3)
for step in range(1, 1501):
    b = rng.choice(idx_tr, 128, replace=False)
    img = embed_images(X[b])
    txt = embed_texts([captions[i] for i in b])
    logits = log_temp.exp() * img @ txt.T
    target = torch.arange(len(b))
    # Read the table by rows (picture -> caption) and by columns (caption -> picture); average the two losses.
    loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (1, 500, 1500):
        print(f"step {step:4}: contrastive loss {loss.item():.3f}")

# %%
# Zero-shot classification: write one caption per digit, embed them, and give each test picture the digit of its
# most similar caption. "the digit {n}" was a training template; the other two prompts were never seen in training.
@torch.no_grad()
def zero_shot(prompt):
    txt = embed_texts([prompt.format(n=n) for n in NAMES])
    img = embed_images(X[idx_te])
    return float(np.mean((img @ txt.T).argmax(1).numpy() == labels[idx_te]))


for prompt in ["the digit {n}", "a photo of the number {n}", "{n}"]:
    print(f"zero-shot accuracy with prompt {prompt!r}: {zero_shot(prompt):.3f}")

# %%
# Text-to-image search: embed a query, and show the true digits of the 10 test pictures closest to it.
# The last two queries ask about a property (odd/even) rather than a digit.
with torch.no_grad():
    img = embed_images(X[idx_te])
    for query in ["a handwritten three", "a picture of the digit eight", "an odd number", "an even number"]:
        top = (img @ embed_texts([query]).T).squeeze(1).topk(10).indices.numpy()
        print(f"{query!r:32} -> top-10 digits {labels[idx_te][top].tolist()}")

# %%
# Digit identity was learned well from captions alone, and unseen prompts work about as well as a training template.
# Parity did NOT transfer: "an odd number" returns mostly 8s. Every training caption also named the digit, so the model
# never needed "odd" or "even" to find the right caption. It learned a shortcut: a contrastive model learns what helps
# it match the pairs in its data, nothing more.
# Try: add captions that mention ONLY parity ("an odd number") and query again.
