# Quantisation: storing weights in 8 or 4 bits
# Model weights are usually trained as 16- or 32-bit decimal numbers. Serving them as 8-bit
# or 4-bit whole numbers cuts memory 2 to 8 times, and decoding speed depends mostly on how
# many bytes must be read per token. The price is rounding error. We round by hand first,
# then quantise a small trained network and measure the error and the accuracy that survives.

# %%
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(0)
torch.set_num_threads(1)

# By hand: store five weights as integers from -7 to +7 (4 bits, one bit is the sign).
# The scale is the biggest weight divided by 7, so the biggest weight becomes exactly 7.
weights = np.array([0.10, -0.32, 0.06, 0.70, -0.21])
scale = np.abs(weights).max() / 7
integers = np.round(weights / scale).astype(int)
restored = integers * scale
print("scale:", round(float(scale), 3))
print("stored integers:", integers.tolist())
print("restored weights:", np.round(restored, 3).tolist())
print("rounding error:", np.round(weights - restored, 3).tolist())


# The same idea for a whole matrix. "per_channel" gives every row (one output channel) its own
# scale; otherwise the whole matrix shares one scale. The function returns the restored
# (de-quantised) values so we can measure the error.
def quantize(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return q * scale


# %%
# 1. Error on a random weight matrix with a few large "outlier" values, as real LLM
# weights have. W[mask] *= 20 makes about 1 in 1000 weights 20 times bigger.
W = torch.randn(512, 512) * 0.02
W[torch.rand_like(W) < 0.001] *= 20
print("\nrelative error of the weights (||W - Wq|| / ||W||):")
for bits in [8, 4, 2]:
    for pc in [False, True]:
        err = ((W - quantize(W, bits, pc)).norm() / W.norm()).item()
        print(f"  int{bits} {'per-channel' if pc else 'per-tensor ':11}: {err:.3f}")

# %%
# 2. Does the network still work? Train a small classifier on the 8 x 8 digit images, then
# quantise all its weight matrices and test again.
d = load_digits()
X_tr, X_te, y_tr, y_te = train_test_split(torch.tensor(d.data / 16, dtype=torch.float32),
                                          torch.tensor(d.target), test_size=0.3, random_state=0)
net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for _ in range(300):
    loss = nn.functional.cross_entropy(net(X_tr), y_tr)
    opt.zero_grad()
    loss.backward()
    opt.step()


# Accuracy = the share of test images whose highest-scored digit is the right one.
def accuracy(model):
    with torch.no_grad():
        return (model(X_te).argmax(1) == y_te).float().mean().item()


print(f"\nfloat32 network: test accuracy {accuracy(net):.3f}")

# Keep a copy of the original weights, then for each bit width overwrite the weights with
# their quantised versions and test. At the end we put the originals back.
original = {n: p.detach().clone() for n, p in net.named_parameters() if p.dim() == 2}
for bits in [8, 4, 3, 2]:
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n in original:
                p.copy_(quantize(original[n], bits, per_channel=True))
    print(f"int{bits} weights (per-channel): test accuracy {accuracy(net):.3f}")
with torch.no_grad():
    for n, p in net.named_parameters():
        if n in original:
            p.copy_(original[n])

# %%
# 3. What it means for an LLM: weight memory = number of parameters x bytes per weight.
print("\nweight memory for a 7-billion-parameter model:")
for name, bits in [("float32", 32), ("bfloat16", 16), ("int8", 8), ("int4", 4)]:
    print(f"  {name:9} {7e9 * bits / 8 / 1e9:5.1f} GB")

# %%
# For this small network 8, 4 and even 3 bits per channel cost almost no accuracy; at 2
# bits (every weight becomes -1, 0 or +1 times a scale) it breaks down. Large models are
# more sensitive, so 8 and 4 bits are the common choices. Per-channel scales matter
# because one outlier would otherwise set the scale for everything. Real 4-bit methods
# add finer groups and use calibration data to choose which errors matter.
# Try: use per-tensor scales in part 2. At how many bits does accuracy collapse?
