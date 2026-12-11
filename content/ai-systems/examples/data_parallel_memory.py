# Data parallelism, memory budgets and energy
# Part 1 simulates data-parallel training on one machine: split a batch across
# 4 "workers", let each compute gradients on its share, average them (the
# all-reduce step), and check that the result equals the gradient of the whole
# batch. Part 2 estimates how much GPU memory training and inference need.
# Part 3 turns compute into energy and cost -- with every assumption printed.

# %%
import copy

import torch
from torch import nn

# By hand first. Suppose four examples give these gradients for one weight.
# One worker with all four examples averages them: (2 + 4 + 6 + 8) / 4 = 5.
# Two workers with two examples each average their own pair, then average the
# two answers: (2 + 4) / 2 = 3 and (6 + 8) / 2 = 7, then (3 + 7) / 2 = 5. Same!
example_grads = [2.0, 4.0, 6.0, 8.0]
one_worker = sum(example_grads) / 4
two_workers = (sum(example_grads[:2]) / 2 + sum(example_grads[2:]) / 2) / 2
print(f"one worker: {one_worker}, two workers averaged: {two_workers}")

# %%
# The same check with a real (small) neural network. The model has two layers,
# 32 inputs -> 64 -> 10 outputs; X holds 256 random examples, y their classes.
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
X = torch.randn(256, 32)
y = torch.randint(0, 10, (256,))
loss_fn = nn.CrossEntropyLoss()

# Reference: one worker, the whole batch of 256. backward() fills p.grad with
# the gradient of the loss for every parameter p; clone() keeps a copy.
model.zero_grad()
loss_fn(model(X), y).backward()
full_grad = [p.grad.clone() for p in model.parameters()]

# Data parallel: 4 workers, each with an identical copy of the model and 64 examples.
# X.chunk(4) cuts the batch into 4 equal pieces; zip walks over workers and pieces together.
workers = [copy.deepcopy(model) for _ in range(4)]
local_grads = []
for w, xb, yb in zip(workers, X.chunk(4), y.chunk(4)):
    w.zero_grad()
    loss_fn(w(xb), yb).backward()                 # each worker: forward + backward on its shard
    local_grads.append([p.grad for p in w.parameters()])

# All-reduce: for every parameter, stack the 4 workers' gradients and take their mean.
averaged = [torch.stack(gs).mean(0) for gs in zip(*local_grads)]

# How different are the two answers? Any difference is only rounding of decimals.
diff = max((a - b).abs().max().item() for a, b in zip(averaged, full_grad))
print(f"largest difference between averaged and full-batch gradient: {diff:.1e}")
n_params = sum(p.numel() for p in model.parameters())
print(f"each step, every worker sends and receives about {n_params:,} numbers "
      f"({n_params * 4 / 1024:.1f} KiB in float32)")

# %%
# Part 2, by hand first: training with the Adam optimiser in mixed precision
# keeps, for every parameter, 2 bytes of weight + 2 of gradient + 4 for a
# full-precision master copy + 8 for Adam's two running averages = 16 bytes.
# A model with 1 billion parameters therefore needs 1e9 x 16 = 16e9 bytes = 16 GB.
# Serving only needs the weights: 2 bytes each in bf16, half a byte at 4 bits.
def training_memory_gb(n_params, bytes_weights=2, bytes_grads=2, bytes_master=4, bytes_adam=8):
    per_param = bytes_weights + bytes_grads + bytes_master + bytes_adam
    return n_params * per_param / 1e9, per_param


def inference_memory_gb(n_params, bytes_per_weight):
    return n_params * bytes_per_weight / 1e9


# The KV cache (see the serving chapter) stores keys and values (the factor 2)
# for every layer, every token and every request in the batch.
def kv_cache_gb(layers, d_model, seq_len, batch, bytes_per=2):
    return 2 * layers * d_model * seq_len * batch * bytes_per / 1e9


# One row per model size. ":>8" right-aligns a value in 8 characters so columns line up.
print(f"{'model':>8} {'train (no activations)':>24} {'infer bf16':>11} {'infer int4':>11}")
for name, n in [("125M", 125e6), ("1.3B", 1.3e9), ("7B", 7e9), ("70B", 70e9)]:
    train, per = training_memory_gb(n)
    print(f"{name:>8} {train:>20.1f} GB {inference_memory_gb(n, 2):>8.1f} GB {inference_memory_gb(n, 0.5):>8.1f} GB")
print(f"(training: {per} bytes/parameter = bf16 weights 2 + grads 2 + fp32 master copy 4 + Adam moments 8)")
print(f"KV cache, 32 layers, d_model 4096, 4,096 tokens, batch 8: {kv_cache_gb(32, 4096, 4096, 8):.1f} GB")

# %%
# Part 3, by hand first. A common estimate: training a transformer needs about
# 6 x parameters x tokens FLOPs (2 forward, 4 backward). For 125 million
# parameters and 2.5 billion tokens: 6 x 125e6 x 2.5e9 = 1.875e18 FLOPs.
# A GPU that does 400e12 FLOP/s at 40% efficiency delivers 1.6e14 FLOP/s,
# so it needs 1.875e18 / 1.6e14 = 11,719 seconds = 3.26 hours.
# At 700 watts = 0.7 kW that is 3.26 x 0.7 = 2.3 kWh of energy, and at 2 dollars
# per GPU-hour about 6.5 dollars. The loop below does exactly this arithmetic.
# ALL hardware numbers are ASSUMPTIONS for illustration: change them.
ASSUMED_GPU_FLOPS = 400e12        # peak bf16 FLOP/s of one accelerator (assumption)
ASSUMED_UTILISATION = 0.40        # fraction of peak actually achieved (assumption)
ASSUMED_GPU_WATTS = 700           # power per accelerator incl. a share of the server (assumption)
ASSUMED_PRICE_PER_GPU_HOUR = 2.0  # rental price in dollars (assumption)

for name, n, tokens in [("125M on 2.5B tokens", 125e6, 2.5e9), ("7B on 2T tokens", 7e9, 2e12)]:
    flops = 6 * n * tokens
    gpu_hours = flops / (ASSUMED_GPU_FLOPS * ASSUMED_UTILISATION) / 3600
    energy_kwh = gpu_hours * ASSUMED_GPU_WATTS / 1e3
    print(f"\n{name}: {flops:.1e} FLOPs -> {gpu_hours:,.2f} GPU-hours, "
          f"{energy_kwh:,.1f} kWh, about ${gpu_hours * ASSUMED_PRICE_PER_GPU_HOUR:,.2f} under these assumptions")

# %%
# Data parallelism gives exactly the large-batch gradient. The cost is
# communication: every step, every worker exchanges a full set of gradients.
# Memory is usually the first wall: training needs about 8 times the memory of
# bf16 inference, which is why large models are split across devices (tensor,
# pipeline and fully sharded data parallelism) and why quantised inference
# fits on small machines.
# Try: halve ASSUMED_UTILISATION. Which numbers double? What does that say
# about the value of making kernels efficient?
