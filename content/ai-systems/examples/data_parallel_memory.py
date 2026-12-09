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

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
X = torch.randn(256, 32)
y = torch.randint(0, 10, (256,))
loss_fn = nn.CrossEntropyLoss()

# Reference: one worker, the whole batch of 256.
model.zero_grad()
loss_fn(model(X), y).backward()
full_grad = [p.grad.clone() for p in model.parameters()]

# Data parallel: 4 workers, each with an identical copy of the model and 64 examples.
workers = [copy.deepcopy(model) for _ in range(4)]
local_grads = []
for w, xb, yb in zip(workers, X.chunk(4), y.chunk(4)):
    w.zero_grad()
    loss_fn(w(xb), yb).backward()                 # each worker: forward + backward on its shard
    local_grads.append([p.grad for p in w.parameters()])
averaged = [torch.stack(gs).mean(0) for gs in zip(*local_grads)]   # all-reduce (average)

diff = max((a - b).abs().max().item() for a, b in zip(averaged, full_grad))
print(f"largest difference between averaged and full-batch gradient: {diff:.1e}")
n_params = sum(p.numel() for p in model.parameters())
print(f"each step, every worker sends and receives about {n_params:,} numbers "
      f"({n_params * 4 / 1024:.1f} KiB in float32)")

# %%
# Part 2: memory needed to TRAIN a model with Adam in mixed precision
# (a common rule of thumb: 16 bytes per parameter before activations).
def training_memory_gb(n_params, bytes_weights=2, bytes_grads=2, bytes_master=4, bytes_adam=8):
    per_param = bytes_weights + bytes_grads + bytes_master + bytes_adam
    return n_params * per_param / 1e9, per_param


def inference_memory_gb(n_params, bytes_per_weight):
    return n_params * bytes_per_weight / 1e9


def kv_cache_gb(layers, d_model, seq_len, batch, bytes_per=2):
    return 2 * layers * d_model * seq_len * batch * bytes_per / 1e9   # keys and values


print(f"\n{'model':>8} {'train (no activations)':>24} {'infer bf16':>11} {'infer int4':>11}")
for name, n in [("125M", 125e6), ("1.3B", 1.3e9), ("7B", 7e9), ("70B", 70e9)]:
    train, per = training_memory_gb(n)
    print(f"{name:>8} {train:>20.1f} GB {inference_memory_gb(n, 2):>8.1f} GB {inference_memory_gb(n, 0.5):>8.1f} GB")
print(f"(training: {per} bytes/parameter = bf16 weights 2 + grads 2 + fp32 master copy 4 + Adam moments 8)")
print(f"KV cache, 32 layers, d_model 4096, 4,096 tokens, batch 8: {kv_cache_gb(32, 4096, 4096, 8):.1f} GB")

# %%
# Part 3: compute, energy and cost. A widely used estimate: training a dense
# transformer costs about 6 x parameters x tokens floating-point operations.
# ALL hardware numbers below are ASSUMPTIONS for illustration -- change them.
ASSUMED_GPU_FLOPS = 400e12        # peak bf16 FLOP/s of one accelerator (assumption)
ASSUMED_UTILISATION = 0.40        # fraction of peak actually achieved (assumption)
ASSUMED_GPU_WATTS = 700           # power per accelerator incl. a share of the server (assumption)
ASSUMED_PRICE_PER_GPU_HOUR = 2.0  # rental price in dollars (assumption)

for name, n, tokens in [("125M on 2.5B tokens", 125e6, 2.5e9), ("7B on 2T tokens", 7e9, 2e12)]:
    flops = 6 * n * tokens
    gpu_hours = flops / (ASSUMED_GPU_FLOPS * ASSUMED_UTILISATION) / 3600
    energy_kwh = gpu_hours * ASSUMED_GPU_WATTS / 1e3
    print(f"\n{name}: {flops:.1e} FLOPs -> {gpu_hours:,.0f} GPU-hours, "
          f"{energy_kwh:,.0f} kWh, about ${gpu_hours * ASSUMED_PRICE_PER_GPU_HOUR:,.0f} under these assumptions")

# %%
# Data parallelism gives exactly the large-batch gradient -- the cost is
# communication: every step, every worker exchanges a full set of gradients.
# Memory is usually the first wall: training needs several times the memory of
# inference, which is why large models are split across devices (tensor,
# pipeline and fully sharded data parallelism) and why quantised inference
# (Chapter 30) fits on small machines.
# Try: halve ASSUMED_UTILISATION. Which numbers double? What does that say
# about the value of making kernels efficient?
