# LoRA: fine-tuning a tiny fraction of the parameters
# Full fine-tuning changes every number in a pretrained weight matrix W.
# LoRA keeps W frozen and learns the CHANGE as the product of two thin
# matrices, B times A. If the change has a simple pattern (a low rank), this
# fits just as well while training only a small fraction of the numbers.

# %%
import torch

torch.manual_seed(0)

# By hand first: a 4 x 4 change built from one column times one row.
column = torch.tensor([[1.0], [2.0], [0.0], [1.0]])     # 4 x 1
row = torch.tensor([[3.0, 0.0, 1.0, 2.0]])              # 1 x 4
change = column @ row                                   # 4 x 4, "rank 1"
print("column @ row =\n", change)
print(f"{change.numel()} numbers in the change, described by only {column.numel() + row.numel()}")

# %%
# The real-sized experiment. One pretrained layer: a 256 x 256 matrix, frozen.
d = 256
W0 = torch.randn(d, d) / d ** 0.5

# The new task: the ideal weights differ from W0 by a rank-4 change. The
# training targets are noisy, as real fine-tuning data is.
U = torch.randn(d, 4)
V = torch.randn(4, d)
W_task = W0 + 0.3 * (U @ V) / d ** 0.5
X = torch.randn(1024, d)
Y = X @ W_task.T + 0.1 * torch.randn(1024, d)      # what the fine-tuned layer should output
X_test = torch.randn(512, d)
Y_test = X_test @ W_task.T                          # judged against the clean target


# Mean squared error: the average of (output - target) squared.
def loss_of(W, X, Y):
    return ((X @ W.T - Y) ** 2).mean().item()


print(f"pretrained layer, before fine-tuning: test MSE {loss_of(W0, X_test, Y_test):.4f}")

# %%
# Full fine-tuning: every one of the 256 x 256 numbers may change.
def full_finetune(steps=600):
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=1e-3)
    for _ in range(steps):
        loss = ((X @ W.T - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), W.numel()


# LoRA: W0 stays fixed; only the thin matrices A (r x d) and B (d x r) learn.
def lora_finetune(r, alpha=None, steps=600):
    alpha = alpha or r
    A = (torch.randn(r, d) / d ** 0.5).requires_grad_(True)
    B = torch.zeros(d, r, requires_grad=True)      # B = 0, so training starts exactly at W0
    opt = torch.optim.Adam([A, B], lr=1e-2)
    for _ in range(steps):
        W = W0 + (alpha / r) * B @ A
        loss = ((X @ W.T - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (W0 + (alpha / r) * B @ A).detach(), A.numel() + B.numel()


W_full, n_full = full_finetune()
print(f"full fine-tuning:  {n_full:6,} trainable numbers   test MSE {loss_of(W_full, X_test, Y_test):.4f}")
for r in [1, 2, 4, 8, 16]:
    W_lora, n = lora_finetune(r)
    print(f"LoRA rank {r:2}:      {n:6,} trainable numbers ({n / n_full:5.1%})   test MSE {loss_of(W_lora, X_test, Y_test):.4f}")

# %%
# Below rank 4 the adapter cannot express the change, so the error stays
# high. From rank 4 on, LoRA fits the clean target even BETTER than full
# fine-tuning, with about 3% of the trainable numbers: full fine-tuning is free
# enough to fit the noise in the targets as well. Because W0 is untouched, one
# base model can serve many tasks, each with its own small adapter.
# Try: make the task's change rank 32 instead of 4. Which rank r do you need now?
