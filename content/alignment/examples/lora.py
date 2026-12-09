# LoRA: fine-tuning with a tiny fraction of the parameters
# Full fine-tuning updates every weight of a pretrained layer W (d x d).
# LoRA freezes W and learns a low-rank update instead:
#     W' = W + (alpha / r) * B @ A,   A is r x d, B is d x r, r << d.
# If the change a task needs is (nearly) low-rank, LoRA reaches the same fit
# while training and storing a small fraction of the numbers.

# %%
import torch

torch.manual_seed(0)
d = 256
W0 = torch.randn(d, d) / d ** 0.5                  # "pretrained" weights, frozen

# The new task: the ideal weights differ from W0 by a rank-4 change. The
# training targets are noisy, as real fine-tuning data is.
U, V = torch.randn(d, 4), torch.randn(4, d)
W_task = W0 + 0.3 * (U @ V) / d ** 0.5
X = torch.randn(1024, d)
Y = X @ W_task.T + 0.1 * torch.randn(1024, d)      # what the fine-tuned layer should output
X_test = torch.randn(512, d)
Y_test = X_test @ W_task.T                          # judged against the clean target


def loss_of(W, X, Y):
    return ((X @ W.T - Y) ** 2).mean().item()


print(f"pretrained layer, before fine-tuning: test MSE {loss_of(W0, X_test, Y_test):.4f}")

# %%
def full_finetune(steps=600):
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=1e-3)
    for _ in range(steps):
        loss = ((X @ W.T - Y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), W.numel()


def lora_finetune(r, alpha=None, steps=600):
    alpha = alpha or r
    A = (torch.randn(r, d) / d ** 0.5).requires_grad_(True)
    B = torch.zeros(d, r, requires_grad=True)      # B = 0: training starts exactly at W0
    opt = torch.optim.Adam([A, B], lr=1e-2)
    for _ in range(steps):
        W = W0 + (alpha / r) * B @ A
        loss = ((X @ W.T - Y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return (W0 + (alpha / r) * B @ A).detach(), A.numel() + B.numel()


W_full, n_full = full_finetune()
print(f"full fine-tuning:  {n_full:6,} trainable numbers   test MSE {loss_of(W_full, X_test, Y_test):.4f}")
for r in [1, 2, 4, 8, 16]:
    W_lora, n = lora_finetune(r)
    print(f"LoRA rank {r:2}:      {n:6,} trainable numbers ({n / n_full:5.1%})   test MSE {loss_of(W_lora, X_test, Y_test):.4f}")

# %%
# Below rank 4 the adapter cannot express the change and the error stays
# high. From rank 4 on, LoRA fits the clean target even BETTER than full
# fine-tuning, with about 3% of the trainable numbers: full fine-tuning has
# enough freedom to fit the noise in the training targets too, and the
# low-rank constraint acts as regularisation. Because W0 is untouched, one
# base model can serve many tasks, each with its own small adapter, and an
# adapter can be merged into W after training so inference costs nothing extra.
# Try: make the task change rank 32 instead of 4. Which r do you need now?
