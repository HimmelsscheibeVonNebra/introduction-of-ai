# LoRA: 매개변수의 아주 작은 일부만 파인튜닝하기
# 전체 파인튜닝은 사전학습된 가중치 행렬 W의 숫자를 모두 바꿉니다.
# LoRA는 W를 얼려 두고, "변화"를 가느다란 행렬 두 개의 곱 B × A로
# 배웁니다. 변화에 단순한 패턴(낮은 랭크)이 있다면, 숫자의 작은 일부만
# 학습하고도 똑같이 잘 맞습니다.

# %%
import torch

torch.manual_seed(0)

# 먼저 손으로: 열 하나와 행 하나를 곱해서 만든 4 x 4 변화.
column = torch.tensor([[1.0], [2.0], [0.0], [1.0]])     # 4 x 1
row = torch.tensor([[3.0, 0.0, 1.0, 2.0]])              # 1 x 4
change = column @ row                                   # 4 x 4, "랭크 1"
print("column @ row =\n", change)
print(f"{change.numel()} numbers in the change, described by only {column.numel() + row.numel()}")

# %%
# 실제 크기의 실험. 사전학습된 층 하나: 256 x 256 행렬, 얼려 둠.
d = 256
W0 = torch.randn(d, d) / d ** 0.5

# 새 과제: 이상적인 가중치가 W0과 랭크 4짜리 변화만큼 다릅니다. 학습용 정답에는
# 실제 파인튜닝 데이터처럼 잡음이 섞여 있습니다.
U = torch.randn(d, 4)
V = torch.randn(4, d)
W_task = W0 + 0.3 * (U @ V) / d ** 0.5
X = torch.randn(1024, d)
Y = X @ W_task.T + 0.1 * torch.randn(1024, d)      # 파인튜닝된 층이 내야 할 출력
X_test = torch.randn(512, d)
Y_test = X_test @ W_task.T                          # 잡음 없는 정답과 비교해 채점합니다


# 평균 제곱 오차: (출력 - 정답)을 제곱한 값의 평균.
def loss_of(W, X, Y):
    return ((X @ W.T - Y) ** 2).mean().item()


print(f"pretrained layer, before fine-tuning: test MSE {loss_of(W0, X_test, Y_test):.4f}")

# %%
# 전체 파인튜닝: 256 x 256개의 숫자가 모두 바뀔 수 있습니다.
def full_finetune(steps=600):
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=1e-3)
    for _ in range(steps):
        loss = ((X @ W.T - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), W.numel()


# LoRA: W0은 고정; 가느다란 행렬 A(r x d)와 B(d x r)만 배웁니다.
def lora_finetune(r, alpha=None, steps=600):
    alpha = alpha or r
    A = (torch.randn(r, d) / d ** 0.5).requires_grad_(True)
    B = torch.zeros(d, r, requires_grad=True)      # B = 0이므로 학습이 정확히 W0에서 시작합니다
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
# 랭크 4보다 작으면 어댑터가 변화를 표현하지 못해서 오차가 높게 남습니다.
# 랭크 4부터 LoRA는 학습 숫자의 약 3%만으로 잡음 없는 정답에 전체 파인튜닝보다도
# 더 잘 맞습니다. 전체 파인튜닝은 정답에 섞인 잡음까지 맞출 수 있을 만큼 자유롭기
# 때문입니다. W0은 그대로이므로, 기본 모델 하나가 과제마다 작은 어댑터를 하나씩 붙여
# 여러 과제를 맡을 수 있습니다.
# 해 보기: 과제의 변화를 랭크 4 대신 32로 만들어 보세요. 이제 랭크 r이 얼마나 필요할까요?
