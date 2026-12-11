# 데이터 병렬화, 메모리 예산, 그리고 에너지
# 1부는 한 컴퓨터에서 데이터 병렬 학습을 흉내 냅니다. 배치를 4명의 "워커"에게 나누고,
# 각자 자기 몫의 기울기를 계산하게 한 다음 평균을 내어(all-reduce 단계), 그 결과가
# 배치 전체의 기울기와 같은지 확인합니다.
# 2부는 학습과 추론에 GPU 메모리가 얼마나 드는지 추정합니다.
# 3부는 연산량을 에너지와 비용으로 바꾸고, 모든 가정을 출력합니다.

# %%
import copy

import torch
from torch import nn

# 먼저 손으로. 예제 네 개가 가중치 하나에 대해 이런 기울기를 냈다고 합시다.
# 워커 한 명이 네 예제를 모두 평균하면 (2 + 4 + 6 + 8) / 4 = 5입니다.
# 워커 두 명이 두 예제씩 맡아 각자 평균을 내고, 그 두 답을 다시 평균하면
# (2 + 4) / 2 = 3, (6 + 8) / 2 = 7, 그리고 (3 + 7) / 2 = 5. 같습니다!
example_grads = [2.0, 4.0, 6.0, 8.0]
one_worker = sum(example_grads) / 4
two_workers = (sum(example_grads[:2]) / 2 + sum(example_grads[2:]) / 2) / 2
print(f"one worker: {one_worker}, two workers averaged: {two_workers}")

# %%
# 이번에는 진짜(작은) 신경망으로 같은 확인을 합니다. 모델은 두 층, 입력 32개 -> 64개 ->
# 출력 10개이고, X는 무작위 예제 256개, y는 그 클래스입니다.
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
X = torch.randn(256, 32)
y = torch.randint(0, 10, (256,))
loss_fn = nn.CrossEntropyLoss()

# 기준: 워커 한 명이 256개 배치 전체를 처리합니다. backward()는 모든 파라미터 p의
# p.grad에 손실의 기울기를 채우고, clone()은 복사본을 남깁니다.
model.zero_grad()
loss_fn(model(X), y).backward()
full_grad = [p.grad.clone() for p in model.parameters()]

# 데이터 병렬: 워커 4명이 같은 모델 복사본 하나씩과 예제 64개씩을 가집니다.
# X.chunk(4)는 배치를 같은 크기 4조각으로 자르고, zip은 워커와 조각을 짝지어 훑습니다.
workers = [copy.deepcopy(model) for _ in range(4)]
local_grads = []
for w, xb, yb in zip(workers, X.chunk(4), y.chunk(4)):
    w.zero_grad()
    loss_fn(w(xb), yb).backward()  # 각 워커: 자기 조각에 대한 순전파 + 역전파
    local_grads.append([p.grad for p in w.parameters()])

# All-reduce: 파라미터마다 워커 4명의 기울기를 쌓아 평균을 냅니다.
averaged = [torch.stack(gs).mean(0) for gs in zip(*local_grads)]

# 두 답이 얼마나 다른가요? 차이가 있다면 소수 반올림 때문일 뿐입니다.
diff = max((a - b).abs().max().item() for a, b in zip(averaged, full_grad))
print(f"largest difference between averaged and full-batch gradient: {diff:.1e}")
n_params = sum(p.numel() for p in model.parameters())
print(f"each step, every worker sends and receives about {n_params:,} numbers "
      f"({n_params * 4 / 1024:.1f} KiB in float32)")

# %%
# 2부, 먼저 손으로: 혼합 정밀도에서 Adam 옵티마이저로 학습하면 파라미터마다
# 가중치 2바이트 + 기울기 2바이트 + 전체 정밀도 사본 4바이트 +
# Adam의 이동 평균 두 개 8바이트 = 16바이트를 가집니다.
# 파라미터 10억 개 모델이면 1e9 x 16 = 16e9 바이트 = 16 GB가 듭니다.
# 서빙은 가중치만 필요합니다. bf16이면 2바이트, 4비트이면 반 바이트입니다.
def training_memory_gb(n_params, bytes_weights=2, bytes_grads=2, bytes_master=4, bytes_adam=8):
    per_param = bytes_weights + bytes_grads + bytes_master + bytes_adam
    return n_params * per_param / 1e9, per_param


def inference_memory_gb(n_params, bytes_per_weight):
    return n_params * bytes_per_weight / 1e9


# KV 캐시(서빙 장에서 배웁니다)는 모든 층, 모든 토큰, 배치의 모든 요청에 대해
# 키와 값(그래서 2를 곱함)을 저장합니다.
def kv_cache_gb(layers, d_model, seq_len, batch, bytes_per=2):
    return 2 * layers * d_model * seq_len * batch * bytes_per / 1e9


# 모델 크기마다 한 줄씩. ":>8"은 값을 8칸에 오른쪽 정렬해서 열을 맞춥니다.
print(f"{'model':>8} {'train (no activations)':>24} {'infer bf16':>11} {'infer int4':>11}")
for name, n in [("125M", 125e6), ("1.3B", 1.3e9), ("7B", 7e9), ("70B", 70e9)]:
    train, per = training_memory_gb(n)
    print(f"{name:>8} {train:>20.1f} GB {inference_memory_gb(n, 2):>8.1f} GB {inference_memory_gb(n, 0.5):>8.1f} GB")
print(f"(training: {per} bytes/parameter = bf16 weights 2 + grads 2 + fp32 master copy 4 + Adam moments 8)")
print(f"KV cache, 32 layers, d_model 4096, 4,096 tokens, batch 8: {kv_cache_gb(32, 4096, 4096, 8):.1f} GB")

# %%
# 3부, 먼저 손으로. 흔한 추정: 트랜스포머를 학습하는 데 약
# 6 x 파라미터 수 x 토큰 수 FLOP가 듭니다(순전파 2, 역전파 4). 파라미터 1억 2,500만 개,
# 토큰 25억 개라면 6 x 125e6 x 2.5e9 = 1.875e18 FLOP입니다.
# 효율 40%에서 400e12 FLOP/s를 내는 GPU는 1.6e14 FLOP/s를 내므로
# 1.875e18 / 1.6e14 = 11,719초 = 3.26시간이 걸립니다.
# 700와트 = 0.7 kW이면 3.26 x 0.7 = 2.3 kWh의 에너지이고, GPU 시간당 2달러이면
# 약 6.5달러입니다. 아래 반복문이 정확히 이 계산을 합니다.
# 모든 하드웨어 수치는 설명을 위한 가정입니다. 바꿔 보세요.
ASSUMED_GPU_FLOPS = 400e12  # 가속기 한 개의 최대 bf16 FLOP/s (가정)
ASSUMED_UTILISATION = 0.40  # 최대 성능 중 실제로 얻는 비율 (가정)
ASSUMED_GPU_WATTS = 700  # 가속기당 전력, 서버 몫 포함 (가정)
ASSUMED_PRICE_PER_GPU_HOUR = 2.0  # 임대 가격, 달러 (가정)

for name, n, tokens in [("125M on 2.5B tokens", 125e6, 2.5e9), ("7B on 2T tokens", 7e9, 2e12)]:
    flops = 6 * n * tokens
    gpu_hours = flops / (ASSUMED_GPU_FLOPS * ASSUMED_UTILISATION) / 3600
    energy_kwh = gpu_hours * ASSUMED_GPU_WATTS / 1e3
    print(f"\n{name}: {flops:.1e} FLOPs -> {gpu_hours:,.2f} GPU-hours, "
          f"{energy_kwh:,.1f} kWh, about ${gpu_hours * ASSUMED_PRICE_PER_GPU_HOUR:,.2f} under these assumptions")

# %%
# 데이터 병렬화는 큰 배치의 기울기를 정확히 재현합니다. 대가는
# 통신입니다. 매 스텝마다 모든 워커가 기울기 전체를 주고받습니다.
# 메모리가 보통 첫 번째 벽입니다. 학습에는 bf16 추론의 약 8배 메모리가 들고,
# 그래서 큰 모델을 여러 장치에 나누고(텐서, 파이프라인, 완전 샤딩 데이터 병렬),
# 양자화한 추론은
# 작은 기계에도 들어갑니다.
# 해 보기: ASSUMED_UTILISATION을 절반으로 줄여 보세요. 어느 숫자가 두 배가 되나요?
# 그것은 커널(연산 코드)을 효율적으로 만드는 일의 가치에 대해 무엇을 말해 주나요?
