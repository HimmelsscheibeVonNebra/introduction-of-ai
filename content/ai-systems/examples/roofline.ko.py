# 연산 제약일까 메모리 제약일까? 루프라인 실험
# 컴퓨터는 두 한계 중 더 느린 쪽만큼만 빨라질 수 있습니다.
# 1초에 몇 번 계산할 수 있는가, 아니면 1초에 메모리에서 몇 바이트를 가져올 수 있는가입니다.
# 산술 강도 = 연산 수 / 옮긴 바이트 수가 어느 한계에 부딪히는지
# 알려 줍니다. 아주 작은 경우를 먼저 손으로 계산하고, 그다음
# 이 컴퓨터(여기서는 CPU, 같은 코드가 Colab GPU에서도 돌아갑니다)에서 실제 연산의 시간을 잽니다.
# 여러분의 시간은 우리 결과와 다를 것입니다. 결과의 모양은 같습니다.

# %%
import time

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북이 아닌 곳에서 실행할 때 그림을 파일로 저장하도록 합니다
import matplotlib.pyplot as plt
import torch

# GPU가 있으면 GPU를, 없으면 CPU를 씁니다. 나머지 코드는 같습니다.
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# %%
# 먼저 손으로. "FLOP"은 부동소수점 연산 한 번, 즉 소수의 덧셈 한 번 또는 곱셈 한 번입니다.
# float32 숫자 하나는 4바이트입니다.
#
# 길이 3인 벡터 두 개 더하기, c = a + b:
#   연산: 덧셈 3번                              -> 3 FLOP
#   메모리: 3 + 3개를 읽고 3개를 씀              -> 숫자 9개 x 4바이트 = 36바이트
# 2 x 2 행렬 두 개 곱하기:
#   연산: 결과 4개, 각각 곱 2개의 합: 곱셈 2번 + 덧셈 2번
#         = 결과당 4 FLOP, 4 x 4 = 16 FLOP (공식 2*n**3도 16)
#   메모리: 4 + 4개를 읽고 4개를 씀              -> 숫자 12개 x 4바이트 = 48바이트
vector_flops, vector_bytes = 3, 9 * 4
matrix_flops, matrix_bytes = 2 * 2 ** 3, 12 * 4
print(f"vector add, length 3:  {vector_flops} FLOPs / {vector_bytes} bytes = {vector_flops / vector_bytes:.3f} FLOP per byte")
print(f"matrix multiply, 2x2:  {matrix_flops} FLOPs / {matrix_bytes} bytes = {matrix_flops / matrix_bytes:.3f} FLOP per byte")
print("A bigger matrix reuses each number many times, so its ratio keeps growing (n / 6).")


# %%
# 스톱워치. 함수를 한 번 돌려 몸을 풀고(처음 호출은 느립니다),
# 그다음 몇 번 더 돌려서 가장 빠른 시간을 고릅니다. 가장 빠른 시간이
# 기계에서 같이 도는 다른 프로그램의 방해를 가장 적게 받은 시간입니다.
def timeit(fn, repeats=5):
    fn()  # 준비 운동 실행, 시간은 재지 않음
    if device == "cuda":
        torch.cuda.synchronize()  # GPU는 뒤에서 일하므로 끝날 때까지 기다림
    best = float("inf")  # "무한대": 실제 시간은 모두 이보다 작음
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


# %%
# 1. 벡터 두 개 더하기, c = a + b: 원소당 1 FLOP, 원소당 3 x 4바이트를 옮깁니다.
# 길이마다 속도(GFLOP/s = 1초에 몇십억 번 연산), 메모리 이동량(GB/s = 1초에
# 몇십억 바이트), 그리고 강도를 출력합니다.
print(f"\n{'vector add':<12}{'elements':>12}{'GFLOP/s':>10}{'GB/s':>9}{'FLOP/byte':>11}")
add_points = []
for n in [10**5, 10**6, 10**7]:
    a, b = torch.rand(n, device=device), torch.rand(n, device=device)
    t = timeit(lambda: torch.add(a, b))
    flops, bytes_moved = n, 3 * 4 * n
    add_points.append((flops / bytes_moved, flops / t / 1e9))
    print(f"{'':<12}{n:>12,}{flops / t / 1e9:>10.2f}{bytes_moved / t / 1e9:>9.1f}{flops / bytes_moved:>11.3f}")

# %%
# 2. n x n 행렬 두 개 곱하기, C = A @ B: 최소 3 * n**2개의 4바이트 숫자에 대해
# 2*n**3 FLOP. n이 클수록 바이트당 일이 많아집니다.
print(f"\n{'matmul':<12}{'n':>12}{'GFLOP/s':>10}{'ms':>9}{'FLOP/byte':>11}")
mm_points = []
for n in [64, 256, 1024, 2048]:
    A, B = torch.rand(n, n, device=device), torch.rand(n, n, device=device)
    t = timeit(lambda: A @ B, repeats=3)
    flops, bytes_moved = 2 * n ** 3, 3 * 4 * n ** 2
    mm_points.append((flops / bytes_moved, flops / t / 1e9))
    print(f"{'':<12}{n:>12,}{flops / t / 1e9:>10.1f}{t * 1000:>9.2f}{flops / bytes_moved:>11.1f}")

# %%
# 3. 수 형식: 같은 곱셈을 숫자당 8, 4, 2바이트로 해 봅니다.
# 숫자당 바이트가 적으면 옮길 것이 줄고, 특별한 하드웨어가 있으면 더 빨라질 수 있습니다.
n = 1024
print(f"\nmatmul n={n} by number format:")
for dtype in [torch.float64, torch.float32, torch.bfloat16]:
    A = torch.rand(n, n, device=device).to(dtype)
    B = torch.rand(n, n, device=device).to(dtype)
    t = timeit(lambda: A @ B, repeats=3)
    print(f"  {str(dtype).replace('torch.', ''):<9} {2 * n ** 3 / t / 1e9:8.1f} GFLOP/s   "
          f"{A.element_size()} bytes per number")

# %%
# 두 측정을 그립니다. x축은 강도, y축은 실제로 얻은 속도입니다.
# 두 축은 로그 눈금입니다. 눈금 하나가 앞의 열 배입니다.
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(*zip(*add_points), "o-", label="vector add (memory-bound)", color="#d9480f")
ax.loglog(*zip(*mm_points), "s-", label="matmul (compute-bound when large)", color="#4f46c8")
ax.set_xlabel("arithmetic intensity (FLOP per byte)")
ax.set_ylabel("achieved GFLOP/s")
ax.set_title(f"Roofline measurements on {device}")
ax.legend()
fig.tight_layout()
fig.savefig("roofline.png", dpi=110)  # script-only
print("\nsaved roofline.png")  # script-only
# notebook-only: plt.show()

# %%
# 벡터 덧셈은 기계의 연산 속도의 작은 일부밖에 내지 못합니다. 메모리를 기다리기
# 때문입니다. 큰 행렬 곱은 숫자 하나를 여러 번 재사용하므로 연산 한계에 훨씬
# 가깝게 갑니다. 그래서 신경망은 행렬 곱으로 만들어지고,
# GPU(수천 개의 연산 장치와 매우 빠른 메모리)가 잘 맞습니다.
# 작은 행렬(n = 64)은 하드웨어를 낭비합니다.
# 호출 한 번에 할 일이 너무 적기 때문입니다.
# 해 보기: Colab에서 런타임을 GPU로 바꿔 다시 실행해 보세요. 어느 숫자가
# 가장 많이 커지나요? 벡터 덧셈인가요, 큰 행렬 곱인가요?
