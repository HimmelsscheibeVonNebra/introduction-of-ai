# 비트를 줄이기: 작은 기기를 위한 양자화
# 휴대폰의 메모리는 몇 기가바이트뿐이라서, 가중치 하나를 더 적은 비트로 저장합니다.
# 가중치를 정수("integer", 소수점 없는 수)로 반올림하고 배율(scale) 하나만 기억해 둡니다.
# 먼저 숫자 네 개로 손으로 해 보고, 그다음 무작위 가중치 행렬로 해 보고,
# 마지막으로 70억 개 파라미터 모델의 메모리를 계산합니다.

# %%
import numpy as np

# 먼저 손으로. 가중치 네 개를 8비트(-127부터 127까지의 정수)로 저장합니다.
# 배율 = 가장 큰 절댓값 가중치 / 127. 가장 큰 가중치가 127이 되도록 하는 것입니다.
# 저장하는 정수 = round(가중치 / 배율),  복원한 가중치 = 정수 * 배율
weights = np.array([0.31, -0.74, 0.05, 0.90])
scale = np.abs(weights).max() / 127
stored = np.round(weights / scale).astype(int)
restored = stored * scale
print(f"scale = 0.90 / 127 = {scale:.6f}")
print("weights  :", weights)
print("stored   :", stored, "(small whole numbers, 1 byte each)")
print("restored :", np.round(restored, 4))
print("error    :", np.round(restored - weights, 4))


# %%
# 같은 단계를 함수로 만들어 비트 수를 바꿀 수 있게 합니다.
# b비트 부호 있는 정수는 -(2**(b-1) - 1)부터 +(2**(b-1) - 1)까지입니다:
# 8비트는 127, 4비트는 7, 2비트는 1.
def quantise(w, bits):
    top = 2 ** (bits - 1) - 1
    scale = np.abs(w).max() / top
    stored = np.clip(np.round(w / scale), -top, top)
    return stored * scale  # 복원한(반올림된) 가중치


# 같은 가중치 네 개를 4비트로: -7 ... 7의 정수만 쓸 수 있습니다.
print("\n4-bit restored:", np.round(quantise(weights, 4), 4))
print("4-bit error   :", np.round(quantise(weights, 4) - weights, 4))

# %%
# 네트워크의 한 층 같은 무작위 가중치 행렬과 무작위 입력.
# 비트 수마다 두 가지를 잽니다. 가중치 오차의 평균 크기, 그리고
# 정말 중요한 층의 출력 오차입니다.
rng = np.random.default_rng(0)
W = rng.normal(0, 0.1, (256, 256))
x = rng.normal(0, 1, 256)
exact = W @ x  # 원래 가중치로 낸 출력
print(f"\n{'bits':>4} {'bytes per weight':>17} {'mean weight error':>18} {'output error':>13}")
print(f"{32:>4} {4:>17} {0.0:>18.4f} {0.0:>12.1%}")
for bits in [8, 4, 2]:
    W_hat = quantise(W, bits)
    weight_error = np.abs(W_hat - W).mean()
    output_error = np.linalg.norm(W_hat @ x - exact) / np.linalg.norm(exact)
    print(f"{bits:>4} {bits / 8:>17} {weight_error:>18.4f} {output_error:>12.1%}")

# %%
# 파라미터 70억 개 모델의 가중치 메모리: 파라미터 수 x 가중치당 바이트.
# (1기가바이트 = 1e9 바이트.) 가중치만 센 것이고 작업용 메모리는 빠져 있습니다.
n_params = 7e9
print(f"\n{'format':>8} {'bytes per weight':>17} {'memory for 7B weights':>22}")
for name, bytes_each in [("float32", 4), ("bf16", 2), ("int8", 1), ("int4", 0.5)]:
    print(f"{name:>8} {bytes_each:>17} {n_params * bytes_each / 1e9:>19.1f} GB")

# %%
# 해 보기: 행렬 크기나 rng.normal의 0.1을 바꿔 보세요. 4비트의 오차가 바뀌나요?
# 그다음 W에 아주 큰 가중치(예: 5.0)를 하나 넣어 보세요. 배율은 가장 큰 가중치로
# 정해지므로, 나머지 가중치들의 오차는 어떻게 될까요?
