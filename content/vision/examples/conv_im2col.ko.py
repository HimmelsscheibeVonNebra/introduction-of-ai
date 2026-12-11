# 진짜 숫자에 필터 적용하기: 느린 방법과 빠른 방법(im2col)
# 손으로 만든 필터 네 개가 손글씨 숫자 위를 미끄러집니다. 먼저 읽기는 쉽지만 느린
# 반복문으로, 그다음 모든 조각을 큰 표의 한 행으로 복사해서 합성곱 전체를 곱셈
# 한 번으로 바꾸는 im2col로 계산합니다. 두 방법의 답은 같고, im2col이 훨씬
# 빠릅니다.

# %%
import time

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits


# x에는 H x W 픽셀, C개 채널인 이미지 N장이 들어 있습니다. 모양: (N, C, H, W).
# w에는 필터 F개가 들어 있고, 필터마다 kh x kw 가중치 조각이 C장 있습니다. 모양: (F, C, kh, kw).
def conv_loops(x, w, stride=1, pad=0):
    N, C, H, W = x.shape
    F, _, kh, kw = w.shape
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    out = np.zeros((N, F, out_h, out_w))
    for n in range(N):                       # 모든 이미지
        for f in range(F):                   # 모든 필터
            for i in range(out_h):           # 출력의 모든 행
                for j in range(out_w):       # 출력의 모든 열
                    patch = x[n, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
                    out[n, f, i, j] = np.sum(patch * w[f])
    return out


# im2col: 조각(이미지와 위치마다)당 한 행, 조각의 픽셀당 한 열인 표를
# 만듭니다.
def im2col(x, kh, kw, stride=1, pad=0):
    N, C, H, W = x.shape
    out_h = (H + 2 * pad - kh) // stride + 1
    out_w = (W + 2 * pad - kw) // stride + 1
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    col = np.zeros((N, C, kh, kw, out_h, out_w))
    for i in range(kh):                      # 3x3 필터 안의 자리에 대해서만 반복합니다
        for j in range(kw):
            col[:, :, i, j] = x[:, :, i:i + stride * out_h:stride, j:j + stride * out_w:stride]
    return col.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, -1), out_h, out_w


def conv_im2col(x, w, stride=1, pad=0):
    F = w.shape[0]
    col, out_h, out_w = im2col(x, w.shape[2], w.shape[3], stride, pad)
    out = col @ w.reshape(F, -1).T           # 큰 행렬 곱셈 한 번
    return out.reshape(x.shape[0], out_h, out_w, F).transpose(0, 3, 1, 2)


# %%
# 8x8 픽셀 숫자 200장. 밝기는 0~1로 맞추고 채널은 하나씩입니다.
digits = load_digits()
x = digits.images[:200, None, :, :] / 16.0
print("images:", x.shape, "(images, channels, rows, columns)")

filters = np.array([
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],     # 세로 경계선 (소벨)
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],     # 가로 경계선
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],        # 항등: 그림을 그대로 복사
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]],        # 흐림: 픽셀 9개의 평균
], dtype=float)[:, None, :, :] / np.array([4, 4, 1, 9])[:, None, None, None]
print("filters:", filters.shape, "(filters, channels, rows, columns)")

# %%
# 아주 작은 그림으로 im2col 표가 어떻게 생겼는지 봅니다. 3x3 그림과 2x2 필터에는
# 조각이 4개 있고, 조각 하나가 숫자 4개짜리 한 행이 됩니다.
tiny = np.arange(9).reshape(1, 1, 3, 3)
tiny_filter = np.array([[1, 0],
                        [0, 2]]).reshape(1, 1, 2, 2)
print("tiny picture:")
print(tiny[0, 0])
table, _, _ = im2col(tiny, 2, 2)
print("im2col table (one row per patch):")
print(table)
print("table @ flattened filter:", (table @ tiny_filter.reshape(1, -1).T).ravel())
print("nested loops            :", conv_loops(tiny, tiny_filter).ravel())

# %%
# 같은 이미지 200장으로 두 방법의 시간을 잽니다.
t = time.perf_counter()
slow = conv_loops(x, filters, pad=1)
t_loop = time.perf_counter() - t
t = time.perf_counter()
fast = conv_im2col(x, filters, pad=1)
t_col = time.perf_counter() - t
print("output:", fast.shape, "  same result:", np.allclose(slow, fast))
print(f"loops {t_loop * 1000:.0f} ms, im2col {t_col * 1000:.1f} ms (your timings will differ)")
print("the table im2col builds:", im2col(x, 3, 3, pad=1)[0].shape, "(one row per patch, one column per patch pixel)")


# %%
# 2x2 블록 최대 풀링: 모양을 바꿔 블록마다 자기만의 축 두 개를 갖게 한 뒤,
# 그 축들에서 가장 큰 값을 고릅니다.
def max_pool(x, size=2):
    N, C, H, W = x.shape
    return x.reshape(N, C, H // size, size, W // size, size).max(axis=(3, 5))


pooled = max_pool(fast)
print("after 2x2 max pooling:", pooled.shape, "-- a quarter of the numbers, the strongest kept")

# %%
# 첫 번째 숫자와, 각 필터가 그것을 어떻게 바꾸는지 그립니다.
names = ["vertical edges", "horizontal edges", "identity", "blur"]
fig, axes = plt.subplots(1, 5, figsize=(10, 2.3))
axes[0].imshow(x[0, 0], cmap="gray_r")
axes[0].set_title(f"input: {digits.target[0]}")
for ax, k, name in zip(axes[1:], range(4), names):
    ax.imshow(fast[0, k], cmap="RdBu_r")
    ax.set_title(name)
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig("filters.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 대각선 획을 찾는 3x3 필터를 만들어 `filters`에 넣고, "7"에서 그 답이
# 어떻게 나오는지 보세요. 그다음 이미지 1000장으로 걸리는 시간을 비교해 보세요.
