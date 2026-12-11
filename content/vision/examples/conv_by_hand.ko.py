# 작은 그림에서 손으로 하는 합성곱
# 왼쪽은 어둡고 오른쪽은 밝은 7x7 그림과, "오른쪽이 왼쪽보다 밝은가?"를 묻는 3x3 필터를
# 사용합니다. 곱하고 더하는 계산을 모두 평범한 Python으로 해서 연필로도 확인할 수 있습니다.
# 이어서 패딩과 스트라이드가 출력 크기를 어떻게 바꾸는지 보고, 풀링도 해 봅니다.

# %%
import numpy as np

# 그림: 0 = 검정, 9 = 밝음. 0~2번 열은 어둡고 3~6번 열은 밝습니다.
image = np.array([[0, 0, 0, 9, 9, 9, 9]] * 7)
print("image (7 x 7):")
print(image)

# 필터: 왼쪽 열은 -1, 가운데 열은 0, 오른쪽 열은 +1.
edge_filter = np.array([[-1, 0, 1],
                        [-1, 0, 1],
                        [-1, 0, 1]])

# %%
# 한 자리만 손으로: 왼쪽 위 모서리가 0행 1열인 3x3 조각 위에 필터를 올립니다.
# 짝이 되는 9쌍을 곱하고, 9개의 곱을 모두 더합니다.
patch = image[0:3, 1:4]
print("patch at row 0, column 1:")
print(patch)
products = patch * edge_filter
print("products, position by position:")
print(products)
print("sum =", products.sum())


# %%
# 전체 합성곱: 필터를 모든 자리로 밀면서 같은 계산을 합니다.
def convolve(img, filt, padding=0, stride=1):
    k = filt.shape[0]
    if padding > 0:
        img = np.pad(img, padding)                 # 0으로 된 테두리를 덧붙입니다
    out_size = (img.shape[0] - k) // stride + 1
    out = np.zeros((out_size, out_size), dtype=int)
    for i in range(out_size):                      # 출력의 행
        for j in range(out_size):                  # 출력의 열
            r, c = i * stride, j * stride          # 조각의 왼쪽 위 모서리
            out[i, j] = np.sum(img[r:r + k, c:c + k] * filt)
    return out


feature_map = convolve(image, edge_filter)
print("feature map (padding 0, stride 1):")
print(feature_map)

# 같은 필터를 옆으로 눕히면 가로 경계선을 찾습니다.
# 이 그림에는 가로 경계선이 없으므로 답은 어디서나 0입니다.
print("horizontal-edge filter on the same picture:")
print(convolve(image, edge_filter.T))

# %%
# 출력 크기 = (H + 2 * padding - k) // stride + 1.
# 설정 네 가지로 공식과 실제 출력을 맞춰 봅니다.
H, k = 7, 3
for padding, stride in [(0, 1), (1, 1), (0, 2), (1, 2)]:
    formula = (H + 2 * padding - k) // stride + 1
    real = convolve(image, edge_filter, padding, stride).shape[0]
    print(f"padding {padding}, stride {stride}: formula says {formula}, real output is {real} x {real}")

print("the picture with padding 1 (a border of zeros):")
print(np.pad(image, 1))

# %%
# 최대 풀링: 특징 지도를 2x2 블록으로 자르고, 블록마다 가장 큰 수 하나만 남깁니다.
fmap = np.array([[1, 3, 0, 2],
                 [4, 2, 1, 0],
                 [0, 1, 5, 6],
                 [2, 0, 7, 1]])
pooled = np.zeros((2, 2), dtype=int)
for i in range(2):
    for j in range(2):
        block = fmap[2 * i:2 * i + 2, 2 * j:2 * j + 2]
        pooled[i, j] = block.max()
        print(f"block ({i}, {j}): {block.ravel().tolist()} -> keep {block.max()}")
print("after 2x2 max pooling:")
print(pooled)

# %%
# 해 보기: 밝은 부분이 3번 열 대신 5번 열에서 시작하게 바꿔 보세요. 큰 숫자의
# 띠는 어디로 옮겨 가나요? 그다음 필터에 -1을 곱하면 무엇이 달라지나요?
