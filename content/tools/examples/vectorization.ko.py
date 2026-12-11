# 벡터화된 코드가 빠른 이유
# 점 200,000개에서 중심점 하나까지의 거리를, 먼저 Python 반복문으로, 그다음 NumPy
# 식 하나로 잽니다. 이렇게 가장 가까운 점을 찾는 것이 k-최근접 이웃(3부)의 핵심입니다.
# 측정 시간은 컴퓨터마다 다르게 나옵니다.

# %%
import math
import time

import numpy as np

rng = np.random.default_rng(0)
points = rng.random((200_000, 2))
centre = np.array([0.5, 0.5])
print("points:", points.shape)
print("first three:\n", points[:3].round(3))

# %%
# 거리 하나를 손으로, 피타고라스 정리로: dx² + dy²의 제곱근.
x, y = points[0]
d = math.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
print("distance of point 0:", round(d, 4))

# %%
# 거리 200,000개 전부를 Python 반복문으로 ...
start = time.perf_counter()
loop_result = []
for x, y in points.tolist():
    loop_result.append(math.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2))
loop_time = time.perf_counter() - start

# ... 그리고 NumPy 식 하나로. 반복문이 보이지 않습니다.
start = time.perf_counter()
vec_result = np.sqrt(((points - centre) ** 2).sum(axis=1))
vec_time = time.perf_counter() - start

print(f"Python loop: {loop_time * 1000:8.1f} ms")
print(f"NumPy:       {vec_time * 1000:8.1f} ms")
print(f"speed-up:    {loop_time / vec_time:8.0f}x")
print("same answers:", np.allclose(loop_result, vec_result))

# %%
# 가장 가까운 점도 반복문 없이: argmin은 가장 작은 값이 있는 자리를 알려 줍니다.
i = vec_result.argmin()
print("nearest point:", points[i].round(4), " distance:", round(float(vec_result[i]), 6))

# %%
# 이유: 반복문은 Python 인터프리터에게 숫자를 하나씩, 200,000번 처리하게 합니다.
# NumPy 한 줄은 메모리에 나란히 저장된 숫자 위에서, C로 작성된 반복문 몇 개를
# 돌립니다. 딥러닝 프레임워크는 같은 아이디어를 더 밀고 나가 GPU에서 실행합니다 (6부).

# %%
# 해 보기: 200_000을 2_000_000으로 바꿔 보세요. 몇 배 빨라지는지가 대략 그대로일까요?
