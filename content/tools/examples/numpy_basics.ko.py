# 10분 NumPy
# 학생 점수 표로 배웁니다: 배열과 shape, 원하는 칸 꺼내기, 한 방향으로 모으기(축),
# 브로드캐스팅, 그리고 다시 만들 수 있는 난수.

# %%
import numpy as np

# Python 리스트와 NumPy 배열은 비슷해 보이지만, 계산하는 방식이 다릅니다.
marks_list = [70, 80, 90]
marks = np.array(marks_list)
print("list  * 2:", marks_list * 2)
print("array * 2:", marks * 2)
print("array + 5:", marks + 5)

# %%
# 학생 5명, 과제 3개인 반: 학생 한 명이 한 행, 과제 하나가 한 열입니다.
scores = np.array([
    [78, 85, 92],
    [64, 70, 58],
    [90, 95, 88],
    [55, 80, 72],
    [83, 77, 91],
])
print(scores)
print("shape:", scores.shape, " dtype:", scores.dtype, " ndim:", scores.ndim)

# %%
# 인덱싱과 슬라이싱: [행, 열], 둘 다 0부터 셉니다.
print("student 0, all assignments:", scores[0])
print("student 3, assignment 1:   ", scores[3, 1])
print("assignment 2, all students:", scores[:, 2])
print("students 1-2, assignments 0-1:\n", scores[1:3, :2])

# %%
# 비교를 하면 참/거짓(True/False) 값의 표("마스크")가 나옵니다 ...
above = scores > 85
print(above)
# ... 그리고 마스크는 True인 칸만 골라냅니다.
print("scores above 85:", scores[above])
print("how many:", above.sum())

# %%
# 축을 따라 모으기. axis=0은 행을 따라 아래로 내려가며 열(과제)마다 결과 하나를,
# axis=1은 각 행을 따라 옆으로 가며 행(학생)마다 결과 하나를 냅니다.
print("assignment 0 by hand:", (78 + 64 + 90 + 55 + 83) / 5)
print("mean per assignment:", scores.mean(axis=0).round(1))
print("mean per student:   ", scores.mean(axis=1).round(1))
print("best student (row number):", scores.mean(axis=1).argmax())

# %%
# 브로드캐스팅: (5, 3) 배열과 (3,) 배열 사이의 연산은 작은 쪽을 모든 행에
# 늘여 붙이므로, 반복문이 필요 없습니다.
mean = scores.mean(axis=0)
std = scores.std(axis=0)
z = (scores - mean) / std
print("shapes:", scores.shape, mean.shape, z.shape)
print("std per assignment:", std.round(2))
print("standardised scores (z):\n", z.round(2))
print("column means are now ~0:", np.allclose(z.mean(axis=0), 0))
print("column stds are now ~1: ", np.allclose(z.std(axis=0), 1))

# %%
# 다시 만들 수 있는 난수: 시드(seed)를 주고 난수 생성기를 만듭니다.
rng = np.random.default_rng(seed=42)
print("seed 42:      ", rng.integers(0, 100, size=5))
rng = np.random.default_rng(seed=42)
print("seed 42 again:", rng.integers(0, 100, size=5))

# %%
# 해 보기: 학생마다 가장 높은 점수와 그것이 몇 번 과제인지 구해 보세요 (axis=1로
# max와 argmax). 그다음 시드를 7로 바꾸고 마지막 셀을 두 번 실행해 보세요.
