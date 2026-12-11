# 행렬: 점을 옮기는 숫자 표
# 행렬은 숫자를 직사각형으로 늘어놓은 것입니다. 두 가지로 씁니다. 데이터를 담는
# 표로, 그리고 그림의 모든 점을 한꺼번에 옮기는 기계로.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# 쓰임 1: 데이터 표로서의 행렬. 학생 한 명이 한 행, 특징 하나가 한 열.
#                  잠   공부  커피
data = np.array([[7, 3, 1],     # alice
                 [5, 6, 3],     # bob
                 [8, 2, 0]])    # chris
print("data:\n", data)
print("shape (rows, columns):", data.shape)
print("bob's row:", data[1])
print("the 'studied' column:", data[:, 1])

# %%
# 쓰임 2: 점을 옮기는 기계로서의 행렬.
# 행렬과 점 (x, y)의 곱을 한 단계씩:
M = np.array([[2, 0],
              [0, 1]])
p = np.array([3, 4])
new_x = M[0, 0] * p[0] + M[0, 1] * p[1]     # 첫째 행 · 점
new_y = M[1, 0] * p[0] + M[1, 1] * p[1]     # 둘째 행 · 점
print("by hand :", new_x, new_y)
print("by NumPy:", M @ p)

# %%
# 기계 세 개:
stretch = np.array([[2.0, 0.0],      # 가로는 두 배로 넓게
                    [0.0, 0.5]])     # 세로는 절반으로 낮게
rotate = np.array([[0.0, -1.0],      # 시계 반대 방향으로
                   [1.0,  0.0]])     # 90도 돌리기
shear = np.array([[1.0, 1.0],        # 위쪽을 오른쪽으로
                  [0.0, 1.0]])       # 밀기

# 작은 집: 꼭짓점들을 한 열에 점 하나씩 (2행 x 6열).
house = np.array([[0, 2, 2, 1, 0, 0],
                  [0, 0, 2, 3, 2, 0]], dtype=float)
for name, m in [("stretch", stretch), ("rotate", rotate), ("shear", shear)]:
    print(f"{name:8} moves (2, 2) to {m @ np.array([2.0, 2.0])}")

# %%
# 순서가 중요합니다: "돌린 다음 늘리기"와 "늘린 다음 돌리기"는 다릅니다.
rotate_then_stretch = stretch @ rotate     # 오른쪽 행렬이 먼저 작동합니다
stretch_then_rotate = rotate @ stretch
print("rotate then stretch:\n", rotate_then_stretch)
print("stretch then rotate:\n", stretch_then_rotate)
print("same machine?", np.allclose(rotate_then_stretch, stretch_then_rotate))

# %%
# 기계를 통과하기 전과 후의 집을 그립니다.
pictures = [("original", house), ("stretch", stretch @ house), ("rotate", rotate @ house),
            ("shear", shear @ house), ("rotate, then stretch", rotate_then_stretch @ house),
            ("stretch, then rotate", stretch_then_rotate @ house)]
fig, axes = plt.subplots(2, 3, figsize=(9, 6))
for ax, (title, pts) in zip(axes.flat, pictures):
    ax.fill(house[0], house[1], color="lightgray")           # 비교용 원래 집
    ax.fill(pts[0], pts[1], color="tab:blue", alpha=0.6)
    ax.plot(pts[0, 3], pts[1, 3], "o", color="tab:red")     # 지붕 꼭대기
    ax.set_title(title)
    ax.set_xlim(-6.5, 5)
    ax.set_ylim(-3, 5)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("matrices.png", dpi=100)  # script-only
