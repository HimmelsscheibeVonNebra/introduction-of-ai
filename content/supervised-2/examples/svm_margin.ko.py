# 서포트 벡터 머신: 가장 넓은 길, 그리고 커널로 휘기
# SVM은 두 클래스 사이에 비어 있는 "길"이 가장 넓도록 경계를 긋습니다. 길의 폭을
# 손으로 확인한 다음, 새 특징 하나를 더하면 어떤 직선으로도 못 가르던 데이터를
# 직선 하나로 가를 수 있게 되는 모습을 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC

# 평면 위의 점 여섯 개: 클래스 -1이 셋(왼쪽 아래), 클래스 +1이 셋.
X = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]], dtype=float)
y = np.array([-1, -1, -1, 1, 1, 1])

# %%
# 선형 SVM을 맞춥니다. C가 아주 크면 "어떤 점도 길 안으로 들어오면 안 된다"는 뜻입니다.
# 경계는 직선 w . x + b = 0 이고, w = (w1, w2)와 숫자 b로 정해집니다.
svm = SVC(kernel="linear", C=1000).fit(X, y)
w = svm.coef_[0]
b = svm.intercept_[0]
print("w =", w.round(3), "  b =", round(float(b), 3))

# 점수 w . x + b 는 길의 한쪽 가장자리에서 +1, 반대쪽 가장자리에서 -1입니다.
# 가장자리에 정확히 놓인 점(점수가 +1 또는 -1)이 서포트 벡터입니다.
print("\npoint    class   w.x + b")
for point, label in zip(X, y):
    print(f"{point}   {label:>2}   {w @ point + b:7.3f}")
print("support vectors:", svm.support_vectors_.tolist())

# %%
# 길의 폭을 손으로: 두 가장자리는 점수 = -1 선과 +1 선이므로,
# 길의 폭은 2를 w의 길이로 나눈 값입니다.
length_w = np.sqrt(w @ w)
print(f"\nlength of w = {length_w:.3f}  ->  street width = 2 / {length_w:.3f} = {2 / length_w:.3f}")

# 피타고라스로 확인: 클래스 -1의 서포트 벡터 (2, 1)과 (1, 2)는 한 가장자리 위에 있고
# 그 중점은 (1.5, 1.5)입니다. 클래스 +1의 서포트 벡터 (4, 4)는 반대쪽 가장자리 위에서
# 그 중점 정면에 있습니다.
across = np.sqrt((4 - 1.5) ** 2 + (4 - 1.5) ** 2)
print(f"distance from (1.5, 1.5) to (4, 4) = sqrt(2.5^2 + 2.5^2) = {across:.3f}")

# %%
# 커널의 아이디어. 1차원에서 -1, 0, 1은 클래스 1이고 그보다 바깥 점들은 클래스 0입니다.
# 어떤 자르는 점 하나로도 둘을 가를 수 없습니다.
x = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=float)
label = np.array([0, 0, 1, 1, 1, 0, 0])
best_cut = 0
for cut in x + 0.5:
    for flip in (1, -1):                 # 자르는 점의 오른쪽이 클래스 1인 경우, 왼쪽이 클래스 1인 경우
        predicted = (flip * (x - cut) > 0).astype(int)
        best_cut = max(best_cut, (predicted == label).mean())
print(f"\nbest accuracy of ANY single cut on the line: {best_cut:.3f}")

# 점마다 두 번째 숫자로 x의 제곱을 줍니다. 이제 점들은 곡선(포물선) 위에 놓이고,
# 높이 2에서 수평으로 자르면 두 클래스가 갈립니다.
x_squared = x ** 2
print("\n   x   x squared   class")
for a, b2, c in zip(x, x_squared, label):
    print(f"{a:>4.0f}   {b2:8.0f}   {c:>5}")
lifted = np.column_stack([x, x_squared])
predicted = (x_squared < 2).astype(int)
print(f"accuracy of the cut 'x squared < 2': {(predicted == label).mean():.3f}")

# %%
# 커널은 새 열을 직접 쓰지 않고도 이런 "끌어올리기"를 해 줍니다. RBF 커널은 가까운
# 점들과의 비슷한 정도를 재는 방식으로 경계를 휘게 만듭니다.
linear_1d = SVC(kernel="linear").fit(x.reshape(-1, 1), label)
rbf_1d = SVC(kernel="rbf", gamma=1, C=10).fit(x.reshape(-1, 1), label)
print(f"\nlinear SVM on x alone  : accuracy {linear_1d.score(x.reshape(-1, 1), label):.3f}")
print(f"RBF-kernel SVM on x    : accuracy {rbf_1d.score(x.reshape(-1, 1), label):.3f}")

# %%
# 길(왼쪽)과 끌어올린 점들(오른쪽)을 그립니다.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
ax.scatter(X[y == -1, 0], X[y == -1, 1], c="tab:blue", s=60, label="class -1")
ax.scatter(X[y == 1, 0], X[y == 1, 1], c="tab:orange", s=60, label="class +1")
ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1], s=220,
           facecolors="none", edgecolors="black", label="support vectors")
xs = np.linspace(0, 6, 50)
for level, style in [(0, "-"), (1, "--"), (-1, "--")]:
    # w1*x + w2*y + b = level 을 y에 대해 풀어서 각 선을 그립니다.
    ax.plot(xs, (level - b - w[0] * xs) / w[1], "k" + style, lw=1)
ax.set_xlim(0, 6)
ax.set_ylim(0, 6)
ax.set_aspect("equal")
ax.set_title("widest street between the classes")
ax.legend(loc="lower right", fontsize=8)
ax = axes[1]
ax.scatter(lifted[label == 0, 0], lifted[label == 0, 1], c="tab:blue", s=60, label="class 0")
ax.scatter(lifted[label == 1, 0], lifted[label == 1, 1], c="tab:orange", s=60, label="class 1")
ax.axhline(2, color="black", lw=1)
ax.set_xlabel("x")
ax.set_ylabel("x squared")
ax.set_title("add x squared: a flat cut now works")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("svm_margin.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 클래스 +1에 일곱 번째 점 (3, 3)을 넣고 어느 점들이 서포트 벡터가 되는지
# 보세요. 그다음 C=0.1로 바꿔서 길이 어떻게 달라지는지 보세요.
