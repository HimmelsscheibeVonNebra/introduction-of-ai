# 벡터는 숫자 목록이다
# 벡터는 순서가 있는 숫자 목록입니다. 각 계산을 두 번 해 봅니다. 한 번은
# 평범한 Python 반복문으로 손계산하듯이, 한 번은 NumPy로 하고 결과가 같은지 확인합니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# 학생 두 명을 각각 숫자 세 개로 나타냅니다:
#        [잠잔 시간, 공부한 시간, 마신 커피 잔 수]
alice = [7, 3, 1]
bob = [5, 6, 3]

# %%
# 두 벡터 더하기: 같은 자리에 있는 숫자끼리 더합니다.
total = [a + b for a, b in zip(alice, bob)]
print("alice + bob =", total)

# 숫자 곱하기(스칼라배): 모든 칸에 같은 숫자를 곱합니다.
double = [2 * a for a in alice]
print("2 * alice   =", double)

# %%
# 내적 손계산: 같은 자리끼리 곱한 다음, 전부 더합니다.
dot = 0
for a, b in zip(alice, bob):
    print(f"  {a} x {b} = {a * b}")
    dot = dot + a * b
print("alice . bob =", dot)

# %%
# 같은 계산을 NumPy로. 배열(array)이 반복문을 대신 돌려 줍니다.
A = np.array(alice)
B = np.array(bob)
print("A + B =", A + B)
print("2 * A =", 2 * A)
print("A @ B =", A @ B)

# %%
# 길이(노름): 피타고라스 정리를, 차원이 몇 개든 그대로 씁니다.
length = np.sqrt(A @ A)
print("length of A by hand :", round(float(length), 3))
print("length of A by NumPy:", round(float(np.linalg.norm(A)), 3))

# %%
# 코사인 유사도: 두 벡터가 같은 방향을 가리키는가?
# 1 = 같은 방향, 0 = 직각(공통점 없음).
def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))


carol = 2 * A   # 앨리스의 숫자를 모두 두 배로 한 학생
print("cos(alice, bob)   =", round(float(cosine(A, B)), 3))
print("cos(alice, carol) =", round(float(cosine(A, carol)), 3), "<- same direction, twice as long")

# %%
# 2차원에서 벡터는 (0, 0)에서 출발하는 화살표입니다. 벡터를 더한다는 것은
# 화살표를 꼬리에 머리를 잇듯 이어 붙이는 것입니다.
u = np.array([3, 1])
v = np.array([1, 2])
fig, ax = plt.subplots(figsize=(4.5, 4.5))
for vec, start, color, name in [(u, (0, 0), "tab:blue", "u = (3, 1)"),
                                (v, u, "tab:orange", "v = (1, 2), drawn from the tip of u"),
                                (u + v, (0, 0), "tab:green", "u + v = (4, 3)")]:
    ax.annotate("", xy=np.add(start, vec), xytext=start,
                arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
    ax.plot([], [], color=color, lw=2.5, label=name)
ax.set_xlim(-0.5, 5)
ax.set_ylim(-0.5, 4)
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=8)
ax.set_title("Adding vectors: tip to tail")
fig.tight_layout()
fig.savefig("vectors.png", dpi=110)  # script-only
print("u + v =", u + v)
