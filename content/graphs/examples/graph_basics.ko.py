# 숫자 표로 나타낸 그래프, 그리고 메시지 전달 한 걸음
# 친구 네 명을 그래프로 그립니다. 사람이 노드이고 친구 관계가 간선입니다. 그래프를
# 인접 행렬로 저장하고, 각자의 친구 수를 세고, 모두가 친구들의 숫자를 평균 내게
# 해 봅니다. 이것이 "메시지 전달" 한 걸음입니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# 사람들(노드)은 0~3번이고, 친구 관계(간선)가 있습니다.
# Ana, Ben, Cho는 서로 모두 친구이고, Dia는 Cho만 압니다.
names = ["Ana", "Ben", "Cho", "Dia"]
edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
n = len(names)

# %%
# 인접 행렬: 사람 i와 j가 친구이면 A[i, j]가 1, 아니면 0입니다.
# 친구 관계는 양쪽이 같으므로 A[i, j]와 A[j, i]를 둘 다 씁니다.
A = np.zeros((n, n), dtype=int)
for i, j in edges:
    A[i, j] = 1
    A[j, i] = 1
print("adjacency matrix (row = person, column = friend):")
print(A)

# 노드의 차수는 친구 수, 곧 그 행의 합입니다.
degree = A.sum(axis=1)
for name, d in zip(names, degree):
    print(f"{name}: {d} friend(s)")

# i번 행은 i의 이웃을 알려 줍니다. 1이 들어 있는 열이 그 이웃입니다.
cho = names.index("Cho")
print("Cho's friends:", [names[j] for j in np.flatnonzero(A[cho])])

# %%
# 손으로 하는 메시지 전달. 사람마다 숫자(나이)가 있습니다. 한 걸음: 각자 친구들의
# 숫자를 모으고, 자기 숫자를 더하고, 평균을 냅니다. Cho의 친구는 Ana(20), Ben(30),
# Dia(50)이고, Cho 자신은 40입니다.
x = np.array([20.0, 30.0, 40.0, 50.0])
cho_by_hand = (20 + 30 + 40 + 50) / 4
print("\nCho after one step, by hand:", cho_by_hand)

# 모두에게 같은 일을 반복문으로: 모으고, 자기를 더하고, 평균을 냅니다.
x_loop = np.zeros(n)
for i in range(n):
    group = [i] + list(np.flatnonzero(A[i]))
    x_loop[i] = x[group].mean()
print("everyone, with a loop     :", x_loop)

# %%
# 이번에는 행렬로, 한 줄에. 단위 행렬 I를 더하면 모든 사람이 자기 자신과도 친구가
# 되므로 "자기를 더하기"가 저절로 됩니다. 행의 합으로 나누면 합이 평균이 됩니다.
A_self = A + np.eye(n)
x_matrix = (A_self @ x) / A_self.sum(axis=1)
print("everyone, with matrices   :", x_matrix)
print("same answer?", np.allclose(x_loop, x_matrix))

# 두 번째 걸음: 이제 각 숫자에 이미 친구들의 정보가 들어 있으므로, 친구의 친구
# 정보까지 전해집니다. Dia는 이제 Ana와 Ben의 소식도 (간접적으로) 듣습니다!
x_two = (A_self @ x_matrix) / A_self.sum(axis=1)
print("after two steps           :", x_two.round(2))

# %%
# 한 걸음 전과 후의 그래프를 그립니다. 노드 위치는 손으로 정해 둡니다.
G = nx.Graph(edges)
pos = {0: (0, 1), 1: (0, -1), 2: (1.5, 0), 3: (3, 0)}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, values, title in [(axes[0], x, "before: each person's age"),
                          (axes[1], x_matrix, "after one step of averaging")]:
    labels = {i: f"{names[i]}\n{values[i]:.1f}" for i in range(n)}
    nx.draw_networkx(G, pos, ax=ax, labels=labels, node_color="lightsteelblue",
                     node_size=1800, font_size=9)
    ax.set_title(title)
    ax.set_xlim(-0.8, 3.8)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")
fig.tight_layout()
fig.savefig("graph_basics.png", dpi=100)  # script-only

# %%
# 해 보기: Dia하고만 친구인 다섯 번째 사람 Eli를 추가해 보세요(names, edges, x를
# 바꿉니다). 실행하기 전에 예측해 보세요. Eli의 숫자에 Ana의 정보가 들어오려면 몇
# 걸음이 필요할까요?
