# 처음부터 만드는 그래프 신경망: 재커리의 가라테 클럽
# 1977년 어느 대학 가라테 클럽의 회원 34명이, 강사(노드 0)와 관리자(노드 33)의 분쟁
# 뒤 둘로 갈라졌습니다. 그래프는 클럽 밖에서 누가 누구와 어울렸는지를 기록합니다.
# 이 두 사람이 어느 쪽인지만 알려 주면, 그래프 합성곱 신경망(GCN)이 나머지 모두가
# 어느 쪽에 갔는지 맞힐 수 있을까요? 층마다 모든 노드가 이웃의 정보를 평균 냅니다.
# 이것이 "메시지 전달"입니다.

# %%
import networkx as nx
import numpy as np

G = nx.karate_club_graph()
n = G.number_of_nodes()
truth = np.array([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(n)])
print(f"{n} members, {G.number_of_edges()} friendships; final split {np.bincount(truth).tolist()}")

# 인접 행렬: 회원 i와 j가 친구이면 A[i, j] = 1 (graph_basics.py 참고).
A = nx.to_numpy_array(G, nodelist=range(n))
# 단위 행렬을 더해서 모든 회원이 자기 자신의 값도 "듣게" 합니다.
A_hat = A + np.eye(n)                                  # 자기 자신으로 가는 간선 추가: 자기 특징을 유지
# d = 각 행에 들어 있는 항목 수(친구 + 자기). 항목 (i, j)를 sqrt(d_i * d_j)로 나누면
# 인기 많은 회원이 평균을 지배하지 못합니다.
d = A_hat.sum(axis=1)
A_norm = A_hat / np.sqrt(np.outer(d, d))               # 대칭 정규화 D^-1/2 (A+I) D^-1/2

# %%
# 학습 없는 메시지 전달: 레이블이 있는 두 회원에서 시작해 이웃을 반복해서 평균
# 냅니다(레이블 전파).
# scores[i] = (회원 i가 0쪽이라는 믿음, 1쪽이라는 믿음). 알려진 두 회원만 믿음을
# 가지고 시작합니다.
scores = np.zeros((n, 2))
scores[0, 0] = scores[33, 1] = 1
for _ in range(10):
    scores = A_norm @ scores
    scores[0], scores[33] = [1, 0], [0, 1]             # 알려진 레이블은 고정
pred_prop = scores.argmax(axis=1)
print(f"label propagation alone: {np.mean(pred_prop == truth):.0%} correct")

# %%
# 2층 GCN:  H1 = ReLU(A_norm X W1),  out = A_norm H1 W2.
# 층 하나 = 이웃 평균(A_norm @ ...) 다음에 학습되는 행렬(W1, W2). 신경망 장들의
# 층과 같습니다.
# 특징 X = 단위 행렬(각 노드는 자기가 누구인지만 압니다). 레이블 있는 노드 두 개에
# 대한 교차 엔트로피로 학습하고, 기울기는 손으로 적었습니다.
rng = np.random.default_rng(0)
X = np.eye(n)
W1 = rng.normal(0, 0.1, (n, 16))                       # 1층: 숫자 34개가 들어가 16개가 나옴
W2 = rng.normal(0, 0.1, (16, 2))                       # 2층: 16개가 들어가 2개가 나옴 (두 편)
labelled = np.array([0, 33])                           # 어느 편인지 공개하는 유일한 두 회원
y = truth[labelled]


# 순전파: 그래프에서 출발해 회원마다 각 편에 대한 확률을 구합니다.
def forward(W1, W2):
    Z1 = A_norm @ X @ W1
    H1 = np.maximum(Z1, 0)
    logits = A_norm @ H1 @ W2
    p = np.exp(logits - logits.max(1, keepdims=True))   # 소프트맥스: 점수 -> 확률
    return Z1, H1, p / p.sum(1, keepdims=True)


# 200걸음 학습합니다. 걸음마다 네트워크를 돌리고, 레이블 있는 두 회원이 얼마나
# 틀렸는지 재고, W1과 W2를 어떻게 바꿔야 할지 계산하고(역전파, 여기서는 손으로
# 적었습니다), 조금 바꿉니다(학습률 lr).
lr = 0.2
for step in range(1, 201):
    Z1, H1, P = forward(W1, W2)
    # 각 추측이 얼마나 틀렸을까요? (확률 빼기 실제 0/1 답)
    G_logits = np.zeros_like(P)
    G_logits[labelled] = P[labelled]
    G_logits[labelled, y] -= 1
    G_logits /= len(labelled)
    # 오차를 2층을 거쳐, 그다음 1층을 거쳐 거꾸로 전달합니다.
    dW2 = (A_norm @ H1).T @ G_logits
    dH1 = A_norm.T @ G_logits @ W2.T
    dW1 = (A_norm @ X).T @ (dH1 * (Z1 > 0))
    # 내리막으로 한 걸음. 5e-4 항은 가중치를 살짝 줄입니다(가중치 감쇠).
    W1 -= lr * (dW1 + 5e-4 * W1)
    W2 -= lr * (dW2 + 5e-4 * W2)
    if step in (1, 50, 200):
        acc = np.mean(P.argmax(1) == truth)
        print(f"step {step:3}: accuracy on all 34 members {acc:.0%}")

# 학습 뒤: 34명 중 네트워크가 아직 틀리는 사람은 누구일까요?
_, H1, P = forward(W1, W2)
wrong = np.flatnonzero(P.argmax(1) != truth)
print("misclassified members:", wrong.tolist(), "(their friendships are split between the two sides)"
      if len(wrong) else "")

# %%
# 레이블 두 개로 충분했던 것은 친구 관계의 구조가 신호를 담고 있기 때문입니다.
# 사람들은 대체로 친구들이 간 편에 섰습니다. 같은 메시지 전달 아이디어가 분자
# (원자 = 노드, 결합 = 간선)를 분류하고, 결제 그래프에서 사기 조직을 찾아내고,
# 사용자–항목 그래프에서 추천을 합니다.
# GCN이 틀린 회원은 누구이고, 그 회원의 친구 관계는 어떨까요?
for i in wrong:
    nbrs = list(G.neighbors(int(i)))
    print(f"member {i}: true side {truth[i]}, friends on side 0: {sum(truth[j] == 0 for j in nbrs)}, "
          f"side 1: {sum(truth[j] == 1 for j in nbrs)}")

# %%
# 해 보기: 회원 한 명의 편을 더 공개해 보세요(`labelled`에 번호를 추가합니다. 아래
# 첫 줄이 방법입니다). 또는 회원 0만 공개해 보세요. 정확도가 바뀌나요?
# labelled = np.array([0, 33, 5])
