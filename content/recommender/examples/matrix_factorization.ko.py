# 행렬 분해: 숨은 취향 배우기
# 사용자 u와 항목 i가 각각 숨은 요인의 짧은 벡터 p_u, q_i를 가지고, 점수는 대략 둘의
# 내적에 편향을 더한 값이라고 가정합니다.
#     점수 ~ mu + b_u + b_i + p_u . q_i
# 알려진 점수에 확률적 경사 하강법(SGD)을 써서 이 값들을 모두 배우고, 모르는 점수를
# 예측합니다. 이 아이디어는 넷플릭스 프라이즈(2006-2009)에서 중심 역할을 했습니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# %%
# 손으로: 사용자 한 명, 항목 하나, 숨은 요인 두 개("기술적"과 "창의적"이라고 합시다).
# 이 사용자는 기술적인 것을 좋아하고 창의적인 것은 싫어합니다.
mu = 3.2                           # 모든 항목의 전체 평균 점수
b_u, b_i = 0.3, -0.1               # 이 사용자는 점수를 좀 후하게 주고, 이 항목은 조금 덜 인기 있음
p = np.array([1.0, -0.5])          # 사용자의 취향 벡터
q = np.array([0.8, 0.4])           # 항목의 특성 벡터
guess = mu + b_u + b_i + p @ q
print(f"dot product p . q = {p @ q:.2f}   prediction = {mu} + {b_u} + {b_i} + {p @ q:.2f} = {guess:.2f}")

# 이 사용자는 실제로 4.5점을 줬습니다. SGD 한 걸음은 오차가 줄어드는 방향으로 모든 숫자를
# 조금씩 움직입니다. lr(학습률)은 움직이는 크기이고, reg(규제)는 숫자들을 0 쪽으로
# 살짝 끌어당깁니다.
rating, lr, reg = 4.5, 0.1, 0.05
err = rating - guess
print(f"error = {rating} - {guess:.2f} = {err:.2f}")
b_u = b_u + lr * (err - reg * b_u)
b_i = b_i + lr * (err - reg * b_i)
p, q = p + lr * (err * q - reg * p), q + lr * (err * p - reg * q)
guess = mu + b_u + b_i + p @ q
print(f"after one step: p = {p.round(3).tolist()}, q = {q.round(3).tolist()}, new prediction = {guess:.3f}")

# %%
# 모의 세계: 사용자 300명, 항목 120개, 진짜 숨은 요인 3개.
rng = np.random.default_rng(0)
n_users, n_items, true_k = 300, 120, 3

# 숨은 취향과 항목의 특성, 그리고 항목마다 인기 점수.
U_true = rng.normal(0, 1, (n_users, true_k))
V_true = rng.normal(0, 1, (n_items, true_k))
item_pop = rng.normal(0, 0.5, n_items)
full = 3.2 + item_pop + 0.6 * U_true @ V_true.T + rng.normal(0, 0.3, (n_users, n_items))
full = full.clip(1, 5)

# 사용자는 항목의 15% 정도에만 점수를 주고, 인기 있는 항목은 더 자주 평가받습니다.
p_seen = 0.15 * np.exp(item_pop) / np.exp(item_pop).mean()
observed = rng.random((n_users, n_items)) < p_seen
users, items = np.nonzero(observed)
ratings = full[users, items]
# 알려진 점수의 80%는 학습용, 20%는 시험용으로 둡니다.
order = rng.permutation(len(ratings))
split = int(0.8 * len(order))
train, test = order[:split], order[split:]
print(f"\n{n_users} users x {n_items} items, {len(ratings)} known ratings ({observed.mean():.1%} of the matrix)")


# %%
# RMSE(평균 제곱 오차의 제곱근): 오차를 제곱하고, 평균을 내고, 제곱근을 취합니다.
# 예측 오차의 전형적인 크기를 점수 단위로 나타냅니다.
def rmse(pred, idx):
    return float(np.sqrt(np.mean((pred - ratings[idx]) ** 2)))


# 이겨야 할 단순한 기준선 두 개: 늘 전체 평균을 찍거나, 항목별 평균을 찍습니다.
mu = ratings[train].mean()
print(f"\nbaseline 'global mean':       test RMSE {rmse(np.full(len(test), mu), test):.3f}")

item_mean = np.array([ratings[train][items[train] == i].mean() if (items[train] == i).any() else mu
                      for i in range(n_items)])
print(f"baseline 'item average':      test RMSE {rmse(item_mean[items[test]], test):.3f}")


# %%
# SGD로 모델을 학습합니다. k는 배울 숨은 요인의 수입니다. 학습용 점수를 한 바퀴 도는 것
# ("에포크")마다, 위에서 본 조금씩 움직이기를 점수 하나씩에 적용합니다.
def train_mf(k, epochs=150, lr=0.02, reg=0.05):
    P = rng.normal(0, 0.1, (n_users, k))
    Q = rng.normal(0, 0.1, (n_items, k))
    bu, bi = np.zeros(n_users), np.zeros(n_items)
    for _ in range(epochs):
        for t in rng.permutation(train):
            u, i, r = users[t], items[t], ratings[t]
            err = r - (mu + bu[u] + bi[i] + P[u] @ Q[i])
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            P[u], Q[i] = P[u] + lr * (err * Q[i] - reg * P[u]), Q[i] + lr * (err * P[u] - reg * Q[i])
    predict = lambda idx: mu + bu[users[idx]] + bi[items[idx]] + np.sum(P[users[idx]] * Q[items[idx]], axis=1)
    return predict, P, Q, bi


# 숨은 요인 k = 1, 3, 10, 30개를 시험하고 학습 오차와 시험 오차를 비교합니다.
ks = [1, 3, 10, 30]
train_err, test_err = [], []
for k in ks:
    predict, P, Q, _ = train_mf(k)
    train_err.append(rmse(predict(train), train))
    test_err.append(rmse(predict(test), test))
    print(f"matrix factorisation, k={k:<2}    train RMSE {train_err[-1]:.3f}   test RMSE {test_err[-1]:.3f}")

# %%
# 인기 편향: 추천 상위 10개 중 몇 퍼센트가 가장 인기 있는 20%의 항목에서 나올까요?
predict, P, Q, bi = train_mf(3)
scores = mu + bi[None, :] + P @ Q.T                     # 사용자 편향은 한 사용자의 순위를 바꾸지 않습니다
popular = set(np.argsort(item_pop)[-n_items // 5:])
# 사용자마다 이미 평가한 항목은 가리고 점수가 가장 높은 10개를 고릅니다.
top10 = np.argsort(np.where(observed, -np.inf, scores), axis=1)[:, -10:]
share = np.mean([i in popular for row in top10 for i in row])
print(f"\nshare of top-10 recommendations from the 20% most popular items: {share:.0%}")
print("(if recommendations ignored popularity, it would be about 20%)")

# %%
# k에 따른 학습 오차와 시험 오차를 그립니다.
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(range(len(ks)), train_err, "o-", label="train RMSE")
ax.plot(range(len(ks)), test_err, "o-", label="test RMSE")
ax.set_xticks(range(len(ks)))
ax.set_xticklabels([f"k={k}" for k in ks])
ax.set_ylabel("RMSE (lower is better)")
ax.set_title("the best k is the true number of hidden factors")
ax.legend()
fig.tight_layout()
fig.savefig("matrix_factorization.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: train_mf에서 k=10으로 두고 reg=0, 그다음 reg=0.5로 해 보세요. 시험 RMSE가
# 어떻게 되나요? 그다음 요인만으로 예측해서(`scores`에서 bi를 빼서) 비율을 다시 구해
# 보세요. 인기 편향 중 항목 편향에서 온 몫은 얼마나 될까요?
