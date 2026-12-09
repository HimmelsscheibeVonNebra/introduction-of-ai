# Matrix factorisation: learning hidden tastes
# Assume each user u and each item i has a short vector of hidden factors,
# p_u and q_i, and a rating is roughly their dot product plus biases:
#     r_ui ~ mu + b_u + b_i + p_u . q_i
# Learn all of them with stochastic gradient descent on the known ratings,
# then predict the unknown ones. This idea won the Netflix Prize (2009).

# %%
import numpy as np

rng = np.random.default_rng(0)
n_users, n_items, true_k = 300, 120, 3

# Simulated world: hidden tastes and item properties, plus popularity.
U_true = rng.normal(0, 1, (n_users, true_k))
V_true = rng.normal(0, 1, (n_items, true_k))
item_pop = rng.normal(0, 0.5, n_items)
full = 3.2 + item_pop + 0.6 * U_true @ V_true.T + rng.normal(0, 0.3, (n_users, n_items))
full = full.clip(1, 5)

# Users rate only about 15% of items -- and popular items get rated more often.
p_seen = 0.15 * np.exp(item_pop) / np.exp(item_pop).mean()
observed = rng.random((n_users, n_items)) < p_seen
users, items = np.nonzero(observed)
ratings = full[users, items]
order = rng.permutation(len(ratings))
split = int(0.8 * len(order))
train, test = order[:split], order[split:]
print(f"{n_users} users x {n_items} items, {len(ratings)} known ratings ({observed.mean():.1%} of the matrix)")

# %%
def rmse(pred, idx):
    return float(np.sqrt(np.mean((pred - ratings[idx]) ** 2)))


mu = ratings[train].mean()
print(f"\nbaseline 'global mean':       test RMSE {rmse(np.full(len(test), mu), test):.3f}")

item_mean = np.array([ratings[train][items[train] == i].mean() if (items[train] == i).any() else mu
                      for i in range(n_items)])
print(f"baseline 'item average':      test RMSE {rmse(item_mean[items[test]], test):.3f}")

# %%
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


for k in [1, 3, 10, 30]:
    predict, P, Q, _ = train_mf(k)
    print(f"matrix factorisation, k={k:<2}    train RMSE {rmse(predict(train), train):.3f}   test RMSE {rmse(predict(test), test):.3f}")

# %%
# Popularity bias: what fraction of the top-10 recommendations come from the
# 20% most popular items?
predict, P, Q, bi = train_mf(3)
scores = mu + bi[None, :] + P @ Q.T                     # user bias does not change a user's ranking
popular = set(np.argsort(item_pop)[-n_items // 5:])
top10 = np.argsort(np.where(observed, -np.inf, scores), axis=1)[:, -10:]
share = np.mean([i in popular for row in top10 for i in row])
print(f"\nshare of top-10 recommendations from the 20% most popular items: {share:.0%}")
print("(if recommendations ignored popularity, it would be about 20%)")

# %%
# The model beats both baselines, and k=3 -- the true number of hidden
# factors -- fits best. Larger k fits the training ratings more closely but
# not the test ratings. Popular items get more ratings AND higher learned
# biases, so they crowd the top of the list: the rich get richer. Try:
# predict with the factors only (drop bi) and recompute the share.
