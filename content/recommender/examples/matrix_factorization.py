# Matrix factorisation: learning hidden tastes
# Assume each user u and each item i has a short vector of hidden factors,
# p_u and q_i, and a rating is roughly their dot product plus biases:
#     rating ~ mu + b_u + b_i + p_u . q_i
# Learn all of them with stochastic gradient descent (SGD) on the known
# ratings, then predict the unknown ones. This idea was central to the
# Netflix Prize (2006-2009).

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# %%
# By hand, one user, one item, two hidden factors (say "technical" and
# "creative"). The user likes technical things and dislikes creative ones.
mu = 3.2                           # the average rating of everything
b_u, b_i = 0.3, -0.1               # this user rates a bit high; this item is a bit less liked
p = np.array([1.0, -0.5])          # the user's taste vector
q = np.array([0.8, 0.4])           # the item's property vector
guess = mu + b_u + b_i + p @ q
print(f"dot product p . q = {p @ q:.2f}   prediction = {mu} + {b_u} + {b_i} + {p @ q:.2f} = {guess:.2f}")

# The user actually gave 4.5. One SGD step nudges every number a little in the
# direction that shrinks the error. lr (learning rate) is the size of the nudge,
# reg (regularisation) pulls the numbers gently back towards 0.
rating, lr, reg = 4.5, 0.1, 0.05
err = rating - guess
print(f"error = {rating} - {guess:.2f} = {err:.2f}")
b_u = b_u + lr * (err - reg * b_u)
b_i = b_i + lr * (err - reg * b_i)
p, q = p + lr * (err * q - reg * p), q + lr * (err * p - reg * q)
guess = mu + b_u + b_i + p @ q
print(f"after one step: p = {p.round(3).tolist()}, q = {q.round(3).tolist()}, new prediction = {guess:.3f}")

# %%
# A simulated world: 300 users, 120 items, 3 true hidden factors.
rng = np.random.default_rng(0)
n_users, n_items, true_k = 300, 120, 3

# Hidden tastes and item properties, plus a popularity score for each item.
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
# Keep 80% of the known ratings for training and 20% for testing.
order = rng.permutation(len(ratings))
split = int(0.8 * len(order))
train, test = order[:split], order[split:]
print(f"\n{n_users} users x {n_items} items, {len(ratings)} known ratings ({observed.mean():.1%} of the matrix)")


# %%
# RMSE (root mean squared error): square each error, average, take the root.
# It is the typical size of a prediction error, in rating points.
def rmse(pred, idx):
    return float(np.sqrt(np.mean((pred - ratings[idx]) ** 2)))


# Two simple baselines to beat: always guess the global mean, or each item's average.
mu = ratings[train].mean()
print(f"\nbaseline 'global mean':       test RMSE {rmse(np.full(len(test), mu), test):.3f}")

item_mean = np.array([ratings[train][items[train] == i].mean() if (items[train] == i).any() else mu
                      for i in range(n_items)])
print(f"baseline 'item average':      test RMSE {rmse(item_mean[items[test]], test):.3f}")


# %%
# Train the model with SGD. k is the number of hidden factors to learn. Every
# pass over the training ratings (an "epoch") applies the nudge from above to
# one rating at a time.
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


# Try k = 1, 3, 10 and 30 hidden factors and compare training and test error.
ks = [1, 3, 10, 30]
train_err, test_err = [], []
for k in ks:
    predict, P, Q, _ = train_mf(k)
    train_err.append(rmse(predict(train), train))
    test_err.append(rmse(predict(test), test))
    print(f"matrix factorisation, k={k:<2}    train RMSE {train_err[-1]:.3f}   test RMSE {test_err[-1]:.3f}")

# %%
# Popularity bias: what fraction of the top-10 recommendations come from the
# 20% most popular items?
predict, P, Q, bi = train_mf(3)
scores = mu + bi[None, :] + P @ Q.T                     # user bias does not change a user's ranking
popular = set(np.argsort(item_pop)[-n_items // 5:])
# For each user, hide the items already rated and take the 10 highest scores.
top10 = np.argsort(np.where(observed, -np.inf, scores), axis=1)[:, -10:]
share = np.mean([i in popular for row in top10 for i in row])
print(f"\nshare of top-10 recommendations from the 20% most popular items: {share:.0%}")
print("(if recommendations ignored popularity, it would be about 20%)")

# %%
# Draw training and test error against k.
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
# Try: set reg=0 and then reg=0.5 for k=10 in train_mf. What happens to the
# test RMSE? Then predict with the factors only (drop bi from `scores`) and
# recompute the share: how much of the popularity bias came from the item bias?
