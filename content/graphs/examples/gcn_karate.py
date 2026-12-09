# A graph neural network from scratch: Zachary's karate club
# In 1977 a university karate club of 34 members split into two after a
# dispute between the instructor (node 0) and the administrator (node 33).
# The graph records who interacted with whom outside the club. Given ONLY
# those two members' sides, can a graph convolutional network (GCN) predict
# which side everyone else joined? Each layer lets every node average
# information from its neighbours -- "message passing".

# %%
import networkx as nx
import numpy as np

G = nx.karate_club_graph()
n = G.number_of_nodes()
truth = np.array([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(n)])
print(f"{n} members, {G.number_of_edges()} friendships; final split {np.bincount(truth).tolist()}")

A = nx.to_numpy_array(G, nodelist=range(n))
A_hat = A + np.eye(n)                                  # add self-loops: keep your own features
d = A_hat.sum(axis=1)
A_norm = A_hat / np.sqrt(np.outer(d, d))               # symmetric normalisation D^-1/2 (A+I) D^-1/2

# %%
# Message passing without any learning: start with the two labelled members
# and repeatedly average over neighbours (label propagation).
scores = np.zeros((n, 2))
scores[0, 0] = scores[33, 1] = 1
for _ in range(10):
    scores = A_norm @ scores
    scores[0], scores[33] = [1, 0], [0, 1]             # keep the known labels fixed
pred_prop = scores.argmax(axis=1)
print(f"label propagation alone: {np.mean(pred_prop == truth):.0%} correct")

# %%
# A two-layer GCN:  H1 = ReLU(A_norm X W1),  out = A_norm H1 W2.
# Features X = identity (each node only knows who it is); trained with
# cross-entropy on the TWO labelled nodes; gradients written out by hand.
rng = np.random.default_rng(0)
X = np.eye(n)
W1 = rng.normal(0, 0.1, (n, 16))
W2 = rng.normal(0, 0.1, (16, 2))
labelled = np.array([0, 33])
y = truth[labelled]


def forward(W1, W2):
    Z1 = A_norm @ X @ W1
    H1 = np.maximum(Z1, 0)
    logits = A_norm @ H1 @ W2
    p = np.exp(logits - logits.max(1, keepdims=True))
    return Z1, H1, p / p.sum(1, keepdims=True)


lr = 0.2
for step in range(1, 201):
    Z1, H1, P = forward(W1, W2)
    G_logits = np.zeros_like(P)
    G_logits[labelled] = P[labelled]
    G_logits[labelled, y] -= 1
    G_logits /= len(labelled)
    dW2 = (A_norm @ H1).T @ G_logits
    dH1 = A_norm.T @ G_logits @ W2.T
    dW1 = (A_norm @ X).T @ (dH1 * (Z1 > 0))
    W1 -= lr * (dW1 + 5e-4 * W1)
    W2 -= lr * (dW2 + 5e-4 * W2)
    if step in (1, 50, 200):
        acc = np.mean(P.argmax(1) == truth)
        print(f"step {step:3}: accuracy on all 34 members {acc:.0%}")

_, H1, P = forward(W1, W2)
wrong = np.flatnonzero(P.argmax(1) != truth)
print("misclassified members:", wrong.tolist(), "(their friendships are split between the two sides)"
      if len(wrong) else "")

# %%
# Two labels were enough because friendship structure carries the signal:
# people mostly joined the side their friends joined. The same message-
# passing idea classifies molecules (atoms = nodes, bonds = edges), detects
# fraud rings in payment graphs, and powers recommendation on user-item
# graphs (Chapter 17).
for i in wrong:
    nbrs = list(G.neighbors(int(i)))
    print(f"member {i}: true side {truth[i]}, friends on side 0: {sum(truth[j] == 0 for j in nbrs)}, "
          f"side 1: {sum(truth[j] == 1 for j in nbrs)}")
