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

# The adjacency matrix: A[i, j] = 1 if members i and j are friends (see graph_basics.py).
A = nx.to_numpy_array(G, nodelist=range(n))
# Add the identity matrix so that every member also "hears" their own value.
A_hat = A + np.eye(n)                                  # add self-loops: keep your own features
# d = how many entries each row has (friends + self). Dividing entry (i, j) by
# sqrt(d_i * d_j) keeps popular members from dominating the averages.
d = A_hat.sum(axis=1)
A_norm = A_hat / np.sqrt(np.outer(d, d))               # symmetric normalisation D^-1/2 (A+I) D^-1/2

# %%
# Message passing without any learning: start with the two labelled members
# and repeatedly average over neighbours (label propagation).
# scores[i] = (belief that member i is on side 0, belief that i is on side 1).
# Only the two known members start with a belief.
scores = np.zeros((n, 2))
scores[0, 0] = scores[33, 1] = 1
for _ in range(10):
    scores = A_norm @ scores
    scores[0], scores[33] = [1, 0], [0, 1]             # keep the known labels fixed
pred_prop = scores.argmax(axis=1)
print(f"label propagation alone: {np.mean(pred_prop == truth):.0%} correct")

# %%
# A two-layer GCN:  H1 = ReLU(A_norm X W1),  out = A_norm H1 W2.
# Each layer = average over neighbours (A_norm @ ...) followed by a learned
# matrix (W1, W2), like a layer of the neural-network chapters.
# Features X = identity (each node only knows who it is); trained with
# cross-entropy on the TWO labelled nodes; gradients written out by hand.
rng = np.random.default_rng(0)
X = np.eye(n)
W1 = rng.normal(0, 0.1, (n, 16))                       # layer 1: 34 numbers in, 16 out
W2 = rng.normal(0, 0.1, (16, 2))                       # layer 2: 16 in, 2 out (the two sides)
labelled = np.array([0, 33])                           # the only two members whose side we reveal
y = truth[labelled]


# The forward pass: from the graph to a probability for each side, per member.
def forward(W1, W2):
    Z1 = A_norm @ X @ W1
    H1 = np.maximum(Z1, 0)
    logits = A_norm @ H1 @ W2
    p = np.exp(logits - logits.max(1, keepdims=True))   # softmax: scores -> probabilities
    return Z1, H1, p / p.sum(1, keepdims=True)


# Training for 200 steps. Each step: run the network, measure how wrong the two
# labelled members are, work out how W1 and W2 should change (backpropagation,
# written out by hand here), and change them a little (learning rate lr).
lr = 0.2
for step in range(1, 201):
    Z1, H1, P = forward(W1, W2)
    # How wrong is each guess? (probability minus the true 0/1 answer)
    G_logits = np.zeros_like(P)
    G_logits[labelled] = P[labelled]
    G_logits[labelled, y] -= 1
    G_logits /= len(labelled)
    # Pass the error backwards through layer 2, then through layer 1.
    dW2 = (A_norm @ H1).T @ G_logits
    dH1 = A_norm.T @ G_logits @ W2.T
    dW1 = (A_norm @ X).T @ (dH1 * (Z1 > 0))
    # Step downhill; the 5e-4 term gently shrinks the weights (weight decay).
    W1 -= lr * (dW1 + 5e-4 * W1)
    W2 -= lr * (dW2 + 5e-4 * W2)
    if step in (1, 50, 200):
        acc = np.mean(P.argmax(1) == truth)
        print(f"step {step:3}: accuracy on all 34 members {acc:.0%}")

# After training: which of the 34 members does the network still get wrong?
_, H1, P = forward(W1, W2)
wrong = np.flatnonzero(P.argmax(1) != truth)
print("misclassified members:", wrong.tolist(), "(their friendships are split between the two sides)"
      if len(wrong) else "")

# %%
# Two labels were enough because friendship structure carries the signal:
# people mostly joined the side their friends joined. The same message-
# passing idea classifies molecules (atoms = nodes, bonds = edges), detects
# fraud rings in payment graphs, and powers recommendation on user-item
# graphs.
# Which members did the GCN get wrong, and what do their friendships look like?
for i in wrong:
    nbrs = list(G.neighbors(int(i)))
    print(f"member {i}: true side {truth[i]}, friends on side 0: {sum(truth[j] == 0 for j in nbrs)}, "
          f"side 1: {sum(truth[j] == 1 for j in nbrs)}")

# %%
# Try: reveal one more member's side (add their number to `labelled`; the
# first line below shows how), or reveal only member 0. Does the accuracy change?
# labelled = np.array([0, 33, 5])
