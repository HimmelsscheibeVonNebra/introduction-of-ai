# A graph as a table of numbers, and one step of message passing
# Four friends, drawn as a graph: people are nodes, friendships are edges.
# We store the graph as an adjacency matrix, count each person's friends, and
# let every person average the numbers of their friends: one step of "message passing".

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# The people (nodes), numbered 0 to 3, and the friendships (edges).
# Ana, Ben and Cho are all friends with each other; Dia knows only Cho.
names = ["Ana", "Ben", "Cho", "Dia"]
edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
n = len(names)

# %%
# The adjacency matrix: A[i, j] is 1 if person i and person j are friends, else 0.
# A friendship works both ways, so we write both A[i, j] and A[j, i].
A = np.zeros((n, n), dtype=int)
for i, j in edges:
    A[i, j] = 1
    A[j, i] = 1
print("adjacency matrix (row = person, column = friend):")
print(A)

# The degree of a node is its number of friends: the sum of its row.
degree = A.sum(axis=1)
for name, d in zip(names, degree):
    print(f"{name}: {d} friend(s)")

# Row i lists the neighbours of person i: the columns that hold a 1.
cho = names.index("Cho")
print("Cho's friends:", [names[j] for j in np.flatnonzero(A[cho])])

# %%
# Message passing by hand. Every person has a number (their age). One step:
# each person collects the numbers of their friends, adds their own, and
# takes the average. Cho has friends Ana (20), Ben (30) and Dia (50), and is 40.
x = np.array([20.0, 30.0, 40.0, 50.0])
cho_by_hand = (20 + 30 + 40 + 50) / 4
print("\nCho after one step, by hand:", cho_by_hand)

# The same thing for everyone with a loop: collect, add self, average.
x_loop = np.zeros(n)
for i in range(n):
    group = [i] + list(np.flatnonzero(A[i]))
    x_loop[i] = x[group].mean()
print("everyone, with a loop     :", x_loop)

# %%
# And with matrices, in one line. Adding the identity matrix I gives every
# person a friendship with themselves, so "add self" happens automatically.
# Dividing by the row sums turns the sums into averages.
A_self = A + np.eye(n)
x_matrix = (A_self @ x) / A_self.sum(axis=1)
print("everyone, with matrices   :", x_matrix)
print("same answer?", np.allclose(x_loop, x_matrix))

# A second step: now each number already contains information from friends,
# so it carries information from friends of friends. Dia now hears (indirectly) about Ana and Ben!
x_two = (A_self @ x_matrix) / A_self.sum(axis=1)
print("after two steps           :", x_two.round(2))

# %%
# Draw the graph before and after one step. The positions are fixed by hand.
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
# Try: add a fifth person, Eli, who is a friend of Dia only (change names,
# edges and x). Before running, predict: how many steps until Eli's number
# contains information from Ana?
