# Vectors and matrices
# Part 1: vectors as lists of features, and cosine similarity -- the measure
#         behind word embeddings (Ch. 23) and RAG retrieval (Ch. 32).
# Part 2: a matrix as a transformation that moves every point at once.

# %%
import numpy as np

# Toy "meaning vectors" with 4 hand-made features:
#                 [royal, male, female, animal]
words = {
    "king":   np.array([0.9, 0.8, 0.1, 0.0]),
    "queen":  np.array([0.9, 0.1, 0.8, 0.0]),
    "man":    np.array([0.1, 0.9, 0.1, 0.0]),
    "woman":  np.array([0.1, 0.1, 0.9, 0.0]),
    "cat":    np.array([0.0, 0.3, 0.3, 0.9]),
}


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


print("dot(king, queen) =", round(float(words["king"] @ words["queen"]), 3))
print("|king|           =", round(float(np.linalg.norm(words["king"])), 3))
for other in ["queen", "man", "cat"]:
    print(f"cos(king, {other:5}) = {cosine(words['king'], words[other]):.3f}")

# %%
# Vector arithmetic: king - man + woman lands closest to ...?
target = words["king"] - words["man"] + words["woman"]
ranking = sorted(words, key=lambda w: -cosine(target, words[w]))
print("king - man + woman ->", [(w, round(float(cosine(target, words[w])), 3)) for w in ranking[:3]])

# %%
# Part 2: matrices transform points. Columns of the matrix say where the
# unit vectors (1,0) and (0,1) go.
square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]).T       # 2 x 4: one point per column

theta = np.pi / 2
rotate = np.array([[np.cos(theta), -np.sin(theta)],
                   [np.sin(theta),  np.cos(theta)]])
stretch = np.array([[2.0, 0.0],
                    [0.0, 0.5]])

print("square corners:\n", square)
print("rotated 90 degrees:\n", (rotate @ square).round(2))
print("stretched x2 / x0.5:\n", (stretch @ square).round(2))

# %%
# Composing transformations = multiplying matrices. Order matters:
a = stretch @ rotate      # rotate first, then stretch
b = rotate @ stretch      # stretch first, then rotate
print("stretch after rotate:\n", (a @ square).round(2))
print("rotate after stretch:\n", (b @ square).round(2))
print("same result?", np.allclose(a, b))
