# Vectors are lists of numbers
# A vector is an ordered list of numbers. We compute each idea twice: once by
# hand with a plain Python loop, and once with NumPy, and check they agree.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt
import numpy as np

# Two students, each described by three numbers:
#        [hours slept, hours studied, cups of coffee]
alice = [7, 3, 1]
bob = [5, 6, 3]

# %%
# Adding two vectors: add the numbers in matching positions.
total = [a + b for a, b in zip(alice, bob)]
print("alice + bob =", total)

# Multiplying by a number (scaling): multiply every entry by it.
double = [2 * a for a in alice]
print("2 * alice   =", double)

# %%
# Dot product by hand: multiply matching positions, then add it all up.
dot = 0
for a, b in zip(alice, bob):
    print(f"  {a} x {b} = {a * b}")
    dot = dot + a * b
print("alice . bob =", dot)

# %%
# The same with NumPy. An array does the loop for us.
A = np.array(alice)
B = np.array(bob)
print("A + B =", A + B)
print("2 * A =", 2 * A)
print("A @ B =", A @ B)

# %%
# Length (norm): Pythagoras, in as many dimensions as we like.
length = np.sqrt(A @ A)
print("length of A by hand :", round(float(length), 3))
print("length of A by NumPy:", round(float(np.linalg.norm(A)), 3))

# %%
# Cosine similarity: do two vectors point the same way?
# 1 = same direction, 0 = at right angles (nothing in common).
def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))


carol = 2 * A   # Alice with every number doubled
print("cos(alice, bob)   =", round(float(cosine(A, B)), 3))
print("cos(alice, carol) =", round(float(cosine(A, carol)), 3), "<- same direction, twice as long")

# %%
# In two dimensions a vector is an arrow from (0, 0). Adding vectors means
# putting the arrows tip to tail.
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
