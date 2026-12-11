# Collaborative filtering: "people like you also liked..."
# Eight students rated eight courses from 1 to 5 (0 = not taken). Predict a
# missing rating from the ratings of SIMILAR USERS (user-based) or from the
# user's ratings of SIMILAR ITEMS (item-based). No information about the
# courses themselves is used -- only the pattern of ratings.

# %%
import numpy as np

courses = ["Python", "Databases", "AI", "Deep Learning", "Robotics", "Design", "Marketing", "Statistics"]
students = ["Mina", "Joon", "Sara", "Leo", "Yuna", "Omar", "Hana", "Tom"]
# One row per student, one column per course. 0 means "has not taken it".
R = np.array([
    #Py  DB  AI  DL  Rob Des Mkt Stat
    [5,  4,  5,  0,  4,  1,  0,  4],   # Mina
    [4,  5,  4,  5,  0,  0,  1,  5],   # Joon
    [5,  0,  5,  5,  5,  1,  1,  0],   # Sara
    [1,  2,  0,  1,  1,  5,  5,  2],   # Leo
    [0,  1,  1,  0,  2,  5,  4,  1],   # Yuna
    [2,  1,  2,  1,  0,  4,  5,  0],   # Omar
    [4,  4,  0,  4,  4,  2,  0,  4],   # Hana
    [1,  0,  2,  2,  1,  4,  0,  2],   # Tom
], dtype=float)
rated = R > 0     # True where a rating exists


# Cosine similarity of two rating lists, using only the courses both rated.
def cosine(a, b, mask):
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return 0.0
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# Subtract each student's own average rating, so that a generous rater's 4 and
# a strict rater's 4 are not treated as the same opinion.
def centred(R):
    means = np.array([R[u, rated[u]].mean() for u in range(len(R))])
    return np.where(rated, R - means[:, None], 0.0), means


# %%
# By hand: what will Mina give "Deep Learning", a course she has not taken?
# Step 1: Mina's average rating, and her ratings relative to it.
C, means = centred(R)
mina = students.index("Mina")
dl = courses.index("Deep Learning")
print(f"Mina's average rating: {means[mina]:.2f}")

# Step 2: how similar is Mina to each student who HAS rated Deep Learning?
print("\nstudent   similarity to Mina   their rating of DL, relative to their own average")
for v, name in enumerate(students):
    if v != mina and rated[v, dl]:
        s = cosine(C[mina], C[v], rated[mina] & rated[v])
        print(f"{name:8}  {s:18.2f}   {C[v, dl]:+.2f}")

# %%
# Step 3: take the weighted average of the three most similar students'
# relative ratings (a more similar student counts for more), and add it back
# onto Mina's own average.
def predict_user_based(u, i, k=3):
    C, means = centred(R)
    # (similarity, student) for every other student who rated course i.
    sims = [(cosine(C[u], C[v], rated[u] & rated[v]), v)
            for v in range(len(R)) if v != u and rated[v, i]]
    top = sorted(sims, reverse=True)[:k]          # keep the k most similar
    num = sum(s * C[v, i] for s, v in top)        # similarity x relative rating
    den = sum(abs(s) for s, _ in top)             # total similarity
    return means[u] + (num / den if den else 0.0), top


u, i = students.index("Mina"), courses.index("Deep Learning")
pred, neighbours = predict_user_based(u, i)
print(f"Predicted rating of {students[u]} for {courses[i]}: {pred:.2f}")
print("  most similar students who took it:",
      [(students[v], round(s, 2)) for s, v in neighbours])


# %%
# The same idea turned around: compare courses instead of students. Predict
# Mina's rating of Deep Learning from her own ratings of courses that are
# rated like Deep Learning by the other students.
def predict_item_based(u, i, k=3):
    C, means = centred(R)
    sims = [(cosine(C[:, i], C[:, j], rated[:, i] & rated[:, j]), j)
            for j in range(R.shape[1]) if j != i and rated[u, j]]
    top = sorted(sims, reverse=True)[:k]
    num = sum(s * C[u, j] for s, j in top)
    den = sum(abs(s) for s, _ in top)
    return means[u] + (num / den if den else 0.0), top


pred, similar = predict_item_based(u, i)
print(f"\nItem-based prediction for {students[u]} / {courses[i]}: {pred:.2f}")
print("  courses most similar to it:", [(courses[j], round(s, 2)) for s, j in similar])

# %%
# Recommend: predict every course a student has not taken and rank them.
for name in ["Mina", "Yuna", "Tom"]:
    u = students.index(name)
    preds = [(predict_user_based(u, i)[0], courses[i]) for i in range(len(courses)) if not rated[u, i]]
    print(f"\nfor {name}: " + ", ".join(f"{c} ({p:.1f})" for p, c in sorted(preds, reverse=True)))

# %%
# Try: add a ninth student of your own (a new row of eight ratings, 0 for
# courses you have not taken). Who are your nearest neighbours, and what is
# recommended? Then give a student with no ratings at all a row of zeros: this
# is the "cold-start problem". Why can the method say nothing about that student?
