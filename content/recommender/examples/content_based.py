# Content-based recommendation: "more like the things you liked"
# Describe every course by a few numbers (a feature vector), build a taste
# profile from the courses a student liked, and recommend the unseen courses
# whose vectors point in the same direction as the profile (cosine similarity).

# %%
import numpy as np

# Each course: [technical, creative, maths-heavy, business], scored 0 to 1.
courses = {
    "Python":        [0.9, 0.2, 0.4, 0.0],
    "Databases":     [0.8, 0.0, 0.3, 0.3],
    "AI":            [0.9, 0.3, 0.9, 0.0],
    "Robotics":      [0.8, 0.5, 0.6, 0.0],
    "Design":        [0.1, 1.0, 0.0, 0.2],
    "Marketing":     [0.0, 0.5, 0.1, 1.0],
    "Statistics":    [0.4, 0.0, 1.0, 0.1],
}
names = list(courses)
features = np.array([courses[n] for n in names])


# Cosine similarity: the dot product divided by both lengths. It is 1 when two
# vectors point the same way, whatever their lengths, and 0 at a right angle.
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# %%
# A student liked Python and Robotics. The taste profile is the average of the
# vectors of the liked courses (add them up, divide by how many).
liked = ["Python", "Robotics"]
profile = np.mean([courses[n] for n in liked], axis=0)
print("taste profile [technical, creative, maths, business]:", profile.round(2).tolist())

# %%
# Score every course the student has not seen by its similarity to the profile.
print("\nrecommendations (cosine similarity to the profile):")
scores = {n: cosine(profile, np.array(courses[n])) for n in names if n not in liked}
for n, s in sorted(scores.items(), key=lambda pair: pair[1], reverse=True):
    print(f"  {n:11} {s:.3f}")

# %%
# No cold-start problem for a NEW item: a course nobody has rated yet can be
# recommended at once, because we only need its features.
new_course = np.array([0.85, 0.4, 0.8, 0.0])        # say, "Deep Learning"
print(f"\nnew course 'Deep Learning' (no ratings yet): {cosine(profile, new_course):.3f}")

# But the list is "more of the same": a creative or business course scores low
# even if this student might love it. Content-based systems rarely surprise.

# %%
# Try: let the student also like "Design". How does the profile change, and
# does Marketing move up the list? Then make up a course of your own.
