# Words as vectors
# Computers cannot read words, but they can compare numbers. Give each word a
# few numbers ("features") and similar words end up pointing the same way.
# Real systems learn hundreds of features from text; here we write 4 by hand.

# %%
import numpy as np

# Each word gets 4 hand-made features:
#                    [royal, male, female, animal]
words = {
    "king":   np.array([0.9, 0.8, 0.1, 0.0]),
    "queen":  np.array([0.9, 0.1, 0.8, 0.0]),
    "man":    np.array([0.1, 0.9, 0.1, 0.0]),
    "woman":  np.array([0.1, 0.1, 0.9, 0.0]),
    "cat":    np.array([0.0, 0.3, 0.3, 0.9]),
}


def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


# %%
# How similar is "king" to each other word?
for other in ["queen", "man", "woman", "cat"]:
    print(f"cos(king, {other:5}) = {cosine(words['king'], words[other]):.3f}")

# %%
# Vector arithmetic: start at king, remove "male", add "female".
target = words["king"] - words["man"] + words["woman"]
print("king - man + woman =", target.round(2))

# Which word is closest to the result?
ranking = sorted(words, key=lambda w: -cosine(target, words[w]))
for w in ranking[:3]:
    print(f"  {w:6} {cosine(target, words[w]):.3f}")

# %%
# Try: add "prince" and "princess", or a fifth feature such as "young".
