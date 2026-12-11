# A forward pass, step by step
# Numbers flow through a tiny network: 2 inputs -> 3 hidden units (ReLU) ->
# 2 output scores -> softmax probabilities. We compute it by hand with a loop,
# then with one line of NumPy per layer, and check that the two agree.

# %%
import numpy as np


def relu(z):
    return np.maximum(0, z)


x = np.array([1.0, 2.0])                  # the input: two numbers
W1 = np.array([[0.5, -1.0, 0.3],          # weights from input 1 to the 3 hidden units
               [0.2, 0.4, 0.6]])          # weights from input 2 to the 3 hidden units
b1 = np.array([0.1, 0.0, 0.2])            # one bias per hidden unit
W2 = np.array([[1.0, -1.0],               # hidden unit 1 -> the 2 output scores
               [0.5, 0.8],                # hidden unit 2 -> the 2 output scores
               [-0.4, 0.3]])              # hidden unit 3 -> the 2 output scores
b2 = np.array([0.0, 0.1])

# %%
# Layer 1 by hand: every hidden unit is a perceptron with ReLU instead of a step.
h = []
for j in range(3):
    z = x[0] * W1[0, j] + x[1] * W1[1, j] + b1[j]
    h.append(max(0.0, z))
    print(f"hidden {j + 1}: {x[0]}*{W1[0, j]} + {x[1]}*{W1[1, j]} + {b1[j]} = {z:5.2f}  -> ReLU -> {max(0.0, z):.2f}")

# %%
# The same layer with NumPy: one matrix multiplication does all three units.
h_numpy = relu(x @ W1 + b1)
print("hidden by hand :", np.round(h, 2))
print("hidden by NumPy:", h_numpy.round(2))

# Layer 2: one score per class
scores = h_numpy @ W2 + b2
print("scores:", scores.round(2))

# %%
# Softmax by hand: exp makes every score positive, then divide by the total.
exps = np.exp(scores)
print("exp(scores):", exps.round(3), "  total:", round(float(exps.sum()), 3))
probs = exps / exps.sum()
print("probabilities:", probs.round(3), "  sum:", round(float(probs.sum()), 3))


def softmax(s):
    s = s - s.max()       # subtracting the largest score changes nothing ...
    e = np.exp(s)
    return e / e.sum()


# ... but it stops exp() from overflowing when the scores are large:
big = np.array([1000.0, 999.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive softmax of [1000, 999]:", np.exp(big) / np.exp(big).sum())
print("safe softmax of [1000, 999]: ", softmax(big).round(3))

# %%
# A real-sized network: 8x8 pictures of handwritten digits (64 pixels) ->
# 50 hidden units -> 10 scores, one per digit. The weights are random numbers,
# so the network has not learned anything yet.
from sklearn.datasets import load_digits

digits = load_digits()
images = digits.data / 16.0               # 1,797 pictures, pixel values from 0 to 1
# Random weights, not too big and not too small (the recipe is called He initialization;
# a later chapter explains it). default_rng(0) makes the 'random' numbers the same every run.
rng = np.random.default_rng(0)
W_hidden = rng.normal(0, np.sqrt(2 / 64), (64, 50))
b_hidden = np.zeros(50)
W_out = rng.normal(0, np.sqrt(2 / 50), (50, 10))
b_out = np.zeros(10)
print("weights and biases to learn:", W_hidden.size + b_hidden.size + W_out.size + b_out.size)

p = softmax(relu(images[0] @ W_hidden + b_hidden) @ W_out + b_out)
print("first picture shows the digit", digits.target[0])
print("probabilities for 0..9:", p.round(2))

# The network's guess for every picture: the digit with the highest score
all_scores = relu(images @ W_hidden + b_hidden) @ W_out + b_out
guesses = all_scores.argmax(axis=1)
print(f"accuracy before any learning: {np.mean(guesses == digits.target):.3f}   (blind guessing: 0.100)")

# %%
# Try: change b1 so that hidden unit 2 switches on. How do the probabilities change?
# Try: give the digit network 200 hidden units. How many weights does it have now?
