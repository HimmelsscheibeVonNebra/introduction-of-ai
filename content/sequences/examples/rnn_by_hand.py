# A recurrent network by hand: memory, unrolling and the vanishing gradient
# A recurrent network (RNN) reads one number at a time and keeps a small memory
# called the hidden state. We compute one step with a pencil, run it over a
# short sequence, watch the memory fade, and measure how the gradient shrinks.

# %%
import numpy as np

# The weights of a tiny RNN with 1 input number and 2 memory numbers (the hidden state).
W_xh = np.array([[0.5],
                 [-0.3]])          # how the input feeds each memory number
W_hh = np.array([[0.4, 0.1],
                 [-0.2, 0.6]])     # how the old memory feeds the new memory
b = np.zeros(2)                    # a constant added to each memory number


# One step of the RNN: new memory = tanh(W_xh * x + W_hh * old memory + b).
def rnn_step(x, h):
    return np.tanh(W_xh @ x + W_hh @ h + b)


# %%
# One step by hand. The memory starts empty (all zeros) and the input is 1.0.
x = np.array([1.0])
h_old = np.array([0.0, 0.0])
# First memory number: add up its three contributions, then squash with tanh.
total_0 = W_xh[0, 0] * x[0] + W_hh[0, 0] * h_old[0] + W_hh[0, 1] * h_old[1] + b[0]
total_1 = W_xh[1, 0] * x[0] + W_hh[1, 0] * h_old[0] + W_hh[1, 1] * h_old[1] + b[1]
print("before tanh:", total_0, total_1)
print("by hand    :", np.tanh(total_0).round(4), np.tanh(total_1).round(4))
print("rnn_step   :", rnn_step(x, h_old).round(4))

# %%
# Run the RNN over a sequence. The input is 1 at the first step and 0 afterwards:
# one "event" and then silence. The same weights are used at every step.
sequence = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
h = np.zeros(2)
for t, value in enumerate(sequence):
    h = rnn_step(np.array([value]), h)
    print(f"step {t}: input {value}  memory {h.round(4)}")

# %%
# Does the memory remember the first input? Run two sequences that differ ONLY in
# the first number (+1 or -1), then print how far apart the two memories are.
for first in (+1.0, -1.0):
    seq = [first] + [0.0] * 7
    h = np.zeros(2)
    for value in seq:
        h = rnn_step(np.array([value]), h)
    print(f"first input {first:+}: memory after 8 steps {h.round(5)}")
h_plus, h_minus = np.zeros(2), np.zeros(2)
print("gap between the two memories after each step:")
for t in range(8):
    value = 0.0 if t > 0 else 1.0
    h_plus = rnn_step(np.array([value]), h_plus)
    h_minus = rnn_step(np.array([-value]), h_minus)
    print(f"  step {t}: {np.abs(h_plus - h_minus).max():.5f}")

# %%
# Backpropagation through time (BPTT) in miniature: ONE memory number and ONE
# weight w. h_t = tanh(w * h_(t-1)). How much does the last memory change if
# we nudge the very first memory h_0? By the chain rule, multiply one factor
# w * (1 - h_t^2) for every step (that is the slope of tanh).
def run(w, h0, steps):
    hs = [h0]
    for _ in range(steps):
        hs.append(np.tanh(w * hs[-1]))
    return hs


for w in (0.5, 1.0, 1.5):
    steps = 10
    hs = run(w, 0.5, steps)
    gradient = 1.0
    for t in range(1, steps + 1):
        gradient *= w * (1 - hs[t] ** 2)          # one factor per step
    nudge = 1e-6
    measured = (run(w, 0.5 + nudge, steps)[-1] - hs[-1]) / nudge
    print(f"w = {w}: chain rule {gradient:.5f}   measured by nudging h_0: {measured:.5f}")

# %%
# The product of many factors smaller than 1 shrinks very fast.
for factor in (0.9, 0.5, 0.1):
    print(f"factor {factor} per step -> after 10 steps {factor ** 10:.2e}, after 50 steps {factor ** 50:.2e}")

# %%
# Try: right after the weights are defined, add the line W_hh = 2 * W_hh and re-run.
# Does the gap between the two memories still shrink? Then try W_hh = 0 * W_hh:
# what does the network remember when old memory is not connected to new memory?
