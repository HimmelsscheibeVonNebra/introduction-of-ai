# A character-level RNN language model in NumPy
# The network reads text one character at a time, keeps a hidden state h as
# its memory, and predicts the next character. Training uses backpropagation
# through time (BPTT): unroll the network over a short stretch of text and apply
# the chain rule backwards through every step. Then we let it write.

# %%
import numpy as np

# A tiny training text, repeated 4 times so the network sees it again and again.
text = (
    "the agent sees the world. the agent acts in the world. "
    "the world changes and the agent sees it again. "
    "a good agent learns from what it sees and acts a little better each time. "
) * 4

# The vocabulary is the list of different characters. Each gets a number.
chars = sorted(set(text))
V = len(chars)
index_of = {c: i for i, c in enumerate(chars)}      # a dictionary: character -> number
data = np.array([index_of[c] for c in text])        # the whole text as numbers
print(f"{len(text)} characters, vocabulary of {V}: {''.join(chars)!r}")
print("the first 10 characters as numbers:", data[:10])

# %%
# One-hot coding: a character becomes a list of V numbers, all 0 except a 1 at its
# own position. This is how we hand a letter to a network that only reads numbers.
one_hot_t = np.zeros(V)
one_hot_t[index_of["t"]] = 1
print("one-hot code of 't':", one_hot_t.astype(int))

# Sizes and starting weights. H is the size of the memory (hidden state).
H, T, lr = 64, 25, 0.1           # memory size, steps per window, learning rate
rng = np.random.default_rng(0)   # a random number generator with a fixed seed
W_xh = rng.normal(0, 0.01, (H, V))   # input -> memory
W_hh = rng.normal(0, 0.01, (H, H))   # old memory -> new memory
W_hy = rng.normal(0, 0.01, (V, H))   # memory -> scores for the next character
b_h = np.zeros(H)
b_y = np.zeros(V)


# %%
# Turn a list of scores into probabilities that add up to 1 (softmax).
def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()


# Forward pass over one window of text, then BPTT backwards through it.
# inputs and targets are lists of character numbers; the target at each step is
# the character that comes NEXT. h_prev is the memory carried in from before.
def forward_backward(inputs, targets, h_prev):
    xs, hs, ps = {}, {-1: h_prev}, {}
    loss = 0.0
    # Forward through time: read one character at a time.
    for t in range(len(inputs)):
        xs[t] = np.zeros(V)
        xs[t][inputs[t]] = 1                                       # one-hot input
        hs[t] = np.tanh(W_xh @ xs[t] + W_hh @ hs[t - 1] + b_h)     # new memory
        ps[t] = softmax(W_hy @ hs[t] + b_y)                        # probabilities of the next character
        loss -= np.log(ps[t][targets[t]])                          # cost: -log(probability of the right one)
    # Backward through time: start at the last step and walk back to the first.
    dW_xh, dW_hh, dW_hy = np.zeros_like(W_xh), np.zeros_like(W_hh), np.zeros_like(W_hy)
    db_h, db_y = np.zeros_like(b_h), np.zeros_like(b_y)
    dh_next = np.zeros(H)               # gradient arriving from the later step
    for t in reversed(range(len(inputs))):
        dy = ps[t].copy()
        dy[targets[t]] -= 1             # gradient of the loss at the scores
        dW_hy += np.outer(dy, hs[t])
        db_y += dy
        dh = W_hy.T @ dy + dh_next      # memory affects this output AND the later steps
        d_raw = (1 - hs[t] ** 2) * dh   # through the tanh
        db_h += d_raw
        dW_xh += np.outer(d_raw, xs[t])
        dW_hh += np.outer(d_raw, hs[t - 1])
        dh_next = W_hh.T @ d_raw        # hand the gradient to the step before
    grads = [dW_xh, dW_hh, dW_hy, db_h, db_y]
    for g in grads:
        np.clip(g, -5, 5, out=g)        # gradient clipping: cap huge gradients
    return loss / len(inputs), grads, hs[len(inputs) - 1]


# Write new text: start from one character, repeatedly pick the next one at random
# according to the predicted probabilities, and feed it back in.
def sample(first, n, temperature=1.0):
    h = np.zeros(H)
    x = np.zeros(V)
    x[index_of[first]] = 1
    out = first
    for _ in range(n):
        h = np.tanh(W_xh @ x + W_hh @ h + b_h)
        p = softmax((W_hy @ h + b_y) / temperature)    # low temperature = play safe
        i = rng.choice(V, p=p)
        x = np.zeros(V)
        x[i] = 1
        out += chars[i]
    return out


# %%
# Before training: what does the network predict? With tiny random weights every
# character gets about the same probability, 1/19.
p0 = softmax(W_hy @ np.tanh(W_xh @ one_hot_t + b_h) + b_y)
print(f"before training: largest probability {p0.max():.3f}, smallest {p0.min():.3f}  (equal guessing would be 1/{V} = {1 / V:.3f})")

# %%
# Training. Walk through the text in windows of T characters. AdaGrad gives each
# weight its own step size: weights with big past gradients take smaller steps.
params = [W_xh, W_hh, W_hy, b_h, b_y]
memory = [np.zeros_like(p) for p in params]
h = np.zeros(H)
pos = 0
for step in range(1, 3001):
    if pos + T + 1 >= len(data):
        pos, h = 0, np.zeros(H)               # reached the end of the text: start over
    loss, grads, h = forward_backward(data[pos:pos + T], data[pos + 1:pos + T + 1], h)
    for p, g, m in zip(params, grads, memory):
        m += g * g
        p -= lr * g / np.sqrt(m + 1e-8)       # the weight update
    pos += T
    if step in (1, 300, 1000, 3000):
        print(f"\nstep {step}, loss per character {loss:.3f}")
        print("  sample:", repr(sample("t", 70, temperature=0.7)))

# %%
# Chance level: guessing uniformly among V characters costs ln(V) per character.
print(f"\nchance level: ln({V}) = {np.log(V):.2f} nats per character")

# %%
# The same trained network at three temperatures.
for temperature in (0.2, 1.0, 2.0):
    print(f"temperature {temperature}: {sample('t', 60, temperature)!r}")

# %%
# Try: set H to 8 (a much smaller memory) and re-run from the top. What happens to
# the loss and the samples? Then set the temperature to 3.0 above.
