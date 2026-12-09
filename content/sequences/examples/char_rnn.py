# A character-level RNN language model in NumPy
# The network reads text one character at a time, keeps a hidden state h as
# its memory, and predicts the next character. Training uses backpropagation
# through time (BPTT): unroll the network over a sequence and apply the chain
# rule backwards through every step. Then let it write.

# %%
import numpy as np

text = (
    "the agent sees the world. the agent acts in the world. "
    "the world changes and the agent sees it again. "
    "a good agent learns from what it sees and acts a little better each time. "
) * 4
chars = sorted(set(text))
V = len(chars)
idx = {c: i for i, c in enumerate(chars)}
data = np.array([idx[c] for c in text])
print(f"{len(text)} characters, vocabulary of {V}: {''.join(chars)!r}")

H, T, lr = 64, 25, 0.1                        # hidden size, unroll length, learning rate
rng = np.random.default_rng(0)
Wxh = rng.normal(0, 0.01, (H, V))
Whh = rng.normal(0, 0.01, (H, H))
Why = rng.normal(0, 0.01, (V, H))
bh, by = np.zeros(H), np.zeros(V)


# %%
def forward_backward(inputs, targets, h_prev):
    xs, hs, ps = {}, {-1: h_prev}, {}
    loss = 0.0
    for t, (i, j) in enumerate(zip(inputs, targets)):          # forward through time
        xs[t] = np.zeros(V); xs[t][i] = 1                      # one-hot input
        hs[t] = np.tanh(Wxh @ xs[t] + Whh @ hs[t - 1] + bh)    # new memory
        logits = Why @ hs[t] + by
        ps[t] = np.exp(logits - logits.max()); ps[t] /= ps[t].sum()
        loss -= np.log(ps[t][j])
    grads = [np.zeros_like(a) for a in (Wxh, Whh, Why, bh, by)]
    dWxh, dWhh, dWhy, dbh, dby = grads
    dh_next = np.zeros(H)
    for t in reversed(range(len(inputs))):                    # backward through time
        dy = ps[t].copy(); dy[targets[t]] -= 1
        dWhy += np.outer(dy, hs[t]); dby += dy
        dh = Why.T @ dy + dh_next
        draw = (1 - hs[t] ** 2) * dh
        dbh += draw; dWxh += np.outer(draw, xs[t]); dWhh += np.outer(draw, hs[t - 1])
        dh_next = Whh.T @ draw
    for g in grads:
        np.clip(g, -5, 5, out=g)                               # gradient clipping
    return loss / len(inputs), grads, hs[len(inputs) - 1]


def sample(h, first, n, temperature=1.0):
    x = np.zeros(V); x[idx[first]] = 1
    out = first
    for _ in range(n):
        h = np.tanh(Wxh @ x + Whh @ h + bh)
        logits = (Why @ h + by) / temperature
        p = np.exp(logits - logits.max()); p /= p.sum()
        i = rng.choice(V, p=p)
        x = np.zeros(V); x[i] = 1
        out += chars[i]
    return out


# %%
params = [Wxh, Whh, Why, bh, by]
memory = [np.zeros_like(p) for p in params]                    # AdaGrad (Chapter 20)
h = np.zeros(H)
pos = 0
for step in range(1, 3001):
    if pos + T + 1 >= len(data):
        pos, h = 0, np.zeros(H)
    loss, grads, h = forward_backward(data[pos:pos + T], data[pos + 1:pos + T + 1], h)
    for p, g, m in zip(params, grads, memory):
        m += g * g
        p -= lr * g / np.sqrt(m + 1e-8)
    pos += T
    if step in (1, 300, 1000, 3000):
        print(f"\nstep {step}, loss per character {loss:.3f}")
        print("  sample:", repr(sample(np.zeros(H), "t", 70, temperature=0.7)))

# %%
print(f"\nchance level: ln({V}) = {np.log(V):.2f} nats per character")

# %%
# Early samples are random letters; then words appear; then phrases from the
# training text. The hidden state is the network's only memory: information
# about the start of a long sentence must survive many tanh steps to be used
# at the end, and gradients flowing back through them shrink. LSTMs (next
# example) were designed to fix exactly that.
