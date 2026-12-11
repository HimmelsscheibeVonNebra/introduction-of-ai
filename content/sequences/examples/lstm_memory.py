# RNN vs LSTM: gates, an additive memory, and how far the gradient can reach
# Part 1 computes one LSTM step by hand and checks it against PyTorch. Part 2
# shows how a forget gate near 1 keeps a number safe for many steps. Part 3
# measures the vanishing gradient directly: how much does the LAST output change
# when we nudge the FIRST input, in a plain RNN and in an LSTM?

# %%
import numpy as np
import torch
from torch import nn


# The sigmoid squashes any number into the range 0 to 1. We use it as a "gate":
# 0 means closed (let nothing through), 1 means open (let everything through).
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# %%
# Part 1: ONE LSTM step by hand. PyTorch's LSTMCell with 1 input and 2 memory
# numbers holds its weights in four blocks of 2 rows, in the order
# input gate (i), forget gate (f), new idea (g), output gate (o).
torch.manual_seed(0)
cell = nn.LSTMCell(1, 2)
W_x = cell.weight_ih.detach().numpy()       # input -> the 4 blocks, shape (8, 1)
W_h = cell.weight_hh.detach().numpy()       # old hidden state -> the 4 blocks, shape (8, 2)
bias = (cell.bias_ih + cell.bias_hh).detach().numpy()

x = np.array([1.0])                         # the input
h_old = np.array([0.5, -0.5])               # the old hidden state
c_old = np.array([1.0, 2.0])                # the old cell state (the long-term memory)

raw = W_x @ x + W_h @ h_old + bias          # 8 numbers: 4 blocks of 2
i_gate = sigmoid(raw[0:2])                  # how much NEW information to write
f_gate = sigmoid(raw[2:4])                  # how much OLD memory to keep
g_new = np.tanh(raw[4:6])                   # the new information itself
o_gate = sigmoid(raw[6:8])                  # how much memory to show as output
c_new = f_gate * c_old + i_gate * g_new     # keep some old, add some new
h_new = o_gate * np.tanh(c_new)             # the output is a filtered view of the memory
print("forget gate f:", f_gate.round(3), "  input gate i:", i_gate.round(3))
print("new cell state c:", c_new.round(4))
print("new hidden state h:", h_new.round(4))

h_start = torch.tensor(h_old[None, :], dtype=torch.float32)
c_start = torch.tensor(c_old[None, :], dtype=torch.float32)
h_torch, c_torch = cell(torch.tensor([[1.0]]), (h_start, c_start))
print("PyTorch h:", h_torch.detach().numpy().round(4)[0], " c:", c_torch.detach().numpy().round(4)[0])

# %%
# Part 2: why the gates help. Suppose the forget gate is almost 1 and the input
# gate is almost 0 ("keep what you have, write nothing new"). The cell state then
# passes through time almost unchanged, because it is only multiplied by f and
# ADDED to. Compare with a plain RNN memory, which is squashed by tanh every step.
c = 1.0                  # the thing we want to remember
h_rnn = 0.9              # the same number in a plain RNN's memory
f, i = 0.99, 0.01        # forget gate almost open, input gate almost closed
for step in range(1, 51):
    c = f * c + i * 0.0                 # LSTM: keep 99%, add nothing
    h_rnn = np.tanh(0.5 * h_rnn)        # plain RNN with weight 0.5 and no input
    if step in (1, 10, 25, 50):
        print(f"after {step:2d} steps: LSTM cell {c:.3f}   plain RNN memory {h_rnn:.1e}")


# %%
# Part 3: the vanishing gradient, measured. We build an RNN or an LSTM with 32
# memory numbers. For the LSTM we start the forget-gate bias at 1, so its gate
# starts mostly open (a common trick). Nothing is trained: we only look at the
# network's structure.
def make(cell_type):
    layer = cell_type(input_size=1, hidden_size=32, batch_first=True)
    if cell_type is nn.LSTM:
        for name, p in layer.named_parameters():
            if "bias_hh" in name:
                with torch.no_grad():
                    p[32:64].fill_(1.0)         # the forget-gate block of the bias
    return layer


# How big is d(last output) / d(first input)? Average over 20 random networks.
def gradient_to_first_input(cell_type, length, trials=20):
    sizes = []
    for seed in range(trials):
        torch.manual_seed(seed)
        layer = make(cell_type)
        x = torch.randn(1, length, 1, requires_grad=True)
        out, _ = layer(x)
        out[0, -1].sum().backward()                     # gradients flow back to the inputs
        sizes.append(x.grad[0, 0, 0].abs().item())      # the gradient at the FIRST input
    return float(np.mean(sizes))


print("size of d(last output)/d(first input), averaged over 20 random networks")
print(f"{'length':>7} {'RNN':>10} {'LSTM':>10}")
for length in [5, 10, 20, 50, 100]:
    rnn_size = gradient_to_first_input(nn.RNN, length)
    lstm_size = gradient_to_first_input(nn.LSTM, length)
    print(f"{length:>7} {rnn_size:10.1e} {lstm_size:10.1e}")

# %%
# Reading the table: after 50 steps the RNN's signal is about a million times
# weaker than the LSTM's. Neither is large, which is why even LSTMs struggle with
# very long contexts, and why attention connects every position directly.
# Try: remove the forget-gate line (the p[32:64].fill_(1.0) line) and run again.
# How do the LSTM numbers at lengths 50 and 100 change?
