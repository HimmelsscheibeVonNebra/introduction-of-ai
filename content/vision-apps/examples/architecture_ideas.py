# Two ideas behind famous CNNs: small filters (VGG) and skip connections (ResNet)
# Part 1 counts weights: two stacked 3x3 filters see as much as one 5x5 filter
# but use fewer weights. Part 2 measures how far a gradient can travel back through
# a deep stack of layers with and without a skip connection (x + F(x)).

# %%
import numpy as np
import torch
from torch import nn

# Part 1: weights of one 5x5 convolution layer vs two 3x3 layers, with C channels in and out.
# One filter has k * k * C weights, and there are C filters. We ignore the biases.
C = 32
one_5x5 = 5 * 5 * C * C
two_3x3 = 2 * (3 * 3 * C * C)
print(f"one 5x5 layer : {one_5x5:,} weights")
print(f"two 3x3 layers: {two_3x3:,} weights  ({two_3x3 / one_5x5:.0%} of the 5x5 layer)")

# Check the count with PyTorch itself.
layer_5x5 = nn.Conv2d(C, C, kernel_size=5, bias=False)
layers_3x3 = nn.Sequential(nn.Conv2d(C, C, kernel_size=3, bias=False), nn.Conv2d(C, C, kernel_size=3, bias=False))
print("PyTorch says:", sum(p.numel() for p in layer_5x5.parameters()), "and",
      sum(p.numel() for p in layers_3x3.parameters()))

# %%
# How much of the picture does ONE output pixel of each version "see"? Feed a 9x9
# picture, take the output pixel in the middle, and count the input pixels it depends on
# (the ones with a non-zero gradient).
def pixels_seen(model, channels):
    x = torch.randn(1, channels, 9, 9, requires_grad=True)
    out = model(x)
    middle = out.shape[-1] // 2
    out[0, 0, middle, middle].backward()
    return int((x.grad[0].abs().sum(dim=0) > 0).sum())


print("input pixels seen by one output pixel:")
print("  one 5x5 layer :", pixels_seen(nn.Conv2d(1, 1, 5), 1))
print("  two 3x3 layers:", pixels_seen(nn.Sequential(nn.Conv2d(1, 1, 3), nn.Conv2d(1, 1, 3)), 1))
print("  (both see a 5 x 5 = 25 pixel square)")


# %%
# Part 2: a deep stack of 16-number layers, plain and with skip connections.
# plain layer:    x -> tanh(W x)
# residual layer: x -> x + tanh(W x)    (the layer's input is ADDED to its output)
class Stack(nn.Module):
    def __init__(self, depth, residual):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(depth)])
        self.residual = residual

    def forward(self, x):
        for layer in self.layers:
            if self.residual:
                x = x + torch.tanh(layer(x))
            else:
                x = torch.tanh(layer(x))
        return x


# How strongly does the output react to a change of the input? Average over 20 random networks.
def gradient_size(depth, residual, trials=20):
    sizes = []
    for seed in range(trials):
        torch.manual_seed(seed)
        net = Stack(depth, residual)
        x = torch.randn(1, 16, requires_grad=True)
        net(x).sum().backward()
        sizes.append(x.grad.abs().mean().item())
    return float(np.mean(sizes))


print("size of d(output)/d(input), averaged over 20 random networks")
print(f"{'layers':>7} {'plain':>10} {'with skip':>10}")
for depth in [2, 10, 30, 60]:
    print(f"{depth:>7} {gradient_size(depth, False):10.1e} {gradient_size(depth, True):10.1e}")

# %%
# Reading the table: without skips the gradient shrinks layer by layer (the same
# vanishing gradient as in an RNN). With x + F(x), the gradient has a direct path
# of "plus 1" back to the input, so it does not vanish; it even grows a little, which
# real ResNets control with normalisation layers.
# Try: change `x + torch.tanh(layer(x))` to `x + 0.1 * torch.tanh(layer(x))` (a weaker
# branch). How does the number for 60 layers change? Then try the width 64 instead of 16.
