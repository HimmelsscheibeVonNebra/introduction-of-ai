# A tiny automatic-differentiation framework (define-by-run)
# The core idea of "Deep Learning from Scratch 3" (DeZero) and of PyTorch:
# every operation on a Variable records itself in a graph while the code runs,
# and backward() walks that graph in reverse, applying the chain rule.
# About 100 lines. Then we use it to fit a straight line, and, as an optional
# extra, to take a second derivative for Newton's method.

# %%
import numpy as np


# A Variable holds a number (or array), its gradient, and the Function that made it.
class Variable:
    def __init__(self, data, creator=None):
        self.data = np.asarray(data, dtype=float)
        self.grad = None
        self.creator = creator               # the Function that produced this value
        self.generation = 0 if creator is None else creator.generation + 1

    def backward(self, create_graph=False):
        if self.grad is None:
            self.grad = Variable(np.ones_like(self.data))   # dL/dL = 1
        funcs, seen = [self.creator], {id(self.creator)}
        while funcs:
            funcs.sort(key=lambda f: f.generation)      # newest functions are handled first
            f = funcs.pop()
            gys = [o.grad for o in f.outputs]
            gxs = f.backward(*gys) if create_graph else _no_graph(f.backward, *gys)
            for x, gx in zip(f.inputs, gxs):
                # a Variable used twice receives the SUM of both gradients
                x.grad = gx if x.grad is None else x.grad + gx
                if x.creator is not None and id(x.creator) not in seen:
                    seen.add(id(x.creator))
                    funcs.append(x.creator)

    # Operators such as + and * build the graph by calling Functions
    def __add__(self, o): return add(self, o)
    def __radd__(self, o): return add(self, o)
    def __mul__(self, o): return mul(self, o)
    def __rmul__(self, o): return mul(self, o)
    def __sub__(self, o): return add(self, mul(o, -1.0))
    def __neg__(self): return mul(self, -1.0)
    def __pow__(self, c): return power(self, c)
    def __repr__(self): return f"Variable({self.data})"


# A switch: while it is off, operations are computed but not recorded.
GRAPH = {"enabled": True}


def _no_graph(fn, *args):
    GRAPH["enabled"] = False
    try:
        return fn(*args)
    finally:
        GRAPH["enabled"] = True


def as_var(x):
    return x if isinstance(x, Variable) else Variable(x)


# A Function computes its result (forward) and remembers its inputs and output.
class Function:
    def __call__(self, *inputs):
        inputs = [as_var(x) for x in inputs]
        out = Variable(self.forward(*[x.data for x in inputs]))
        if GRAPH["enabled"]:
            self.inputs, self.outputs = inputs, [out]
            self.generation = max(x.generation for x in inputs)
            out.creator = self
            out.generation = self.generation + 1
        return out


# Undo broadcasting: sum a gradient back to the shape of the input it belongs to.
def _sum_to(g, shape):
    while g.data.ndim > len(shape):
        g = sum_(g, axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.data.shape[i] != 1:
            g = sum_(g, axis=i, keepdims=True)
    return g


# Each Function knows only its own local derivative.
class Add(Function):
    def forward(self, a, b): return a + b
    def backward(self, gy):                      # plus: copy the gradient to both inputs
        a, b = self.inputs
        return _sum_to(gy, a.data.shape), _sum_to(gy, b.data.shape)


class Mul(Function):
    def forward(self, a, b): return a * b
    def backward(self, gy):                      # times: multiply by the OTHER input
        a, b = self.inputs
        return _sum_to(gy * b, a.data.shape), _sum_to(gy * a, b.data.shape)


class Power(Function):
    def __init__(self, c): self.c = c
    def forward(self, x): return x ** self.c
    def backward(self, gy):                      # d(x^c)/dx = c * x^(c-1)
        (x,) = self.inputs
        return (gy * self.c * x ** (self.c - 1),)


class Sum(Function):
    def __init__(self, axis=None, keepdims=False): self.axis, self.keepdims = axis, keepdims
    def forward(self, x): return x.sum(axis=self.axis, keepdims=self.keepdims)
    def backward(self, gy):                      # every summed element gets the same gradient
        (x,) = self.inputs
        g = gy.data if self.keepdims or self.axis is None else np.expand_dims(gy.data, self.axis)
        return (Variable(np.broadcast_to(g, x.data.shape).copy()),)


class MatMul(Function):
    def forward(self, a, b): return a @ b
    def backward(self, gy):
        a, b = self.inputs
        return matmul(gy, transpose(b)), matmul(transpose(a), gy)


class Transpose(Function):
    def forward(self, x): return x.T
    def backward(self, gy): return (transpose(gy),)


# Short names, so we can write add(a, b) instead of Add()(a, b)
def add(a, b): return Add()(a, b)
def mul(a, b): return Mul()(a, b)
def power(x, c): return Power(c)(x)
def sum_(x, axis=None, keepdims=False): return Sum(axis, keepdims)(x)
def matmul(a, b): return MatMul()(a, b)
def transpose(x): return Transpose()(x)


# %%
# 1. Check against a derivative worked by hand: f(x) = x^3 + 2x at x = 2.
x = Variable(2.0)
y = x ** 3 + 2 * x
y.backward()
print(f"f(2) = {y.data}, f'(2) from autograd = {x.grad.data}, by hand 3*2^2 + 2 = {3 * 4 + 2}")

# The graph is built by RUNNING code, so an ordinary Python loop works too:
x = Variable(3.0)
y = x
for _ in range(3):
    y = y * x                         # after the loop, y = x^4
y.backward()
print(f"loop-built x^4 at 3: grad {x.grad.data}  (4*3^3 = {4 * 27})")

# %%
# 2. Fit y = Wx + b by gradient descent, with every gradient from the framework.
rng = np.random.default_rng(0)
X = rng.random((100, 1))
Y = 5 + 2 * X + 0.1 * rng.normal(size=(100, 1))
W, b = Variable(np.zeros((1, 1))), Variable(np.zeros(1))
for step in range(500):
    pred = matmul(Variable(X), W) + b
    loss = sum_((pred - Variable(Y)) ** 2) * (1 / len(X))
    W.grad = b.grad = None            # forget the gradients of the previous step
    loss.backward()
    W.data -= 0.1 * W.grad.data
    b.data -= 0.1 * b.grad.data
print(f"\nfitted y = {b.data[0]:.3f} + {W.data[0, 0]:.3f} x   (true: 5 + 2 x), final loss {float(loss.data):.4f}")

# %%
# 3. Optional extra: second derivatives. backward(create_graph=True) records the
#    backward pass itself, so we can differentiate again. Newton's method uses
#    f'' to jump to the minimum of f(x) = x^4 - 2x^2.
x = Variable(2.0)
for i in range(6):
    y = x ** 4 - 2 * x ** 2
    x.grad = None
    y.backward(create_graph=True)
    gx = x.grad                       # f'(x), itself a Variable with a graph
    x.grad = None
    gx.backward()
    gx2 = x.grad                      # f''(x)
    print(f"Newton step {i}: x = {float(x.data):.6f}   f'(x) = {float(gx.data):9.5f}   f''(x) = {float(gx2.data):8.4f}")
    x = Variable(x.data - gx.data / gx2.data)
print("minimum at x = 1 (where f'(x) = 4x^3 - 4x = 0 and f''(1) = 8 > 0)")

# %%
# Try: add an Exp function (forward np.exp, backward gy * exp(x)) and check
# d/dx e^(2x) at x = 0 against the answer by hand, 2.
