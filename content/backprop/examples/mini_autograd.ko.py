# 작은 자동 미분 프레임워크 (define-by-run)
# 『밑바닥부터 시작하는 딥러닝 3』(DeZero)과 PyTorch의 핵심 아이디어입니다.
# Variable에 대한 모든 연산은 코드가 실행되는 동안 그래프에 자신을 기록하고,
# backward()는 그 그래프를 거꾸로 따라가며 연쇄 법칙을 적용합니다.
# 약 100줄입니다. 그다음 이것으로 직선을 맞추고, 선택 사항으로
# 뉴턴 방법에 쓸 이계도함수를 구해 봅니다.

# %%
import numpy as np


# Variable은 숫자(또는 배열), 그 기울기, 그리고 그것을 만든 Function을 가집니다.
class Variable:
    def __init__(self, data, creator=None):
        self.data = np.asarray(data, dtype=float)
        self.grad = None
        self.creator = creator               # 이 값을 만든 Function
        self.generation = 0 if creator is None else creator.generation + 1

    def backward(self, create_graph=False):
        if self.grad is None:
            self.grad = Variable(np.ones_like(self.data))   # dL/dL = 1
        funcs, seen = [self.creator], {id(self.creator)}
        while funcs:
            funcs.sort(key=lambda f: f.generation)      # 가장 나중에 만들어진 함수부터 처리합니다
            f = funcs.pop()
            gys = [o.grad for o in f.outputs]
            gxs = f.backward(*gys) if create_graph else _no_graph(f.backward, *gys)
            for x, gx in zip(f.inputs, gxs):
                # 두 번 쓰인 Variable은 두 기울기의 합을 받습니다
                x.grad = gx if x.grad is None else x.grad + gx
                if x.creator is not None and id(x.creator) not in seen:
                    seen.add(id(x.creator))
                    funcs.append(x.creator)

    # +나 * 같은 연산자는 Function을 불러서 그래프를 만듭니다
    def __add__(self, o): return add(self, o)
    def __radd__(self, o): return add(self, o)
    def __mul__(self, o): return mul(self, o)
    def __rmul__(self, o): return mul(self, o)
    def __sub__(self, o): return add(self, mul(o, -1.0))
    def __neg__(self): return mul(self, -1.0)
    def __pow__(self, c): return power(self, c)
    def __repr__(self): return f"Variable({self.data})"


# 스위치: 꺼져 있는 동안에는 연산을 계산하지만 기록하지는 않습니다.
GRAPH = {"enabled": True}


def _no_graph(fn, *args):
    GRAPH["enabled"] = False
    try:
        return fn(*args)
    finally:
        GRAPH["enabled"] = True


def as_var(x):
    return x if isinstance(x, Variable) else Variable(x)


# Function은 결과를 계산하고(forward) 입력과 출력을 기억합니다.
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


# 브로드캐스팅 되돌리기: 기울기를 합쳐서 그것이 속한 입력의 모양으로 되돌립니다.
def _sum_to(g, shape):
    while g.data.ndim > len(shape):
        g = sum_(g, axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.data.shape[i] != 1:
            g = sum_(g, axis=i, keepdims=True)
    return g


# 각 Function은 자기의 국소 도함수만 압니다.
class Add(Function):
    def forward(self, a, b): return a + b
    def backward(self, gy):                      # 덧셈: 기울기를 두 입력에 복사합니다
        a, b = self.inputs
        return _sum_to(gy, a.data.shape), _sum_to(gy, b.data.shape)


class Mul(Function):
    def forward(self, a, b): return a * b
    def backward(self, gy):                      # 곱셈: 반대쪽 입력을 곱합니다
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
    def backward(self, gy):                      # 더해진 원소는 모두 같은 기울기를 받습니다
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


# 짧은 이름: Add()(a, b) 대신 add(a, b)라고 쓸 수 있게 합니다
def add(a, b): return Add()(a, b)
def mul(a, b): return Mul()(a, b)
def power(x, c): return Power(c)(x)
def sum_(x, axis=None, keepdims=False): return Sum(axis, keepdims)(x)
def matmul(a, b): return MatMul()(a, b)
def transpose(x): return Transpose()(x)


# %%
# 1. 손으로 구한 도함수와 비교합니다: x = 2에서 f(x) = x^3 + 2x.
x = Variable(2.0)
y = x ** 3 + 2 * x
y.backward()
print(f"f(2) = {y.data}, f'(2) from autograd = {x.grad.data}, by hand 3*2^2 + 2 = {3 * 4 + 2}")

# 그래프는 코드를 실행하면서 만들어지므로 평범한 Python 반복문도 됩니다.
x = Variable(3.0)
y = x
for _ in range(3):
    y = y * x                         # 반복문이 끝나면 y = x^4
y.backward()
print(f"loop-built x^4 at 3: grad {x.grad.data}  (4*3^3 = {4 * 27})")

# %%
# 2. 경사하강법으로 y = Wx + b를 맞춥니다. 모든 기울기는 프레임워크가 구해 줍니다.
rng = np.random.default_rng(0)
X = rng.random((100, 1))
Y = 5 + 2 * X + 0.1 * rng.normal(size=(100, 1))
W, b = Variable(np.zeros((1, 1))), Variable(np.zeros(1))
for step in range(500):
    pred = matmul(Variable(X), W) + b
    loss = sum_((pred - Variable(Y)) ** 2) * (1 / len(X))
    W.grad = b.grad = None            # 이전 걸음의 기울기를 지웁니다
    loss.backward()
    W.data -= 0.1 * W.grad.data
    b.data -= 0.1 * b.grad.data
print(f"\nfitted y = {b.data[0]:.3f} + {W.data[0, 0]:.3f} x   (true: 5 + 2 x), final loss {float(loss.data):.4f}")

# %%
# 3. 선택 사항: 이계도함수. backward(create_graph=True)는 역전파 자체를
# 기록하므로 다시 미분할 수 있습니다. 뉴턴 방법은
# f''를 써서 f(x) = x^4 - 2x^2의 최솟값으로 곧장 뛰어갑니다.
x = Variable(2.0)
for i in range(6):
    y = x ** 4 - 2 * x ** 2
    x.grad = None
    y.backward(create_graph=True)
    gx = x.grad                       # f'(x), 그 자체가 그래프를 가진 Variable입니다
    x.grad = None
    gx.backward()
    gx2 = x.grad                      # f''(x)
    print(f"Newton step {i}: x = {float(x.data):.6f}   f'(x) = {float(gx.data):9.5f}   f''(x) = {float(gx2.data):8.4f}")
    x = Variable(x.data - gx.data / gx2.data)
print("minimum at x = 1 (where f'(x) = 4x^3 - 4x = 0 and f''(1) = 8 > 0)")

# %%
# 해 보기: Exp 함수(forward는 np.exp, backward는 gy * exp(x))를 추가하고
# x = 0에서 d/dx e^(2x)를 손으로 구한 답 2와 비교해 보세요.
