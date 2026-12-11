# 같은 지형에서 SGD, 모멘텀, AdaGrad, Adam 비교하기
# f(x, y) = x^2 / 20 + y^2은 길고 좁은 골짜기입니다. 가로지르는 방향(y)은 가파르고
# 따라가는 방향(x)은 거의 평평합니다. 평범한 SGD는 골짜기를 가로질러 지그재그로 가고, 다른 옵티마이저는
# 바로 그 문제를 고치려고 만들어졌습니다. 출발점과 걸음 수는 같게 하고, 옵티마이저마다
# 손으로 고른 학습률을 씁니다. 그다음 AdamW의 가중치 감쇠, 학습률
# 스케줄, 그리고 16비트 숫자에서 아주 작은 갱신이 사라질 수 있는 이유를 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np


# 지형: f는 점 p = (x, y)의 높이이고, 우리가 찾는 가장 낮은 곳은 (0, 0)입니다
def f(p):
    x, y = p
    return x ** 2 / 20 + y ** 2


# f의 기울기: f가 x 방향과 y 방향으로 얼마나 가파르게 올라가는지
def grad(p):
    x, y = p
    return np.array([x / 10.0, 2.0 * y])


# %%
# SGD 세 걸음을 손으로: 새 점 = 점 - 학습률 * 기울기
p = np.array([-7.0, 2.0])
lr = 0.95
for step in range(1, 4):
    g = grad(p)
    p = p - lr * g
    print(f"step {step}: gradient ({g[0]:.3f}, {g[1]:.3f})  ->  point ({p[0]:.3f}, {p[1]:.3f})   f = {f(p):.3f}")

# %%
# 옵티마이저 네 개. 각각 기울기 g를 자기만의 방식으로 한 걸음으로 바꿉니다.
class SGD:
    def __init__(self, lr):
        self.lr = lr

    def step(self, p, g):
        return p - self.lr * g


class Momentum:
    def __init__(self, lr, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, 0

    def step(self, p, g):
        self.v = self.beta * self.v - self.lr * g      # 속도가 과거의 기울기를 기억합니다
        return p + self.v


class AdaGrad:
    def __init__(self, lr):
        self.lr, self.h = lr, 0

    def step(self, p, g):
        self.h = self.h + g * g                        # 좌표마다 제곱을 계속 더한 합
        return p - self.lr * g / (np.sqrt(self.h) + 1e-7)


class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.m, self.v, self.t = lr, b1, b2, 0, 0, 0

    def step(self, p, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g        # 모멘텀
        self.v = self.b2 * self.v + (1 - self.b2) * g * g    # 최근 기울기의 크기
        m_hat = self.m / (1 - self.b1 ** self.t)             # 처음 몇 걸음의 값이 0 쪽으로 치우친 것을
        v_hat = self.v / (1 - self.b2 ** self.t)             # 바로잡는 편향 보정
        return p - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


# 옵티마이저마다 같은 출발점에서 30걸음을 가고 경로를 기록합니다
optimizers = {"SGD": SGD(0.95), "Momentum": Momentum(0.1), "AdaGrad": AdaGrad(1.5), "Adam": Adam(0.3)}
paths = {}
for name, opt in optimizers.items():
    p = np.array([-7.0, 2.0])
    path = [p]
    for _ in range(30):
        p = opt.step(p, grad(p))
        path.append(p)
    paths[name] = np.array(path)
    final = paths[name][-1]
    print(f"{name:9} after 30 steps: ({final[0]:6.3f}, {final[1]:6.3f})   f = {f(final):.4f}")

# %%
# 골짜기의 등고선 위에 네 경로를 그립니다. +는 최솟값의 자리입니다.
xs, ys = np.meshgrid(np.linspace(-8, 8, 200), np.linspace(-3, 3, 200))
fig, axes = plt.subplots(2, 2, figsize=(9, 5.4))
for ax, (name, path) in zip(axes.ravel(), paths.items()):
    ax.contour(xs, ys, xs ** 2 / 20 + ys ** 2, levels=15, cmap="viridis", linewidths=0.6)
    ax.plot(path[:, 0], path[:, 1], "o-", color="#d9480f", markersize=3)
    ax.plot(0, 0, "+", color="black", markersize=12)
    ax.set_title(name)
fig.tight_layout()
fig.savefig("optimizers.png", dpi=100)  # script-only

# %%
# AdamW = Adam + 가중치에 직접 적용하는 가중치 감쇠: 모든 가중치를 조금(여기서는 5%)
# 줄인 다음 평소처럼 Adam 한 걸음을 갑니다. 기울기가 0일 때 시험해 보면,
# Adam은 가중치를 그대로 두지만 AdamW는 여전히 0 쪽으로 끌어당깁니다.
w_adam = np.array([1.0])
w_adamw = np.array([1.0])
adam, adamw = Adam(0.1), Adam(0.1)
no_gradient = np.array([0.0])
for step in range(1, 6):
    w_adam = adam.step(w_adam, no_gradient)
    w_adamw = adamw.step(w_adamw * (1 - 0.1 * 0.5), no_gradient)    # (1 - 학습률 * 감쇠)만큼 줄입니다
    print(f"step {step}: Adam weight {w_adam[0]:.4f}   AdamW weight {w_adamw[0]:.4f}")

# %%
# 학습률 스케줄: 100걸음 동안 워밍업한 다음, 코사인 곡선을 따라 0까지 내립니다.
def schedule(step, total=1000, warmup=100, peak=0.001):
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * 0.5 * (1 + np.cos(np.pi * progress))


for s in [0, 50, 100, 325, 550, 775, 1000]:
    print(f"step {s:4}: learning rate {schedule(s):.6f}")

# %%
# 혼합 정밀도가 가중치의 32비트 복사본을 따로 두는 이유: 16비트 숫자에서는
# 아주 작은 갱신이 반올림으로 완전히 사라질 수 있습니다.
update = 0.0001
print("float32: 1.0 + 0.0001 =", np.float32(1.0) + np.float32(update))
print("float16: 1.0 + 0.0001 =", np.float16(1.0) + np.float16(update))
print("float16 can only step from 1.0 to", np.nextafter(np.float16(1.0), np.float16(2.0)))

# %%
# 해 보기: SGD의 학습률을 0.95에서 1.05로 올려 보세요. 무슨 일이 일어나고, 왜 그럴까요?
# (기울기가 2y인 y 방향을 보세요.)
# 해 보기: Adam에게 30걸음 대신 100걸음을 주세요. 어디에서 끝나나요?
