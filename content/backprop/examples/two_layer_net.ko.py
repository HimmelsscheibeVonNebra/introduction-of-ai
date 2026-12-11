# 처음부터 만드는 2층 신경망, 계층으로 쌓기
# 『밑바닥부터 시작하는 딥러닝』의 방식으로, 계층마다 forward()와 backward() 메서드를 가진
# 작은 클래스입니다. Affine -> ReLU -> Affine ->
# SoftmaxWithLoss를 쌓으면 역전파는 backward()를 거꾸로 부르는 것일 뿐입니다.
# scikit-learn의 8x8 손글씨 숫자(그림 1,797개)로 학습합니다.

# %%
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# Affine 계층: x @ W + b. backward()에 필요하므로 입력 x를 기억해 둡니다.
class Affine:
    def __init__(self, W, b):
        self.W, self.b = W, b

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout          # 가중치의 기울기
        self.db = dout.sum(axis=0)         # 편향의 기울기
        return dout @ self.W.T             # 아래 계층으로 넘기는 기울기


# ReLU 계층: 양수는 통과시키고 나머지는 0으로 만듭니다.
class ReLU:
    def forward(self, x):
        self.mask = x <= 0                 # 꺼진 입력이 어느 것인지 기억합니다
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout = dout.copy()
        dout[self.mask] = 0                # 꺼진 단위로는 기울기가 흐르지 않습니다
        return dout


# softmax와 교차 엔트로피 손실을 한데 묶습니다. 역전파가 아주 단순하기 때문입니다.
class SoftmaxWithLoss:
    def forward(self, x, t):
        x = x - x.max(axis=1, keepdims=True)            # 수치 안정성
        self.y = np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)
        self.t = t
        return float(-np.mean(np.log(self.y[np.arange(len(t)), t] + 1e-12)))

    def backward(self):
        dx = self.y.copy()
        dx[np.arange(len(self.t)), self.t] -= 1           # 확률에서 정답(원-핫)을 뺍니다
        return dx / len(self.t)


# 신경망은 계층의 목록입니다: Affine -> ReLU -> Affine, 그다음 손실 계층.
# predict()는 계층을 앞으로 실행하고, gradient()는 뒤로 실행합니다.
class TwoLayerNet:
    def __init__(self, n_in, n_hidden, n_out, rng):
        self.layers = [
            Affine(rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)), np.zeros(n_hidden)),
            ReLU(),
            Affine(rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)), np.zeros(n_out)),
        ]
        self.last = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        return self.last.forward(self.predict(x), t)

    def gradient(self, x, t):
        self.loss(x, t)
        dout = self.last.backward()
        for layer in reversed(self.layers):            # 역전파 = 거꾸로 부르기
            dout = layer.backward(dout)

    def accuracy(self, x, t):
        return float(np.mean(self.predict(x).argmax(axis=1) == t))


# %%
# 데이터: 그림의 70%는 학습에 쓰고, 30%는 테스트용으로 따로 둡니다
digits = load_digits()
X = digits.data / 16.0                                 # 픽셀을 0~1로 맞춤
X_train, X_test, y_train, y_test = train_test_split(X, digits.target, test_size=0.3,
                                                    random_state=0, stratify=digits.target)
rng = np.random.default_rng(0)
net = TwoLayerNet(64, 50, 10, rng)
affines = [layer for layer in net.layers if isinstance(layer, Affine)]

# %%
# 학습 전에 그림 한 장으로: 손실과 그 기울기는 어떤 모습일까요?
first_loss = net.loss(X_train[:1], y_train[:1])
print("true digit:", y_train[0])
print("probabilities:", net.last.y[0].round(2))
print(f"loss = -log(probability of the true digit) = {first_loss:.3f}")
print("gradient for the 10 scores:", net.last.backward()[0].round(2))

# %%
# 그림 32개짜리 미니배치와 평범한 SGD(학습률 0.1)로 학습합니다
print(f"before training: test accuracy {net.accuracy(X_test, y_test):.3f} (chance = 0.100)")
batch, lr = 32, 0.1
for epoch in range(1, 31):
    order = rng.permutation(len(X_train))              # 에폭마다 그림 순서를 섞습니다
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        net.gradient(X_train[idx], y_train[idx])
        for a in affines:                              # 평범한 SGD 갱신
            a.W -= lr * a.dW
            a.b -= lr * a.db
    if epoch in (1, 5, 10, 20, 30):
        print(f"epoch {epoch:2}  loss {net.loss(X_train, y_train):.3f}  "
              f"train acc {net.accuracy(X_train, y_train):.3f}  test acc {net.accuracy(X_test, y_test):.3f}")

# %%
# 아직 틀리는 테스트 그림은 어떤 것일까요?
pred = net.predict(X_test).argmax(axis=1)
wrong = np.flatnonzero(pred != y_test)
print(f"{len(wrong)} of {len(y_test)} test digits misclassified; first few (true -> predicted):",
      [(int(y_test[i]), int(pred[i])) for i in wrong[:6]])

# %%
# 해 보기: 은닉 단위를 10개, 50개, 200개로 해 보세요. 테스트 정확도가 어떻게 바뀌나요?
# 해 보기: 학습률을 0.1 대신 1.0이나 0.01로 해 보세요.
