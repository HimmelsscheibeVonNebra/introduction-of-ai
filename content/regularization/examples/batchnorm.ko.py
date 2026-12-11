# 배치 정규화: 손계산과 깊은 신경망
# 배치 정규화는 층이 내놓는 숫자의 크기를 조정해서, 배치 전체로 볼 때
# 특징마다 평균 0, 퍼짐 1이 되게 합니다. 먼저 숫자 네 개로 손계산을 하고,
# 나쁜 시작 가중치를 가진 10층 신경망을 구해 내는 모습을 보고,
# 테스트할 때 예제 하나가 어떻게 정규화되는지 봅니다.

# %%
import numpy as np

# %%
# 손계산: 그림 4장짜리 배치에서 특징 하나(예: 은닉 단위 하나의 출력).
z = np.array([2.0, 4.0, 6.0, 12.0])
mean = z.mean()                                   # 배치의 평균
var = ((z - mean) ** 2).mean()                    # 분산: 평균에서 떨어진 거리의 제곱의 평균
print(f"mean = {mean},  variance = {var},  standard deviation = {np.sqrt(var):.3f}")

# 평균을 빼고 표준편차로 나눕니다(1e-5는 0으로 나누는 것을 막습니다).
z_hat = (z - mean) / np.sqrt(var + 1e-5)
print("normalized:", z_hat.round(3), "  new mean:", round(float(z_hat.mean()), 3),
      "  new variance:", round(float(z_hat.var()), 3))

# 신경망이 다른 평균과 퍼짐을 원할 수도 있으므로 숫자 두 개를 학습합니다.
# gamma(늘이기)와 beta(옮기기)입니다. gamma = 1, beta = 0으로 시작하면 아무것도 바뀌지 않습니다.
gamma, beta = 2.0, 0.5
print("after stretch and shift:", (gamma * z_hat + beta).round(3))

# %%
# 배치 전체: 특징이 3개인 그림 6장. 열(특징)마다 따로,
# 그 열의 값 6개를 써서 정규화합니다.
rng = np.random.default_rng(0)
batch = rng.normal([10.0, -3.0, 0.5], [4.0, 0.1, 50.0], size=(6, 3))
print("column means before:", batch.mean(axis=0).round(2), " column stds before:", batch.std(axis=0).round(2))
normalized = (batch - batch.mean(axis=0)) / np.sqrt(batch.var(axis=0) + 1e-5)
print("column means after: ", normalized.mean(axis=0).round(2), " column stds after: ", normalized.std(axis=0).round(2))

# %%
# 층마다 단위 100개이고 ReLU를 쓰는 10층 신경망입니다. 무작위 시작 가중치의
# 크기 네 가지를 배치 정규화 없이, 그리고 있이 시험합니다.
x0 = rng.normal(0, 1, (1000, 100))


def relu(z):
    return np.maximum(0, z)


def last_layer_std(scale, use_batchnorm, layers=10, n=100):
    weight_rng = np.random.default_rng(1)         # 배치 정규화가 있을 때와 없을 때 같은 무작위 가중치를 씁니다
    x = x0
    for _ in range(layers):
        W = weight_rng.normal(0, 1, (n, n)) * scale
        z = x @ W
        if use_batchnorm:
            z = (z - z.mean(axis=0)) / np.sqrt(z.var(axis=0) + 1e-5)    # 단위마다 배치 전체에 걸쳐 정규화합니다
        x = relu(z)
    return x.std()


sizes = {"std 0.01": 0.01, "std 1.0": 1.0, "Xavier 1/sqrt(n)": 0.1, "He sqrt(2/n)": np.sqrt(2 / 100)}
print("spread of the outputs after 10 ReLU layers:")
print(f"  {'weights':17} {'without':>10} {'with batch norm':>16}")
for name, scale in sizes.items():
    print(f"  {name:17} {last_layer_std(scale, False):10.2e} {last_layer_std(scale, True):16.3f}")

# %%
# 테스트할 때는 그림이 한 장뿐일 수 있어서 평균을 낼 배치가 없습니다.
# 그래서 학습하는 동안 특징마다 평균과 분산의 이동 평균을 계속 기록해 두고
# 나중에 그 숫자를 씁니다. 여기서는 32개짜리 학습 배치 200개를 씁니다.
true_mean, true_std = 5.0, 2.0
running_mean, running_var = 0.0, 1.0
momentum = 0.1                                    # 이동 평균이 새 배치를 따라가는 빠르기
for step in range(200):
    values = rng.normal(true_mean, true_std, 32)
    running_mean = (1 - momentum) * running_mean + momentum * values.mean()
    running_var = (1 - momentum) * running_var + momentum * values.var()
print(f"running mean {running_mean:.2f} (true {true_mean}),  running std {np.sqrt(running_var):.2f} (true {true_std})")

single = 7.0                                      # 테스트 값 하나를 이동 평균 숫자로 정규화합니다
print("one test value 7.0 becomes", round((single - running_mean) / np.sqrt(running_var + 1e-5), 3))

# %%
# 층 정규화(트랜스포머에서 씁니다)는 배치 대신 그림 한 장의 특징들에 걸쳐
# 정규화하므로 배치도 이동 평균도 필요 없습니다.
one_picture = np.array([2.0, 4.0, 6.0, 12.0])
layer_norm = (one_picture - one_picture.mean()) / np.sqrt(one_picture.var() + 1e-5)
print("layer norm of one picture:", layer_norm.round(3))

# %%
# 해 보기: 두 번째 셀에서 배치 크기 6을 2로 바꿔 보세요. 정규화한 열이 여전히 쓸 만한가요?
# 해 보기: 세 번째 셀에 "sigmoid"나 "tanh" 신경망을 추가해 보세요. 배치 정규화가 거기서도 도움이 되나요?
