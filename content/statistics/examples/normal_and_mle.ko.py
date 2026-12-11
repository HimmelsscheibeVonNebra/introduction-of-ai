# 정규분포와 최대가능도
# 키는 종 모양 곡선을 따릅니다. 평균에서 표준편차 1, 2, 3배 안에 몇 퍼센트가
# 들어오는지 세어 보고, 반대로 측정값이 주어졌을 때 어떤 곡선이 가장 잘
# 맞는지 묻습니다.

# %%
import math

import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(seed=7)

# %%
# 정규분포는 숫자 두 개로 정해집니다: 평균(종의 중심)과 표준편차 sd(종의 너비).
# 평균 170, sd 8인 성인 키(cm) 50,000개를 만들어 봅니다.
mean = 170
sd = 8
heights = rng.normal(loc=mean, scale=sd, size=50_000)
print("first five heights:", heights[:5].round(1))
print(f"sample mean {heights.mean():.2f}   sample sd {heights.std():.2f}")

# %%
# 68-95-99.7 규칙: 평균에서 표준편차 1, 2, 3배 안에 들어오는 키의 비율을
# 셉니다. abs()는 평균과의 거리입니다.
for k in [1, 2, 3]:
    inside = np.mean(np.abs(heights - mean) < k * sd)
    print(f"within {k} sd ({mean - k * sd} to {mean + k * sd} cm): {inside:.3f}")

# %%
# x에서의 종 모양 곡선의 높이를 밀도라고 합니다. 중심에서는
# 1 / (sd * sqrt(2 * pi))이고, 멀어질수록 빠르게 줄어듭니다.
def normal_density(x, mean, sd):
    return np.exp(-((x - mean) ** 2) / (2 * sd ** 2)) / (sd * math.sqrt(2 * math.pi))


print("density at the mean, by hand:", round(1 / (sd * math.sqrt(2 * math.pi)), 5))
print("density at the mean, function:", round(float(normal_density(170, mean, sd)), 5))
print("density 2 sd away:", round(float(normal_density(186, mean, sd)), 5))

# %%
# 그림: 시뮬레이션한 키의 히스토그램 위에 종 모양 곡선을 겹쳐 그립니다.
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(heights, bins=60, density=True, color="#c5d8f0", label="50,000 simulated heights")
xs = np.linspace(135, 205, 300)
ax.plot(xs, normal_density(xs, mean, sd), color="tab:red", lw=2, label="normal curve")
for k, shade in [(3, 0.08), (2, 0.12), (1, 0.18)]:
    ax.axvspan(mean - k * sd, mean + k * sd, color="tab:blue", alpha=shade)
ax.set_xlabel("height (cm)")
ax.set_ylabel("density")
ax.set_title("Shaded bands: 1, 2 and 3 sd around the mean")
ax.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig("normal_heights.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 최대가능도, 먼저 동전으로. 동전을 10번 던져 앞면이 7번 나왔습니다. 앞면이
# 나올 확률이 p라면, 정확히 이런 결과가 나올 확률은 p를 7번 곱하고 (1 - p)를
# 3번 곱한 값입니다. p에 여러 값을 넣어 보고, 어느 값이 우리 데이터를 가장
# 그럴듯하게 만드는지 봅니다.
heads = 7
tails = 3
for p in [0.3, 0.5, 0.7, 0.9]:
    likelihood = p ** heads * (1 - p) ** tails
    print(f"p = {p}: likelihood {likelihood:.6f}")

# %%
# p를 0부터 1까지 0.01씩 바꿔 가며 모두 해 보고 가장 좋은 것을 고릅니다.
grid_p = np.linspace(0, 1, 101)
likelihoods = grid_p ** heads * (1 - grid_p) ** tails
best_p = grid_p[likelihoods.argmax()]
print(f"best p by search: {best_p:.2f}   heads / flips = {heads / (heads + tails):.2f}")

fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.plot(grid_p, likelihoods, color="tab:green", lw=2)
ax.axvline(best_p, color="black", ls="--", lw=1, label=f"best p = {best_p:.2f}")
ax.set_xlabel("p (chance of heads)")
ax.set_ylabel("likelihood of 7 heads in 10 flips")
ax.set_title("The data are most probable at p = 0.7")
ax.legend()
fig.tight_layout()
fig.savefig("coin_likelihood.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 이제 종 모양 곡선에 같은 생각을 적용합니다. 측정한 키 200개가 있고, 어떤 평균과
# sd가 이 데이터를 가장 그럴듯하게 만드는지 묻습니다. 작은 밀도 200개를 곱하면
# 너무 작아서 다루기 어려우므로 대신 로그를 더합니다. 로그가능도가 가장 큰 곳은
# 가능도가 가장 큰 곳과 같습니다.
sample = rng.normal(loc=170, scale=8, size=200)


def log_likelihood(mu, sigma, data):
    return np.sum(np.log(normal_density(data, mu, sigma)))


best_score = -np.inf
best_mu = None
best_sigma = None
for mu in np.arange(160, 180.01, 0.25):
    for sigma in np.arange(4, 12.01, 0.25):
        score = log_likelihood(mu, sigma, sample)
        if score > best_score:
            best_score = score
            best_mu = mu
            best_sigma = sigma
print(f"grid search:  mean {best_mu:.2f}  sd {best_sigma:.2f}")

# 이 답은 공식으로도 알려져 있습니다: 데이터의 평균과 퍼짐 정도입니다.
print(f"closed form:  mean {sample.mean():.2f}  sd {sample.std():.2f}")

# %%
# 해 보기: 표본 크기를 200에서 20으로 바꿔 다시 실행해 보세요. 구한 평균이
# 여전히 170에 가깝나요? 시드를 몇 가지로 바꿔 가며 얼마나 흔들리는지 보세요.
