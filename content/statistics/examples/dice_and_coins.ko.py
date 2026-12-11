# 주사위와 동전: 확률, 평균, 종 모양 곡선
# 공정한 주사위와 동전을 먼저 손으로 계산하고, 시뮬레이션으로 확인합니다.
# 움직이는 평균이 차츰 안정되는 모습과, 주사위 눈의 합이 종 모양으로
# 변해 가는 모습을 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# 시드를 준 난수 생성기: 실행할 때마다 같은 숫자가 나옵니다.
rng = np.random.default_rng(seed=7)

# %%
# 확률변수는 우연에 따라 값이 정해지는 수입니다. 여기서는 공정한 주사위의 눈이
# 확률변수입니다. 분포는 각 값이 얼마나 일어나기 쉬운지를 알려 줍니다:
# 여섯 눈이 각각 1/6의 확률을 가집니다.
faces = [1, 2, 3, 4, 5, 6]
probability = 1 / 6
print("probability of each face:", round(probability, 4))
print("all probabilities add up to:", round(len(faces) * probability, 4))

# %%
# 기댓값: 각 값에 그 확률을 곱해서 모두 더한 것. 오랫동안 되풀이했을 때 나오는
# 평균입니다.
expectation = 0
for face in faces:
    expectation = expectation + face * probability
print("expectation:", round(expectation, 4))

# 분산: 값이 기댓값에서 얼마나 떨어져 있는지를 제곱한 뒤 같은 확률로 평균 낸 것.
# 표준편차는 그 제곱근입니다.
variance = 0
for face in faces:
    variance = variance + (face - expectation) ** 2 * probability
print(f"variance: {variance:.4f}   (35/12 = {35 / 12:.4f})")
print("standard deviation:", round(variance ** 0.5, 4))

# %%
# 이제 컴퓨터로 주사위를 60,000번 굴립니다. 각 눈은 여섯 번에 한 번꼴로
# 나와야 합니다.
rolls = rng.integers(1, 7, size=60_000)
counts = np.bincount(rolls)[1:]
for face, count in zip(faces, counts):
    print(f"face {face}: {count:5d} times  ({count / len(rolls):.4f} of all rolls)")
print(f"simulated mean {rolls.mean():.3f}  variance {rolls.var():.3f}")

# %%
# 큰 수의 법칙: 더 많이 굴려 평균을 낼수록 평균이 기댓값 3.5에 가까워집니다.
# np.cumsum은 누적 합을 주고, 이것을 1, 2, 3, ...으로 나누면 움직이는
# 평균이 됩니다.
running_average = np.cumsum(rolls) / np.arange(1, len(rolls) + 1)
for n in [10, 100, 1_000, 10_000, 60_000]:
    print(f"after {n:6d} rolls the average is {running_average[n - 1]:.3f}")

# 동전도 같습니다: 1은 앞면, 0은 뒷면.
flips = rng.integers(0, 2, size=10_000)
heads_so_far = np.cumsum(flips) / np.arange(1, len(flips) + 1)
for n in [10, 100, 1_000, 10_000]:
    print(f"after {n:6d} flips the share of heads is {heads_so_far[n - 1]:.3f}")

# %%
# 같은 생각을 그림으로: 5,000번씩 굴린 서로 다른 세 줄. 처음에는 이리저리
# 흔들리지만 나중에는 모두 3.5 근처에서 안정됩니다.
fig, ax = plt.subplots(figsize=(6, 3.6))
roll_number = np.arange(1, 5_001)
for run in range(3):
    series = rng.integers(1, 7, size=5_000)
    ax.plot(roll_number, np.cumsum(series) / roll_number, lw=1.2, label=f"series {run + 1}")
ax.axhline(3.5, color="black", ls="--", lw=1, label="expectation 3.5")
ax.set_xscale("log")
ax.set_xlabel("number of rolls (log scale)")
ax.set_ylabel("running average")
ax.set_title("The average of many rolls settles down")
ax.legend()
fig.tight_layout()
fig.savefig("running_average.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 주사위 더하기. 주사위 두 개로는 똑같이 일어나기 쉬운 짝이 6 x 6 = 36가지입니다.
# 합마다 몇 가지 짝이 그 합을 만드는지 세어 봅니다.
pair_counts = {}
for a in faces:
    for b in faces:
        pair_counts[a + b] = pair_counts.get(a + b, 0) + 1
for total, count in pair_counts.items():
    print(f"total {total:2d}: {count} of 36 pairs  {'#' * count}")

# %%
# 점점 더 많은 주사위의 합, 각각 20,000번 시행. 주사위 몇 개를 굴려 더하면
# 히스토그램이 종 모양으로 자라납니다.
trials = 20_000
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, n_dice in zip(axes, [1, 2, 5, 30]):
    sums = rng.integers(1, 7, size=(trials, n_dice)).sum(axis=1)
    ax.hist(sums, bins=np.arange(sums.min() - 0.5, sums.max() + 1.5), color="#4c78a8")
    ax.set_title(f"sum of {n_dice} dice")
    ax.set_xlabel("total")
    print(f"dice per trial {n_dice:2d}: mean {sums.mean():7.2f}  standard deviation {sums.std():5.2f}")
axes[0].set_ylabel("number of trials")
fig.tight_layout()
fig.savefig("dice_sums.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 주사위 30개의 이론값: 평균은 30 x 3.5, 분산은 30 x 35/12입니다.
print("theory for 30 dice: mean", 30 * 3.5, " standard deviation", round((30 * 35 / 12) ** 0.5, 2))

# %%
# 해 보기: 첫 번째 시뮬레이션에서 주사위를 1개 대신 6개 굴리고, 실행하기 전에
# 평균을 예상해 보세요. 그다음 시드를 7에서 8로 바꿔 보세요. 어떤 숫자가 바뀌고
# 어떤 숫자는 거의 그대로인가요?
