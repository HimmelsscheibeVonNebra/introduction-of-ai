# 베이지안 네트워크: 도난 경보기
# 예/아니오 사실 다섯 가지. 도둑이 들거나 지진이 나면 경보기가 울릴 수 있고,
# 이웃 존과 메리는 경보음을 들으면 전화합니다 (가끔은 착각해서도 전화합니다).
# 네트워크에는 작은 지역 표만 저장하지만 어떤 질문에든 답할 수 있습니다.
# 예를 들면 존과 메리가 둘 다 전화했을 때 도둑이 들었을 확률은 얼마일까요?
#
#   Burglary   Earthquake
#        \       /
#         Alarm
#        /     \
#   JohnCalls  MaryCalls

# %%
import itertools
import random

# 사실마다 작은 표가 하나씩 있습니다. 부모가 주어졌을 때 "예"가 될 확률입니다.
P_B = 0.001                                  # 도둑: 1000일 중 하루
P_E = 0.002                                  # 지진: 1000일 중 이틀
P_A = {(True, True): 0.95, (True, False): 0.94,     # (도둑, 지진)이 주어졌을 때 경보
       (False, True): 0.29, (False, False): 0.001}
P_J = {True: 0.90, False: 0.05}              # 경보가 예 / 아니오일 때 존이 전화할 확률
P_M = {True: 0.70, False: 0.01}              # 경보가 예 / 아니오일 때 메리가 전화할 확률
print("numbers stored in the network:", 1 + 1 + len(P_A) + len(P_J) + len(P_M))
print("numbers in a full joint table:", 2 ** 5 - 1)


def chance(value, p_yes):
    # "예"의 확률이 p_yes일 때, 예/아니오 사실이 이 값이 될 확률.
    if value:
        return p_yes
    return 1 - p_yes


# 완전한 "세계" 하나의 확률: 각 사실의 (부모가 주어졌을 때) 확률을 곱합니다.
def joint(b, e, a, j, m):
    return (chance(b, P_B) * chance(e, P_E) * chance(a, P_A[(b, e)])
            * chance(j, P_J[a]) * chance(m, P_M[a]))


# %%
# 세계 하나를 손으로: 도둑 없음, 지진 없음, 경보 울림, 둘 다 전화함.
factors = [chance(False, P_B), chance(False, P_E), P_A[(False, False)], P_J[True], P_M[True]]
print(" x ".join(str(f) for f in factors), "=", f"{joint(False, False, True, True, True):.6f}")

# %%
# 열거로 하는 정확 추론. 증거(존과 메리가 전화함)는 고정합니다.
# 숨은 사실의 모든 값을 나열하고, 확률을 더한 다음, 정규화합니다.
totals = {True: 0.0, False: 0.0}
print("burglary  quake  alarm  P(world and both call)")
for b, e, a in itertools.product([True, False], repeat=3):
    p = joint(b, e, a, True, True)
    totals[b] = totals[b] + p
    print(f"{str(b):8}  {str(e):5}  {str(a):5}  {p:.7f}")
exact = totals[True] / (totals[True] + totals[False])
print(f"sum with burglary {totals[True]:.7f}, without {totals[False]:.7f}")
print(f"exact: P(burglary | John and Mary call) = {exact:.4f}")

# %%
# 근사 추론 1: 기각 샘플링. 세계를 여러 번 시뮬레이션하고,
# 존과 메리가 둘 다 전화한 시뮬레이션만 남깁니다.
def sample_world(rng):
    b = rng.random() < P_B
    e = rng.random() < P_E
    a = rng.random() < P_A[(b, e)]
    j = rng.random() < P_J[a]
    m = rng.random() < P_M[a]
    return b, e, a, j, m


def rejection_sampling(n, rng):
    kept = 0
    burglaries = 0
    for _ in range(n):
        b, e, a, j, m = sample_world(rng)
        if j and m:
            kept = kept + 1
            burglaries = burglaries + b
    return burglaries / kept, kept


# 근사 추론 2: 가능도 가중. 증거는 고정하고, 나머지만 시뮬레이션하며,
# 각 시뮬레이션에 증거가 얼마나 그럴듯했는지를 가중치로 줍니다.
def likelihood_weighting(n, rng):
    weights = {True: 0.0, False: 0.0}
    for _ in range(n):
        b = rng.random() < P_B
        e = rng.random() < P_E
        a = rng.random() < P_A[(b, e)]
        weights[b] = weights[b] + P_J[a] * P_M[a]
    return weights[True] / (weights[True] + weights[False])


rng = random.Random(42)
for n in [10_000, 100_000, 1_000_000]:
    estimate, kept = rejection_sampling(n, rng)
    weighted = likelihood_weighting(n, rng)
    print(f"n = {n:>9,}   rejection {estimate:.4f} (kept {kept:,})   likelihood weighting {weighted:.4f}")

# %%
# 해 보기: P(도둑 | 존은 전화, 메리는 전화 안 함)은 얼마일까요? 열거 셀에서
# 증거를 바꾸고(joint(b, e, a, True, False)), 먼저 예측한 다음 실행해 보세요.
