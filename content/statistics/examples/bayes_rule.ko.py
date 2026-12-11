# 베이즈 정리: 양성 판정은 얼마나 걱정해야 할까?
# 드문 병을 찾는 검사가 꽤 정확한데도, 양성 결과의 대부분은 오경보입니다.
# 사람 수를 손으로 세어 보고, 베이즈 정리를 적용하고, 100만 명 시뮬레이션으로
# 확인합니다.

# %%
import numpy as np

rng = np.random.default_rng(seed=7)

# %%
# 주어진 사실: 100명 중 1명이 아픕니다. 검사는 아픈 사람 100명 중 95명에게
# "양성"을 내고, 건강한 사람 100명 중 5명에게도 잘못 "양성"을 냅니다.
p_sick = 0.01
p_pos_given_sick = 0.95
p_pos_given_healthy = 0.05

# %%
# 손으로 세기: 10,000명이 있다고 상상해 봅시다.
people = 10_000
sick = people * p_sick
healthy = people - sick
true_positives = sick * p_pos_given_sick
false_positives = healthy * p_pos_given_healthy
print(f"sick people:    {sick:.0f}   of whom test positive: {true_positives:.0f}")
print(f"healthy people: {healthy:.0f}   of whom test positive: {false_positives:.0f}")
print(f"all positives:  {true_positives + false_positives:.0f}")
print(f"share of positives who are really sick: {true_positives / (true_positives + false_positives):.3f}")

# %%
# 베이즈 정리는 같은 내용을 확률로 말합니다:
# P(아픔 | 양성) = P(양성 | 아픔) * P(아픔) / P(양성)
# 여기서 P(양성)은 양성이 나오는 두 가지 경우를 모두 더한 값입니다.
p_pos = p_pos_given_sick * p_sick + p_pos_given_healthy * (1 - p_sick)
posterior = p_pos_given_sick * p_sick / p_pos
print(f"P(positive) = {p_pos:.4f}")
print(f"P(sick | positive) = {posterior:.3f}")

# %%
# 시뮬레이션으로 확인: 100만 명을 만들고, 누가 아픈지 정하고, 각 사람에게 알맞은
# "양성" 확률로 검사 결과를 줍니다.
n = 1_000_000
is_sick = rng.random(n) < p_sick
chance_of_positive = np.where(is_sick, p_pos_given_sick, p_pos_given_healthy)
positive = rng.random(n) < chance_of_positive
print("people who tested positive:", positive.sum())
print(f"of those, share who are sick: {is_sick[positive].mean():.3f}")

# %%
# 답은 병이 얼마나 흔한가(기저율)에 크게 달라집니다.
# 같은 검사, 다른 기저율:
for base_rate in [0.001, 0.01, 0.10, 0.50]:
    pos = p_pos_given_sick * base_rate + p_pos_given_healthy * (1 - base_rate)
    print(f"base rate {base_rate:5.3f}: P(sick | positive) = {p_pos_given_sick * base_rate / pos:.3f}")

# %%
# 해 보기: 독립적인 두 번째 검사를 더해 보세요. 첫 양성 뒤의 새 "기저율"은
# 0.161입니다. P(아픔 | 두 번 양성)은 얼마일까요? 먼저 예상해 보세요.
