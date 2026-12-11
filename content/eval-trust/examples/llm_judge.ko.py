# LLM 심판은 얼마나 편향되어 있을까?
# "LLM 심판(LLM-as-judge)": 언어 모델이 같은 질문에 대한 두 답을 읽고 어느 쪽이
# 더 나은지 말합니다. 싸고 빠르지만 심판에게는 알려진 버릇이 있습니다. 먼저
# 보여 준 답을 좋아하고(위치 편향), 긴 답을 좋아하고(장황함 편향), 자기와 같은
# 모델 계열이 쓴 답을 좋아합니다(자기 선호). 진짜 심판의 속은 들여다볼 수 없으니,
# 이런 버릇을 일부러 심어 둔 가상의 심판을, 실제 품질을 아는 답 쌍 1,000개에
# 적용합니다. 그러면 모든 측정을 정답과 맞춰 볼 수 있습니다.

# %%
import numpy as np

rng = np.random.default_rng(0)
N = 1000                                              # 답 쌍의 개수
quality = rng.normal(0, 1, size=(N, 2))               # 답 0과 답 1의 실제 품질 (높을수록 좋음)
length = rng.integers(80, 400, size=(N, 2))           # 단어 수로 잰 길이. 품질과는 아무 관계가 없습니다
same_family = rng.random((N, 2)) < 0.3                # True = 심판과 같은 모델 계열이 쓴 답
truth = (quality[:, 1] > quality[:, 0]).astype(int)   # 답 1이 정말 더 나으면 1, 답 0이 더 나으면 0

# 처음 세 쌍을 살펴봅니다.
for i in range(3):
    print(f"pair {i}: quality {quality[i, 0]:+.2f} vs {quality[i, 1]:+.2f}, "
          f"length {length[i, 0]} vs {length[i, 1]}, own family {same_family[i, 0]} vs {same_family[i, 1]}"
          f" -> better answer: {truth[i]}")

# %%
# 가상의 심판은 답마다 점수를 줍니다. 실제 품질에, 먼저 보여 준 답이면 보너스,
# 단어 하나마다 조금씩, 같은 계열의 답이면 보너스를 더하고, 약간의 무작위
# 잡음을 섞습니다. 진짜 심판의 버릇은 알 수 없습니다. 이 크기들은 수업을 위해
# 지어낸 값입니다.
def simulated_judge(first, second, i, position_bias=0.6, verbosity=0.004, self_pref=0.5, noise=0.5):
    s_first = quality[i, first] + position_bias + verbosity * length[i, first] + self_pref * same_family[i, first]
    s_second = quality[i, second] + verbosity * length[i, second] + self_pref * same_family[i, second]
    s_second += rng.normal(0, noise)
    return s_second - s_first                         # 0보다 크면 두 번째로 보여 준 답을 더 좋아한다는 뜻


# %%
# 코헨의 카파: 일치율에서, 두 사람이 순전히 운으로 맞출 만큼의 일치를 걸러 낸 값.
def cohens_kappa(a, b):
    po = np.mean(a == b)                                                 # 실제로 관찰된 일치율
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))   # 운으로 기대되는 일치율
    return (po - pe) / (1 - pe)


# 손으로 확인하기: 판정 10개 중 8개가 정답과 일치합니다.
judge_demo = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0])
truth_demo = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
print(f"demo: agreement {np.mean(judge_demo == truth_demo):.1f}, kappa {cohens_kappa(judge_demo, truth_demo):.2f}")

# %%
# 1. 모든 쌍을 한 번씩 판정합니다. 언제나 답 0을 먼저 보여 줍니다.
d01 = np.array([simulated_judge(0, 1, i) for i in range(N)])
verdict = (d01 > 0).astype(int)                       # 1 = 심판이 답 1을 더 좋아함
print(f"single order: agreement with truth {np.mean(verdict == truth):.3f}, "
      f"Cohen's kappa {cohens_kappa(verdict, truth):.3f}")
print(f"  judge picks the FIRST answer {np.mean(verdict == 0):.0%} of the time "
      f"(truth: answer 0 is better in {np.mean(truth == 0):.0%})")

# %%
# 2. 순서를 바꿉니다. 답 1을 먼저 보여 주고 모든 쌍을 다시 판정합니다.
# 위치 편향이 없는 심판이라면 두 번 다 같은 답을 고를 것입니다.
d10 = np.array([simulated_judge(1, 0, i) for i in range(N)])
pick_ab = (d01 > 0).astype(int)                     # 답 0을 먼저 보여 줬을 때 이긴 답
pick_ba = (d10 <= 0).astype(int)                    # 답 1을 먼저 보여 줬을 때 이긴 답
flips = np.mean(pick_ab != pick_ba)
print(f"verdict changes when the order is swapped: {flips:.0%} of pairs")

# %%
# 3. 두 가지 해결책. (가) 두 순서를 평균합니다. 첫 자리 보너스가 양쪽에 한 번씩
# 나타나 서로 지워집니다. (나) 두 순서의 판정이 같은 쌍만 남깁니다.
avg = (d01 - d10) / 2                               # 0보다 크면 답 1 쪽
both = (avg > 0).astype(int)
print(f"both orders averaged: agreement {np.mean(both == truth):.3f}, kappa {cohens_kappa(both, truth):.3f}")
consistent = pick_ab == pick_ba
print(f"keeping only order-consistent verdicts: {consistent.mean():.0%} of pairs kept, "
      f"agreement {np.mean(pick_ab[consistent] == truth[consistent]):.3f}")

# %%
# 4. 장황함: 평균한 심판이 틀렸을 때, 더 긴 답을 골랐을까?
wrong = both != truth
chosen_longer = np.where(both == 1, length[:, 1] > length[:, 0], length[:, 0] > length[:, 1])
print(f"wrong verdicts: {wrong.sum()}; the judge chose the longer answer in "
      f"{chosen_longer[wrong].mean():.0%} of them (about 50% would mean no length bias)")

# 5. 자기 선호: 두 답 중 정확히 하나만 심판과 같은 계열이 쓴 쌍.
mixed = same_family[:, 0] != same_family[:, 1]
own_idx = np.where(same_family[:, 1], 1, 0)         # 어느 쪽이 심판과 같은 계열의 답인지
print(f"pairs with exactly one own-family answer: {mixed.sum()}")
print(f"  judge picks its own family's answer {np.mean(both[mixed] == own_idx[mixed]):.0%}; "
      f"it is truly better {np.mean(truth[mixed] == own_idx[mixed]):.0%}")

# %%
# 순서 바꾸기는 위치 편향을 없애지만, 장황함과 자기 선호는 없애지 못합니다.
# 둘은 순서를 어떻게 바꿔도 살아남습니다. 대책: 다른 모델 계열의 심판 쓰기,
# 길이 통제하기, 참조 답이나 채점 기준표 주기, 그리고 무엇보다, 나머지 데이터에
# 심판을 믿고 쓰기 전에 일부 표본에서 사람이 매긴 레이블과 비교해 검증하기.
# 해 보기: position_bias=0으로 두고 뒤집힘 비율이 어떻게 되는지 보세요. 이어서
# self_pref=0, verbosity=0까지 두면, 잡음이 0.5인 심판은 얼마나 좋아질 수 있나요?
