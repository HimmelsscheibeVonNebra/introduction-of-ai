# 결합 확률표: 하나의 표로 모든 질문에 답하기
# 치과 환자에 대한 예/아니오 사실 세 가지: 충치가 있는가, 이가 아픈가, 치과 탐침이
# 이에 걸리는가? 결합 확률표는 모든 조합의 확률을 나열합니다.
# 어떤 질문이든 행을 더하기만 하면 답이 나옵니다.

# %%
import itertools

# 경험으로 아는 세 가지 사실 (이 예제를 위해 지어낸 숫자):
p_cavity = 0.2                       # 환자 10명 중 2명이 충치가 있음
p_ache = {True: 0.6, False: 0.05}   # 충치가 있을 때 / 없을 때 이가 아플 확률
p_catch = {True: 0.9, False: 0.2}    # 충치가 있을 때 / 없을 때 탐침이 걸릴 확률


def chance(value, p_yes):
    # "예"의 확률이 p_yes일 때, 예/아니오 사실이 이 값이 될 확률.
    if value:
        return p_yes
    return 1 - p_yes


def yn(flag):
    # True/False를 "yes"/"no"로 바꿔 출력하기 위한 함수.
    if flag:
        return "yes"
    return "no"


# %%
# 결합 확률표 만들기: 2 x 2 x 2 = 8가지 조합마다 한 행씩.
# 각 행은 확률 세 개를 곱합니다 (연쇄 법칙).
table = {}
for cavity, ache, catch in itertools.product([True, False], repeat=3):
    table[(cavity, ache, catch)] = (chance(cavity, p_cavity)
                                    * chance(ache, p_ache[cavity])
                                    * chance(catch, p_catch[cavity]))

print("cavity  ache  catch  probability")
for (cavity, ache, catch), p in table.items():
    print(f"{yn(cavity):6}  {yn(ache):4}  {yn(catch):5}  {p:.3f}")
print("sum of all 8 rows:", round(sum(table.values()), 3))

# %%
# 주변화: P(cavity)는 cavity가 "예"인 모든 행을 더한 값입니다.
p_c = sum(p for (cavity, ache, catch), p in table.items() if cavity)
p_a = sum(p for (cavity, ache, catch), p in table.items() if ache)
p_k = sum(p for (cavity, ache, catch), p in table.items() if catch)
print(f"P(cavity)    = {p_c:.3f}")
print(f"P(toothache) = {p_a:.3f}")
print(f"P(catch)     = {p_k:.3f}")

# %%
# 조건부 확률: 이가 아픈 행만 남기고,
# 그중 충치가 있는 행의 몫이 얼마인지 구합니다.
p_cavity_and_ache = sum(p for (cavity, ache, catch), p in table.items() if cavity and ache)
print(f"P(cavity and toothache) = {p_cavity_and_ache:.3f}")
print(f"P(cavity | toothache)   = {p_cavity_and_ache:.3f} / {p_a:.3f} = {p_cavity_and_ache / p_a:.3f}")

# 표를 전혀 보지 않고 베이즈 정리로 구한 같은 답:
bayes = p_ache[True] * p_cavity / p_a
print(f"Bayes' rule: {p_ache[True]} x {p_cavity} / {p_a:.3f} = {bayes:.3f}")

# %%
# 독립: "치통"과 "탐침 걸림"은 독립일까요? 독립이라면
# P(ache and catch)가 P(ache) x P(catch)와 같아야 합니다.
p_ache_and_catch = sum(p for (cavity, ache, catch), p in table.items() if ache and catch)
print(f"P(ache and catch) = {p_ache_and_catch:.3f}   P(ache) x P(catch) = {p_a * p_k:.3f}")

# 이번에는 충치가 있는 환자만 봅니다 (합이 1이 되도록 행을 다시 조정).
with_cavity = {key: p / p_c for key, p in table.items() if key[0]}
a = sum(p for (cavity, ache, catch), p in with_cavity.items() if ache)
k = sum(p for (cavity, ache, catch), p in with_cavity.items() if catch)
ak = sum(p for (cavity, ache, catch), p in with_cavity.items() if ache and catch)
print(f"given a cavity: P(ache and catch) = {ak:.3f}   P(ache) x P(catch) = {a * k:.3f}")

# %%
# 모든 것에 결합표를 두면 안 될까요? 예/아니오 사실이 하나 늘 때마다 행이 두 배가 됩니다.
for n in [3, 10, 30, 100]:
    print(f"{n:>3} yes/no facts -> {2 ** n:,} rows")

# %%
# 해 보기: 병을 더 드물게 만들어 보세요 (p_cavity = 0.05). P(cavity | toothache)가
# 어떻게 될지 먼저 추측한 다음, 셀을 다시 실행해서 비교해 보세요.
