# 버그는 컴퓨터가 찾게 하기: 성질 기반 검사
# 테스트 사례를 손으로 짐작하는 대신, 무작위 리스트를 천 개 만들어 믿을 수 있는
# 것(Python의 statistics 모듈)의 답과 비교합니다. 실패하는 리스트를 찾으면,
# 여전히 실패하는 가장 작은 리스트로 줄입니다.

# %%
import random
import statistics


# 도우미가 쓴 median 다시 등장(길이가 짝수인 리스트에서 틀립니다).
def median(values):
    values = sorted(values)
    return values[len(values) // 2]


# 리스트가 비어 있지 않은데 우리 median이 믿을 수 있는 답과 다르면, 그 리스트는 "실패"입니다.
def fails(values):
    return len(values) > 0 and median(values) != statistics.median(values)


# 무작위 리스트 만들기: -20에서 20 사이의 정수 1~8개.
def random_list():
    length = random.randint(1, 8)
    values = []
    for _ in range(length):
        values.append(random.randint(-20, 20))
    return values


# %%
# 1단계: 무작위 리스트를 최대 1000개 시도하고, 처음 실패하는 리스트에서 멈춥니다.
random.seed(7)
counterexample = None
for attempt in range(1000):
    values = random_list()
    if fails(values):
        counterexample = values
        break
print("random counterexample:", counterexample)

# %%
# 2단계: 줄이기. 실패하는 리스트를, 계속 실패하는 동안 더 단순하게 만듭니다:
#   (a) 숫자 하나 빼기, (b) 숫자 두 개 빼기, (c) 숫자 하나를 0 쪽으로 절반만큼 옮기기.
# 여전히 실패하는 첫 번째 단순한 리스트를 골라 같은 일을 되풀이합니다.
# (//는 내림을 하므로 -1 // 2는 그대로 -1입니다. 0과 -1은 0에 더 가까워질 수 없습니다.)
def shrink(values):
    changed = True
    while changed:
        changed = False
        n = len(values)
        candidates = []
        for i in range(n):
            candidates.append(values[:i] + values[i + 1:])
        for i in range(n):
            for j in range(i + 1, n):
                candidates.append(values[:i] + values[i + 1:j] + values[j + 1:])
        for i in range(n):
            if values[i] not in (0, -1):
                candidates.append(values[:i] + [values[i] // 2] + values[i + 1:])
        for smaller in candidates:
            if fails(smaller):
                values = smaller
                changed = True
                break
    return values


small = shrink(counterexample)
print("shrunk counterexample:", small)
print(f"median({small}) = {median(small)}, but statistics.median gives {statistics.median(small)}")

# %%
# 3단계: 믿을 수 있는 답이 전혀 필요 없는 성질:
# "리스트를 섞어도 중앙값은 바뀌지 않아야 한다".
random.seed(2)
violation = None
for attempt in range(1000):
    values = random_list()
    shuffled = values[:]              # 리스트의 사본
    random.shuffle(shuffled)
    if median(values) != median(shuffled):
        violation = values
        break
print("shuffle property violated by:", violation)

# %%
# 버그가 있는 median도 섞기 검사는 통과합니다. 틀리긴 했지만 매번 똑같이 틀리기
# 때문입니다. 성질 검사 하나를 통과했다는 것으로는 거의 아무것도 증명되지 않습니다.

# %%
# 해 보기: 무작위 리스트 1000개에서 성질 두 개를 더 검사해 보세요:
#   min(v) <= median(v) <= max(v),   그리고   (모든 수에 5를 더한 v)의 median == median(v) + 5.
# 먼저 예측해 보세요: 어느 쪽이 버그를 잡아낼까요?
