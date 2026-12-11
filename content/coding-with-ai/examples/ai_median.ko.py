# 그럴듯해 보이는 코드
# 코딩 도우미에게 "숫자 리스트의 중앙값을 돌려주는 함수"를 부탁했더니 이 함수를
# 써 주었다고 해 봅시다. 짧고, 읽기 쉽고, 함께 온 테스트도 통과합니다. 정말 맞을까요?

# %%
# 도우미가 쓴 함수. 중앙값은 정렬한 리스트의 가운데 값입니다.
def median(values):
    values = sorted(values)         # 작은 것부터 정렬한 사본
    middle = len(values) // 2       # //는 나눈 뒤 나머지를 버립니다
    return values[middle]


# 함께 온 테스트. `assert`는 주장이 거짓이면 프로그램을 멈춥니다.
# 그러니 print 줄까지 왔다면 테스트를 통과한 것입니다.
assert median([3, 1, 2]) == 2
print("the provided test passes")

# %%
# 이제 "여러분이" 쓸 테스트입니다. 경계 사례를 생각해 보세요: 값의 개수가 짝수일 때,
# 값이 하나뿐일 때, 음수일 때, 값이 두 개일 때.
# 각 사례는 짝 하나입니다: (입력 리스트, 기대하는 답).
cases = [
    ([3, 1, 2], 2),
    ([5], 5),
    ([4, 1, 3, 2], 2.5),      # 짝수 길이: 가운데 두 값의 평균
    ([-5, -1, -3], -3),
    ([10, 20], 15),
]
for values, expected in cases:
    got = median(values)
    if got == expected:
        mark = "ok  "
    else:
        mark = "FAIL"
    print(f"{mark} median({values}) = {got}, expected {expected}")

# %%
# 빈 리스트는요? 가운데 값이 없습니다. 함수는 진짜 문제를 설명해 주지 않는
# 오류 메시지를 내며 멈춥니다.
try:
    median([])
except Exception as error:
    print("median([]) raised", type(error).__name__, "-", error)

# %%
# 고친 버전: 짝수 길이에서는 가운데 두 값의 평균을 내고, 빈 리스트에 무엇이
# 문제인지 분명하게 알려 줍니다.
def median_fixed(values):
    if len(values) == 0:
        raise ValueError("median() of an empty list is undefined")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


for values, expected in cases:
    assert median_fixed(values) == expected, values
print("median_fixed passes all cases")

try:
    median_fixed([])
except ValueError as error:
    print("median_fixed([]) raised ValueError -", error)

# %%
# 해 보기: `cases`에 ([1, 2, 3, 4, 5, 6], 3.5)를 추가해 보세요. 실행하기 전에
# median()과 median_fixed()가 무엇을 돌려줄지 먼저 적어 보세요.
