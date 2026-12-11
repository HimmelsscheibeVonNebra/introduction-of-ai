# 첫걸음: 작은 성적표
# 이 과목의 모든 예제를 이루는 Python입니다: 값, 변수, print, 리스트,
# for 반복문, if. 셀을 하나씩 실행하고, 다음으로 넘어가기 전에 결과를 읽어 보세요.

# %%
# 값은 정수(int), 소수점이 있는 수(float), 따옴표 안의 글자(str)가 될 수 있습니다.
# 변수는 값에 붙인 이름입니다.
name = "Mina"
age = 20
height = 1.62
print(name, age, height)
print(type(name), type(age), type(height))

# %%
# 산수는 계산기처럼 합니다.
print(7 + 3, 7 - 3, 7 * 3, 7 / 3)
# //는 나머지를 버린 몫, %는 나머지만, **는 거듭제곱("몇 제곱")입니다.
print(7 // 3, 7 % 3, 7 ** 2)

# "="는 "같다"가 아니라 "저장하라"는 뜻입니다. Python은 오른쪽을 먼저 계산한 뒤,
# 그 결과를 왼쪽 이름에 저장합니다.
count = 0
count = count + 1
count = count + 1
print("count:", count)

# %%
# f-문자열은 글 안에 값을 끼워 넣습니다. 따옴표 앞에 f를 쓰고, 값은 {} 안에 씁니다.
print(f"{name} is {age} years old and {height} m tall.")
print(f"7 / 3 = {7 / 3:.2f}")

# %%
# 리스트는 여러 값을 순서대로 대괄호 안에 담습니다.
scores = [72, 95, 58, 84, 66]
print("scores:", scores)
print("how many:", len(scores))

# 자리 번호(인덱스)는 0부터 시작합니다. 음수 번호는 끝에서부터 셉니다.
print("first:", scores[0], " second:", scores[1], " last:", scores[-1])

# 슬라이스 [start:stop]은 start부터 stop 바로 앞까지(stop은 빼고) 가져옵니다.
print("first three:", scores[0:3])

# 리스트는 늘어날 수 있습니다.
scores.append(90)
print("after append:", scores)

# %%
# for 반복문은 리스트의 항목마다 한 번씩, 들여쓴 줄들을 되풀이합니다.
total = 0
for s in scores:
    total = total + s
    print(f"  added {s:3d} -> running total {total}")
average = total / len(scores)
print(f"average: {average:.1f}")

# 자주 하는 계산에는 Python에 미리 만들어진 도우미 함수가 있습니다.
print("sum:", sum(scores), " max:", max(scores), " min:", min(scores))

# %%
# if / elif / else는 갈래 하나만 고릅니다. 처음으로 참(True)이 되는 조건이 이깁니다.
for s in scores:
    if s >= 90:
        grade = "A"
    elif s >= 70:
        grade = "B"
    else:
        grade = "C"
    print(f"{s:3d} -> {grade}")

# %%
# range(n)은 0, 1, ..., n-1을 셉니다. 번호를 매기거나, 두 리스트의 같은 자리를
# 함께 볼 때 씁니다.
names = ["Ana", "Ben", "Chae", "Dev", "Eun", "Fay"]
passed = 0
for i in range(len(names)):
    if scores[i] >= 60:
        result = "pass"
        passed = passed + 1
    else:
        result = "fail"
    print(f"{i}  {names[i]:5} {scores[i]:3d}  {result}")
print(f"{passed} of {len(names)} students passed")

# %%
# 뒷장에서 만날 지름길 두 가지.
# zip은 두 리스트를 나란히 훑으며 짝을 하나씩 건네줍니다:
for n, s in zip(names, scores):
    if s == max(scores):
        print("top student:", n, s)

# 리스트 컴프리헨션은 새 리스트를 한 줄로 만듭니다:
curved = [s + 5 for s in scores]
print("curved scores:", curved)

# %%
# 해 보기: 두 리스트에 일곱 번째 학생을 추가하고 셀들을 다시 실행해 보세요.
# 합격 기준을 60에서 70으로 바꾸면 누가 불합격할까요? 먼저 예측하고, 그다음 실행하세요.
