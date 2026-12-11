# 함수, 딕셔너리, 오류 메시지
# def로 계산에 이름을 붙이고, 이름표가 붙은 값을 딕셔너리에 담고,
# import로 다른 사람이 만든 코드를 빌려 쓰고, 오류 메시지 읽는 연습을 합니다.

# %%
# def는 함수를 만듭니다. 함수는 이름이 붙은 요리법입니다. 괄호 안의 이름이 입력
# (매개변수)이고, return은 결과를 함수를 부른 줄로 돌려줍니다.
def average(numbers):
    total = 0
    for x in numbers:
        total = total + x
    return total / len(numbers)


def grade(score):
    if score >= 90:
        return "A"
    elif score >= 70:
        return "B"
    else:
        return "C"


print(average([72, 95, 58]))
print(grade(95), grade(72), grade(58))

# %%
# 함수는 입력을 여러 개 받을 수 있습니다. 기본값이 있는 매개변수(pass_mark=60)는
# 부르는 쪽에서 생략해도 됩니다.
def describe(name, score, pass_mark=60):
    if score >= pass_mark:
        return f"{name}: {score} ({grade(score)}, pass)"
    return f"{name}: {score} ({grade(score)}, fail)"


print(describe("Ana", 72))
print(describe("Ben", 72, pass_mark=80))

# %%
# 딕셔너리는 값을 자리 번호 대신 이름(키) 아래에 저장합니다.
student = {"name": "Chae", "year": 2, "scores": [84, 91, 77]}
print(student["name"], student["scores"])

# 새 키를 추가하고, 있던 값을 바꿉니다.
student["major"] = "AI"
student["year"] = 3
for key, value in student.items():
    print(f"  {key:7} -> {value}")
print("average:", average(student["scores"]))

# %%
# import는 다른 사람이 만든 코드를 빌려 옵니다. "as np"는 numpy에 짧은 별명을 붙입니다.
import math

import numpy as np

print(math.sqrt(16), round(math.pi, 4))
print(np.mean([84, 91, 77]))

# %%
# 오류 메시지. 어떤 줄이 실패하면 Python은 멈추고 보고서를 출력합니다. 그 보고서의
# 마지막 줄이 오류의 종류와 무엇이 잘못됐는지를 말해 줍니다. 여기서는 실수마다
# try/except 안에 넣었습니다. except가 오류를 붙잡아 그 마지막 줄만 출력하므로 셀이
# 끝까지 실행됩니다. 여러분의 코드에서는 try가 필요 없습니다. 메시지를 읽으면 됩니다.
try:
    print(stduent)
except NameError as error:
    print("NameError:", error)

try:
    print(average([]))
except ZeroDivisionError as error:
    print("ZeroDivisionError:", error)

marks = [72, 95, 58]
try:
    print(marks[3])
except IndexError as error:
    print("IndexError:", error)

try:
    print(student["email"])
except KeyError as error:
    print("KeyError:", error)

try:
    print("score: " + 95)
except TypeError as error:
    print("TypeError:", error)

# %%
# 메시지마다 고치는 방법을 가리킵니다:
# NameError  -> 철자를 확인합니다 (student를 쓰려던 것이었습니다);
# ZeroDivisionError -> 빈 리스트에는 평균이 없으니, 그 경우를 먼저 확인합니다;
# IndexError -> 항목이 3개인 리스트에는 0, 1, 2번 자리만 있습니다;
# KeyError   -> 딕셔너리에 있는 키를 쓰거나, 먼저 키를 추가합니다;
# TypeError  -> str()로 숫자를 글자로 바꾸거나, f-문자열을 씁니다.
print("score: " + str(95), "|", f"score: {95}")

# %%
# 해 보기: 자기 이름과 점수로 describe()를 불러 보세요. 그다음 일부러 실수를 하고
# (예: 닫는 괄호 하나를 지우기) 메시지를 읽어 보세요.
