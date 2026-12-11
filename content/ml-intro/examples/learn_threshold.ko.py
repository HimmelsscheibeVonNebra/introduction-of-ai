# 예제에서 규칙 배우기
# 학생은 시험에 통과할까요? 손으로 쓴 규칙("8시간은 공부해야 한다")과 데이터에서 배운 규칙을
# 비교합니다. 배운 규칙은 모든 기준값을 시험해 보고 과거 학생에서 실수가 가장 적은 것을
# 고릅니다. 그런 다음 두 규칙을 새로운 학생에게 시험해 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt

# 과거 학생: (주당 공부 시간, 통과했는가? 1 = 예, 0 = 아니오)
train = [(1.0, 0), (2.0, 0), (2.5, 0), (3.0, 0), (4.0, 0), (4.5, 1),
         (5.0, 0), (6.0, 1), (6.5, 1), (7.0, 1), (8.0, 1), (9.5, 1)]
# 규칙이 한 번도 본 적 없는 새 학생
test = [(1.5, 0), (3.5, 0), (4.8, 0), (5.0, 1), (5.5, 1), (6.0, 1), (7.5, 1), (8.5, 1)]


def predict(hours, threshold):
    # 규칙: "공부 시간이 기준값 이상이면 통과".
    if hours >= threshold:
        return 1
    return 0


def mistakes(data, threshold):
    # 이 규칙이 몇 명을 틀리게 맞히는지 셉니다.
    return sum(1 for hours, passed in data if predict(hours, threshold) != passed)


# %%
# 손으로 쓴 규칙: 선생님의 짐작.
guess = 8.0
print(f"teacher's rule (pass if hours >= {guess}): {mistakes(train, guess)} mistakes on {len(train)} past students")

# %%
# 데이터에서 배운 규칙. "가설 공간"은 0부터 10까지 0.5씩 늘린 모든 기준값입니다.
# 학습 = 전부 시험해 보고 가장 좋은 것을 남기기.
candidates = [step / 2 for step in range(0, 21)]
for t in candidates:
    print(f"threshold {t:4.1f}: mistakes = {mistakes(train, t)}")
best = min(candidates, key=lambda t: mistakes(train, t))
print(f"learned rule: pass if hours >= {best}  (mistakes = {mistakes(train, best)})")

# %%
# 진짜 질문: 두 규칙은 새 학생에게 얼마나 잘 맞을까요?
for name, t in [("teacher's rule", guess), ("learned rule", best)]:
    correct = len(test) - mistakes(test, t)
    print(f"{name:15} correct on new students: {correct} of {len(test)}")

# %%
# "암기하는 기계"는 과거 학생을 하나도 빠짐없이 저장합니다. 과거에는 완벽하지만,
# 본 적 없는 시간에는 답이 없습니다. 일반화하지 못합니다.
memory = dict(train)
right_past = sum(1 for hours, passed in train if memory[hours] == passed)
print(f"memoriser on past students: {right_past} of {len(train)} correct")
for hours, passed in test:
    answer = memory.get(hours, "no idea")
    print(f"  new student, {hours} hours: memoriser says {answer}, truth {passed}")

# %%
# 학생들을 한 줄 위에 그리고, 두 규칙의 기준선도 그립니다.
fig, ax = plt.subplots(figsize=(7, 2.2))
for data, y, name in [(train, 1, "past"), (test, 0, "new")]:
    xs = [h for h, p in data]
    colors = ["tab:green" if p == 1 else "tab:red" for h, p in data]
    ax.scatter(xs, [y] * len(xs), c=colors, s=60, edgecolor="k", zorder=3)
ax.axvline(best, color="tab:blue", lw=2, label=f"learned: {best} h")
ax.axvline(guess, color="gray", ls="--", lw=2, label=f"teacher: {guess} h")
ax.set_yticks([0, 1], ["new students", "past students"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("hours studied per week (green = passed, red = failed)")
ax.set_xlim(0.5, 13)
ax.legend(loc="center right", fontsize=8)
fig.tight_layout()
fig.savefig("threshold.png", dpi=110)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: 과거 학생 (5.5, 0)을 train에 추가해 보세요. 이제 어떤 기준값이 배워지고,
# 새 학생에게는 얼마나 잘 맞나요?
