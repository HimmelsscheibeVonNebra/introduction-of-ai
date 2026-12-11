# 퍼셉트론과 첫 번째 AI 겨울
# 프랭크 로젠블랫의 퍼셉트론(1958)은 예시를 보고 간단한 규칙을 배웠습니다.
# 민스키와 패퍼트(1969)는 퍼셉트론 하나로는 XOR이라는 규칙을 절대 배울 수 없음을
# 보였습니다. 두 결과를 직접 확인하고, 그 이유를 그림으로 봅니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt

# 가능한 입력 네 가지: 스위치 두 개가 각각 꺼짐(0) 또는 켜짐(1).
INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]

# 배울 규칙 세 가지. 각 목록은 위 네 입력에 대한 정답입니다.
#   AND: 두 스위치가 모두 켜졌을 때만 1
#   OR:  스위치가 하나라도 켜졌으면 1
#   XOR: 스위치가 정확히 하나만 켜졌을 때 1
RULES = {
    "AND": [0, 0, 0, 1],
    "OR": [0, 1, 1, 1],
    "XOR": [0, 1, 1, 0],
}


# %%
# 퍼셉트론: 입력마다 가중치를 곱하고, 편향을 더한 다음, 합계가 0보다 크면
# 1("발화")이라고 답합니다. 아니면 0이라고 답합니다.
def perceptron(x1, x2, w1, w2, b):
    total = w1 * x1 + w2 * x2 + b
    if total > 0:
        return 1
    return 0


# 로젠블랫의 학습 규칙. 예시 네 개를 차례로 봅니다. 틀릴 때마다, 맞히는 데
# 도움이 되었을 방향으로 가중치를 조금씩 움직입니다.
# 예시 네 개를 한 번 다 보는 것을 한 라운드(또는 "에포크")라고 합니다.
def train(answers, rounds=20, step=0.1):
    w1, w2, b = 0.0, 0.0, 0.0
    for round_number in range(1, rounds + 1):
        mistakes = 0
        for (x1, x2), answer in zip(INPUTS, answers):
            error = answer - perceptron(x1, x2, w1, w2, b)
            if error != 0:
                w1 = w1 + step * error * x1
                w2 = w2 + step * error * x2
                b = b + step * error
                mistakes = mistakes + 1
        if mistakes == 0:
            return w1, w2, b, round_number
    return w1, w2, b, None


# %%
# 규칙마다 퍼셉트론을 하나씩 학습시키고, 대답을 확인합니다.
learned = {}
for name, answers in RULES.items():
    w1, w2, b, rounds_needed = train(answers)
    learned[name] = (w1, w2, b, rounds_needed)
    predictions = []
    for x1, x2 in INPUTS:
        predictions.append(perceptron(x1, x2, w1, w2, b))
    print(f"{name}: right answers {answers}, perceptron says {predictions}")
    print(f"     weights w1 = {w1:.1f}, w2 = {w2:.1f}, bias b = {b:.1f}")
    if rounds_needed is None:
        print("     FAILED: still making mistakes after 20 rounds")
    else:
        print(f"     learned in {rounds_needed} rounds")

# %%
# 그림. 규칙마다 네 모서리 사이의 여러 점에 대해 퍼셉트론에게 묻고, 대답에 따라
# 점을 칠합니다(주황 = 1, 파랑 = 0). 두 색의 경계는 언제나 직선 하나입니다.
grid = [i / 20 for i in range(-10, 31)]          # -0.5, -0.45, ..., 1.5
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, name in zip(axes, RULES):
    w1, w2, b, rounds_needed = learned[name]
    xs, ys, colours = [], [], []
    for gx in grid:
        for gy in grid:
            xs.append(gx)
            ys.append(gy)
            colours.append("#ffc078" if perceptron(gx, gy, w1, w2, b) == 1 else "#bac8ff")
    ax.scatter(xs, ys, c=colours, s=30, marker="s", linewidths=0)
    for (x1, x2), answer in zip(INPUTS, RULES[name]):
        ax.scatter([x1], [x2], s=220, c="tab:red" if answer == 1 else "white",
                   edgecolors="black", zorder=3)
        ax.annotate(str(answer), (x1, x2), ha="center", va="center", fontsize=10,
                    color="white" if answer == 1 else "black", zorder=4)
    if rounds_needed is None:
        ax.set_title(f"{name}: never learned")
    else:
        ax.set_title(f"{name}: learned in {rounds_needed} rounds")
    ax.set_xlabel("switch 1 (x1)")
    ax.set_ylabel("switch 2 (x2)")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect("equal")
fig.suptitle("Orange area: perceptron says 1.  Red circle: the right answer is 1.", fontsize=10)
fig.tight_layout()
fig.savefig("perceptron_lines.png", dpi=110)  # script-only

# %%
# 해 보기: 네 번째 규칙으로 NAND(AND의 반대) "NAND": [1, 1, 1, 0]을 추가해 보세요.
# 퍼셉트론이 배울 수 있을까요? 빨간 원들을 한쪽에 모으는 직선 하나를 상상해서
# 먼저 판단한 다음, 셀들을 다시 실행해 보세요.
