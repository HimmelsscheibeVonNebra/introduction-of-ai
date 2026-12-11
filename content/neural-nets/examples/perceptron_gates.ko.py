# 퍼셉트론으로 만드는 논리 게이트
# 퍼셉트론은 입력마다 가중치를 곱하고, 편향과 함께 모두 더한 다음,
# 합계가 0보다 크면 1이라고 답합니다. 숫자를 손으로 고르면
# AND, OR, NAND가 됩니다. 퍼셉트론 하나로는 XOR을 못 하지만 두 층이면 할 수 있습니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt
import numpy as np

# %%
# 뉴런은 가중치를 준 투표입니다. 오늘 소풍을 갈까요?
# 사실마다 값은 1(예) 또는 0(아니오)입니다. 가중치는 그 사실이 얼마나 중요한지 말해 줍니다.
# 편향은 우리를 설득하기가 얼마나 어려운지입니다. 음수 편향은 "표가 많이 필요하다"는 뜻입니다.
weights = {"sunny": 3.0, "free time": 2.0, "friends come": 1.0}
bias = -4.0
days = {"Saturday": {"sunny": 1, "free time": 1, "friends come": 0},
        "Sunday": {"sunny": 0, "free time": 1, "friends come": 1}}
for day, facts in days.items():
    total = bias
    for fact, value in facts.items():
        total = total + weights[fact] * value      # 이 사실의 표를 더합니다
    print(f"{day}: total = {total:+.1f} -> {'go' if total > 0 else 'stay home'}")


def perceptron(x1, x2, w1, w2, b):
    # 입력의 가중합에 편향을 더합니다
    total = w1 * x1 + w2 * x2 + b
    # 계단 함수: 합계가 0보다 크면 1, 아니면 0이라고 답합니다
    return 1 if total > 0 else 0


# 입력이 두 개인 게이트가 받을 수 있는 네 가지 입력
inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]

# %%
# 게이트 세 개를 위해 손으로 고른 가중치와 편향: (w1, w2, b)
gates = {
    "AND": (0.5, 0.5, -0.7),
    "OR": (0.5, 0.5, -0.2),
    "NAND": (-0.5, -0.5, 0.7),
}
for name, (w1, w2, b) in gates.items():
    print(f"{name}: w1 = {w1}, w2 = {w2}, b = {b}")
    for x1, x2 in inputs:
        total = w1 * x1 + w2 * x2 + b
        print(f"  input ({x1}, {x2})   total = {total:+.1f}   answer = {perceptron(x1, x2, w1, w2, b)}")

# %%
# 퍼셉트론 하나로 XOR을 할 수 있을까요? -1.0부터 1.0까지 가중치와 편향을 모두 시도합니다.
# 0.1 간격이므로 게이트마다 21 x 21 x 21 = 9,261개의 서로 다른 퍼셉트론입니다.
values = np.round(np.arange(-1.0, 1.01, 0.1), 1)
targets = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0], "XOR": [0, 1, 1, 0]}
for name, target in targets.items():
    count = 0
    for w1 in values:
        for w2 in values:
            for b in values:
                answers = [perceptron(x1, x2, w1, w2, b) for x1, x2 in inputs]
                if answers == target:
                    count += 1
    print(f"{name:4}: {count:4} of {len(values) ** 3} perceptrons get all four inputs right")

# %%
# 두 층: 먼저 NAND와 OR을 나란히 놓고, 두 답을 AND로 합칩니다.
print("x1 x2 | NAND OR | XOR")
for x1, x2 in inputs:
    s1 = perceptron(x1, x2, *gates["NAND"])
    s2 = perceptron(x1, x2, *gates["OR"])
    y = perceptron(s1, s2, *gates["AND"])
    print(f" {x1}  {x2} |   {s1}   {s2} |  {y}")

# %%
# 그림: 퍼셉트론 하나는 직선 w1*x1 + w2*x2 + b = 0을 하나 긋습니다.
# 색칠한 점은 1, 속이 빈 점은 0이라고 답해야 합니다.
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
line_x = np.array([-0.5, 1.5])
panels = [("AND", ["AND"], targets["AND"]), ("OR", ["OR"], targets["OR"]),
          ("NAND", ["NAND"], targets["NAND"]), ("XOR: needs two lines", ["NAND", "OR"], targets["XOR"])]
for ax, (title, lines, target) in zip(axes, panels):
    for (x1, x2), t in zip(inputs, target):
        ax.scatter(x1, x2, s=140, color="tab:blue" if t == 1 else "white",
                   edgecolors="tab:blue", linewidths=2, zorder=3)
    for gate in lines:
        w1, w2, b = gates[gate]
        ax.plot(line_x, -(w1 * line_x + b) / w2, color="tab:orange", lw=2)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("gates.png", dpi=100)  # script-only

# %%
# 해 보기: AND의 편향을 -0.7에서 -0.2로 바꿔 보세요. 이제 어떤 게이트가 되나요?
# 해 보기: NOR(두 입력이 모두 0일 때만 1)의 가중치와 편향을 찾아 보세요.
