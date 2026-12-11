# 탐지 상자: 손으로 하는 IoU와 비최댓값 억제
# 객체 탐지기는 물체 둘레에 상자를 그립니다. 두 가지 질문이 자꾸 나옵니다.
# "이 상자는 정답 상자와 얼마나 잘 맞나?"(IoU, 합집합 분의 교집합)와
# "탐지기가 고양이 하나에 상자를 다섯 개 그렸으니 하나만 남기자"(NMS,
# 비최댓값 억제)입니다. 둘 다 평범한 Python으로 계산하고 결과를 그림으로 그립니다.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: 노트북 밖에서 실행하면 그림을 파일로 저장
import matplotlib.pyplot as plt

# 상자는 (x1, y1, x2, y2), 즉 왼쪽, 위, 오른쪽, 아래 가장자리입니다. y축은 아래로 향합니다.
box_a = (0, 0, 4, 4)
box_b = (2, 2, 6, 6)


# 상자의 넓이 = 너비 * 높이.
def area(box):
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


# IoU = (두 상자가 겹친 넓이) / (적어도 한 상자가 덮는 넓이).
def iou(a, b, show=False):
    # 겹친 부분도 상자입니다. 왼쪽 가장자리는 두 왼쪽 가장자리 중 큰 쪽,
    # 오른쪽 가장자리는 두 오른쪽 가장자리 중 작은 쪽이고, 위와 아래도 같은 식입니다.
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    # 상자가 닿지 않으면 너비나 높이가 음수가 되므로 0으로 바꿉니다.
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = area(a) + area(b) - inter          # 겹친 부분이 두 번 세어졌으니 한 번 뺍니다
    if show:
        print(f"  overlap box: ({ix1}, {iy1}) to ({ix2}, {iy2}), area {inter}")
        print(f"  area A {area(a)} + area B {area(b)} - overlap {inter} = union {union}")
    return inter / union


# %%
# 손으로 하는 IoU: A = (0,0,4,4)와 B = (2,2,6,6)는 2 x 2 정사각형을 공유합니다.
print("A and B:")
print("IoU =", round(iou(box_a, box_b, show=True), 4), "(= 4 / 28)")
print("a box with itself:", iou(box_a, box_a))
print("two boxes far apart:", iou(box_a, (10, 10, 14, 14)))

# %%
# 정답(진짜 상자)과 탐지기의 추측. 추측마다 확신 점수가 붙어 있습니다.
truth = {"cat": (10, 10, 50, 50), "dog": (60, 30, 100, 80)}
guesses = [
    ((12, 11, 52, 49), 0.95),
    ((8, 14, 48, 54), 0.80),
    ((14, 8, 56, 46), 0.60),
    ((62, 32, 98, 82), 0.90),
    ((58, 26, 104, 76), 0.70),
    ((30, 60, 70, 95), 0.30),
]
print("IoU of every guess with every true box:")
for number, (box, score) in enumerate(guesses):
    ious = {name: round(iou(box, t), 2) for name, t in truth.items()}
    print(f"  guess {number} (score {score}): {ious}")


# %%
# 비최댓값 억제: 가장 확신하는 추측부터 가장 덜 확신하는 추측까지 차례로 봅니다.
# 이미 남긴 추측과 많이 겹치면(IoU가 기준보다 크면) 같은 물체를 두 번 본 것일
# 가능성이 높으니 버리고, 아니면 남깁니다.
def nms(guesses, threshold=0.5):
    order = sorted(range(len(guesses)), key=lambda i: guesses[i][1], reverse=True)
    kept = []
    for i in order:
        box, score = guesses[i]
        overlaps = [iou(box, guesses[j][0]) for j in kept]
        if all(o <= threshold for o in overlaps):
            kept.append(i)
            print(f"  keep guess {i} (score {score})")
        else:
            print(f"  drop guess {i} (score {score}): IoU with a kept box is {max(overlaps):.2f}")
    return kept


print("NMS with threshold 0.5:")
kept = nms(guesses)
print("kept:", kept)

# %%
# 마지막 추측(점수 0.30)은 아무것과도 겹치지 않아 NMS를 통과했습니다. 점수 기준이
# 이것을 없앱니다. 실제 탐지기는 둘 다 씁니다. 낮은 점수를 버린 뒤 NMS를 합니다.
final = [i for i in kept if guesses[i][1] >= 0.5]
print("after also dropping scores below 0.5:", final)
for i in final:
    best = max(truth, key=lambda name: iou(guesses[i][0], truth[name]))
    value = iou(guesses[i][0], truth[best])
    print(f"  guess {i} matches the {best}: IoU {value:.2f} -> {'correct' if value >= 0.5 else 'miss'}")

# %%
# NMS 전의 모든 추측과 NMS 뒤에 살아남은 추측을 그립니다.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, title, chosen in [(axes[0], "all guesses", range(len(guesses))), (axes[1], "after NMS and score threshold", final)]:
    for name, (x1, y1, x2, y2) in truth.items():
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="green", linestyle="--", linewidth=2))
    for i in chosen:
        (x1, y1, x2, y2), score = guesses[i]
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="tab:red", linewidth=1.5))
        ax.text(x1, y1 - 1, f"{i}: {score}", color="tab:red", fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_ylim(100, 0)                       # y는 사진처럼 아래로 커집니다
    ax.set_aspect("equal")
    ax.set_title(title)
axes[0].text(2, 98, "green dashed = true boxes, red = guesses (index: score)", fontsize=7)
fig.tight_layout()
fig.savefig("boxes.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# 해 보기: NMS 기준을 0.3과 0.9로 바꿔 보세요. 겹치는 상자들은 어떻게 되나요?
# 그다음 고양이와 개를 모두 덮는 새 추측을 만들어 보세요. IoU는 얼마인가요?
