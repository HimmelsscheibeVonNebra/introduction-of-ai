# Detection boxes: IoU and non-maximum suppression by hand
# An object detector draws boxes around things. Two questions come up again and
# again: "how well does this box match the true box?" (IoU, intersection over
# union) and "the detector drew five boxes around one cat; keep only one" (NMS,
# non-maximum suppression). We do both with plain Python and draw the result.

# %%
import matplotlib

matplotlib.use("Agg")  # script-only: draw to a file when run outside a notebook
import matplotlib.pyplot as plt

# A box is (x1, y1, x2, y2): the left, top, right and bottom edges. The y axis points down.
box_a = (0, 0, 4, 4)
box_b = (2, 2, 6, 6)


# Area of a box = width * height.
def area(box):
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


# IoU = (area where the boxes overlap) / (area covered by at least one of them).
def iou(a, b, show=False):
    # The overlap is itself a box: its left edge is the larger of the two left edges,
    # its right edge the smaller of the two right edges, and the same for top and bottom.
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    # If the boxes do not touch, the width or height would be negative: use 0 instead.
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = area(a) + area(b) - inter          # the overlap was counted twice, so subtract it once
    if show:
        print(f"  overlap box: ({ix1}, {iy1}) to ({ix2}, {iy2}), area {inter}")
        print(f"  area A {area(a)} + area B {area(b)} - overlap {inter} = union {union}")
    return inter / union


# %%
# IoU by hand: A = (0,0,4,4) and B = (2,2,6,6) share a 2 x 2 square.
print("A and B:")
print("IoU =", round(iou(box_a, box_b, show=True), 4), "(= 4 / 28)")
print("a box with itself:", iou(box_a, box_a))
print("two boxes far apart:", iou(box_a, (10, 10, 14, 14)))

# %%
# Ground truth (the true boxes) and the detector's guesses, each with a confidence score.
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
# Non-maximum suppression: go through the guesses from the most to the least
# confident. Keep a guess unless it overlaps (IoU above the threshold) a guess we
# already kept; then it is probably the same object seen twice.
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
# The last guess (score 0.30) survived NMS because it overlaps nothing. A score
# threshold removes it. Real detectors use both: drop low scores, then run NMS.
final = [i for i in kept if guesses[i][1] >= 0.5]
print("after also dropping scores below 0.5:", final)
for i in final:
    best = max(truth, key=lambda name: iou(guesses[i][0], truth[name]))
    value = iou(guesses[i][0], truth[best])
    print(f"  guess {i} matches the {best}: IoU {value:.2f} -> {'correct' if value >= 0.5 else 'miss'}")

# %%
# Draw all guesses before NMS, and the survivors after.
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, title, chosen in [(axes[0], "all guesses", range(len(guesses))), (axes[1], "after NMS and score threshold", final)]:
    for name, (x1, y1, x2, y2) in truth.items():
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="green", linestyle="--", linewidth=2))
    for i in chosen:
        (x1, y1, x2, y2), score = guesses[i]
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="tab:red", linewidth=1.5))
        ax.text(x1, y1 - 1, f"{i}: {score}", color="tab:red", fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_ylim(100, 0)                       # y grows downwards, like in a picture
    ax.set_aspect("equal")
    ax.set_title(title)
axes[0].text(2, 98, "green dashed = true boxes, red = guesses (index: score)", fontsize=7)
fig.tight_layout()
fig.savefig("boxes.png", dpi=100)  # script-only
# notebook-only: plt.show()

# %%
# Try: set the NMS threshold to 0.3 and to 0.9. What happens to the duplicate boxes?
# Then draw a new guess that covers both the cat and the dog: what are its IoUs?
