# 다음 토큰 고르기: 탐욕, 온도, top-k, top-p
# 언어 모델은 가능한 다음 단어마다 확률을 줍니다. 그중 어떤 단어를 실제로 쓸지는 "디코딩 규칙"이
# 정합니다. 먼저 단어 세 개로 손계산을 해 보고, 작은 단어 모델을 만든 뒤 글 전체에서 규칙들을 비교합니다.

# %%
import numpy as np

# 먼저 손으로 해 봅시다. 모델이 "the" 다음에 올 후보 단어 세 개에 점수를 매겼습니다. 이 날것의
# 점수를 로짓(logit)이라고 합니다. 점수가 높을수록 더 그럴듯하지만, 아직 확률은 아닙니다.
words = ["robot", "lab", "map"]
logits = np.array([2.0, 1.0, 0.5])


# 소프트맥스는 점수를 확률로 바꿉니다. 점수마다 e의 거듭제곱을 구하고, 합이 1이 되도록 전체
# 합으로 나눕니다. 온도 T는 그 전에 점수를 나누는 숫자입니다.
def softmax_with_temperature(scores, T):
    z = np.exp(scores / T)
    return z / z.sum()


# 온도가 낮으면 선택이 뾰족해지고, 높으면 평평해집니다.
for T in [0.5, 1.0, 2.0]:
    probs = softmax_with_temperature(logits, T)
    print(f"T = {T}: " + ", ".join(f"{w} {p:.2f}" for w, p in zip(words, probs)))

# %%
# 이제 아주 작은 언어 모델입니다. 바로 앞 단어만 보고, 몇 문장에서 그 뒤에 어떤 단어가
# 나왔는지 세어 둡니다(이런 모델을 "바이그램" 모델이라고 합니다).
from collections import Counter, defaultdict

text = (
    "the robot reads the map and plans a route . the robot follows the route to the lab . "
    "the lab is quiet and the robot waits for a student . a student asks the robot a question . "
    "the robot answers the question and the student smiles . the student writes a report . "
    "the report explains the route and the map . the map shows the lab and the library . "
    "a robot in the library reads a book about maps . the book explains how robots plan ."
).split()
vocab = sorted(set(text))
counts = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    counts[a][b] += 1

# 예: "the" 뒤에 어떤 단어가 몇 번 나왔을까요?
print("words seen after 'the':", dict(counts["the"]))


# 세어 둔 횟수를 모든 어휘 단어의 로그 확률로 바꿉니다. 횟수마다 0.02를 더해서, 한 번도 본 적
# 없는 단어도 0이 아닌 아주 작은 확률을 갖게 합니다(스무딩이라고 부릅니다).
def next_logits(word):
    c = np.array([counts[word][w] for w in vocab], dtype=float) + 0.02
    return np.log(c / c.sum())


# %%
# 모든 디코딩 규칙을 한 함수에 담았습니다. 점수를 받아서 고른 단어의 번호를 돌려줍니다.
def decode(logits, rule, rng, T=1.0, k=5, p=0.9):
    # 탐욕(greedy): 항상 가장 높은 점수 하나를 고릅니다. 무작위가 전혀 없습니다.
    if rule == "greedy":
        return int(np.argmax(logits))
    # 나머지 규칙은 먼저 온도를 적용하고 소프트맥스를 합니다(최댓값을 먼저 빼 두면 숫자가 너무
    # 커지는 것을 막을 수 있고, 결과는 달라지지 않습니다).
    z = logits / T
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    # top-k: 가장 확률이 높은 k개 단어만 남기고 나머지는 0으로 만듭니다.
    if rule == "top-k":
        keep = np.argsort(probs)[-k:]
        mask = np.zeros_like(probs)
        mask[keep] = 1
        probs = probs * mask
    # top-p: 확률이 높은 순서로 세우고, 확률의 합이 p에 닿을 때까지의 단어만 남깁니다.
    elif rule == "top-p":
        order = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[order])
        cutoff = order[: np.searchsorted(cum, p) + 1]
        mask = np.zeros_like(probs)
        mask[cutoff] = 1
        probs = probs * mask
    # 남은 확률의 합이 다시 1이 되도록 맞춘 뒤, 주사위를 굴려 하나를 뽑습니다.
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


# 한 단계를 자세히 봅니다. "the" 뒤에 올 수 있는 단어는 무엇이고, 온도는 1등 단어의 확률을
# 어떻게 바꿀까요?
l = next_logits("the")
pr = np.exp(l)
top = np.argsort(pr)[::-1][:6]
print("P(next | 'the'):", ", ".join(f"{vocab[i]} {pr[i]:.2f}" for i in top))
for T in [0.5, 1.0, 2.0]:
    z = np.exp(l / T)
    z /= z.sum()
    # 엔트로피는 확률이 얼마나 퍼져 있는지 재는 숫자입니다. 클수록 더 불확실합니다.
    print(f"  temperature {T}: top word {z.max():.2f}, entropy {-(z * np.log(z)).sum():.2f} nats")

# %%
# 글 만들기: "the"에서 시작해서, 고른 규칙으로 다음 단어를 계속 뽑아 이어 붙입니다.
def generate(rule, seed, n=25, **kw):
    rng = np.random.default_rng(seed)
    w, out = "the", ["the"]
    for _ in range(n):
        w = vocab[decode(next_logits(w), rule, rng, **kw)]
        out.append(w)
    return out


# 다양성 점수: 글 속 단어 쌍 중 서로 다른 쌍의 비율입니다. 1.0이면 반복되는 쌍이 없고,
# 낮으면 같은 말을 계속 되풀이한다는 뜻입니다.
def distinct2(words):
    bigrams = list(zip(words, words[1:]))
    return len(set(bigrams)) / len(bigrams)


# 다섯 가지 설정을 해 봅니다. 운이 아니도록 각각 글 20개(시드 0~19)를 만듭니다.
settings = [("greedy", {}), ("sample T=0.7", {"T": 0.7}), ("sample T=1.5", {"T": 1.5}),
            ("top-k k=3", {"k": 3}), ("top-p p=0.9", {"p": 0.9})]
for name, kw in settings:
    rule = name.split()[0] if name.split()[0] in ("greedy", "top-k", "top-p") else "sample"
    samples = [generate(rule, s, **kw) for s in range(20)]
    d2 = np.mean([distinct2(s) for s in samples])
    unique = len({" ".join(s) for s in samples})
    print(f"\n{name:13} distinct bigrams {d2:.2f}, {unique:2}/20 different texts")
    print("   ", " ".join(samples[0]))

# %%
# 탐욕 디코딩은 언제나 가장 그럴듯한 단어 하나만 고르기 때문에 반복에 빠지고, 실행할 때마다
# 결과가 똑같습니다. 낮은 온도는 안전하지만 단조롭고, 높은 온도는 다양하지만 말이 흐트러집니다.
# 확률이 낮은 단어들이 모이면 합쳐서 꽤 큰 확률이 되기 때문입니다. top-k와 top-p(핵 표본추출)는
# 이 긴 꼬리를 잘라 내고 다양성은 지킵니다. 챗봇은 보통 온도와 top-p를 조절하게 해 주며,
# 매번 같은 결과가 필요하면 온도를 0으로 둡니다.
# 해 보기: top-p를 p = 0.5와 p = 0.99로 바꿔 보세요. 가장 좋은 지점은 어디인가요?
