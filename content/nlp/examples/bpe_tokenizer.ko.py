# 처음부터 만드는 바이트 페어 인코딩 (BPE)
# 언어 모델은 글자나 단어를 보지 않습니다. 토큰 ID라는 정수를 봅니다. 글을 조각내는
# 세 가지 방법을 살펴본 뒤, 거의 모든 현대 언어 모델이 쓰는 BPE 토크나이저를 만듭니다.

# %%
# 1단계: 컴퓨터 안에서 글은 이미 숫자입니다. UTF-8은 모든 글자를 1~4바이트
# (0~255 사이의 숫자)로 저장합니다.
for text in ["AI", "인공지능", "🤖"]:
    b = text.encode("utf-8")
    print(f"{text!r}: {len(text)} characters, {len(b)} bytes: {list(b)}")

# %%
# 2단계: 문장을 토큰으로 자르는 간단한 방법 두 가지.
sentence = "the learner is learning to relearn"
print("words     :", sentence.split())
print("characters:", list(sentence.replace(" ", "_")))

# %%
# 3단계: BPE는 작은 단어 모음(말뭉치)에서 조각들을 배웁니다.
from collections import Counter

corpus = (
    "low lower lowest slow slower slowly "
    "new newer newest renew renewal "
    "learn learner learning relearn unlearn "
    "agent agents agentic agency "
    "token tokens tokenizer tokenization"
).split()

# 단어마다 글자 하나하나의 나열로 시작하고, 끝을 표시하는 "_"를 붙입니다. 튜플은
# 바꿀 수 없는 리스트이고, Counter는 각 단어가 몇 번 나왔는지 기억하는 딕셔너리입니다.
words = Counter(tuple(w) + ("_",) for w in corpus)
print(len(corpus), "words, for example", list(words)[0])


# 모든 단어에서 이웃한 기호 쌍을 전부 셉니다.
# zip(symbols, symbols[1:])은 각 기호를 바로 다음 기호와 짝지어 줍니다.
def pair_counts(words):
    pairs = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


# 고른 쌍을 나오는 곳마다 붙입니다. 단어를 따라 걸으며, 그 쌍이 나오면 둘 대신
# 붙인 기호 하나를 씁니다.
def merge(words, pair):
    new = Counter()
    for symbols, freq in words.items():
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        new[tuple(out)] += freq
    return new


# %%
# 4단계: "가장 자주 나오는 쌍을 찾아 합치기"를 최대 30번 되풀이합니다.
# 두 번 이상 나오는 쌍이 없으면 일찍 멈춥니다.
merges = []
for step in range(30):
    pairs = pair_counts(words)
    best, count = pairs.most_common(1)[0]
    if count < 2:
        break
    words = merge(words, best)
    merges.append(best)
    if step < 10 or step % 5 == 0:
        print(f"merge {step + 1:2}: {best[0]!r} + {best[1]!r} -> {best[0] + best[1]!r}  (seen {count} times)")

vocab = sorted({s for symbols in words for s in symbols}, key=lambda s: (-len(s), s))
print(f"\n{len(merges)} merges learned; longest tokens: {vocab[:8]}")


# %%
# 5단계: 배운 순서대로 병합을 다시 적용해서 새 단어를 토큰으로 나눕니다.
def tokenize(word):
    symbols = list(word) + ["_"]
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i:i + 2] = [a + b]
            else:
                i += 1
    return symbols


for w in ["learning", "relearning", "newest", "slowest", "tokenizers", "agentless", "robot"]:
    print(f"{w:12} -> {tokenize(w)}")

# %%
# 해 보기: 말뭉치에 한국어 단어 열 개(학습, 학습자, 학습하다, 재학습 ...)를
# 추가해 보세요. BPE는 어떤 조각을 배울까요? 그다음 range(30)을 range(60)으로
# 바꾸면 "learning"은 어떻게 될까요? 실제 토크나이저는 같은 아이디어를 글자 대신
# 바이트에 적용하고, 병합을 수만 번 합니다.
