# 모두 합치기: 단어 세기
# 컴퓨터가 글을 "읽는" 방법을 처음 맛봅니다. 글을 단어로 쪼개고, 딕셔너리로
# 단어를 셉니다. 이 장에서 배운 것을 모두 씁니다.

# %%
text = "the cat sat on the mat and the dog sat on the log"
words = text.split()
print(words)
print(len(words), "words")

# %%
# 딕셔너리로 단어마다 셉니다: 단어 -> 지금까지 본 횟수.
counts = {}
for w in words:
    if w in counts:
        counts[w] = counts[w] + 1
    else:
        counts[w] = 1
print(counts)

# %%
# (단어, 횟수) 짝을 횟수가 큰 순서로 정렬하고, 글자로 막대그래프를 그립니다.
pairs = list(counts.items())
print("first pairs:", pairs[:3])
pairs = sorted(pairs, key=lambda pair: pair[1], reverse=True)
for word, n in pairs[:4]:
    print(f"{word:4} {'#' * n} {n}")

# %%
# 함수로 감싸면 어떤 글에도 쓸 수 있습니다.
def count_words(text):
    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts


print(count_words("To be or not to be"))

# %%
# 해 보기: 좋아하는 문장의 단어를 세어 보세요. "cat,"과 "cat"은 같은 단어로
# 세어질까요? (힌트: text.replace(",", "")는 쉼표를 지웁니다.)
