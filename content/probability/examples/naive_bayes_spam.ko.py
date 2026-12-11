# 처음부터 만드는 나이브 베이즈 스팸 필터
# 이름표가 붙은 메시지 아홉 개에서 단어를 세기만 해서 배우고, 베이즈 정리로 새 메시지에
# 점수를 매깁니다. "나이브(순진)"란, 메시지의 종류를 알면 그 안의 단어들이 서로
# 독립적으로 나타난다고 (실제로는 아니지만) 가정한다는 뜻입니다.

# %%
import math
from collections import Counter

# 학습 데이터: (이름표, 메시지). "ham"은 정상적인, 받고 싶은 메시지입니다.
TRAIN = [
    ("spam", "win a free prize now"),
    ("spam", "free money claim your prize"),
    ("spam", "cheap pills free shipping now"),
    ("spam", "you won a free vacation claim now"),
    ("ham",  "meeting moved to monday morning"),
    ("ham",  "can you review my draft before the meeting"),
    ("ham",  "lunch on monday with the project team"),
    ("ham",  "the lecture notes are now online"),
    ("ham",  "please send the project report by friday"),
]

# %%
# 1단계: 세기. 종류별 메시지가 몇 개인지, 그리고 각 단어가 종류별로 몇 번
# 나오는지 셉니다. "학습"은 이게 전부입니다.
class_counts = Counter(label for label, text in TRAIN)
word_counts = {"spam": Counter(), "ham": Counter()}
for label, text in TRAIN:
    word_counts[label].update(text.split())
vocab = sorted(set(word_counts["spam"]) | set(word_counts["ham"]))

print("messages per class:", dict(class_counts))
print("words in spam:", sum(word_counts["spam"].values()), "| words in ham:", sum(word_counts["ham"].values()))
print("different words (the vocabulary):", len(vocab))
print("'free' appears", word_counts["spam"]["free"], "times in spam and", word_counts["ham"]["free"], "times in ham")

# %%
# 2단계: 센 값을 확률로 바꿉니다. 라플라스 평활은 모든 횟수에 1을 더해서,
# 한 종류에서 본 적 없는 단어도 0이 아니라 작은 확률을 갖게 합니다.
def p_word(word, label):
    n_words = sum(word_counts[label].values())
    return (word_counts[label][word] + 1) / (n_words + len(vocab))


for w in ["free", "meeting", "pizza"]:
    print(f"P({w} | spam) = {p_word(w, 'spam'):.4f}   P({w} | ham) = {p_word(w, 'ham'):.4f}")

# %%
# 3단계: 메시지 하나를 손으로 채점합니다. 사전 확률 P(종류)에서 시작해서,
# 메시지의 모든 단어마다 P(단어 | 종류)를 곱합니다.
prior = {label: class_counts[label] / len(TRAIN) for label in class_counts}
message = "claim your free prize"
score = dict(prior)
print(f"start with the priors:  spam {score['spam']:.3f}   ham {score['ham']:.3f}")
for w in message.split():
    for label in score:
        score[label] = score[label] * p_word(w, label)
    print(f"after '{w}':".ljust(22), f"spam {score['spam']:.2e}   ham {score['ham']:.2e}")
total = score["spam"] + score["ham"]
print(f"P(spam | message) = {score['spam']:.2e} / {total:.2e} = {score['spam'] / total:.3f}")

# %%
# 4단계: 왜 로그를 쓸까요? 작은 수를 많이 곱하면 결국 0.0이 되지만 (컴퓨터가
# 자릿수를 다 씁니다), 로그를 더하면 그렇지 않습니다.
product = 1.0
log_sum = 0.0
for _ in range(400):
    product = product * 0.01
    log_sum = log_sum + math.log(0.01)
print("0.01 multiplied 400 times:", product)
print("the sum of 400 logarithms:", round(log_sum, 1))

# %%
# 5단계: 곱하는 대신 로그를 더하는 완성된 분류기.
def classify(text):
    log_score = {}
    for label in class_counts:
        log_score[label] = math.log(prior[label])
        for w in text.split():
            log_score[label] = log_score[label] + math.log(p_word(w, label))
    # 로그 점수를 다시 합이 1인 확률로 바꿉니다.
    top = max(log_score.values())
    back = {label: math.exp(s - top) for label, s in log_score.items()}
    total = sum(back.values())
    return {label: v / total for label, v in back.items()}


for text in ["claim your free prize",
             "project meeting on friday",
             "free lunch with the team on monday",
             "the notes are free to download now"]:
    probs = classify(text)
    label = "spam" if probs["spam"] > 0.5 else "ham"
    print(f"{probs['spam']:6.1%} spam  -> {label:4}  '{text}'")

# %%
# 어떤 단어가 가장 세게 밀까요? P(단어 | 스팸)과 P(단어 | 정상)을 비교합니다.
ratio = {w: p_word(w, "spam") / p_word(w, "ham") for w in vocab}
ranked = sorted(vocab, key=lambda w: ratio[w], reverse=True)
print("most spam-like:", [(w, round(ratio[w], 1)) for w in ranked[:5]])
print("most ham-like: ", [(w, round(ratio[w], 2)) for w in ranked[-5:]])

# %%
# 해 보기: p_word의 마지막 줄을 다음처럼 바꿔서 평활을 꺼 보세요.
#     return word_counts[label][word] / n_words
# 그리고 셀을 다시 실행하세요. 어떤 메시지가 망가지며, 그 이유는 무엇일까요?
