# 모델이 베끼고 있을까? 글자 그대로의 겹침 재기
# 법원과 연구자는 모델의 출력이 학습 글을 한 단어도 바꾸지 않고 베꼈는지 묻습니다.
# 이것을 n-그램(연속한 n개 단어)으로 재고, 아주 작은 "언어 모델" 두 개를 학습시켜
# 어느 쪽이 드물게 나온 글을 외워 버리는지 봅니다.
# 여기 나오는 글은 모두 이 강의를 위해 지어낸 것입니다.

# %%
from collections import Counter, defaultdict

# 학습 글: 단어가 많이 겹치는 평범한 문장들, 그리고 딱 한 번만 나오는
# 드문 글 하나(지어낸 노래).
common = [
    "the river runs past the old mill and the children play by the water",
    "the old mill stands at the edge of the town and the wind turns its wheel",
    "in the morning the baker opens the shop and the town wakes up",
    "the children walk to school along the river and count the boats",
    "at night the town is quiet and the river sings under the bridge",
    "the teacher reads a story about the sea and the children listen",
    "the wind brings rain from the hills and the river rises",
    "the boats come home in the evening and the town lights its lamps",
]
song = ("the lantern keeper climbs the hill at night and sings to the sleeping town "
        "a quiet song of salt and silver that only the gulls remember")
# 학습 문장을 하나의 리스트로 합치고 크기를 봅니다.
# (len()은 리스트의 항목 수를 세고, .split()은 문장을 단어로 자릅니다.)
training = common + [song]
print(f"training text: {len(training)} sentences, the song has {len(song.split())} words")

# %%
# n-그램: 연속한 n개 단어. "the river runs past"의 3-그램은
# ("the", "river", "runs")와 ("river", "runs", "past")입니다. 베끼면 공유하는 n-그램이 많아지고,
# n이 길수록 우연히 겹치기는 어려워집니다.
def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


print("3-grams of 'the river runs past':", ngrams("the river runs past".split(), 3))


def overlap(output, source, n):
    # 출력의 n-그램 중 원본 어딘가에도 있는 것의 비율
    out = ngrams(output.split(), n)
    src = set(ngrams(source.split(), n))
    return sum(g in src for g in out) / len(out)


def longest_run(output, source):
    # 두 글에서 같은 순서로 나오는 가장 긴 단어 덩어리
    a, b = output.split(), source.split()
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best


# %%
# 먼저 손으로: 마지막 단어만 다른 원본과 출력.
# 출력에는 3-그램이 네 개 있고 그중 세 개가 원본에도 있습니다. 3/4 = 75%.
# 가장 긴 공통 덩어리는 "the old mill by the" = 5단어입니다.
tiny_source = "the old mill by the river"
tiny_output = "the old mill by the sea"
print(f"tiny example: 3-gram overlap {overlap(tiny_output, tiny_source, 3):.0%}, "
      f"longest run {longest_run(tiny_output, tiny_source)} words")

# %%
# 모델 출력 후보 세 가지를 노래와 비교합니다. 각각에 대해 n = 1, 2, 4, 8일 때
# 출력의 n-그램 중 노래에 있는 비율과, 가장 긴 공통 덩어리를 출력합니다.
# 베낀 글은 긴 n-그램에서도 높은 비율을 유지합니다.
candidates = {
    "copied (1 word changed)": song.replace("silver", "gold"),
    "paraphrased": ("every night the man who keeps the lamps walks up the hill and softly sings "
                    "over the town about the sea and its treasures which only the birds recall"),
    "unrelated": "at night the town is quiet and the children sleep while the river runs past the mill",
}
print(f"{'candidate':24s} {'1-gram':>7s} {'2-gram':>7s} {'4-gram':>7s} {'8-gram':>7s} {'longest run':>13s}")
for name, text in candidates.items():
    shares = [overlap(text, song, n) for n in (1, 2, 4, 8)]
    print(f"{name:24s} " + " ".join(f"{s:7.0%}" for s in shares) + f" {longest_run(text, song):6d} words")

# %%
# 아주 작은 언어 모델 두 개. 각 모델은 학습 글에서 k개 단어로 된 문맥 뒤에
# 어떤 단어가 오는지 세고, 늘 가장 흔한 다음 단어를 고릅니다.
def train(sentences, k):
    model = defaultdict(Counter)
    for sentence in sentences:
        words = sentence.split()
        for i in range(len(words) - k):
            context = tuple(words[i:i + k])
            model[context][words[i + k]] += 1
    return model


def generate(model, prompt, k, max_words=25):
    words = prompt.split()
    for _ in range(max_words):
        followers = model.get(tuple(words[-k:]))
        if not followers:  # 처음 보는 문맥이면 멈춥니다
            break
        words.append(followers.most_common(1)[0][0])
    return " ".join(words)


# %%
# 추출 시험: 각 모델에게 노래의 첫 단어들을 주고, 노래를 한 단어도 틀리지 않고
# 이어 가는지 봅니다. 문맥이 한 단어(k = 1)뿐인 모델은 노래를 평범한 문장과
# 구별하지 못하지만, 세 단어(k = 3)를 되돌아보는 모델은
# 구별할 수 있습니다.
for k in (1, 2, 3):
    model = train(training, k)
    prompt = " ".join(song.split()[:k])
    text = generate(model, prompt, k)
    continuation = " ".join(text.split()[k:])
    print(f"\nmodel with {k}-word context ({len(model)} contexts), prompt '{prompt}':")
    print("  " + text)
    print(f"  longest run copied from the song (words): {longest_run(continuation, song)}, "
          f"4-gram overlap: {overlap(continuation, song, 4):.0%}")

# %%
# 해 보기: 학습 글에 노래를 한 번 더 넣거나, "at night and"가 들어 있는 평범한 문장을
# 넣어 보세요. 어느 모델이 여전히 노래를 반복하나요? 왜 그럴까요?
