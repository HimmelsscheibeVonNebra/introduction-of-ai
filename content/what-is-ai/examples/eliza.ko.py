# 작은 ELIZA
# 조지프 와이젠바움의 ELIZA(1966)는 글자 규칙 몇 개만으로 심리 상담사를 흉내 냈는데도,
# 사람들은 이해받는다고 느꼈습니다. 규칙을 읽고 대화를 실행한 다음, 직접 판단해 보세요.
# 이 프로그램은 지능이 있을까요?

# %%
# 규칙 1: 문장이 이 단어들로 "시작하면", 나머지 부분을 대답에 다시 씁니다.
# 규칙 하나는 짝 하나입니다: (찾을 시작 부분, 대답 후보 목록).
# 대답 안의 {}는 문장의 나머지 부분이 끼워질 자리입니다.
START_RULES = [
    ("i need ", ["Why do you need {}?", "Would it really help you to get {}?"]),
    ("i am ", ["How long have you been {}?", "Why do you think you are {}?"]),
    ("i feel ", ["Tell me more about feeling {}.", "Do you often feel {}?"]),
]

# 규칙 2: 문장 어디에든 이 단어가 "들어 있으면", 정해진 대답을 합니다.
WORD_RULES = [
    ("mother", "Tell me more about your family."),
    ("because", "Is that the real reason?"),
]

# 나머지 모든 문장에 쓰는 대답. ELIZA는 이 둘을 번갈아 씁니다.
DEFAULT_REPLIES = ["Please go on.", "I see. And what does that tell you?"]

# "I"와 "you"를 서로 바꾸는 사전. 그래서 "my exam"이 "your exam"으로 돌아옵니다.
SWAP = {"i": "you", "me": "you", "my": "your", "am": "are",
        "you": "I", "your": "my", "myself": "yourself"}


# %%
# 글 속의 대명사를 한 단어씩 바꿉니다.
def swap_pronouns(text):
    new_words = []
    for word in text.split():
        new_words.append(SWAP.get(word, word))
    return " ".join(new_words)


# 대답을 고릅니다. `turn`은 지금까지 나온 줄의 번호(0, 1, 2, ...)여서,
# ELIZA가 한 규칙의 대답들을 번갈아 쓸 수 있게 해 줍니다.
def respond(sentence, turn):
    # 소문자로 바꾸고, 끝에 붙은 마침표나 느낌표를 떼어 냅니다.
    sentence = sentence.lower().strip(".! ")
    # 규칙을 위에서부터 차례로 시도합니다. 처음으로 맞는 규칙이 이깁니다.
    for start, replies in START_RULES:
        if sentence.startswith(start):
            rest = sentence[len(start):]
            reply = replies[turn % len(replies)]
            return reply.format(swap_pronouns(rest))
    for word, reply in WORD_RULES:
        if word in sentence.split():
            return reply
    if sentence.endswith("?"):
        return "Why do you ask that?"
    return DEFAULT_REPLIES[turn % len(DEFAULT_REPLIES)]


# %%
# 대화 하나. ELIZA가 한 줄씩 차례로 대답합니다.
conversation = [
    "I am worried about my AI exam.",
    "I need more time to study.",
    "Because my mother wants me to get an A.",
    "I feel nobody understands me.",
    "Do you understand me?",
    "The weather is nice today.",
]
for turn, line in enumerate(conversation):
    print("You:  ", line)
    print("ELIZA:", respond(line, turn))
    print()

# %%
# 같은 규칙이 속아 넘어가는 모습. ELIZA는 어떤 단어의 뜻도 모릅니다.
tricky = [
    "I am a computer program.",
    "I need you to stop asking questions.",
    "What is 2 + 2?",
]
for turn, line in enumerate(tricky):
    print("You:  ", line)
    print("ELIZA:", respond(line, turn))
    print()

# %%
# 해 보기: "i can't "로 시작하는 문장을 위한 규칙을 START_RULES에, "computer"라는
# 단어를 위한 규칙을 WORD_RULES에 추가해 보세요. 그다음 ELIZA를 바보처럼 보이게
# 만드는 문장을 직접 세 개 써 보세요.
