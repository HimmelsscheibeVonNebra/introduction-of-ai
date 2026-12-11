# 퓨샷 프롬프트: 패턴을 따라 하는 모델
# 퓨샷 프롬프트는 진짜 질문 앞에 "입력 -> 출력" 예시 몇 개를 보여 줍니다. 진짜 LLM은 그 패턴을 따라
# 합니다(문맥 속 학습이라고 합니다). 예시의 실수까지 따라 합니다. 주의: 여기에는 진짜 LLM이
# 없습니다. `copycat_model`은 가장 비슷한 예시와 같은 라벨을 붙이는 대본 있는 대역이고, 예시가
# 답을 어떻게 바꾸는지를 인터넷 없이 되풀이해서 보여 주기에 충분합니다.

# %%
# 과제: 학생의 질문에 "logistics"(일정, 강의실, 성적), "concept"(개념), "code"(프로그램) 중 하나의
# 라벨을 붙입니다. 예시는 (질문, 라벨) 쌍입니다.
EXAMPLES = [
    ("when is the midterm exam", "logistics"),
    ("which room is the lecture in", "logistics"),
    ("can i submit the homework late", "logistics"),
    ("what does overfitting mean", "concept"),
    ("why does a larger model need more data", "concept"),
    ("what is the idea behind attention", "concept"),
    ("my python loop raises an index error", "code"),
    ("how do i print a numpy array shape", "code"),
    ("why does my function return none", "code"),
]


# 프롬프트 글을 만듭니다. 지시문, 그다음 예시마다 "Question: ... / Label: ...", 마지막에 라벨을 빈칸으로
# 남긴 새 질문을 붙입니다. 빈칸은 모델이 채웁니다.
def build_prompt(examples, question):
    lines = ["Label each question as logistics, concept or code."]
    for q, label in examples:
        lines.append(f"Question: {q}\nLabel: {label}")
    lines.append(f"Question: {question}\nLabel:")
    return "\n\n".join(lines)


# 제로샷(예시 없음)과 쓰리샷(라벨마다 예시 하나)을 비교합니다. 프롬프트가 크면 읽을 토큰이 늘고
# 비용도 늘어서 예시는 공짜가 아닙니다.
question = "what time does the lab open"
print(build_prompt([], question))
print("-" * 40)
print(build_prompt([EXAMPLES[0], EXAMPLES[3], EXAMPLES[6]], question))
print("words in the prompt: zero-shot", len(build_prompt([], question).split()),
      "| three-shot", len(build_prompt([EXAMPLES[0], EXAMPLES[3], EXAMPLES[6]], question).split()))

# %%
# 대역 모델입니다. 짧은 단어는 무시하고, 질문을 예시마다 비교해서 겹치는 단어 수를 세고, 겹치는
# 단어가 가장 많은 예시의 라벨을 그대로 따라 합니다. 예시가 없으면 따라 할 것이 없어서 "unknown"이라고
# 합니다. 동점이면 나중 예시가 이기는데, 진짜 모델이 마지막에 읽은 것을 더 따르는 경향과 조금 닮았습니다.
STOP = {"a", "the", "is", "do", "i", "my", "to", "in", "does", "what", "how", "why", "can", "of"}


def words(text):
    return {w for w in text.lower().split() if w not in STOP}


def copycat_model(examples, question):
    best_label, best_score = "unknown", 0
    for q, label in examples:
        score = len(words(q) & words(question))
        if score >= best_score and score > 0:
            best_label, best_score = label, score
    return best_label


# 새 질문 12개와 정답 라벨(채점에 쓸 정답지)입니다.
TEST = [
    ("when is the final exam", "logistics"), ("which room is the lab session in", "logistics"),
    ("is the homework due friday", "logistics"), ("when are the office hours", "logistics"),
    ("what does a loss function mean", "concept"), ("why does attention need more memory", "concept"),
    ("what is the idea of regularization", "concept"), ("what does bias mean in a model", "concept"),
    ("my function raises an index error", "code"), ("how do i print the shape of a list", "code"),
    ("why does my loop return none", "code"), ("my numpy array has the wrong shape", "code"),
]


def accuracy(examples):
    right = sum(copycat_model(examples, q) == label for q, label in TEST)
    return right / len(TEST)


# 모델에게 예시를 0개, 3개, 6개, 9개 줄 때의 정확도입니다(라벨이 골고루 섞이는 순서로 고릅니다).
balanced = [EXAMPLES[i] for i in [0, 3, 6, 1, 4, 7, 2, 5, 8]]
for n in [0, 3, 6, 9]:
    print(f"{n} examples: accuracy {accuracy(balanced[:n]):.2f}")

# %%
# 예시는 오히려 잘못 이끌 수도 있습니다. 예시 9개를 복사하되, 시험 질문과 많이 겹치는 "which room is the
# lecture in"의 라벨을 "code"로 뒤집습니다. 따라쟁이는 실수도 충실히 따라 하므로, 강의실 질문이
# 이제 틀린 라벨을 받습니다.
spoiled = [(q, "code" if q == "which room is the lecture in" else label) for q, label in balanced]
print(f"9 examples, one wrong label: accuracy {accuracy(spoiled):.2f}")
print("question:", TEST[1][0])
print("  with the correct examples ->", copycat_model(balanced, TEST[1][0]))
print("  with the spoiled example  ->", copycat_model(spoiled, TEST[1][0]))

# 순서도 영향을 줍니다. 같은 예시 9개를 거꾸로 놓으면 동점일 때의 결과가 달라질 수 있습니다.
print(f"same 9 examples, reversed order: accuracy {accuracy(balanced[::-1]):.2f}")

# %%
# 예시가 충분해질 때까지는 많을수록 도움이 되었고, 틀린 예시 하나가 정확도를 깎았으며, 예시의 순서가
# 결과를 바꾸었습니다. 진짜 LLM은 이 따라쟁이보다 훨씬 유연하지만 교훈은 그대로입니다. 올바르고,
# 다양하고, 돌려받고 싶은 형식으로 쓰인 예시를 고르고, 처음 보는 질문으로 프롬프트를 시험하세요.
# 해 보기: 예시 하나를 망치기 전에 순서를 거꾸로 해 보거나, 예시 두 개짜리 네 번째 라벨 "other"를 추가해
# 보세요. 정확도는 어떻게 움직이나요?
