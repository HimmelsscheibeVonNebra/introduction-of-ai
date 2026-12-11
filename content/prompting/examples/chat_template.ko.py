# 모델이 실제로 보는 것: 채팅 템플릿과 문맥 예산
# 채팅은 역할(system, user, assistant)이 붙은 메시지의 목록입니다. 하지만 모델이 읽는 것은 토큰이
# 길게 이어진 "하나의" 줄입니다. 채팅 템플릿이 메시지들을 특수 표지 토큰을 넣어 그 한 줄로
# 펼칩니다. 아래는 여러 오픈 모델이 쓰는 방식(ChatML 비슷한 형태)을 따랐고, 모델 계열마다 자기
# 형식이 따로 있어서 엉뚱한 형식을 쓰면 답이 나빠집니다.

# %%
import re

# 대화를 Python 리스트로 나타냅니다. 메시지 하나는 딕셔너리이고, 역할(role)과 내용(content)이 들어 있습니다.
messages = [
    {"role": "system", "content": "You are a teaching assistant for an AI course. Answer in two sentences."},
    {"role": "user", "content": "What is a KV cache?"},
    {"role": "assistant", "content": "It stores the attention keys and values of earlier tokens. "
                                     "New tokens then reuse them instead of recomputing the whole sequence."},
    {"role": "user", "content": "Why does it use so much memory?"},
]


# 템플릿: 메시지마다 시작 표지, 역할, 내용, 끝 표지를 차례로 씁니다. 맨 끝에는 도우미 차례의
# 시작 표지를 붙여서 모델이 "이제 내가 쓸 차례"임을 알게 합니다(생성 프롬프트). "\n"은 줄바꿈입니다.
def apply_template(messages, add_generation_prompt=True):
    text = ""
    for m in messages:
        text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return text


prompt = apply_template(messages)
print(prompt)

# %%
# 개수를 세기 위한 거친 토크나이저입니다. 진짜는 단어를 조각으로 쪼개지만(자연어처리 장 참고), 여기서는
# 표지, 단어, 문장부호, 줄바꿈이 각각 토큰 하나입니다. "re.findall" 뒤의 패턴이 "한 조각"이 무엇인지 정합니다.
SPECIAL = ["<|im_start|>", "<|im_end|>"]


def tokens(text):
    return re.findall(r"<\|im_start\|>|<\|im_end\|>|\w+|[^\w\s]|\n", text)


# 먼저 손으로: "What is a KV cache?"는 What / is / a / KV / cache / ? 로 6토큰입니다.
print("tokens of a short question:", tokens("What is a KV cache?"))
print("how many:", len(tokens("What is a KV cache?")))

# 이제 프롬프트 전체입니다. 토큰이 몇 개이고, 그중 특수 표지가 몇 개이며, 시스템 메시지만으로 몇 개일까요?
toks = tokens(prompt)
print(f"{len(toks)} tokens; special tokens: {sum(t in SPECIAL for t in toks)}; "
      f"the system message alone: {len(tokens(apply_template(messages[:1], False)))}")

# %%
# 문맥 창은 유한합니다. 대화가 예산을 넘으면 무언가를 버려야 합니다. 흔한 방침은 시스템 메시지와
# 가장 최근 차례는 꼭 남기고 가장 오래된 것부터 버리는(또는 요약하는) 것입니다. 먼저 질문과 답
# 30쌍으로 된 긴 가짜 대화를 만듭니다.
long_chat = [messages[0]]
for i in range(1, 31):
    long_chat.append({"role": "user", "content": f"Question {i}: explain topic number {i} of the course in detail please."})
    long_chat.append({"role": "assistant", "content": f"Answer {i}: here is a two-sentence explanation of topic {i}. It covers the key idea."})
long_chat.append({"role": "user", "content": "Which topic did I ask about first?"})


# 대화를 토큰 예산에 맞춥니다. 메시지를 최신 것부터 거꾸로 훑으면서, 전체 길이(답을 쓸 여유를
# 더한 값)가 예산 안에 있는 동안 계속 담습니다. 처음으로 안 들어가는 메시지에서 멈춥니다.
def fit_to_budget(msgs, budget, reserve_for_answer=50):
    system, rest = msgs[0], msgs[1:]
    kept = []
    for m in reversed(rest):
        trial = [system] + [m] + kept
        if len(tokens(apply_template(trial))) + reserve_for_answer > budget:
            break
        kept.insert(0, m)
    return [system] + kept


# 예산 세 가지를 시험하고, 모델이 아직 볼 수 있는 가장 오래된 질문이 무엇인지 알려 줍니다.
for budget in [4000, 1000, 400]:
    fitted = fit_to_budget(long_chat, budget)
    first_user = next(m["content"][:12] for m in fitted if m["role"] == "user")
    print(f"budget {budget:4}: keeps {len(fitted) - 1:2} of {len(long_chat) - 1} messages, "
          f"{len(tokens(apply_template(fitted))):4} tokens; earliest question still visible: {first_user!r}")

# %%
# 예산이 400토큰이면 모델은 "Question 1"을 더 이상 볼 수 없어서 "내가 맨 처음 무슨 주제를 물었지?"에
# 정직하게 답할 수 없습니다. 그런데도 자신 있게 답할 수 있습니다. 챗봇의 "기억" 기능은 이 위에
# 만들어집니다. 버려진 차례를 짧은 메모로 요약하거나, 사실을 따로 저장해 두었다가 필요할 때
# 검색해 옵니다(RAG 장 참고).
# 해 보기: fit_to_budget이 첫 번째 user 메시지도 항상 남기도록 바꿔 보세요. 비용은 얼마이고, 언제 그럴 가치가 있을까요?
