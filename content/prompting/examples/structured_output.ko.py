# 구조화된 출력: 검증하고, 고치기
# 프로그램에는 글이 아니라 데이터가 필요합니다. "이 필드들이 있는 JSON으로 답하라"고 하면 언어 모델은
# 대체로 따르지만 가끔 어깁니다. 앞뒤에 군더더기 글을 붙이거나, 쉼표를 하나 더 찍거나, 숫자를 글자로
# 쓰거나, 필드를 빼먹습니다. 믿을 만한 방법은 파싱하고, 스키마로 검증하고, 실패하면 정확한 오류
# 메시지를 되돌려 주며 고쳐 달라고 하되, 재시도 횟수에 한도를 두는 것입니다.
# 주의: 여기에는 진짜 LLM이 없습니다. `stand_in_model`은 진짜 모델이 하는 종류의 실수를 일부러 하는
# 대본 있는 대역이라서, 이 반복을 인터넷 없이 실행하고 시험할 수 있습니다.

# %%
import json
import random

# JSON은 데이터를 적는 글 형식입니다: {"이름": 값, ...}. json.loads는 그 글을 Python 딕셔너리로
# 바꾸고, 올바른 JSON이 아니면 오류를 냅니다. 먼저 손으로 해 봅니다.
print(json.loads('{"minutes": 45}'))
try:
    json.loads('{"minutes": 45,}')
except json.JSONDecodeError as e:
    print("trailing comma ->", e.msg)

# 스키마는 올바른 답이 어떻게 생겼는지 적어 둔 것입니다. 필드마다 자료형과 작은 검사 함수가 있습니다.
# 검사 함수는 "lambda v: ..."로 썼는데, 값 v를 받아 True나 False를 돌려주는 한 줄짜리 함수입니다.
SCHEMA = {
    "title": (str, lambda v: 0 < len(v) <= 80),
    "difficulty": (str, lambda v: v in {"easy", "medium", "hard"}),
    "minutes": (int, lambda v: 1 <= v <= 240),
    "topics": (list, lambda v: len(v) > 0 and all(isinstance(t, str) for t in v)),
}


# 검증기입니다. 답이 괜찮으면 (데이터, None)을, 아니면 (None, 오류 메시지)를 돌려줍니다.
# 1단계: 첫 "{"와 마지막 "}" 사이에서 JSON을 찾아 주변의 잡담은 무시합니다. 2단계: 파싱합니다.
# 3단계: 스키마의 필드를 하나씩 검사합니다. 4단계: 모르는 필드가 있으면 거절합니다.
def validate(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None, "No JSON object found. Reply with only a JSON object."
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        return None, f"Invalid JSON: {e.msg} at position {e.pos}."
    for field, (typ, check) in SCHEMA.items():
        if field not in data:
            return None, f"Missing field '{field}'."
        if not isinstance(data[field], typ) or isinstance(data[field], bool):
            return None, f"Field '{field}' must be of type {typ.__name__}, got {type(data[field]).__name__}."
        if not check(data[field]):
            return None, f"Field '{field}' has an invalid value: {data[field]!r}."
    extra = set(data) - set(SCHEMA)
    if extra:
        return None, f"Unexpected fields: {sorted(extra)}."
    return data, None


# %%
# 올바른 답 하나와, 진짜 모델이 내놓는 여섯 종류의 틀린 답입니다.
GOOD = '{"title": "Gradient descent", "difficulty": "medium", "minutes": 45, "topics": ["loss", "learning rate"]}'
MISTAKES = [
    'Sure! Here is the JSON:\n' + GOOD,
    '{"title": "Gradient descent", "difficulty": "medium", "minutes": 45, "topics": ["loss",],}',
    '{"title": "Gradient descent", "difficulty": "medium", "minutes": "forty-five", "topics": ["loss"]}',
    '{"title": "Gradient descent", "difficulty": "Medium", "minutes": 45, "topics": ["loss"]}',
    '{"title": "Gradient descent", "minutes": 45, "topics": ["loss"]}',
    'Gradient descent is a medium-difficulty topic that takes about 45 minutes.',
]

# 틀린 답마다 검증기를 돌려 보고 오류 메시지를 읽어 봅니다. 이 메시지를 모델에게 되돌려 줄 것입니다.
for reply in MISTAKES:
    data, error = validate(reply)
    print("valid" if data else error)


# 대역 모델: 60%는 맞게 답하고, 프롬프트에 오류 메시지가 들어 있으면 85%는 맞게 답합니다(진짜
# 모델도 무엇이 틀렸는지 들으면 나아집니다). 나머지는 위의 실수 중 하나를 무작위로 고릅니다.
# "rng"는 시드가 고정된 난수 생성기여서 실행할 때마다 같은 결과가 나옵니다.
def stand_in_model(prompt, rng):
    p_ok = 0.6 if "Your previous answer was invalid" not in prompt else 0.85
    return GOOD if rng.random() < p_ok else rng.choice(MISTAKES)


# 고치기 반복: 묻고, 검증하고, 틀렸으면 오류를 프롬프트에 덧붙여 다시 묻기를 최대 max_attempts번
# 합니다. 데이터(실패하면 None)와 쓴 시도 횟수를 돌려줍니다.
def ask(task, rng, max_attempts=3, verbose=False):
    prompt = task
    for attempt in range(1, max_attempts + 1):
        reply = stand_in_model(prompt, rng)
        data, error = validate(reply)
        if verbose:
            print(f"  attempt {attempt}: {reply[:70]!r}{'...' if len(reply) > 70 else ''}")
            print(f"    -> {'valid' if data else error}")
        if data:
            return data, attempt
        prompt = f"{task}\nYour previous answer was invalid: {error}\nReturn only the corrected JSON."
    return None, max_attempts


# 요청 네 개를 자세히 지켜봅니다.
task = 'Describe the lesson "Gradient descent" as JSON with fields title, difficulty (easy|medium|hard), minutes (integer), topics (list of strings).'
rng = random.Random(5)
for request in range(1, 5):
    print(f"request {request}:")
    ask(task, rng, verbose=True)

# %%
# 요청 1000개에 대해, 올바른 데이터를 얻는 비율은 얼마이고 모델 호출은 평균 몇 번 드는지 봅니다.
for max_attempts in [1, 2, 3]:
    rng = random.Random(0)
    results = [ask(task, rng, max_attempts) for _ in range(1000)]
    ok = sum(d is not None for d, _ in results)
    calls = sum(a for _, a in results)
    print(f"up to {max_attempts} attempt(s): {ok / 10:.1f}% valid, {calls / 1000:.2f} model calls per request on average")

# %%
# 검증은 "대체로 맞음"을 "맞거나, 아니면 분명한 실패"로 바꿔 줍니다. 오류 메시지가 중요합니다. 무엇이
# 틀렸는지 정확히 알려 주어야 모델이 고칠 단서를 얻습니다. 많은 API는 디코딩을 제약해서, 출력이
# 올바른 JSON으로 남는 토큰만 뽑히게 할 수도 있습니다(서빙 장 참고). 문법 오류는 사라지지만 틀린
# 값은 막지 못하므로 그래도 검증해야 합니다.
# 해 보기: 검증기가 "minutes"가 5의 배수인지도 확인하게 해 보세요.
