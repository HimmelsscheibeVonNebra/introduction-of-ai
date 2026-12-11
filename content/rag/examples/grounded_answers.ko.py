# 검색된 구절은 언제 근거가 되는가?
# RAG 시스템은 출처가 뒷받침하는 것만 답해야 합니다. 여기서는 대역 "생성기"가 인용 구절과 근거 문장을
# 붙인 답을 내놓습니다. 진짜 언어 모델이 아니라, 전형적인 실수가 들어가도록 일부러 쓴 "대본"입니다.
# 검사기는 다음을 모두 만족할 때만 답을 받아들입니다.
#   1. 인용한 구절이 이 질문에 대해 실제로 검색되었다.
#   2. 인용문이 그 구절에 글자 그대로 들어 있다.
#   3. 답에 나오는 숫자와 이름이 모두 인용문에도 있다.
# 검색이 관련된 것을 하나도 못 찾으면 시스템은 그렇게 말해야 합니다.

# %%
import math
import re
from collections import Counter

# 문서 모음: 짧은 구절 여섯 개이고, 각각 번호(P1~P6)가 있습니다.
PASSAGES = {
    "P1": "The Dartmouth workshop was held in the summer of 1956. John McCarthy coined the term artificial intelligence in the proposal for it.",
    "P2": "Minsky and Papert published Perceptrons in 1969 and showed that a single-layer perceptron cannot learn the XOR function.",
    "P3": "AlexNet won the ImageNet competition in 2012 by a large margin and started the deep-learning boom.",
    "P4": "The transformer architecture was introduced in 2017 in the paper Attention Is All You Need.",
    "P5": "Deep Blue defeated the world chess champion Garry Kasparov in 1997 using search rather than learning.",
    "P6": "AlphaGo beat Lee Sedol at Go in 2016 by combining deep neural networks with Monte Carlo tree search.",
}
# 검색할 때 무시할 단어들과, 글을 소문자 단어로 나누는 도우미 함수입니다.
STOP = set("a an the of and or to in is it was were by for with who what when which did how at on that".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


# BM25 키워드 검색을 준비합니다(검색 파이프라인 예제와 같은 공식). 구절별 단어 목록, 평균 길이,
# 그리고 각 단어가 들어 있는 구절의 수입니다.
doc_tokens = {k: tokens(v) for k, v in PASSAGES.items()}
avg_len = sum(map(len, doc_tokens.values())) / len(doc_tokens)
df = Counter(w for t in doc_tokens.values() for w in set(t))


# 질문에 대해 모든 구절의 점수를 매기고, 가장 좋은 것부터 나열해 돌려줍니다.
def bm25(query, k1=1.5, b=0.75):
    N = len(PASSAGES)
    scores = {}
    for pid, t in doc_tokens.items():
        tf, s = Counter(t), 0.0
        for w in tokens(query):
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg_len))
        scores[pid] = s
    return sorted(scores.items(), key=lambda kv: -kv[1])


# 검색: 상위 k개 구절 중 점수가 min_score 이상인 것만 돌려줍니다. 약한 일치는 충분하지 않으므로,
# 시스템이 "찾지 못했다"고 말할 수 있게 됩니다.
def retrieve(query, k=2, min_score=2.0):
    return [(pid, s) for pid, s in bm25(query)[:k] if s >= min_score]


# %%
# 글을 비교할 수 있게 만듭니다. 소문자로 바꾸고 글자와 숫자만 남겨서, 대문자와 문장부호의 차이는
# 무시합니다.
def normalise(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# 손으로: 대문자와 문장부호가 달라도 인용문은 구절과 여전히 일치합니다.
print("quote found in P2 despite different capitals:",
      normalise("MINSKY and Papert published Perceptrons in 1969") in normalise(PASSAGES["P2"]))


# 근거 검사입니다. (받아들이는가?, 이유)를 돌려줍니다. 순서대로 세 가지를 시험합니다. 인용한 구절이
# 검색되었는가, 인용문이 인용한 구절에 정말 있는가, 답에 나오는 연도와 이름이 모두 인용문에
# 있는가. 이유는 어느 시험에서 떨어졌는지 알려 줍니다.
def check(answer, retrieved_ids):
    pid, quote, text = answer["cite"], answer["quote"], answer["text"]
    if pid not in retrieved_ids:
        return False, f"cites {pid}, which was not retrieved for this question"
    if normalise(quote) not in normalise(PASSAGES[pid]):
        return False, f"quote not found in {pid}"
    claims = set(re.findall(r"\b\d{3,4}\b|\b[A-Z][a-z]+\b", text)) - {"The", "It", "A"}
    missing = [c for c in claims if c.lower() not in normalise(quote)]
    if missing:
        return False, f"answer states {missing}, which the quote does not support"
    return True, "supported"


# 대역 생성기의 출력: 모델이 "할 수 있는" 말입니다. 일부러 대본으로 썼습니다. 각 사례는 질문과, 답의 글,
# 인용한 구절, 내놓은 인용문으로 이루어져 있습니다.
CASES = [
    ("When was the Dartmouth workshop?",
     {"text": "It was held in 1956.", "cite": "P1", "quote": "was held in the summer of 1956"}),
    ("Who showed that perceptrons cannot learn XOR?",
     {"text": "Minsky and Papert showed it in 1969.", "cite": "P2", "quote": "Minsky and Papert published Perceptrons in 1969"}),
    ("When did AlexNet win ImageNet?",
     {"text": "AlexNet won in 2014.", "cite": "P3", "quote": "AlexNet won the ImageNet competition in 2012"}),
    ("When was the transformer introduced?",
     {"text": "In 2017.", "cite": "P4", "quote": "introduced in 2017 by researchers at Google Brain"}),
    ("Who did Deep Blue defeat?",
     {"text": "Deep Blue defeated Kasparov.", "cite": "P6", "quote": "defeated the world chess champion Garry Kasparov"}),
    ("Who did AlphaGo beat in 2016?",
     {"text": "AlphaGo beat Lee Sedol.", "cite": "P6", "quote": "AlphaGo beat Lee Sedol at Go in 2016"}),
    ("Did AlphaGo rely on search rather than learning?",
     {"text": "It relied on search rather than learning.", "cite": "P5", "quote": "using search rather than learning"}),
    ("Who invented backpropagation?",
     {"text": "Geoffrey Hinton invented it in 1986.", "cite": "P2", "quote": "single-layer perceptron"}),
]

# %%
# 모든 사례를 실행합니다. 구절을 검색하고, 무엇을 찾았는지 알리고, (찾은 것이 있으면) 제안된 답을
# 검사합니다. 아무것도 못 찾았으면 추측하지 않고 답을 보류합니다.
accepted = 0
for question, answer in CASES:
    hits = retrieve(question)
    ids = [pid for pid, _ in hits]
    print(f"Q: {question}")
    print(f"   retrieved: {', '.join(f'{p} ({s:.1f})' for p, s in hits) or 'nothing above threshold'}")
    if not hits:
        print("   -> ABSTAIN: the collection has no passage about this.\n")
        continue
    ok, reason = check(answer, ids)
    accepted += ok
    print(f"   model says: {answer['text']!r} [{answer['cite']}]")
    print(f"   -> {'ACCEPT' if ok else 'REJECT'}: {reason}\n")

print(f"{accepted} of {len(CASES)} proposed answers passed the evidence check")

# %%
# 거부된 답들은 전형적인 실패를 보여 줍니다. 진짜 인용문 옆의 틀린 숫자(2014 대 2012), 지어낸
# 인용문(P4에 "Google Brain" 문구는 없음), 엉뚱한 구절 인용(카스파로프는 P6이 아니라 P5에 있음).
# 마지막 질문은 문서 모음이 전혀 다루지 않으므로, 생성기가 무엇을 제안했든 정직한 출력은 "모른다"입니다.
#
# 이번에는 받아들여진 AlphaGo 답을 보세요. P5가 검색되었고 인용문도 진짜이지만, P5는 Deep Blue에 대한
# 구절이고 AlphaGo에 대한 주장은 거짓입니다(P6은 신경망을 탐색"과 함께" 썼다고 말합니다). 구절이
# 검색되고 정확히 인용되어도 그 주장의 근거가 아닐 수 있습니다. 문자열 검사는 지어낸 것은 잡아도
# 의미는 검사하지 못합니다. 실제 시스템은 함의 모델이나 LLM 심판을 더하고, 그 심판도 평가해야
# 합니다(평가와 신뢰 장 참고).
# 해 보기: check()를 확장해서 질문의 주제("AlphaGo")가 인용한 구절에 나와야 하게 해 보세요. 어떤 답이
# 달라지나요?
